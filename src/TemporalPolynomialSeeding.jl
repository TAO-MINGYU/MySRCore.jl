using LinearAlgebra: UpperTriangular, norm

const TEMPORAL_INTEGRAL_ERROR_LIMIT = 0.05
const TEMPORAL_RAW_ERROR_LIMIT = 0.15

function _matches_centered_derivative(dataset)
    n = dataset.n
    n >= 32 || return false
    centers = round.(Int, range(2, n - 1; length=min(n - 2, 512)))
    target = Float64.(dataset.y[centers])
    target_norm = norm(target .- mean(target))
    isfinite(target_norm) && target_norm > 0 || return false
    for feature in axes(dataset.X, 1)
        @views difference = (Float64.(dataset.X[feature, centers .+ 1]) .-
            Float64.(dataset.X[feature, centers .- 1])) ./ 2
        energy = sum(abs2, difference)
        isfinite(energy) && energy > 0 || continue
        factor = sum(difference .* target) / energy
        isfinite(factor) && !iszero(factor) || continue
        norm(factor .* difference .- target) <= 1e-6 * target_norm && return true
    end
    return false
end

# Average the local interpolant over the two sampling intervals spanned by
# the verified central difference. The offset is already in units of sample steps.
function _integrated_basis(basis, radius)
    offsets = -radius:radius
    moment_matrix = [Float64(offset)^degree for degree in 0:(2 * radius), offset in offsets]
    moments = [iseven(degree) ? 1.0 / (degree + 1) : 0.0 for degree in 0:(2 * radius)]
    weights = moment_matrix \ moments
    nrows = size(basis, 1) - 2 * radius
    result = zeros(nrows, size(basis, 2))
    for (start, weight) in enumerate(weights)
        @views result .+= weight .* basis[start:(start + nrows - 1), :]
    end
    return result
end

function _temporal_supports(record, basis, target)
    nterms = size(basis, 2)

    # Remove the least supported coefficient on the backward path. The row
    # norms of the inverse triangular factor account for correlated columns.
    support = collect(1:nterms)
    while !isempty(support)
        columns = @view basis[:, support]
        fit = _full_rank_fit(columns)
        fit === nothing && break
        coefficients = fit \ target
        length(support) <= 9 && record(support, coefficients, columns)
        length(support) == 1 && break
        inverse_R = inv(UpperTriangular(fit.R))
        deviations = vec(sqrt.(sum(abs2, inverse_R; dims=2)))
        weakest = argmin(abs.(coefficients[fit.p]) ./ deviations)
        deleteat!(support, fit.p[weakest])
    end

    # Extend the forward path using gains after projecting out selected terms.
    empty!(support)
    residual = target
    projected = basis
    for _ in 1:min(9, nterms)
        gain = fill(-Inf, nterms)
        for column in axes(projected, 2)
            column in support && continue
            direction = @view projected[:, column]
            scale = norm(direction)
            scale > 1e-10 && (gain[column] = abs(sum(residual .* direction)) / scale)
        end
        best = argmax(gain)
        isfinite(gain[best]) || break
        push!(support, best)
        columns = @view basis[:, support]
        fit = _full_rank_fit(columns)
        fit === nothing && break
        coefficients = fit \ target
        record(support, coefficients, columns)
        residual = target - columns * coefficients
        length(support) < min(9, nterms) && (projected = basis - columns * (fit \ basis))
    end
    return nothing
end

struct TemporalPolynomialFit
    error::Float64
    raw_error::Float64
    support::Vector{Int}
    coefficients::Vector{Float64}
end

"""Propose a sparse polynomial only when adjacent training rows identify a derivative."""
function temporal_polynomial_seed(dataset::Dataset, options::AbstractOptions)
    _ordinary_seed_problem(dataset, options) || return nothing, 0.0
    binary = options.operators.binops
    add = findfirst(op -> op === (+), binary)
    multiply = findfirst(op -> op === (*), binary)
    (add === nothing || multiply === nothing) && return nothing, 0.0
    nrows = min(dataset.n, 512)
    width = min((nrows - 8) ÷ 2, 35)
    nfeatures = dataset.nfeatures
    0 < nfeatures < width || return nothing, 0.0
    degree = findlast(d -> binomial(nfeatures + d, d) <= width, 1:4)
    degree !== nothing && _matches_centered_derivative(dataset) || return nothing, 0.0

    # The integral dictionary operates on contiguous rows, without resampling
    # the time grid. The final candidate is evaluated on every training row.
    inputs = Matrix{Float64}(transpose(dataset.X[:, 1:nrows]))
    target = Float64.(dataset.y[1:nrows])
    scales = vec(maximum(abs, inputs; dims=1))
    amplitude = maximum(abs, target)
    all(s -> isfinite(s) && s > 0, scales) && isfinite(amplitude) && amplitude > 0 ||
        return nothing, 0.0
    inputs ./= transpose(scales)
    target ./= amplitude
    target_norm = norm(target .- mean(target))
    target_norm > 0 || return nothing, 0.0
    terms = _polynomial_terms(nfeatures, degree)
    basis = _monomial_basis(inputs, terms)

    fits = TemporalPolynomialFit[]
    evaluations = 0.0
    previous = _integrated_basis(basis, 1)
    for radius in 2:4
        integrated = _integrated_basis(basis, radius)
        discrepancy = vec(maximum(abs, integrated .- @view(previous[2:(end - 1), :]); dims=2))
        convergence_order = sortperm(discrepancy)
        centered_target = @view target[(radius + 1):(end - radius)]
        for fraction in (1.0, 0.75, 0.5)
            count = ceil(Int, fraction * length(centered_target))
            count >= length(terms) || continue
            rows = sort!(convergence_order[1:count])
            local_basis = @view integrated[rows, :]
            local_target = @view centered_target[rows]
            local_norm = norm(local_target .- mean(local_target))
            local_norm > 0 || continue
            _temporal_supports(local_basis, local_target) do support, coefficients, columns
                error = norm(columns * coefficients .- local_target) / local_norm
                evaluations += length(local_target) / dataset.n
                error <= TEMPORAL_INTEGRAL_ERROR_LIMIT || return nothing
                raw_error = norm((@view basis[:, support]) * coefficients .- target) / target_norm
                evaluations += nrows / dataset.n
                raw_error <= TEMPORAL_RAW_ERROR_LIMIT || return nothing
                push!(fits, TemporalPolynomialFit(error, raw_error, copy(support), coefficients))
                return nothing
            end
        end
        previous = integrated
    end

    # Establish the error band using the best legal tree. An unrepresentable
    # support cannot prevent the proposal of a valid next-best support.
    sort!(fits; by=fit -> (fit.error, fit.raw_error))
    best_error = Inf
    best_terms = typemax(Int)
    best_tree = nothing
    best_size = 0
    for fit in fits
        fit.error <= 4 * best_error || break
        length(fit.support) < best_terms || continue
        tree, size = _polynomial_seed_tree(
            dataset, options, fit.coefficients, terms[fit.support], scales, amplitude, add, multiply
        )
        tree === nothing && continue
        best_tree, best_size = tree, size
        best_error = min(best_error, fit.error)
        best_terms = length(fit.support)
    end
    return _score_initial_seed(
        dataset, options, best_tree, best_size, evaluations;
        max_relative_loss=TEMPORAL_RAW_ERROR_LIMIT^2,
    )
end
