function _polynomial_terms(nfeatures, degree)
    terms = [Int[]]
    level_start = 1
    for _ in 1:degree
        level_end = length(terms)
        for index in level_start:level_end
            term = terms[index]
            start_feature = isempty(term) ? 1 : last(term)
            for feature in start_feature:nfeatures
                push!(terms, [term; feature])
            end
        end
        level_start = level_end + 1
    end
    return terms
end

function _monomial_basis(inputs, terms)
    basis = ones(size(inputs, 1), length(terms))
    for (column, term) in enumerate(terms), feature in term
        @views basis[:, column] .*= inputs[:, feature]
    end
    return basis
end

function _polynomial_training_fit(dataset::Dataset{T}) where {T}
    nrows = min(dataset.n, 512)
    width = min(nrows ÷ 2, 128)
    nfeatures = dataset.nfeatures
    0 < nfeatures < width || return nothing
    degree = findlast(d -> binomial(nfeatures + d, d) <= width, 1:4)
    degree === nothing && return nothing

    rows = round.(Int, range(1, dataset.n; length=nrows))
    inputs = Matrix{Float64}(transpose(dataset.X[:, rows]))
    target = Float64.(dataset.y[rows])
    scales = vec(maximum(abs, inputs; dims=1))
    amplitude = maximum(abs, target)
    all(s -> isfinite(s) && s > 0, scales) && isfinite(amplitude) && amplitude > 0 ||
        return nothing
    inputs ./= transpose(scales)
    target ./= amplitude

    terms = _polynomial_terms(nfeatures, degree)
    basis = _monomial_basis(inputs, terms)
    fit = _full_rank_fit(basis)
    fit === nothing && return nothing
    coefficients = fit \ target
    cutoff = max(1e-12, 8 * eps(T)) * maximum(abs, coefficients)
    support = findall(coefficient -> abs(coefficient) > cutoff, coefficients)
    return (; terms, basis, target, coefficients, support, scales, amplitude)
end

function _multiply_feature(node, ::Type{T}, term, feature, multiply) where {T}
    variable = node(T; feature)
    return term.degree == 0 && term.constant && isone(term.val) ?
        variable : node(; op=multiply, l=term, r=variable)
end

function _expanded_polynomial(node, coefficients::AbstractVector{T}, terms, add, multiply) where {T}
    result = nothing
    for (coefficient, term) in zip(coefficients, terms)
        tree = node(; val=coefficient)
        for feature in term
            tree = _multiply_feature(node, T, tree, feature, multiply)
        end
        result = result === nothing ? tree : node(; op=add, l=result, r=tree)
    end
    return result
end

function _horner_polynomial(
    node, coefficients::AbstractVector{T}, powers, indices, order, level, add, multiply
) where {T}
    level > length(order) && return node(; val=coefficients[only(indices)])
    feature = order[level]
    groups = Dict{Int,Vector{Int}}()
    for index in indices
        power = powers[index, feature]
        push!(get!(() -> Int[], groups, power), index)
    end
    result = nothing
    for power in maximum(keys(groups)):-1:0
        if result !== nothing
            result = _multiply_feature(node, T, result, feature, multiply)
        end
        if haskey(groups, power)
            term = _horner_polynomial(
                node, coefficients, powers, groups[power], order, level + 1, add, multiply
            )
            result = result === nothing ? term : node(; op=add, l=result, r=term)
        end
    end
    return result
end

"""Propose one compact polynomial fit from a bounded library on training rows."""
function sparse_polynomial_seed(dataset::Dataset{T}, options::AbstractOptions) where {T}
    _ordinary_seed_problem(dataset, options) || return nothing, 0.0
    binary = options.operators.binops
    add = findfirst(op -> op === (+), binary)
    multiply = findfirst(op -> op === (*), binary)
    (add === nothing || multiply === nothing) && return nothing, 0.0

    fit = _polynomial_training_fit(dataset)
    fit === nothing && return nothing, 0.0
    (; terms, basis, target, support, scales, amplitude) = fit
    0 < length(support) <= 8 || return nothing, 0.0
    sparse_basis = @view basis[:, support]
    coefficients = sparse_basis \ target
    evaluations = length(target) / dataset.n
    maximum(abs, sparse_basis * coefficients .- target) <= max(1e-10, 32 * eps(T)) ||
        return nothing, evaluations

    tree, size = _polynomial_seed_tree(dataset, options, coefficients, terms[support], scales, amplitude, add, multiply)
    return _score_initial_seed(dataset, options, tree, size, evaluations)
end

function _polynomial_seed_tree(
    dataset::Dataset{T}, options, coefficients, sparse_terms, scales, amplitude, add, multiply
) where {T}
    raw = map(coefficients, sparse_terms) do coefficient, term
        value = amplitude * coefficient
        for feature in term
            value /= scales[feature]
        end
        return T(value)
    end
    all(value -> isfinite(value) && !iszero(value), raw) || return nothing, 0

    node = constructorof(options.node_type)
    best = nothing
    best_size = options.maxsize + 1
    function consider(tree)
        expression = create_expression(tree, options, dataset)
        complexity = compute_complexity(expression, options)
        if 0 < complexity < best_size && check_constraints(expression, dataset, options, options.maxsize, complexity)
            best, best_size = tree, complexity
        end
        return nothing
    end
    consider(_expanded_polynomial(node, raw, sparse_terms, add, multiply))

    # Put each used variable first once. A shared factor can shrink the tree
    # enough to fit maxsize, while the expanded form may have a shallower depth.
    features = sort!(unique(vcat(sparse_terms...)))
    powers = [count(==(feature), term) for term in sparse_terms, feature in 1:dataset.nfeatures]
    for shift in 0:(length(features) - 1)
        order = circshift(features, shift)
        tree = _horner_polynomial(node, raw, powers, eachindex(raw), order, 1, add, multiply)
        consider(tree)
    end
    return best, best_size
end


"""Fit N(x)/D(x) with D's constant fixed to one. The linear system is
N - y*(D-1) = y. A separate set of training rows checks the original quotient.
"""
function sparse_rational_seed(dataset::Dataset{T}, options::AbstractOptions) where {T}
    _ordinary_seed_problem(dataset, options) || return nothing, 0.0
    binary = options.operators.binops
    add, multiply, divide = (findfirst(==(op), binary) for op in (+, *, /))
    any(isnothing, (add, multiply, divide)) && return nothing, 0.0

    nrows = min(dataset.n, 512)
    nfit = 3 * nrows ÷ 4
    width = min(nfit ÷ 2, 128)
    2 * dataset.nfeatures + 1 <= width || return nothing, 0.0
    rows = round.(Int, range(1, dataset.n; length=nrows))
    X = Matrix{Float64}(transpose(dataset.X[:, rows]))
    y = Float64.(dataset.y[rows])
    scales = vec(maximum(abs, view(X, 1:nfit, :); dims=1))
    amplitude = maximum(abs, view(y, 1:nfit))
    all(s -> isfinite(s) && s > 0, scales) && isfinite(amplitude) && amplitude > 0 ||
        return nothing, 0.0
    X ./= transpose(scales)
    y ./= amplitude
    all(isfinite, X) && all(isfinite, y) || return nothing, 0.0

    evaluations = 0.0
    for degree in 1:2
        nterms = binomial(dataset.nfeatures + degree, degree)
        2 * nterms - 1 <= width || break
        terms = _polynomial_terms(dataset.nfeatures, degree)
        basis = _monomial_basis(X, terms)
        B = view(basis, 1:nfit, :)
        target = view(y, 1:nfit)
        design = hcat(B, -target .* view(B, :, 2:nterms))
        # One fit-row pass for each implicit system attempted.
        evaluations += nfit / dataset.n
        fit = _full_rank_fit(design)
        fit === nothing && continue
        coefficients = fit \ target
        cutoff = max(1e-12, 8 * eps(T)) * maximum(abs, coefficients)
        support = findall(c -> abs(c) > cutoff, coefficients)
        # Existing sparse-polynomial seeds admit at most eight learned terms.
        0 < length(support) <= 8 || continue
        nnum = count(<=(nterms), support)
        0 < nnum < length(support) || continue
        c = view(design, :, support) \ target
        num_indices = support[1:nnum]
        den_indices = support[(nnum + 1):end] .- nterms .+ 1
        num_coef, den_coef = c[1:nnum], c[(nnum + 1):end]
        check_rows = (nfit + 1):nrows
        numerator = view(basis, check_rows, num_indices) * num_coef
        denominator = 1 .+ view(basis, check_rows, den_indices) * den_coef
        error = maximum(abs, numerator ./ denominator .- view(y, check_rows))
        evaluations += length(check_rows) / dataset.n
        error <= max(1e-10, 32 * eps(T)) || continue

        num, _ = _polynomial_seed_tree(dataset, options, num_coef, terms[num_indices],
            scales, amplitude, add, multiply)
        den, _ = _polynomial_seed_tree(dataset, options, [1.0; den_coef],
            terms[[1; den_indices]], scales, 1.0, add, multiply)
        (num === nothing || den === nothing) && continue
        tree = constructorof(options.node_type)(; op=divide, l=num, r=den)
        expression = create_expression(tree, options, dataset)
        size = compute_complexity(expression, options)
        check_constraints(expression, dataset, options, options.maxsize, size) || continue
        seed, evaluations = _score_initial_seed(dataset, options, tree, size, evaluations)
        seed === nothing || return seed, evaluations
    end
    return nothing, evaluations
end
