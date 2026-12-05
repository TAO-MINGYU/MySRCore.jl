using LinearAlgebra: ColumnNorm, qr, rank
using LossFunctions: L2DistLoss
using Statistics: mean
using DynamicExpressions: Expression, Node
using ..ComplexityModule: compute_complexity
using ..CoreModule: safe_log, safe_sqrt
using ..InverseFunctionsModule: approx_inverse
using ..LossFunctionsModule: eval_cost
using ..PopMemberModule: PopMember

function _full_rank_fit(basis)
    factorization = qr(basis, ColumnNorm())
    return rank(factorization.R) == size(basis, 2) ? factorization : nothing
end

function _integer_powers(inputs, target, maxsize)
    log_inputs = log.(abs.(inputs))
    log_target = log.(abs.(target))
    all(isfinite, log_inputs) && all(isfinite, log_target) || return nothing
    log_inputs .-= mean(log_inputs; dims=1)
    fit = _full_rank_fit(log_inputs)
    fit === nothing && return nothing
    slopes = fit \ (log_target .- mean(log_target))
    max_power = (maxsize - 1) ÷ 2
    powers = map(slopes) do slope
        nearest = round(slope)
        return abs(nearest) <= max_power && abs(nearest - slope) <= 0.2 ?
            Int(nearest) : 0
    end
    return any(!iszero, powers) && 2 * sum(abs, powers) < maxsize ? powers : nothing
end

function _quadratic_tree(node, ::Type{T}, coefficients, terms, scales, add, multiply) where {T}
    result = nothing
    for (coefficient, (first, second)) in zip(coefficients, terms)
        iszero(coefficient) && continue
        if first != 0
            coefficient /= scales[first]
            second != 0 && (coefficient /= scales[second])
        end
        value = T(coefficient)
        isfinite(value) && !iszero(value) || return nothing
        term = node(; val=value)
        if first != 0
            feature = node(T; feature=first)
            if second != 0
                feature = node(; op=multiply, l=feature, r=node(T; feature=second))
            end
            term = isone(value) ? feature : node(; op=multiply, l=term, r=feature)
        end
        result = result === nothing ? term : node(; op=add, l=result, r=term)
    end
    return result
end

function _unweighted_l2_seed_problem(dataset::Dataset{T}, options::AbstractOptions) where {T}
    T <: Union{Float32,Float64} || return false
    dataset.weights === nothing && dataset.y !== nothing || return false
    dataset.use_baseline && isfinite(dataset.baseline_loss) && dataset.baseline_loss > 0 ||
        return false
    options.loss_function === nothing && options.loss_function_expression === nothing ||
        return false
    options.uncertainty_mode === :none &&
        (options.loss_preset === :l2 ||
         (options.loss_preset === :default && options.elementwise_loss isa L2DistLoss)) ||
        return false
    return options.expression_type === Expression && options.node_type <: Node &&
        options.popmember_type === PopMember
end

function _ordinary_seed_problem(dataset::Dataset, options::AbstractOptions)
    return _unweighted_l2_seed_problem(dataset, options) && dimension_policy(options) === :ignore &&
        options.population_profiles === nothing && exponent_policy(options) === nothing
end

function _score_initial_seed(
    dataset::Dataset{T}, options, tree, size, evaluations; max_relative_loss=eps(T)
) where {T}
    tree === nothing && return nothing, evaluations
    expression = create_expression(tree, options, dataset)
    cost, loss = eval_cost(dataset, expression, options; complexity=size)
    evaluations += 1
    isfinite(cost) && loss / dataset.baseline_loss <= max_relative_loss || return nothing, evaluations
    member = PopMember(expression, cost, loss, options, size; deterministic=options.deterministic)
    return member, evaluations
end

"""Propose one product of integer powers and a low-degree residual from training data."""
function multiplicative_seed(dataset::Dataset, options::AbstractOptions)
    _ordinary_seed_problem(dataset, options) || return nothing, 0.0
    T = eltype(dataset.X)
    2 <= dataset.nfeatures <= 8 && dataset.n >= 32 || return nothing, 0.0

    binary = options.operators.binops
    add = findfirst(op -> op === (+), binary)
    multiply = findfirst(op -> op === (*), binary)
    divide = findfirst(op -> op === (/), binary)
    any(isnothing, (add, multiply, divide)) && return nothing, 0.0

    # Bound the structure fit independently of dataset size. Native evaluation
    # of the resulting expression always uses the full training data.
    rows = round.(Int, range(1, dataset.n; length=min(dataset.n, 2048)))
    inputs = Matrix{Float64}(transpose(dataset.X[:, rows]))
    target = Float64.(dataset.y[rows])
    powers = _integer_powers(inputs, target, options.maxsize)
    powers === nothing && return nothing, 0.0
    factor = ones(length(rows))
    for (feature, power) in pairs(powers)
        iszero(power) || (factor .*= @view(inputs[:, feature]) .^ power)
    end
    residual = target ./ factor
    all(isfinite, residual) || return nothing, 0.0
    amplitude = maximum(abs, residual)
    amplitude > 0 || return nothing, 0.0

    remaining = findall(iszero, powers)
    terms = [(0, 0); [(i, 0) for i in remaining];
             [(i, j) for i in remaining for j in remaining if i <= j]]
    length(rows) >= 2 * length(terms) || return nothing, 0.0
    scales = vec(maximum(abs, inputs; dims=1))
    inputs ./= transpose(scales)
    basis = ones(length(rows), length(terms))
    for (column, (first, second)) in enumerate(terms)
        if first != 0
            basis[:, column] .= @view(inputs[:, first])
            second != 0 && (basis[:, column] .*= @view(inputs[:, second]))
        end
    end
    fit = _full_rank_fit(basis)
    fit === nothing && return nothing, 0.0

    node = constructorof(options.node_type)
    tolerance = max(1e-8, 64 * eps(T))
    best = nothing
    best_size = options.maxsize + 1
    evaluations = 0.0
    for outer in (identity, safe_sqrt, exp, safe_log)
        operator = findfirst(op -> op === outer, options.operators.unaops)
        outer === identity || operator !== nothing || continue
        scale = outer === safe_log ? 1.0 : amplitude
        if outer === safe_sqrt || outer === exp
            scale = copysign(scale, first(residual))
            all(value -> value / scale > 0, residual) || continue
        end
        normalized = residual ./ scale
        inner_target = approx_inverse(outer).(normalized)
        all(isfinite, inner_target) || continue
        coefficients = fit \ inner_target
        cutoff = tolerance * maximum(abs, coefficients)
        coefficients[abs.(coefficients) .<= cutoff] .= 0.0
        fitted = outer.(basis * coefficients)
        evaluations += length(rows) / dataset.n
        maximum(abs, fitted .- normalized) <= tolerance * maximum(abs, normalized) || continue

        tree = _quadratic_tree(node, T, coefficients, terms, scales, add, multiply)
        tree === nothing && continue
        outer === identity || (tree = node(; op=operator, l=tree))
        value = T(scale)
        isfinite(value) && !iszero(value) || continue
        isone(value) || (tree = node(; op=multiply, l=node(; val=value), r=tree))
        for (feature, power) in pairs(powers), _ in 1:abs(power)
            op = power > 0 ? multiply : divide
            tree = node(; op, l=tree, r=node(T; feature))
        end
        size = compute_complexity(tree, options)
        0 < size < best_size && check_constraints(tree, dataset, options, options.maxsize, size) || continue
        best, best_size = tree, size
    end

    return _score_initial_seed(dataset, options, best, best_size, evaluations)
end
