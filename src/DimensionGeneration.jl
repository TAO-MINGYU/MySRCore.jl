module DimensionGenerationModule

using Random: AbstractRNG, default_rng, rand, shuffle!
import DynamicExpressions
import DynamicQuantities
using DynamicExpressions:
    AbstractExpression,
    AbstractExpressionNode,
    get_op_name,
    get_tree
using DynamicQuantities: DimensionError, dimension

using ..CheckConstraintsModule: check_constraints
using ..CoreModule: AbstractOptions, Dataset, DATA_TYPE, dimension_policy, sample_value
using ..CoreModule.OptionsStructModule: allowed_feature_indices
using ..CoreModule.OperatorGenerationModule: sample_operator_birth
using ..CoreModule.OperatorsModule: safe_pow
using ..CoreModule.ExponentPolicyModule: exponent_policy, exponent_fraction, sample_exponent, check_exponents, check_node_exponents

struct DimensionCandidate
    tree::Any
    output_dimension::Any
    node_count::Int
end

function _dimension_value(qtype, scalar_type::Type, output_dimension)
    return DynamicQuantities.constructorof(qtype)(one(scalar_type), output_dimension)
end

function _operator_name(op)
    try
        return lowercase(String(get_op_name(op)))
    catch
        return lowercase(string(op))
    end
end

function _is_expected_dimension_failure(error)
    return error isa DimensionError ||
        error isa MethodError ||
        error isa DomainError ||
        error isa InexactError ||
        error isa OverflowError ||
        error isa DimensionMismatch
end

function _known_transition(
    name::String,
    child_dimensions::Tuple,
    children::Union{Vector{DimensionCandidate},Tuple{Vararg{DimensionCandidate}}},
    qtype,
    scalar_type::Type,
    dimensionless,
    policy,
)
    if length(child_dimensions) == 2
        left, right = child_dimensions
        if name in ("+", "-", "plus", "sub")
            return left == right ? left : nothing
        elseif name in ("*", "×", "mult", "square", "cube")
            return dimension(
                _dimension_value(qtype, scalar_type, left) *
                _dimension_value(qtype, scalar_type, right)
            )
        elseif name in ("/", "÷")
            return dimension(
                _dimension_value(qtype, scalar_type, left) /
                _dimension_value(qtype, scalar_type, right)
            )
        elseif name in ("^", "pow", "pow_abs", "safe_pow")
            exponent_tree = children[2].tree
            exponent_tree = exponent_tree isa AbstractExpression ?
                get_tree(exponent_tree) : exponent_tree
            exponent_tree.degree == 0 || return nothing
            exponent_tree.constant || return nothing
            right == dimensionless || return nothing
            if policy !== nothing
                value = exponent_fraction(exponent_tree.val, policy)
                value === nothing && return nothing
                return left ^ value
            end
            try
                return dimension(
                    safe_pow(
                        _dimension_value(qtype, scalar_type, left),
                        exponent_tree.val,
                    )
                )
            catch e
                _is_expected_dimension_failure(e) && return nothing
                rethrow()
            end
        elseif name == "mod"
            return left == right ? left : nothing
        else
            return nothing
        end
    elseif length(child_dimensions) == 1
        child = first(child_dimensions)
        if name in ("neg", "-", "abs", "relu", "round", "floor", "ceil")
            return child
        elseif name in ("square",)
            return dimension(
                _dimension_value(qtype, scalar_type, child) *
                _dimension_value(qtype, scalar_type, child)
            )
        elseif name in ("cube",)
            return dimension(
                _dimension_value(qtype, scalar_type, child) *
                _dimension_value(qtype, scalar_type, child) *
                _dimension_value(qtype, scalar_type, child)
            )
        elseif name in ("sqrt", "safe_sqrt")
            try
                return dimension(sqrt(_dimension_value(qtype, scalar_type, child)))
            catch e
                _is_expected_dimension_failure(e) && return nothing
                rethrow()
            end
        elseif name == "cbrt"
            try
                return dimension(cbrt(_dimension_value(qtype, scalar_type, child)))
            catch e
                _is_expected_dimension_failure(e) && return nothing
                rethrow()
            end
        elseif name == "inv"
            try
                return dimension(inv(_dimension_value(qtype, scalar_type, child)))
            catch e
                _is_expected_dimension_failure(e) && return nothing
                rethrow()
            end
        elseif name in (
            "sin", "cos", "tan", "sinh", "cosh", "tanh", "asin", "acos", "atan",
            "asinh", "acosh", "atanh", "exp", "exp2", "exp10", "expm1", "log",
            "log2", "log10", "log1p", "erf", "erfc", "gamma", "sign",
        )
            return child == dimensionless ? dimensionless : nothing
        else
            return nothing
        end
    end
    return nothing
end

function _leaf_candidates(
    dataset::Dataset, options::AbstractOptions, nfeatures::Int, ::Type{T}, rng::AbstractRNG
) where {T}
    candidates = DimensionCandidate[]
    dimensions = dataset.X_dimensions
    for feature in allowed_feature_indices(options, min(nfeatures, length(dimensions)))
        push!(
            candidates,
            DimensionCandidate(
                DynamicExpressions.constructorof(options.node_type)(T; feature=feature),
                dimension(dimensions[feature]),
                1,
            ),
        )
    end
    dimensionless = dimension(dimensions[1] / dimensions[1])
    for _ in 1:4
        push!(
            candidates,
            DimensionCandidate(
                DynamicExpressions.constructorof(options.node_type)(
                    T; val=sample_value(rng, T, options)
                ),
                dimensionless,
                1,
            ),
        )
    end
    if exponent_policy(options) !== nothing
        for _ in 1:4
            push!(candidates, DimensionCandidate(
                DynamicExpressions.constructorof(options.node_type)(
                    T; val=sample_exponent(rng, T, exponent_policy(options))
                ), dimensionless, 1,
            ))
        end
    end
    return candidates
end

function _random_composition(rng::AbstractRNG, total::Int, parts::Int)
    total < parts && return nothing
    parts == 1 && return Int[total]
    if parts == 2
        first_part = rand(rng, 1:(total - 1))
        return Int[first_part, total - first_part]
    end
    available = collect(1:(total - 1))
    shuffle!(rng, available)
    cuts = sort!(available[1:(parts - 1)])
    values = Int[]
    previous = 0
    for cut in cuts
        push!(values, cut - previous)
        previous = cut
    end
    push!(values, total - previous)
    any(≤(0), values) && return nothing
    return values
end

function _make_operator_candidate(
    op,
    op_index::Int,
    children::Union{Vector{DimensionCandidate},Tuple{Vararg{DimensionCandidate}}},
    qtype,
    scalar_type::Type,
    node_type,
    dimensionless;
    options=nothing,
)
    policy = options === nothing ? nothing : exponent_policy(options)
    return _candidate_from_operator_name(_operator_name(op), op_index, children, qtype,
        scalar_type, node_type, dimensionless, policy, nothing, false,
        tree -> options === nothing || check_exponents(tree, options))
end

function _candidate_from_operator_name(
    operator_name::String, op_index::Int, children, qtype::Type{Q}, scalar_type::Type{T},
    node_type::Type{N}, dimensionless, policy, target, target_only::Bool, valid_exponents::F,
) where {Q,T,N,F}
    child_dimensions = children isa Tuple ? map(c -> c.output_dimension, children) :
        Tuple(candidate.output_dimension for candidate in children)
    output_dimension = _known_transition(
        operator_name,
        child_dimensions,
        children,
        qtype,
        scalar_type,
        dimensionless,
        policy,
    )
    output_dimension === nothing && return nothing
    target_only && output_dimension != target && return nothing
    child_trees = map(children) do candidate
        candidate.tree isa AbstractExpression ? get_tree(candidate.tree) : candidate.tree
    end
    tree = DynamicExpressions.constructorof(node_type)(;
        op=op_index,
        children=Tuple(child_trees),
    )
    valid_exponents(tree) || return nothing
    return DimensionCandidate(
        tree,
        output_dimension,
        1 + sum(candidate.node_count for candidate in children),
    )
end

function _valid_target(candidate::DimensionCandidate, target, options)
    return candidate.output_dimension == target && check_constraints(candidate.tree, options)
end

# Recover a strict starting population when its shortest carrier needs three
# feature leaves and the bounded random/closure proposals missed it.
function three_factor_carrier(dataset, options, nfeatures, ::Type{T}, rng) where {T}
    dimension_policy(options) === :strict || return nothing
    dims = dataset.X_dimensions
    (isnothing(dims) || isempty(dims) || isnothing(dataset.y_dimensions)) && return nothing
    length(options.nops) >= 2 && options.maxsize >= 5 || return nothing
    operators = [(i, op, _operator_name(op)) for (i, op) in enumerate(options.operators.ops[2])
                 if _operator_name(op) in ("*", "×", "mult", "/", "÷")]
    isempty(operators) && return nothing
    leaves = filter(c -> !c.tree.constant, _leaf_candidates(dataset, options, nfeatures, T, rng))
    by_unit = Dict{typeof(dimension(first(dims))),Vector{DimensionCandidate}}()
    for leaf in leaves
        push!(get!(Vector{DimensionCandidate}, by_unit, leaf.output_dimension), leaf)
    end
    qtype = typeof(first(dims))
    unitless = dimension(first(dims) / first(dims))
    target = _dimension_value(qtype, T, dimension(dataset.y_dimensions))
    make(op, i, a, b) = _make_operator_candidate(
        op, i, [a, b], qtype, T, options.node_type, unitless; options
    )
    for a in leaves, b in leaves, (i, op, _) in operators
        pair = make(op, i, a, b)
        isnothing(pair) && continue
        unit = _dimension_value(qtype, T, pair.output_dimension)
        for (j, outer, name) in operators, reverse in (false, true)
            needed = name in ("/", "÷") ? (reverse ? target * unit : unit / target) : target / unit
            matching = get(by_unit, dimension(needed), nothing)
            isnothing(matching) && continue
            for leaf in matching
                tree = reverse ? make(outer, j, leaf, pair) : make(outer, j, pair, leaf)
                isnothing(tree) && continue
                check_constraints(tree.tree, dataset, options, options.maxsize) && return tree.tree
            end
        end
    end
    return nothing
end

# A size-limited random proposal can miss a legal target that needs more factors.
# This wider closure runs only after all historical initialization paths fail.
function dimensional_carrier(dataset, options, nfeatures, ::Type{T}, rng) where {T}
    dimension_policy(options) === :strict || return nothing
    dims = dataset.X_dimensions
    (isnothing(dims) || isempty(dims) || isnothing(dataset.y_dimensions)) && return nothing
    leaves = _leaf_candidates(dataset, options, nfeatures, T, rng)
    candidate = _target_closure(leaves, options, dimension(dataset.y_dimensions),
        typeof(first(dims)), T, options.maxsize, dimension(first(dims) / first(dims)), dataset)
    return candidate === nothing ? nothing : candidate.tree
end

function _target_closure(
    leaves,
    options::AbstractOptions,
    target,
    qtype,
    ::Type{T},
    max_nodes::Int,
    dimensionless,
    dataset=nothing,
) where {T}
    node_type = options.node_type
    policy = exponent_policy(options)
    valid_exponents = if node_type <: DynamicExpressions.Node
        tree -> policy === nothing || check_node_exponents(tree, policy)
    else
        tree -> check_exponents(tree, options)
    end
    valid_tree = tree -> check_constraints(tree, options)
    valid_target = dataset === nothing ? valid_tree :
        tree -> check_constraints(tree, dataset, options, options.maxsize)
    return _target_closure(leaves, options.nops, options.operators.ops, node_type,
        policy, target, qtype, T, max_nodes, dimensionless, valid_exponents,
        valid_tree, valid_target, Val(dataset !== nothing))
end

@inline _retain_candidate!(states, candidate, ::Nothing, valid_tree) = push!(states, candidate)
function _retain_candidate!(states, candidate, seen::Set, valid_tree)
    candidate.output_dimension in seen && return
    valid_tree(candidate.tree) || return
    push!(seen, candidate.output_dimension)
    push!(states, candidate)
    return
end

function _target_closure(leaves, nops, operators, node_type::Type{N}, policy,
    target, qtype::Type{Q}, ::Type{T}, max_nodes::Int, dimensionless,
    valid_exponents::F, valid_tree::G, valid_target::H, ::Val{diverse}) where {N,Q,T,F,G,H,diverse}
    by_size = [DimensionCandidate[] for _ in 1:max_nodes]
    by_size[1] = leaves
    max_states = 64
    for candidate in leaves
        candidate.output_dimension == target && valid_target(candidate.tree) && return candidate
    end
    for node_count in 2:max_nodes
        states = by_size[node_count]
        seen = diverse ? Set{typeof(target)}() : nothing
        for degree in eachindex(nops)
            degree == 0 && continue
            for op_index in 1:nops[degree]
                op = operators[degree][op_index]
                operator_name = _operator_name(op)
                if degree == 1
                    child_sizes = (node_count - 1,)
                    for child in by_size[first(child_sizes)]
                        candidate = _candidate_from_operator_name(
                            operator_name, op_index, (child,), qtype, T, node_type,
                            dimensionless, policy, target, length(states) >= max_states, valid_exponents,
                        )
                        candidate === nothing && continue
                        candidate.output_dimension == target && valid_target(candidate.tree) && return candidate
                        length(states) < max_states && _retain_candidate!(states, candidate, seen, valid_tree)
                    end
                elseif degree == 2
                    for left_size in 1:(node_count - 2),
                        left in by_size[left_size],
                        right in by_size[(node_count - 1) - left_size]
                        candidate = _candidate_from_operator_name(
                            operator_name, op_index, (left, right), qtype, T, node_type,
                            dimensionless, policy, target, length(states) >= max_states, valid_exponents,
                        )
                        candidate === nothing && continue
                        candidate.output_dimension == target && valid_target(candidate.tree) && return candidate
                        length(states) < max_states && _retain_candidate!(states, candidate, seen, valid_tree)
                    end
                end
                length(states) >= max_states && !diverse && policy === nothing && break
            end
            length(states) >= max_states && !diverse && policy === nothing && break
        end
    end
    return nothing
end

function gen_random_tree_dimensional(
    dataset::Dataset,
    options::AbstractOptions,
    nlength::Int,
    nfeatures::Int,
    ::Type{T},
    rng::AbstractRNG=default_rng();
    max_nodes::Union{Nothing,Int}=nothing,
) where {T<:DATA_TYPE}
    policy = dimension_policy(options)
    policy in (:compatible, :strict) || return nothing
    dataset.X_dimensions === nothing && return nothing
    policy === :strict && dataset.y_dimensions === nothing && return nothing
    dimensions = dataset.X_dimensions
    isempty(dimensions) && return nothing
    qtype = typeof(first(dimensions))
    dimensionless = dimension(dimensions[1] / dimensions[1])
    budget = isnothing(max_nodes) ?
        max(1, min(options.maxsize, 1 + length(options.nops) * max(nlength, 1))) :
        max(1, min(options.maxsize, max_nodes))
    leaves = _leaf_candidates(dataset, options, nfeatures, T, rng)
    target_dimension = policy === :strict ? dimension(dataset.y_dimensions) : nothing

    if policy === :strict
        # Prefer a feature to a free constant when both have the target units.
        matching_features = filter(leaves) do leaf
            !leaf.tree.constant && _valid_target(leaf, target_dimension, options)
        end
        simple = isempty(matching_features) ? nothing : rand(rng, matching_features)
        if simple !== nothing && (budget == 1 || rand(rng, Bool))
            return simple.tree
        end

        # Try a few short combinations before the shortest-path closure. Intermediate
        # dimensions can also participate (e.g. a ratio followed by a product).
        pool = copy(leaves)
        degrees = [d for d in eachindex(options.nops) if options.nops[d] > 0 && d < budget]
        if !isempty(degrees)
            for _ in 1:12
                degree = rand(rng, degrees)
                children = rand(rng, pool, degree)
                1 + sum(child.node_count for child in children) <= budget || continue
                op_index = sample_operator_birth(rng, degree, options)
                candidate = _make_operator_candidate(
                    options.operators.ops[degree][op_index], op_index, children,
                    qtype, T, options.node_type, dimensionless; options,
                )
                candidate === nothing && continue
                check_constraints(candidate.tree, options) || continue
                if candidate.output_dimension == target_dimension &&
                    any(node -> node.degree == 0 && !node.constant, candidate.tree)
                    return candidate.tree
                end
                push!(pool, candidate)
            end
        end
        simple !== nothing && return simple.tree
        direct = _target_closure(
            leaves,
            options,
            target_dimension,
            qtype,
            T,
            budget,
            dimensionless,
        )
        direct !== nothing && return direct.tree
    end

    by_size = [DimensionCandidate[] for _ in 1:budget]
    by_size[1] = leaves
    max_states = 96
    max_trials = 128
    degree_choices = [d for d in eachindex(options.nops) if options.nops[d] > 0]
    isempty(degree_choices) && return nothing
    for node_count in 2:budget
        trials = 0
        while trials < max_trials && length(by_size[node_count]) < max_states
            trials += 1
            degree = rand(rng, degree_choices)
            parts = _random_composition(rng, node_count - 1, degree)
            parts === nothing && continue
            children = DimensionCandidate[]
            valid_parts = true
            for part in parts
                isempty(by_size[part]) && (valid_parts = false; break)
                push!(children, rand(rng, by_size[part]))
            end
            valid_parts || continue
            op_index = sample_operator_birth(rng, degree, options)
            candidate = _make_operator_candidate(
                options.operators.ops[degree][op_index],
                op_index,
                children,
                qtype,
                T,
                options.node_type,
                dimensionless; options,
            )
            candidate === nothing && continue
            push!(by_size[node_count], candidate)
            if policy === :strict && _valid_target(candidate, target_dimension, options)
                return candidate.tree
            end
        end
    end

    if policy === :strict
        for states in by_size, candidate in states
            _valid_target(candidate, target_dimension, options) && return candidate.tree
        end
        return nothing
    end

    available = DimensionCandidate[candidate for states in by_size for candidate in states]
    isempty(available) && return nothing
    shuffle!(rng, available)
    return first(available).tree
end

end # module DimensionGenerationModule
