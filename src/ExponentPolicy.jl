module ExponentPolicyModule

using Random: AbstractRNG
using DynamicExpressions:
    AbstractExpression, AbstractExpressionNode, get_tree, get_child, set_child!, constructorof

"""Finite, exact domain of constant exponents for the configured binary power operators."""
struct ExponentPolicy
    mode::Symbol
    bounds::Tuple{Float64,Float64}
    max_denominator::Int
    operator_indices::Vector{Int}
    candidates::Vector{Rational{Int}}
    values32::Vector{Float32}
    values64::Vector{Float64}
end

function Base.:(==)(a::ExponentPolicy, b::ExponentPolicy)
    return a.mode == b.mode && a.bounds == b.bounds &&
        a.max_denominator == b.max_denominator && a.operator_indices == b.operator_indices
end

function build_exponent_policy(mode, bounds, max_denominator, operator_indices)
    if mode === nothing
        bounds === nothing && max_denominator === nothing || throw(ArgumentError(
            "Set `exponent_mode` when specifying exponent bounds or a denominator limit.",
        ))
        return nothing
    end
    mode in (:integer, :fractional, :rational) || throw(ArgumentError(
        "`exponent_mode` must be nothing, :integer, :fractional, or :rational.",
    ))
    isempty(operator_indices) && throw(ArgumentError(
        "`exponent_mode` requires the built-in binary ^ (pow) operator.",
    ))
    bounds = something(bounds, (-4.0, 4.0))
    bounds isa Tuple && length(bounds) == 2 &&
        all(x -> x isa Real && !(x isa Bool) && isfinite(x), bounds) ||
        throw(ArgumentError("`exponent_range` must be a pair of finite real bounds."))
    lo, hi = Float64.(bounds)
    -1.0e6 <= lo <= hi <= 1.0e6 || throw(ArgumentError(
        "`exponent_range` must be ordered and contained in [-1e6, 1e6].",
    ))
    qmax = something(max_denominator, mode === :integer ? 1 : 8)
    qmax isa Integer && !(qmax isa Bool) && 1 <= qmax <= 256 ||
        throw(ArgumentError("`exponent_max_denominator` must be an integer in [1, 256]."))
    mode === :integer && qmax != 1 && throw(ArgumentError(
        "Integer exponents require `exponent_max_denominator=1` (or nothing).",
    ))
    candidates = Rational{Int}[]
    for q in (mode === :fractional ? 2 : 1):qmax
        first_p, last_p = ceil(Int, lo * q), floor(Int, hi * q)
        # Bound construction work as well as the resulting allocation.
        last_p - first_p > 1_000_000 && throw(ArgumentError("Exponent range is too large."))
        for p in first_p:last_p
            gcd(abs(p), q) == 1 || continue
            push!(candidates, p // q)
            length(candidates) > 100_000 && throw(ArgumentError(
                "Exponent policy exceeds 100000 candidates; reduce its range or denominator limit.",
            ))
        end
    end
    isempty(candidates) && throw(ArgumentError("The exponent policy has no legal candidates."))
    sort!(candidates)
    return ExponentPolicy(
        mode, (lo, hi), Int(qmax), operator_indices, candidates,
        Float32.(candidates), Float64.(candidates),
    )
end

exponent_policy(options) = hasproperty(options, :exponent_policy) ? options.exponent_policy : nothing
power_node(node, policy::ExponentPolicy) = node.degree == 2 && node.op in policy.operator_indices

candidate_values(policy::ExponentPolicy, ::Type{Float32}) = policy.values32
candidate_values(policy::ExponentPolicy, ::Type{Float64}) = policy.values64
candidate_values(::ExponentPolicy, ::Type{T}) where {T} = throw(ArgumentError(
    "Exponent restrictions currently require Float32 or Float64 expression constants; got $T.",
))

function validate_exponent_precision(options, ::Type{T}) where {T}
    policy = exponent_policy(options)
    policy === nothing && return nothing
    values = candidate_values(policy, T)
    allunique(values) || throw(ArgumentError(
        "Distinct exponent fractions collide at $T precision; narrow the exponent policy.",
    ))
    return nothing
end

function exponent_fraction(value, policy::ExponentPolicy)
    values = candidate_values(policy, typeof(value))
    isfinite(value) || return nothing
    i = searchsortedfirst(values, value)
    return i <= length(values) && values[i] == value ? policy.candidates[i] : nothing
end

function sample_exponent(rng::AbstractRNG, ::Type{T}, policy::ExponentPolicy) where {T}
    return rand(rng, candidate_values(policy, T))
end

function check_exponents(tree::AbstractExpressionNode, options)
    policy = exponent_policy(options)
    policy === nothing && return true
    return check_node_exponents(tree, policy)
end

function check_node_exponents(tree::AbstractExpressionNode, policy::ExponentPolicy)
    return all(tree) do node
        power_node(node, policy) || return true
        child = get_child(node, 2)
        return child.degree == 0 && child.constant &&
            exponent_fraction(child.val, policy) !== nothing
    end
end
check_exponents(ex::AbstractExpression, options) =
    exponent_policy(options) === nothing || check_exponents(get_tree(ex), options)

"""Identify constants by identity, including constants shared with non-exponent positions."""
function exponent_constants(tree::AbstractExpressionNode, options)
    refs = Base.IdSet{Any}()
    policy = exponent_policy(options)
    policy === nothing && return refs
    for node in tree
        if power_node(node, policy)
            child = get_child(node, 2)
            child.degree == 0 && child.constant && push!(refs, child)
        end
    end
    return refs
end

"""Generate legal exponents on newly generated trees; never use this to rewrite user input."""
function generate_exponents!(tree::AbstractExpressionNode{T}, options, rng) where {T}
    policy = exponent_policy(options)
    policy === nothing && return tree
    for node in tree
        power_node(node, policy) || continue
        child = get_child(node, 2)
        if !(child.degree == 0 && child.constant && exponent_fraction(child.val, policy) !== nothing)
            set_child!(node, constructorof(typeof(tree))(T; val=sample_exponent(rng, T, policy)), 2)
        end
    end
    return tree
end

function generate_exponents!(ex::AbstractExpression, options, rng)
    exponent_policy(options) === nothing && return ex
    generate_exponents!(get_tree(ex), options, rng)
    return ex
end

function constant_value(node, operators)
    node.degree == 0 && return node.constant ? node.val : nothing
    args = ntuple(i -> constant_value(get_child(node, i), operators), Int(node.degree))
    any(isnothing, args) && return nothing
    return try
        operators.ops[node.degree][node.op](args...)
    catch err
        err isa DomainError || err isa OverflowError || rethrow()
        nothing
    end
end

"""Fold only constant exponent subtrees, without approximating an illegal exponent."""
function normalize_exponents!(tree::AbstractExpressionNode{T}, options) where {T}
    policy = exponent_policy(options)
    policy === nothing && return tree
    for node in tree
        power_node(node, policy) || continue
        child = get_child(node, 2)
        child.degree == 0 && continue
        value = constant_value(child, options.operators)
        value === nothing && continue
        value = T(value)
        exponent_fraction(value, policy) === nothing && continue
        set_child!(node, constructorof(typeof(tree))(T; val=value), 2)
    end
    return tree
end

function normalize_exponents!(ex::AbstractExpression, options)
    exponent_policy(options) === nothing && return ex
    normalize_exponents!(get_tree(ex), options)
    return ex
end

function exponent_signature(ex, options)
    policy = exponent_policy(options)
    policy === nothing && return ()
    tree = ex isa AbstractExpression ? get_tree(ex) : ex
    return Tuple(
        child.degree == 0 && child.constant ? child.val : nothing
        for node in tree if power_node(node, policy)
        for child in (get_child(node, 2),)
    )
end

function _literal_arithmetic(ex)
    ex isa Real && return Float64(ex)
    ex isa Expr && ex.head === :call || return nothing
    op = first(ex.args)
    f = op === :+ ? (+) : op === :- ? (-) : op === :* ? (*) :
        op in (:/, ://) ? (/) : op === :^ ? (^) : nothing
    f === nothing && return nothing
    values = map(_literal_arithmetic, ex.args[2:end])
    any(isnothing, values) && return nothing
    return try
        f(values...)
    catch err
        err isa DomainError || err isa OverflowError || err isa MethodError || rethrow()
        nothing
    end
end

function _normalize_power_syntax(ex, policy, ::Type{T}) where {T}
    ex isa Expr || return ex
    args = map(arg -> _normalize_power_syntax(arg, policy, T), ex.args)
    if ex.head === :call && length(args) == 3 && first(args) in (:^, :pow)
        value = _literal_arithmetic(args[3])
        if value !== nothing
            value = T(value)
            exponent_fraction(value, policy) === nothing && throw(ArgumentError(
                "Guess expression violates the configured exponent policy.",
            ))
            args[3] = value
        end
    end
    return Expr(ex.head, args...)
end

"""Parse constant exponent arithmetic before operator-vocabulary validation.

This intentionally does not eval Julia code: only literal arithmetic in the
right operand of ^/pow is interpreted. In particular, x^(1/3) does not require
the division operator to be part of the evolving expression vocabulary.
"""
function normalize_exponent_input(input, options, ::Type{T}) where {T}
    policy = exponent_policy(options)
    policy === nothing && return input
    if input isa NamedTuple
        return map(input) do source
            source isa AbstractString || return source
            source = replace(source, r"#(\d+)" => s"__mysr_exponent_arg_\1")
            normalized = _normalize_power_syntax(Meta.parse(source), policy, T)
            return replace(string(normalized), r"__mysr_exponent_arg_(\d+)" => s"#\1")
        end
    end
    input isa AbstractString && return _normalize_power_syntax(Meta.parse(input), policy, T)
    input isa Expr && return _normalize_power_syntax(input, policy, T)
    return input
end

end
