# Modified from SymbolicRegression.jl 2.0.0-beta.8 for MySRCore.
module TemplateExpressionModule

using Random: AbstractRNG
using StatsBase: StatsBase
using Compat: Fix
using Random: default_rng
using DynamicDiff: DynamicDiff
using DispatchDoctor: @unstable, @stable
using StyledStrings: @styled_str, annotatedstring
using DynamicExpressions:
    DynamicExpressions as DE,
    AbstractStructuredExpression,
    AbstractExpressionNode,
    AbstractExpression,
    AbstractOperatorEnum,
    Node,
    OperatorEnum,
    GenericOperatorEnum,
    Metadata,
    EvalContext,
    get_contents,
    get_metadata,
    get_operators,
    get_variable_names,
    get_tree,
    with_metadata,
    with_contents,
    node_type,
    count_nodes,
    preserve_sharing
using DynamicExpressions.InterfacesModule:
    ExpressionInterface, Interfaces, @implements, all_ei_methods_except, Arguments
using DynamicExpressions.ExpressionModule: _copy
using DynamicExpressions.ExpressionAlgebraModule: apply_operator

using ..UtilsModule: FixKws
using ..CoreModule:
    AbstractOptions,
    Options,
    Dataset,
    CoreModule as CM,
    ConstantMutation,
    DATA_TYPE,
    AbstractExpressionSpec,
    ExpressionSpecModule as ES
using ..ConstantOptimizationModule: ConstantOptimizationModule as CO
using ..InterfaceDynamicExpressionsModule: InterfaceDynamicExpressionsModule as IDE
using ..InterfaceDynamicExpressionsModule: _process_eval_options
using ..MutationFunctionsModule: MutationFunctionsModule as MF
using ..ExpressionBuilderModule: ExpressionBuilderModule as EB
using ..HallOfFameModule: HallOfFameModule as HOF
using ..CheckConstraintsModule: CheckConstraintsModule as CC
using ..ComplexityModule: ComplexityModule
using ..LossFunctionsModule: LossFunctionsModule as LF
using ..MutateModule: MutateModule as MM
using ..PopMemberModule: PopMember, AbstractPopMember
using ..PopulationSeedingModule: PopulationSeedingModule as PS
using ..ComposableExpressionModule:
    AbstractComposableExpression, ComposableExpression, ValidVector, get_eval_context

struct ParamVector{T} <: AbstractVector{T}
    _data::Vector{T}
end
Base.size(pv::ParamVector) = size(pv._data)
Base.getindex(pv::ParamVector, i::Integer) = pv._data[i]

# TODO: This likely slows down evaluation a bit. In the future
#       we might want to have integers passed explicitly.
Base.getindex(pv::ParamVector, i::Number) = pv[Int(i)]

function Base.setindex!(::ParamVector, _, _)
    return error(
        "ParamVector should be treated as read-only. Create a new ParamVector instead."
    )
end
function Base.getindex(pv::ParamVector, I::ValidVector)
    data = pv[I.x]
    return ValidVector(data, I.valid)
end
function Base.copy(pv::ParamVector)
    return ParamVector(copy(pv._data))
end

"""
    TemplateStructure{K,E,NF} <: Function

A struct that defines a prescribed structure for a `TemplateExpression`,
including functions that define the result in different contexts.

The `K` parameter is used to specify the symbols representing the inner expressions.
If not declared using the constructor `TemplateStructure{K}(...)`, the keys of the
`variable_constraints` `NamedTuple` will be used to infer this.

The `Kp` parameter is used to specify the symbols representing the parameters, if any.

# Fields
- `combine`: Required function taking a `NamedTuple` of `ComposableExpression`s (sharing the keys `K`),
    and then tuple representing the data of `ValidVector`s. For example,
    `((; f, g), (x1, x2, x3)) -> f(x1, x2) + g(x3)` would be a valid `combine` function. You may also
    re-use the callable expressions and use different inputs, such as
    `((; f, g), (x1, x2)) -> f(x1 + g(x2)) - g(x1)` is another valid choice.
- `num_features`: Optional `NamedTuple` of function keys => integers representing the number of
    features used by each expression. If not provided, it will be inferred using the `combine`
    function. For example, if `f` takes two arguments, and `g` takes one, then
    `num_features = (; f=2, g=1)`.
- `num_parameters`: Optional `NamedTuple` of parameter keys => integers representing the number of
    parameters required for each parameter vector.
- `prototype`: Optional example dataset element used as dummy data when inferring `num_features`.
    This is useful when `combine` only accepts a custom element type. Defaults to `1.0`.
"""
struct TemplateStructure{K,Kp,E<:Function,NF<:NamedTuple{K},NP<:NamedTuple{Kp}} <: Function
    combine::E
    num_features::NF
    num_parameters::NP
end

# Template combiners may contain fixed mathematical operations which are not
# part of the evolutionary search vocabulary.  Keep those operations available
# to the composable inner expressions without adding them to `Options.operators`
# (which remains the set used for tree generation and mutation).
const _TEMPLATE_UNARY_OPERATORS = (
    sin,
    cos,
    tan,
    sinh,
    cosh,
    tanh,
    asin,
    acos,
    asinh,
    acosh,
    atanh,
    log,
    log2,
    log10,
    log1p,
    exp,
    exp2,
    exp10,
    expm1,
    abs,
    real,
    imag,
    conj,
    floor,
    ceil,
    round,
    trunc,
    inv,
    sqrt,
    cbrt,
    abs2,
    sign,
    identity,
)
const _TEMPLATE_BINARY_OPERATORS = (+, -, *, /, ^, mod, log, max, min)

function _append_missing_template_operators(existing::Tuple, extras::Tuple)
    additions = Tuple(
        op for op in extras if all(existing_op -> existing_op !== op, existing)
    )
    return (existing..., additions...)
end

function _template_operators(operators::OperatorEnum)
    old_ops = operators.ops
    n = max(length(old_ops), 2)
    ops = ntuple(n) do degree
        current = degree <= length(old_ops) ? old_ops[degree] : ()
        return if degree == 1
            _append_missing_template_operators(current, _TEMPLATE_UNARY_OPERATORS)
        elseif degree == 2
            _append_missing_template_operators(current, _TEMPLATE_BINARY_OPERATORS)
        else
            current
        end
    end
    return OperatorEnum(ops)
end

function _template_operators(operators::GenericOperatorEnum)
    old_ops = operators.ops
    n = max(length(old_ops), 2)
    ops = ntuple(n) do degree
        current = degree <= length(old_ops) ? old_ops[degree] : ()
        return if degree == 1
            _append_missing_template_operators(current, _TEMPLATE_UNARY_OPERATORS)
        elseif degree == 2
            _append_missing_template_operators(current, _TEMPLATE_BINARY_OPERATORS)
        else
            current
        end
    end
    return GenericOperatorEnum(ops)
end

_template_operators(operators::Union{AbstractOperatorEnum,Nothing}) = operators

function _with_template_operators(
    ex::AbstractComposableExpression, operators::AbstractOperatorEnum
)
    return with_metadata(ex; operators)
end
_with_template_operators(ex, ::Union{AbstractOperatorEnum,Nothing}) = ex

"""
    _template_call(op, args...)

Call a function from a template combiner while constructing its structural AST.

Template combiners are normally evaluated with `ValidVector` values. During
`get_tree`, however, their arguments are `ComposableExpression`s. User-defined
functions commonly provide methods for the concrete value type and
`ValidVector`, but not for `ComposableExpression`; dispatching directly to such
a function would make AST construction fail with a misleading `MethodError`.
For composable arguments we therefore register the function as a temporary
operator and let DynamicExpressions build the corresponding node. The operator
is attached only to the temporary expressions used for AST construction; the
search/evaluation operator vocabulary is never mutated.
"""
function _template_call(op, args...)
    if !any(arg -> arg isa AbstractComposableExpression, args)
        return op(args...)
    end
    try
        return op(args...)
    catch err
        # Do not reinterpret a MethodError raised *inside* a valid custom
        # implementation as an AST-recording request.  Only dispatch failure
        # for the operator itself is eligible for the symbolic fallback.
        err isa MethodError && getfield(err, :f) === op || rethrow()
        return _template_apply_operator(op, args...)
    end
end

function _template_operator_enum(operators::OperatorEnum, op, degree::Integer)
    degree >= 1 || throw(ArgumentError("Template operators must have positive arity."))
    degree <= 2 || throw(
        ArgumentError(
            "Custom template operator $(op) has arity $degree, but the " *
            "current expression node supports at most binary operators.",
        ),
    )
    old_ops = operators.ops
    n = max(length(old_ops), degree)
    additions = ntuple(n) do d
        current = d <= length(old_ops) ? old_ops[d] : ()
        if d == degree && all(existing -> existing !== op, current)
            return (current..., op)
        end
        return current
    end
    return OperatorEnum(additions)
end

function _template_operator_enum(operators::GenericOperatorEnum, op, degree::Integer)
    degree >= 1 || throw(ArgumentError("Template operators must have positive arity."))
    degree <= 2 || throw(
        ArgumentError(
            "Custom template operator $(op) has arity $degree, but the " *
            "current expression node supports at most binary operators.",
        ),
    )
    old_ops = operators.ops
    n = max(length(old_ops), degree)
    additions = ntuple(n) do d
        current = d <= length(old_ops) ? old_ops[d] : ()
        if d == degree && all(existing -> existing !== op, current)
            return (current..., op)
        end
        return current
    end
    return GenericOperatorEnum(additions)
end

function _template_apply_operator(op, args...)
    expr_idx = findfirst(arg -> arg isa AbstractComposableExpression, args)
    expr_idx === nothing && return op(args...)
    example = args[expr_idx]::AbstractComposableExpression
    degree = length(args)
    operators = get_operators(example)
    template_operators = _template_operator_enum(operators, op, degree)
    ast_args = map(args) do arg
        if arg isa AbstractComposableExpression
            return _with_template_operators(arg, template_operators)
        end
        return arg
    end
    return apply_operator(op, ast_args...)
end

function TemplateStructure{K}(
    combine::E,
    _deprecated_num_features=nothing;
    num_features=nothing,
    num_parameters=nothing,
    prototype=nothing,
) where {K,E<:Function}
    return TemplateStructure{K,()}(
        combine, _deprecated_num_features; num_features, num_parameters, prototype
    )
end
function TemplateStructure{K,Kp}(
    combine::E,
    _deprecated_num_features=nothing;
    num_features::Union{NamedTuple{K},Nothing}=nothing,
    num_parameters::Union{NamedTuple{Kp},Nothing}=nothing,
    prototype=nothing,
) where {K,Kp,E<:Function}
    if _deprecated_num_features !== nothing
        Base.depwarn(
            "Passing `num_features` as an argument is deprecated, pass it explicitly as a keyword argument instead",
            :TemplateStructure,
        )
    end
    if !isempty(Kp)
        @assert(
            num_parameters !== nothing,
            "Expected `num_parameters` to be provided to indicate the number of parameters for each symbol in `$Kp`"
        )
    end
    num_parameters = @something(num_parameters, NamedTuple(),)
    num_features = @something(
        num_features,
        _deprecated_num_features,
        infer_variable_constraints(Val(K), num_parameters, combine, prototype)
    )
    all(value -> value isa Integer && value >= 0, values(num_features)) ||
        throw(ArgumentError("TemplateStructure num_features must be non-negative integers."))
    all(value -> value isa Integer && value > 0, values(num_parameters)) ||
        throw(ArgumentError("TemplateStructure num_parameters must be positive integers."))
    return TemplateStructure{K,Kp,E,typeof(num_features),typeof(num_parameters)}(
        combine, num_features, num_parameters
    )
end

@unstable function combine(template::TemplateStructure, args...)
    return template.combine(args...)
end

# COV_EXCL_START
get_function_keys(::TemplateStructure{K}) where {K} = K
get_parameter_keys(::TemplateStructure{<:Any,Kp}) where {Kp} = Kp

has_params(s::TemplateStructure) = !isempty(get_parameter_keys(s))
# COV_EXCL_STOP

function _record_composable_expression!(
    variable_constraints, zero_arg_result, ::Val{k}, args...
) where {k}
    vc = variable_constraints[k][]
    if vc == -1
        variable_constraints[k][] = length(args)
    elseif vc != length(args)
        throw(ArgumentError("Inconsistent number of arguments passed to $k"))
    end
    return isempty(args) ? zero_arg_result : first(args)
end

struct ArgumentRecorder{F} <: Function
    f::F
end
(f::ArgumentRecorder)(args...) = f.f(args...)

# We pass through the derivative operators, since
# we just want to record the number of arguments.
DynamicDiff.D(f::ArgumentRecorder, ::Integer) = f

function check_combiner_applicability(
    @nospecialize(combiner),
    @nospecialize(dummy_expressions),
    @nospecialize(dummy_params),
    @nospecialize(dummy_valid_vectors),
)
    if isempty(dummy_params)
        if !applicable(combiner, dummy_expressions, dummy_valid_vectors)
            throw(
                ArgumentError(
                    "Your template structure's `combine` function must accept\n" *
                    "\t1. A `NamedTuple` of `ComposableExpression`s (or `ArgumentRecorder`s)\n" *
                    "\t2. A tuple of `ValidVector`s",
                ),
            )
        end
    else
        if !applicable(combiner, dummy_expressions, dummy_params, dummy_valid_vectors)
            throw(
                ArgumentError(
                    "Your template structure's `combine` function must accept\n" *
                    "\t1. A `NamedTuple` of `ComposableExpression`s (or `ArgumentRecorder`s)\n" *
                    "\t2. A `NamedTuple` of `ParamVector`s\n" *
                    "\t3. A tuple of `ValidVector`s",
                ),
            )
        end
    end
    return nothing
end

"""Infers number of features used by each subexpression, by passing in test data."""
function infer_variable_constraints(
    ::Val{K},
    @nospecialize(num_parameters::NamedTuple),
    @nospecialize(combiner),
    @nospecialize(prototype = nothing),
) where {K}
    proto = @something(prototype, 1.0)
    zero_arg_result = @something(prototype, 0.0)
    variable_constraints = NamedTuple{K}(map(_ -> Ref(-1), K))
    inner = Fix{1}(
        Fix{1}(_record_composable_expression!, variable_constraints), zero_arg_result
    )
    dummy_expressions = NamedTuple{K}(map(k -> ArgumentRecorder(Fix{1}(inner, Val(k))), K))
    dummy_valid_vectors = Base.Iterators.repeated(ValidVector([proto], true))
    dummy_params = NamedTuple{keys(num_parameters)}(
        map(n -> ParamVector(fill(proto, n)), values(num_parameters))
    )

    check_combiner_applicability(
        combiner, dummy_expressions, dummy_params, dummy_valid_vectors
    )

    # Actually call the combiner
    if isempty(dummy_params)
        combiner(dummy_expressions, dummy_valid_vectors)
    else
        combiner(dummy_expressions, dummy_params, dummy_valid_vectors)
    end

    inferred = NamedTuple{K}(map(x -> x[], values(variable_constraints)))
    if any(==(-1), values(inferred))
        failed_keys = filter(k -> inferred[k] == -1, K)
        throw(ArgumentError("Failed to infer number of features used by $failed_keys"))
    end
    return inferred
end

"""
    TemplateExpression{T,F,N,E,TS,D} <: AbstractExpression{T,N}

A symbolic expression that allows the combination of multiple sub-expressions
in a structured way, with constraints on variable usage.

`TemplateExpression` is designed for symbolic regression tasks where
domain-specific knowledge or constraints must be imposed on the model's structure.

# Constructor

- `TemplateExpression(trees; structure, operators, variable_names)`
    - `trees`: A `NamedTuple` holding the sub-expressions (e.g., `f = Expression(...)`, `g = Expression(...)`).
    - `structure`: A `TemplateStructure` which holds functions that define how the sub-expressions are combined
        in different contexts.
    - `operators`: An `OperatorEnum` that defines the allowed operators for the sub-expressions.
    - `variable_names`: An optional `Vector` of `String` that defines the names of the variables in the dataset.

# Example

Let's create an example `TemplateExpression` that combines two sub-expressions `f(x1, x2)` and `g(x3)`:

```julia
# Define operators and variable names
options = Options(; binary_operators=(+, *, /, -), unary_operators=(sin, cos))
operators = options.operators
variable_names = ["x1", "x2", "x3"]

# Create sub-expressions
x1 = Expression(Node{Float64}(; feature=1); operators, variable_names)
x2 = Expression(Node{Float64}(; feature=2); operators, variable_names)
x3 = Expression(Node{Float64}(; feature=3); operators, variable_names)

# Create TemplateExpression
example_expr = (; f=x1, g=x3)
st_expr = TemplateExpression(
    example_expr;
    structure=TemplateStructure{(:f, :g)}(
        ((; f, g), (x1, x2, x3)) -> sin(f(x1, x2)) + g(x3)^2
    ),
    operators,
    variable_names,
)
```

When fitting a model in SymbolicRegression.jl, you can provide
`expression_spec=TemplateExpressionSpec(; structure=TemplateStructure(...))`
as an option. The `variable_constraints` will constraint `f` to only have access to `x1` and `x2`,
and `g` to only have access to `x3`.
"""
struct TemplateExpression{
    T,
    F<:TemplateStructure,
    N<:AbstractExpressionNode{T},
    E<:AbstractComposableExpression{T,N},
    TS<:NamedTuple{<:Any,<:NTuple{<:Any,E}},
    D<:@NamedTuple{
        structure::F, operators::O, variable_names::V, parameters::P
    } where {O<:AbstractOperatorEnum,V,P<:NamedTuple{<:Any,<:NTuple{<:Any,ParamVector}}},
} <: AbstractExpression{T,N}
    trees::TS
    metadata::Metadata{D}

    function TemplateExpression(
        trees::TS, metadata::Metadata{D}
    ) where {
        TS,
        F<:TemplateStructure,
        D<:@NamedTuple{
            structure::F, operators::O, variable_names::V, parameters::P
        } where {O,V,P<:NamedTuple{<:Any,<:NTuple{<:Any,ParamVector}}},
    }
        @assert keys(trees) == get_function_keys(metadata.structure)
        @assert keys(metadata.parameters) == keys(metadata.structure.num_parameters)
        E = typeof(first(values(trees)))
        N = node_type(E)
        return new{eltype(N),F,N,E,TS,D}(trees, metadata)
    end
end

function TemplateExpression(
    trees::NamedTuple{<:Any,<:NTuple{<:Any,<:AbstractExpression{T}}};
    structure::TemplateStructure,
    operators::Union{AbstractOperatorEnum,Nothing}=nothing,
    variable_names::Union{AbstractVector{<:AbstractString},Nothing}=nothing,
    parameters::Union{NamedTuple,Nothing}=nothing,
) where {T}
    example_tree = first(values(trees))::AbstractExpression
    operators = get_operators(example_tree, operators)
    variable_names = get_variable_names(example_tree, variable_names)
    final_parameters = if has_params(structure)
        resolved_parameters = @something parameters begin
            # Auto-initialize parameters to zeros when not provided
            NamedTuple{keys(structure.num_parameters)}(
                map(Base.Fix1(zeros, T), values(structure.num_parameters))
            )
        end
        for k in keys(structure.num_parameters)
            @assert(
                length(resolved_parameters[k]) == structure.num_parameters[k],
                "Expected `parameters.$k` to have length $(structure.num_parameters[k]), got $(length(resolved_parameters[k]))"
            )
        end
        # TODO: Delete this extra check once we are confident that it works
        NamedTuple{keys(structure.num_parameters)}(
            map(p -> p isa ParamVector ? p : ParamVector(p::Vector), resolved_parameters),
        )
    else
        @assert(
            parameters === nothing || isempty(parameters),
            "Expected `parameters` to not be specified for `structure.num_parameters=$(structure.num_parameters)`"
        )
        NamedTuple()
    end
    metadata = (; structure, operators, variable_names, parameters=final_parameters)
    return TemplateExpression(trees, Metadata(metadata))
end

@unstable DE.constructorof(::Type{<:TemplateExpression}) = TemplateExpression  # COV_EXCL_LINE

@implements(
    ExpressionInterface{all_ei_methods_except(())}, TemplateExpression, [Arguments()]
)

has_params(ex::TemplateExpression) = has_params(get_metadata(ex).structure)

@unstable function combine(ex::TemplateExpression, args...)
    return combine(get_metadata(ex).structure, args...)
end

function Base.copy(e::TemplateExpression)
    ts = get_contents(e)
    copy_ts = NamedTuple{keys(ts)}(map(copy, values(ts)))
    copy_parameters = _copy(get_metadata(e).parameters::NamedTuple)
    return with_metadata(with_contents(e, copy_ts); parameters=copy_parameters)
end
function DE.get_contents(e::TemplateExpression)
    return e.trees
end
function DE.get_metadata(e::TemplateExpression)
    return e.metadata
end
function DE.get_operators(
    e::TemplateExpression, operators::Union{AbstractOperatorEnum,Nothing}=nothing
)
    return @something(operators, get_metadata(e).operators)
end
function DE.get_variable_names(
    e::TemplateExpression,
    variable_names::Union{AbstractVector{<:AbstractString},Nothing}=nothing,
)
    return if variable_names !== nothing
        variable_names
    elseif hasproperty(get_metadata(e), :variable_names)
        get_metadata(e).variable_names
    else
        nothing
    end
end
function _pack_parameters(p::ParamVector{T}) where {T}
    buffer = Vector{DE.get_number_type(T)}(undef, DE.count_scalar_constants(p))
    idx = firstindex(buffer)
    for value in p._data
        idx = DE.pack_scalar_constants!(buffer, idx, value)
    end
    return buffer
end
function _unpack_parameters!(p::ParamVector, constants, idx::Int)
    for i in eachindex(p._data)
        (idx, p._data[i]) = DE.unpack_scalar_constants(constants, idx, p._data[i])
    end
    return idx
end
function DE.get_scalar_constants(e::TemplateExpression)
    # Get constants for each inner expression
    consts_and_refs = map(DE.get_scalar_constants, values(get_contents(e)))
    parameter_chunks = if has_params(e)
        map(_pack_parameters, values(get_metadata(e).parameters))
    else
        ()
    end
    flat_constants = vcat(map(first, consts_and_refs)..., parameter_chunks...)
    # Collect info so we can put them back in the right place,
    # like the indexes of the constants in the flattened array
    refs = map(c_ref -> (; n=length(first(c_ref)), ref=last(c_ref)), consts_and_refs)
    return flat_constants, refs
end
function DE.set_scalar_constants!(e::TemplateExpression, constants, refs)
    cursor = Ref(1)
    foreach(values(get_contents(e)), refs) do tree, r
        n = r.n
        i = cursor[]
        c = constants[i:(i + n - 1)]
        DE.set_scalar_constants!(tree, c, r.ref)
        cursor[] = i + n
    end
    if has_params(e)
        parameters = get_metadata(e).parameters
        for k in keys(parameters)
            cursor[] = _unpack_parameters!(parameters[k], constants, cursor[])
        end
    end
    return e
end

struct TemplateOptimizableRefs{R}
    scalar_refs::R
    length::Int
end

function CO.get_optimizable_parameters(e::TemplateExpression, options)
    combiner = get_metadata(e).structure.combine
    return CO.get_optimizable_parameters(combiner, e, options)
end
function CO.get_optimizable_parameters(_context, e::TemplateExpression, _options)
    parameters, scalar_refs = DE.get_scalar_constants(e)
    return parameters, TemplateOptimizableRefs(scalar_refs, length(parameters))
end
function CO.set_optimizable_parameters!(
    e::TemplateExpression, parameters, refs::TemplateOptimizableRefs
)
    length(parameters) == refs.length || throw(
        DimensionMismatch(
            "received $(length(parameters)) optimizable parameters but expected $(refs.length)",
        ),
    )
    return DE.set_scalar_constants!(e, parameters, refs.scalar_refs)
end
function CO.extract_optimizable_gradient(
    grad, e::TemplateExpression, _refs::TemplateOptimizableRefs
)
    return DE.extract_gradient(grad, e)
end
Base.@kwdef struct PreallocatedTemplateExpression{A,B}
    trees::A
    parameters::B
end

function DE.allocate_container(e::TemplateExpression, n::Union{Nothing,Integer}=nothing)
    ts = get_contents(e)
    parameters = get_metadata(e).parameters
    preallocated_trees = NamedTuple{keys(ts)}(
        map(t -> DE.allocate_container(t, n), values(ts))
    )
    preallocated_parameters = NamedTuple{keys(parameters)}(
        map(p -> similar(p), values(parameters))
    )
    return PreallocatedTemplateExpression(preallocated_trees, preallocated_parameters)
end
function DE.copy_into!(dest::PreallocatedTemplateExpression, src::TemplateExpression)
    ts = get_contents(src)
    parameters = get_metadata(src).parameters
    new_contents = NamedTuple{keys(ts)}(map(DE.copy_into!, values(dest.trees), values(ts)))
    for k in keys(parameters)
        dest.parameters[k][:] = (parameters[k]::ParamVector)[:]
    end
    new_parameters = NamedTuple{keys(parameters)}(
        map(p -> ParamVector(p), values(dest.parameters))
    )
    return with_metadata(with_contents(src, new_contents); parameters=new_parameters)
end

function DE.get_tree(ex::TemplateExpression{<:Any,<:Any,<:Any,E}) where {E}
    raw_contents = get_contents(ex)
    declared_variable_names = get_variable_names(ex)
    inferred_num_features = sum(values(get_metadata(ex).structure.num_features); init=0)
    total_num_features = declared_variable_names === nothing ?
        inferred_num_features : max(length(declared_variable_names), inferred_num_features)
    # The combiner can contain fixed operations (for example `sin`) that are
    # intentionally absent from the evolutionary search vocabulary.  Enrich
    # only this temporary AST-building view; stored inner expressions retain
    # the exact user-selected operators used by search and evaluation.
    tree_operators = _template_operators(get_operators(ex))
    tree_contents = NamedTuple{keys(raw_contents)}(
        map(Base.Fix2(_with_template_operators, tree_operators), values(raw_contents))
    )
    example_inner_ex = first(values(tree_contents))
    example_tree = get_contents(example_inner_ex)::AbstractExpressionNode

    variable_trees = [
        DE.constructorof(typeof(example_tree))(; feature=i) for i in 1:total_num_features
    ]
    # The second argument to `combine` is the tuple of variables available to
    # every inner composable expression.  Its length is determined by the
    # template's feature constraints, not by the number of named inner
    # expressions.  Using `zip(values(raw_contents), variable_trees)` here
    # silently truncated templates such as `f(x, y)` when only one inner
    # expression (`f`) was declared.
    variable_expressions = [
        with_contents(example_inner_ex, variable_tree) for variable_tree in variable_trees
    ]
    metadata = get_metadata(ex)
    combined = if has_params(ex)
        # Keep the current parameter values in the combiner while building the
        # structural AST.  Calls that mix a parameter value with a composable
        # expression are captured by `_template_call` as temporary operators;
        # the stored parameters and the runtime evaluation path are unchanged.
        combine(
            metadata.structure,
            tree_contents,
            metadata.parameters::NamedTuple,
            variable_expressions,
        )
    else
        combine(metadata.structure, tree_contents, variable_expressions)
    end
    return DE.get_tree(combined)
end

# `::Type{IET}` keeps IET as a static parameter inside the closure; a runtime
# `Type` capture widens to `DataType` (see `Core._typeof_captured_variable`).
@inline function _build_inner_template_expressions(
    ::Type{IET},
    t,
    operators,
    variable_names,
    eval_context,
    inner_expression_options::NamedTuple,
    ::Val{N},
) where {IET,N}
    return ntuple(
        _ -> DE.constructorof(IET)(
            copy(t);
            operators,
            variable_names,
            eval_context,
            inner_expression_options...,
        ),
        Val(N),
    )
end

function EB.create_expression(
    t::AbstractExpressionNode{T},
    options::AbstractOptions,
    dataset::Dataset{T,L},
    ::Type{<:AbstractExpressionNode},
    ::Type{E},
    (::Val{embed})=Val(false),
) where {T,L,embed,E<:TemplateExpression}
    function_keys = get_function_keys(options.expression_options.structure)
    inner_expression_type = options.expression_options.inner_expression_type
    inner_expression_options = options.expression_options.inner_expression_options

    operators = options.operators
    variable_names = embed ? dataset.variable_names : nothing
    eval_context = EvalContext(; turbo=options.turbo, bumper=options.bumper)
    inner_expressions = _build_inner_template_expressions(
        inner_expression_type,
        t,
        operators,
        variable_names,
        eval_context,
        inner_expression_options,
        Val(length(function_keys)),
    )
    # TODO: Generalize to other inner expression types
    return DE.constructorof(E)(
        NamedTuple{function_keys}(inner_expressions);
        EB.init_params(options, dataset, nothing, Val(embed))...,
    )
end
function EB.extra_init_params(
    ::Type{E},
    prototype::Union{Nothing,AbstractExpression},
    options::AbstractOptions,
    dataset::Dataset{T},
    ::Val{embed},
) where {T,embed,E<:TemplateExpression}
    num_parameters = options.expression_options.structure.num_parameters
    parameters = if isempty(num_parameters)
        NamedTuple()
    else
        # COV_EXCL_START
        if prototype === nothing
            _initialize_template_parameters(
                default_rng(),
                T,
                num_parameters,
                options.expression_options.parameter_initializer,
                options,
            )
        else
            _copy(get_metadata(prototype).parameters::NamedTuple)
        end
        # COV_EXCL_STOP
    end
    # We also need to include the operators here to be consistent with `create_expression`.
    if hasproperty(options, :profile_feature_masks) || options.feature_affinity !== nothing ||
        options.population_profiles !== nothing
        return (; options.operators, options.expression_options..., parameters, variable_names=dataset.variable_names)
    end
    return (; options.operators, options.expression_options..., parameters)
end

function _initialize_template_parameters(
    rng::AbstractRNG,
    ::Type{T},
    num_parameters::NamedTuple,
    parameter_initializer::Nothing,
    options::AbstractOptions,
) where {T}
    return NamedTuple{keys(num_parameters)}(
        map(values(num_parameters)) do n
            ParamVector(T[CM.sample_value(rng, T, options) for _ in 1:n])
        end,
    )
end
function _initialize_template_parameters(
    rng::AbstractRNG,
    ::Type{T},
    num_parameters::NamedTuple,
    parameter_initializer,
    ::AbstractOptions,
) where {T}
    initialized = parameter_initializer(rng, T, num_parameters)
    initialized isa NamedTuple || throw(
        ArgumentError(
            "`parameter_initializer` must return a `NamedTuple`, got $(typeof(initialized))",
        ),
    )

    expected_keys = keys(num_parameters)
    initialized_keys = keys(initialized)
    issetequal(initialized_keys, expected_keys) || throw(
        ArgumentError(
            "`parameter_initializer` returned keys $(initialized_keys), expected $(expected_keys)",
        ),
    )

    parameters = map(expected_keys, values(num_parameters)) do key, expected_length
        parameter = initialized[key]
        parameter isa AbstractVector || throw(
            ArgumentError(
                "`parameter_initializer` must return an `AbstractVector` for parameter `$(key)`, got $(typeof(parameter))",
            ),
        )
        length(parameter) == expected_length || throw(
            DimensionMismatch(
                "`parameter_initializer` returned $(length(parameter)) values for parameter `$(key)`, expected $(expected_length)",
            ),
        )
        return ParamVector(Vector{T}(parameter))
    end
    return NamedTuple{expected_keys}(parameters)
end

function EB.sort_params(params::NamedTuple, ::Type{<:TemplateExpression})
    return (; params.structure, params.operators, params.variable_names, params.parameters)
end

function ComplexityModule.compute_complexity(
    tree::TemplateExpression, options::AbstractOptions; break_sharing=Val(false)
)
    # Rather than including the complexity of the combined tree,
    # we only sum the complexity of each inner expression, which will be smaller.
    return sum(
        ex -> ComplexityModule.compute_complexity(ex, options; break_sharing),
        values(get_contents(tree)),
    )
end

# Rather than using iterator with repeat, just make a tuple:
function _colors(::Val{n}) where {n}
    return ntuple(
        (i -> (:magenta, :green, :red, :blue, :yellow, :cyan)[mod1(i, 6)]), Val(n)
    )
end
_color_string(s::AbstractString, c::Symbol) = styled"{$c:$s}"

function _format_component(ex::AbstractExpression, c::Symbol; operators, exponent_options=nothing, kws...)
    rendered = exponent_options === nothing ? DE.string_tree(ex, operators; kws...) :
        IDE._restricted_string_tree(ex, operators, exponent_options; kws...)
    return _color_string(rendered, c)
end
function IDE._restricted_string_tree(ex::TemplateExpression, operators, options; kws...)
    return DE.string_tree(ex, operators; exponent_options=options, kws...)
end
function _format_component(param::ParamVector, c::Symbol; pretty, f_constant::FC) where {FC}
    p_str = if !pretty || length(param) <= 5
        join(map(f_constant, param), ", ")
    else
        string(join(map(f_constant, param[1:3]), ", "), ", ..., ", f_constant(param[end]))
    end

    return _color_string('[' * p_str * ']', c)
end
function _prefix_string_with_pipe(k::Symbol, s; all_keys, pretty)
    prefix = if !pretty || length(all_keys) == 1
        ""
    elseif k == first(all_keys)
        "╭ "
    elseif k == last(all_keys)
        "╰ "
    else
        "├ "
    end
    return annotatedstring(prefix, string(k), " = ", s)
end
function DE.string_tree(
    ex::TemplateExpression,
    operators::Union{AbstractOperatorEnum,Nothing}=nothing;
    pretty::Bool=false,
    variable_names=nothing,  # ignored
    f_constant::FC=string,
    kws...,
) where {FC}
    expressions = get_contents(ex)
    num_features = get_metadata(ex).structure.num_features
    total_num_features = max(values(num_features)...)
    variable_names = ['#' * string(i) for i in 1:total_num_features]
    parameters = has_params(ex) ? get_metadata(ex).parameters : NamedTuple()
    all_keys = (keys(num_features)..., keys(parameters)...)
    colors = _colors(Val(length(all_keys)))

    strings = NamedTuple{all_keys}((
        map(
            FixKws(
                _format_component; operators, pretty, variable_names, f_constant, kws...
            ),
            values(expressions),
            colors[1:length(expressions)],
        )...,
        map(
            FixKws(_format_component; pretty, f_constant),
            values(parameters),
            colors[(length(expressions) + 1):end],
        )...,
    ))
    prefixed_strings = NamedTuple{all_keys}(
        map(FixKws(_prefix_string_with_pipe; all_keys, pretty), all_keys, values(strings))
    )
    return annotatedstring(join(prefixed_strings, pretty ? styled"\n" : styled"; "))
end
function HOF.make_prefix(::TemplateExpression, ::AbstractOptions, ::Dataset)
    return ""
end

struct TemplateReturnError <: Exception end

function Base.showerror(io::IO, ::TemplateReturnError)
    return print(
        io,
        """
TemplateReturnError: Template expression returned a regular Vector, but ValidVector is required.

Template expressions must return ValidVector for proper handling:

    ```julia
    return ValidVector(my_data, computation_is_valid)
    ```

The .valid field is used to track whether any upstream computation failed.
It's important to handle this correctly.

Example of manually propagating validity:

    ```julia
    _f_result = f(x1, x2)  # Returns ValidVector
    _g_result = g(x3)      # Returns ValidVector

    # Combine results manually and propagate validity
    combined_data = _f_result.x .+ _g_result.x
    return ValidVector(combined_data, _f_result.valid && _g_result.valid)
    ```

Note that normally we could simply write `_f_result + _g_result`,
and this would automatically handle the validity and vectorization.
""",
    )
end

function _match_input_eltype(
    ::Type{<:AbstractMatrix{T1}}, result::AbstractVector{T2}
) where {T1,T2}
    if T1 != T2 && T1 <: AbstractFloat && T2 <: AbstractFloat
        # Just to handle cases where the user might write
        # 0.5 in their template spec, but the data is Float32.
        return Base.Fix1(convert, T1).(result)
    else
        return result
    end
end

_with_call_time_buffer(contents, ::Nothing) = contents
function _with_call_time_buffer(contents::NamedTuple, eval_context::EvalContext)
    eval_context.buffer === nothing && return contents
    return map(Base.Fix2(_with_call_time_buffer, eval_context), contents)
end
function _with_call_time_buffer(ex::AbstractComposableExpression, eval_context::EvalContext)
    stored = get_eval_context(ex)
    stored.bumper isa Val{true} && return ex
    merged = EvalContext(
        stored.turbo,
        stored.bumper,
        stored.early_exit,
        eval_context.buffer,
        stored.use_fused,
    )
    return with_metadata(ex; eval_context=merged)
end

@stable(
    default_mode = "disable",
    default_union_limit = 2,
    begin
        function DE.eval_tree_array(
            tree::TemplateExpression,
            cX::AbstractMatrix,
            operators::Union{AbstractOperatorEnum,Nothing}=nothing;
            eval_context=nothing,
            kws...,
        )
            eval_context = _process_eval_options(eval_context, kws, :eval_tree_array)
            raw_contents = get_contents(tree)
            metadata = get_metadata(tree)
            if has_invalid_variables(tree)
                return (nothing, false)
            end
            declared_names = get_variable_names(tree)
            # Inner functions may share or repeat inputs, so their local
            # arities do not determine the number of dataset columns.
            expected_features = declared_names === nothing ? 0 : length(declared_names)
            size(cX, 1) >= expected_features ||
                throw(DimensionMismatch(
                    "TemplateExpression expects at least $expected_features feature rows, " *
                    "received $(size(cX, 1)).",
                ))
            extra_args = if has_params(tree)
                (metadata.parameters,)
            else
                ()
            end
            result = combine(
                tree,
                _with_call_time_buffer(raw_contents, eval_context),
                extra_args...,
                map(x -> ValidVector(copy(x), true), eachrow(cX)),
            )
            # Validate that template expression returned a ValidVector
            if !(result isa ValidVector)
                throw(TemplateReturnError())
            end
            return _match_input_eltype(typeof(cX), result.x), result.valid
        end
        function (ex::TemplateExpression)(
            X, operators::Union{AbstractOperatorEnum,Nothing}=nothing; kws...
        )
            result, valid = DE.eval_tree_array(ex, X, operators; kws...)
            if valid
                return result
            else
                return nothing
            end
        end
    end
)
@unstable begin
    # COV_EXCL_START
    IDE.expected_array_type(::AbstractArray, ::Type{<:TemplateExpression}) = Any
    IDE.expected_array_type(::Matrix{T}, ::Type{<:TemplateExpression}) where {T} = Any
    IDE.expected_array_type(
        ::SubArray{T,2,Matrix{T}}, ::Type{<:TemplateExpression}
    ) where {T} = Any
    # COV_EXCL_STOP
end

function MM.condition_mutation_weights!(
    weights::AbstractVector,
    @nospecialize(member::P),
    @nospecialize(options::AbstractOptions),
    curmaxsize::Int,
    nfeatures::Int,
) where {T,L,N<:TemplateExpression,P<:AbstractPopMember{T,L,N}}
    # Backsolve inverts an ordinary expression's evaluation path. A template
    # combine function has no such inverse contract, so it is not a legal move.
    MM._set_weight!(weights, MM.BacksolveMutation, 0.0)
    MM._set_weight!(weights, MM.SemanticBackpropMutation, 0.0)
    if !preserve_sharing(typeof(member.tree))
        MM._set_weight!(weights, MM.FormConnectionMutation, 0.0)
        MM._set_weight!(weights, MM.BreakConnectionMutation, 0.0)
    end

    MM.condition_mutate_constant!(typeof(member.tree), weights, member, options, curmaxsize)

    if nfeatures <= 1
        MM._set_weight!(weights, MM.FeatureMutation, 0.0)
    end

    complexity = ComplexityModule.compute_complexity(member, options)

    if complexity >= curmaxsize
        MM._set_weight!(weights, MM.AddNodeMutation, 0.0)
        MM._set_weight!(weights, MM.InsertNodeMutation, 0.0)
    end

    if !options.should_simplify
        MM._set_weight!(weights, MM.SimplifyMutation, 0.0)
    end
    return nothing
end

"""
We need full specialization for constrained expressions, as they rely on subexpressions being combined.
"""
function CM.operator_specialization(
    ::Type{O}, ::Type{<:TemplateExpression}
) where {O<:OperatorEnum}
    return O
end

CM.OptionsModule.recommend_loss_function_expression(::Type{<:TemplateExpression}) = true

function CM.max_features(
    dataset::Dataset, options::Options{<:Any,<:Any,<:Any,<:Any,<:Any,<:TemplateExpression}
)
    num_features = options.expression_options.structure.num_features
    return max(values(num_features)...)
end

"""
We pick a random subexpression to mutate,
and also return the symbol we mutated on so that we can put it back together later.
"""
function MF.get_contents_for_mutation(ex::TemplateExpression, rng::AbstractRNG)
    raw_contents = get_contents(ex)
    function_keys = keys(raw_contents)

    key_to_mutate = rand(rng, function_keys)
    return raw_contents[key_to_mutate], key_to_mutate
end

function _crossover_template_inners(
    ex1::E, ex2::E, rng::AbstractRNG
) where {E<:AbstractComposableExpression}
    return MF.crossover_trees(copy(ex1), copy(ex2), rng)
end

function _template_crossover_child(
    ex::TemplateExpression, crossed_inner::AbstractComposableExpression, context::Symbol
)
    raw_contents = get_contents(ex)
    raw_contents_keys = keys(raw_contents)
    new_contents = NamedTuple{raw_contents_keys}(
        ntuple(length(raw_contents_keys)) do i
            key = raw_contents_keys[i]
            return key == context ? crossed_inner : copy(raw_contents[key])
        end,
    )
    new_parameters = _copy(get_metadata(ex).parameters::NamedTuple)
    return with_metadata(with_contents(ex, new_contents); parameters=new_parameters)
end

function MF.crossover_trees(
    ex1::E, ex2::E, rng::AbstractRNG=default_rng()
) where {E<:TemplateExpression}
    ex1 === ex2 && error("Attempted to crossover the same expression!")
    inner1, context1 = MF.get_contents_for_mutation(ex1, rng)
    inner2, context2 = MF.get_contents_for_mutation(ex2, rng)
    crossed1, crossed2 = _crossover_template_inners(inner1, inner2, rng)
    child1 = _template_crossover_child(ex1, crossed1, context1)
    child2 = _template_crossover_child(ex2, crossed2, context2)
    return child1, child2
end

"""See `get_contents_for_mutation(::TemplateExpression, ::AbstractRNG)`."""
function MF.with_contents_for_mutation(
    ex::TemplateExpression, new_inner_contents, context::Symbol
)
    raw_contents = get_contents(ex)
    raw_contents_keys = keys(raw_contents)
    new_contents = NamedTuple{raw_contents_keys}(
        ntuple(length(raw_contents_keys)) do i
            if raw_contents_keys[i] == context
                new_inner_contents
            else
                raw_contents[raw_contents_keys[i]]
            end
        end,
    )
    return with_contents(ex, new_contents)
end

"""We only want to mutate to a valid number of features."""
function MF.get_nfeatures_for_mutation(ex::TemplateExpression, ctx::Symbol, _::Int)
    return get_metadata(ex).structure.num_features[ctx]
end

"""Local placeholder policy; full expressions still use the dataset-column policy."""
struct TemplateLocalOptions{O<:AbstractOptions} <: AbstractOptions
    base::O
    allowed_features::Union{Nothing,Vector{Int}}
    feature_affinity::Union{Nothing,Matrix{Float64}}
end
function Base.getproperty(options::TemplateLocalOptions, key::Symbol)
    key in (:base, :allowed_features, :feature_affinity) && return getfield(options, key)
    key === :allow_constant_only && return true
    return getproperty(getfield(options, :base), key)
end
Base.propertynames(options::TemplateLocalOptions; private::Bool=false) =
    (propertynames(options.base)..., :allowed_features, :feature_affinity, :allow_constant_only)
Base.propertynames(options::TemplateLocalOptions, private::Bool) = propertynames(options; private)
CM.ExponentPolicyModule.exponent_policy(options::TemplateLocalOptions) =
    CM.ExponentPolicyModule.exponent_policy(options.base)

_has_feature_scope(options) = hasproperty(options, :allowed_features) && options.allowed_features !== nothing
_has_feature_policy(options) = _has_feature_scope(options) ||
    (hasproperty(options, :profile) && options.feature_affinity !== nothing)
_template_generation_options(options) = _has_feature_policy(options) ?
    TemplateLocalOptions(options, nothing, nothing) : options
function MF.generation_options(options::AbstractOptions, ::Type{<:TemplateExpression})
    return _template_generation_options(options)
end

function _feature_counts(tree)
    counts = Dict{Int,Int}()
    for node in get_tree(tree)
        node.degree == 0 && !node.constant || continue
        counts[node.feature] = get(counts, node.feature, 0) + 1
    end
    return counts
end

function MF.get_options_for_mutation(ex::TemplateExpression{T}, ctx::Symbol, options) where {T}
    _has_feature_policy(options) || return options
    contents = get_contents(ex)
    zero_contents = map(contents) do inner
        with_contents(inner, DE.constructorof(typeof(get_tree(inner)))(; val=zero(T)))
    end
    zero_ex = with_contents(ex, zero_contents)
    baseline = _feature_counts(zero_ex)
    n = get_metadata(ex).structure.num_features[ctx]
    allowed = Int[]
    bindings = Vector{Vector{Int}}()
    for i in 1:n
        inner = with_contents(contents[ctx], DE.constructorof(typeof(get_tree(contents[ctx])))(T; feature=i))
        probe = with_contents(zero_ex, merge(zero_contents, NamedTuple{(ctx,)}((inner,))))
        counts = _feature_counts(probe)
        push!(bindings, sort!([feature for (feature, count) in counts if count > get(baseline, feature, 0)]))
        CM.OptionsStructModule.feature_scope_valid(probe, options) && push!(allowed, i)
    end
    affinity = MF.feature_affinity_enabled(options) ? options.feature_affinity : nothing
    local_affinity = if affinity === nothing
        nothing
    else
        # A local variable must refer to one dataset column to use the existing
        # pairwise affinity contract. Composite/repeated bindings need a separate
        # user decision about how to combine multiple transition weights.
        all(b -> length(b) == 1, bindings) || throw(ArgumentError(
            "Feature affinity with scoped templates requires each local argument to bind to one input column."
        ))
        indices = first.(bindings)
        affinity[indices, indices]
    end
    return TemplateLocalOptions(options, allowed, local_affinity)
end

function MM.condition_mutate_constant!(
    ::Type{<:TemplateExpression},
    weights::AbstractVector,
    member::AbstractPopMember,
    options::AbstractOptions,
    curmaxsize::Int,
)
    # Avoid modifying the mutate_constant weight, since
    # otherwise we would be mutating constants all the time!
    return nothing
end

"""We combine the operators of each inner expression."""
function DE.combine_operators(
    ex::TemplateExpression{T,N}, operators::Union{AbstractOperatorEnum,Nothing}=nothing
) where {T,N}
    raw_contents = get_contents(ex)
    function_keys = keys(raw_contents)
    new_contents = NamedTuple{function_keys}(
        map(Base.Fix2(DE.combine_operators, operators), values(raw_contents))
    )
    return with_contents(ex, new_contents)
end

"""We simplify each inner expression."""
function DE.simplify_tree!(
    ex::TemplateExpression{T,N}, operators::Union{AbstractOperatorEnum,Nothing}=nothing
) where {T,N}
    raw_contents = get_contents(ex)
    function_keys = keys(raw_contents)
    new_contents = NamedTuple{function_keys}(
        map(Base.Fix2(DE.simplify_tree!, operators), values(raw_contents))
    )
    return with_contents(ex, new_contents)
end
function has_constants(tree::AbstractExpression)
    any(get_tree(tree)) do node
        node.degree == 0 && node.constant
    end
end
has_constants(ex::TemplateExpression) = any(has_constants, values(get_contents(ex)))
function MF.mutate_constant(
    ex::TemplateExpression{T},
    temperature,
    options::AbstractOptions,
    m::ConstantMutation=ConstantMutation(),
    rng::AbstractRNG=default_rng(),
) where {T<:DATA_TYPE}
    if CM.ExponentPolicyModule.exponent_policy(options) !== nothing
        return _mutate_restricted_template_constant(ex, temperature, options, m, rng)
    end
    regular_constant_mutation = !has_params(ex) || (has_constants(ex) && rand(rng, Bool))
    if regular_constant_mutation
        # Normal mutation of inner constant
        tree, context = MF.get_contents_for_mutation(ex, rng)
        new_tree = MF.mutate_constant(tree, temperature, options, m, rng)
        return MF.with_contents_for_mutation(ex, new_tree, context)
    else # Mutate parameters

        # We mutate between 1 and all of the parameter vector
        key_to_mutate = rand(rng, keys(get_metadata(ex).parameters))
        num_params = get_metadata(ex).structure.num_parameters[key_to_mutate]::Integer
        num_params_to_mutate = rand(rng, 1:num_params)
        # TODO: I feel we should mutate all keys at once, and only randomize which
        # parameters (of the combined list) to mutate.

        idx_to_mutate = StatsBase.sample(
            rng, 1:num_params, num_params_to_mutate; replace=false
        )
        parameters = get_metadata(ex).parameters[key_to_mutate]::ParamVector
        @inbounds for i in idx_to_mutate
            parameters._data[i] = MF._mutate_value(
                rng, parameters._data[i], temperature, m, options
            )
        end
        return ex
    end
end

function DE.count_scalar_constants(ex::TemplateExpression)
    return (
        sum(DE.count_scalar_constants, values(get_contents(ex))) + (
            if has_params(ex)
                sum(DE.count_scalar_constants, values(get_metadata(ex).parameters))
            else
                0
            end
        )
    )
end
function DE.count_scalar_constants(p::ParamVector)
    return sum(DE.count_scalar_constants, p._data; init=0)
end

# The RNN vocabulary describes editable expressions, not fixed combiner operators.
# Preserve the legacy token path when the exponent policy is disabled.
function PS._training_token_sequences(ex::TemplateExpression, options, nfeatures)
    if PS.seed_strategy(options) === :profile_diverse
        return [PS._expression_tokens(inner, options, nfeatures) for inner in values(get_contents(ex))]
    end
    CM.ExponentPolicyModule.exponent_policy(options) === nothing &&
        return [PS._tree_tokens(ex, options, nfeatures)]
    return [PS._expression_tokens(inner, options, nfeatures) for inner in values(get_contents(ex))]
end

"""A template vocabulary uses local placeholders, never dataset-column IDs."""
function PS._rnn_allowed_token_mask(dataset, options, archive::AbstractVector{<:AbstractPopMember})
    options.expression_type <: TemplateExpression || return invoke(PS._rnn_allowed_token_mask,
        Tuple{Any,Any,Any}, dataset, options, archive)
    nf = CM.max_features(dataset, options)
    mask = trues(length(PS._token_arities(options, nf)))
    # With no real member there is no trustworthy parameter/binding context.
    isempty(archive) && return collect(mask)
    allowed = falses(nf)
    for member in archive
        prototype = member.tree
        for ctx in keys(get_contents(prototype))
            local_options = MF.get_options_for_mutation(prototype, ctx, options)
            n = get_metadata(prototype).structure.num_features[ctx]
            local_allowed = hasproperty(local_options, :allowed_features) ? local_options.allowed_features : nothing
            for i in 1:n
                (local_allowed === nothing || i in local_allowed) && (allowed[i] = true)
            end
        end
    end
    mask[2:(nf + 1)] .= allowed
    return collect(mask)
end

function _template_exponent_options(ex::TemplateExpression, options)
    policy = CM.ExponentPolicyModule.exponent_policy(options)
    policy === nothing && return options
    operators = _template_operators(get_operators(ex, options.operators))
    indices = findall(op -> op === (^) || op === CM.safe_pow || op === CM.pow,
                      collect(operators.ops[2]))
    expanded = CM.ExponentPolicyModule.ExponentPolicy(
        policy.mode, policy.bounds, policy.max_denominator, indices,
        policy.candidates, policy.values32, policy.values64,
    )
    return CM.OptionsStructModule.ExponentOptions(options, expanded)
end

function CM.ExponentPolicyModule.check_exponents(ex::TemplateExpression, options)
    CM.ExponentPolicyModule.exponent_policy(options) === nothing && return true
    all(inner -> CM.ExponentPolicyModule.check_exponents(inner, options),
        values(get_contents(ex))) || return false
    return CM.ExponentPolicyModule.check_exponents(
        get_tree(ex), _template_exponent_options(ex, options)
    )
end

function CM.ExponentPolicyModule.exponent_signature(ex::TemplateExpression, options)
    CM.ExponentPolicyModule.exponent_policy(options) === nothing && return ()
    inner = map(t -> CM.ExponentPolicyModule.exponent_signature(t, options), values(get_contents(ex)))
    combined = CM.ExponentPolicyModule.exponent_signature(
        get_tree(ex), _template_exponent_options(ex, options)
    )
    return Tuple(Iterators.flatten((inner..., combined)))
end

function CM.ExponentPolicyModule.generate_exponents!(ex::TemplateExpression{T}, options, rng) where {T}
    policy = CM.ExponentPolicyModule.exponent_policy(options)
    policy === nothing && return ex
    for inner in values(get_contents(ex))
        CM.ExponentPolicyModule.generate_exponents!(get_tree(inner), options, rng)
    end
    constants, refs = DE.get_scalar_constants(ex)
    # Generated template parameters can control powers in the fixed combiner.
    # Discover those dependencies without evaluating any training samples.
    for i in eachindex(constants)
        signature = CM.ExponentPolicyModule.exponent_signature(ex, options)
        probe = copy(constants)
        probe[i] += T(0.125) * (one(T) + abs(probe[i]))
        dependent = false
        try
            DE.set_scalar_constants!(ex, probe, refs)
            dependent = !isequal(CM.ExponentPolicyModule.exponent_signature(ex, options), signature)
        finally
            DE.set_scalar_constants!(ex, constants, refs)
        end
        if dependent
            constants[i] = CM.ExponentPolicyModule.sample_exponent(rng, T, policy)
            DE.set_scalar_constants!(ex, constants, refs)
        end
    end
    return ex
end

function _mutate_restricted_template_constant(ex::TemplateExpression{T}, temperature, options, m, rng) where {T}
    values, refs = DE.get_scalar_constants(ex)
    isempty(values) && return ex
    signature = CM.ExponentPolicyModule.exponent_signature(ex, options)
    i = rand(rng, eachindex(values))
    values[i] = MF._mutate_value(rng, values[i], temperature, m, options)
    DE.set_scalar_constants!(ex, values, refs)
    if !isequal(CM.ExponentPolicyModule.exponent_signature(ex, options), signature)
        values[i] = CM.ExponentPolicyModule.sample_exponent(
            rng, T, CM.ExponentPolicyModule.exponent_policy(options)
        )
        DE.set_scalar_constants!(ex, values, refs)
    end
    return ex
end

function CM.ExponentPolicyModule.normalize_exponents!(ex::TemplateExpression, options)
    CM.ExponentPolicyModule.exponent_policy(options) === nothing && return ex
    foreach(values(get_contents(ex))) do inner
        CM.ExponentPolicyModule.normalize_exponents!(inner, options)
    end
    return ex
end

function CC.check_constraints(
    ex::TemplateExpression,
    options::AbstractOptions,
    maxsize::Int,
    cursize::Union{Int,Nothing}=nothing,
)::Bool
    # Check local variables before materializing the combined AST.
    if has_invalid_variables(ex)
        return false
    end
    CM.ExponentPolicyModule.check_exponents(ex, options) || return false

    # We also check the combined complexity:
    @something(cursize, ComplexityModule.compute_complexity(ex, options)) > maxsize &&
        return false

    # Then, we check other constraints for inner expressions:
    if _has_feature_scope(options) && !CM.OptionsStructModule.feature_scope_valid(ex, options)
        return false
    end
    inner_options = _template_generation_options(options)
    raw_contents = get_contents(ex)
    for t in values(raw_contents)
        if !CC.check_constraints(t, inner_options, maxsize, nothing)
            return false
        end
    end
    return true
    # TODO: The concept of `cursize` doesn't really make sense here.
end

"""Check a template before materializing its combined AST.

Inner trees use feature indices local to each declared template input.  A
candidate with an out-of-range local feature is invalid and must be rejected
before `get_tree` substitutes composable arguments; otherwise the generic
expression checker would expose an opaque tuple `BoundsError`.
"""
function CC.check_constraints(
    ex::TemplateExpression,
    dataset,
    options::AbstractOptions,
    maxsize::Int,
    cached_size::Union{Int,Nothing}=nothing;
    scope::Symbol=:full,
)
    has_invalid_variables(ex) && return false
    CC.check_constraints(ex, options, maxsize, cached_size) || return false
    # Empirical combiners may use runtime-only operations, such as indexing a
    # parameter vector with a category column. Their mutable inner trees and
    # enabled feature/exponent rules have already been checked above. Only a
    # dimensional policy requires materializing the complete combined tree.
    CM.dimension_policy(options) === :ignore && return true
    try
        return CC.check_constraints(get_tree(ex), dataset, options, maxsize, cached_size; scope)
    catch err
        # A candidate can be edited between the local feature check and AST
        # materialization (for example while a population mutation is being
        # assembled).  Treat only this structural arity failure as an invalid
        # candidate; custom combiner dispatch errors must remain visible.
        err isa BoundsError && return false
        rethrow()
    end
end

function has_invalid_variables(ex::TemplateExpression)
    raw_contents = get_contents(ex)
    num_features = get_metadata(ex).structure.num_features
    any(keys(raw_contents)) do key
        tree = raw_contents[key]
        max_feature = num_features[key]
        contains_features_greater_than(tree, max_feature)
    end
end
function contains_features_greater_than(tree::AbstractExpression, max_feature)
    return contains_features_greater_than(get_tree(tree), max_feature)
end
function contains_features_greater_than(tree::AbstractExpressionNode, max_feature)
    any(tree) do node
        node.degree == 0 && !node.constant && node.feature > max_feature
    end
end

function Base.isempty(ex::TemplateExpression)
    return all(isempty, values(get_contents(ex)))
end

# TODO: Add custom behavior to adjust what feature nodes can be generated

"""
    TemplateExpressionSpec <: AbstractExpressionSpec

(Experimental) Specification for template expressions with pre-defined structure.

# Fields
- `structure`: The `TemplateStructure` defining how inner expressions and parameters
    are combined.
- `inner_expression_type`: The expression type used for each inner expression. Custom
    types must implement the DynamicExpressions expression interface, including
    `Base.copy` with independent copies of any mutable candidate-local metadata.
- `inner_expression_options`: Additional keyword arguments passed to inner expressions.
- `parameter_initializer`: **Experimental** optional function called as
    `parameter_initializer(rng, T, num_parameters)` when creating a new candidate.
    It must return a `NamedTuple` with the same keys and vector lengths as
    `num_parameters`. By default, template parameters are sampled with
    [`sample_value`](@ref).
"""
struct TemplateExpressionSpec{ST<:TemplateStructure,IET,IEO<:NamedTuple,PI} <:
       AbstractExpressionSpec
    structure::ST
    inner_expression_type::Type{IET}
    inner_expression_options::IEO
    parameter_initializer::PI
    function TemplateExpressionSpec{ST,IET,IEO,PI}(
        structure, inner_expression_type, inner_expression_options, parameter_initializer
    ) where {ST<:TemplateStructure,IET,IEO<:NamedTuple,PI}
        return new{ST,IET,IEO,PI}(
            structure,
            inner_expression_type,
            inner_expression_options,
            parameter_initializer,
        )
    end
end
# Positional form. `::Type{IET}` with a positional default binds IET in the
# `where` clause (kwarg defaults don't), so the inferred return type stays
# concrete for downstream consumers.
function TemplateExpressionSpec(
    structure::TemplateStructure,
    (::Type{IET})=ComposableExpression,
    inner_expression_options::NamedTuple=NamedTuple(),
    parameter_initializer=nothing,
) where {IET}
    return TemplateExpressionSpec{
        typeof(structure),IET,typeof(inner_expression_options),typeof(parameter_initializer)
    }(
        structure, IET, inner_expression_options, parameter_initializer
    )
end
@unstable function TemplateExpressionSpec(;
    structure::TemplateStructure,
    inner_expression_type::Type=ComposableExpression,
    inner_expression_options::NamedTuple=NamedTuple(),
    parameter_initializer=nothing,
)
    return TemplateExpressionSpec(
        structure, inner_expression_type, inner_expression_options, parameter_initializer
    )
end

# COV_EXCL_START
ES.get_expression_type(::TemplateExpressionSpec) = TemplateExpression
# Explicit NamedTuple type pins `inner_expression_type` as `Type{IET}`
# (a `(; ...)` shorthand widens it to `Type`, killing inference).
function ES.get_expression_options(
    spec::TemplateExpressionSpec{ST,IET,IEO,PI}
) where {ST,IET,IEO,PI}
    return NamedTuple{
        (
            :structure,
            :inner_expression_type,
            :inner_expression_options,
            :parameter_initializer,
        ),
        Tuple{ST,Type{IET},IEO,PI},
    }((
        spec.structure,
        spec.inner_expression_type,
        spec.inner_expression_options,
        spec.parameter_initializer,
    ),)
end
ES.get_node_type(::TemplateExpressionSpec) = Node
# COV_EXCL_STOP

IDE.require_copy_to_workers(::Type{<:TemplateExpression}) = true  # COV_EXCL_LINE
function IDE.make_example_inputs(
    ::Type{<:TemplateExpression}, ::Type{T}, options, dataset
) where {T}
    ex = EB.create_expression(CM.init_value(T), options, dataset)
    raw_contents = get_contents(ex)
    extra_args = has_params(ex) ? (get_metadata(ex).parameters,) : ()
    return (;
        ops=(get_metadata(ex).structure.combine,),
        example_inputs=(
            raw_contents,
            extra_args...,
            map(x -> ValidVector(copy(x), true), eachrow(dataset.X)),
        ),
    )
end

"""
    parse_expression(ex::NamedTuple; kws...)

Extension of `parse_expression` to handle NamedTuple input for creating template expressions.
Each key in the NamedTuple should map to a string expression using #N placeholder syntax.

# Example
```julia
# With expression_spec (recommended for template expressions):
spec = TemplateExpressionSpec(; structure=TemplateStructure{(:f, :g)}(...))
parse_expression((; f="cos(#1) - 1.5", g="exp(#2) - #1"); expression_spec=spec, operators=operators, variable_names=["x1", "x2"])

# Or with explicit parameters:
parse_expression((; f="cos(#1) - 1.5", g="exp(#2) - #1"); expression_type=TemplateExpression, operators=operators, variable_names=["x1", "x2"])
```
"""
@unstable function DE.parse_expression(
    ex::NamedTuple;
    expression_spec::Union{ES.AbstractExpressionSpec,Nothing}=nothing,
    expression_options::Union{NamedTuple,Nothing}=nothing,
    eval_context::Union{EvalContext,Nothing}=nothing,
    operators::Union{AbstractOperatorEnum,Nothing}=nothing,
    binary_operators::Union{Vector{<:Function},Nothing}=nothing,
    unary_operators::Union{Vector{<:Function},Nothing}=nothing,
    variable_names::Union{AbstractVector,Nothing}=nothing,
    expression_type::Union{Type,Nothing}=nothing,
    node_type::Union{Type,Nothing}=nothing,
    kws...,
)
    eval_context = _process_eval_options(eval_context, kws, :parse_expression)
    kws = Base.structdiff((; kws...), (; eval_options=nothing))
    if expression_spec !== nothing
        resolved_expression_type = ES.get_expression_type(expression_spec)
        resolved_expression_options = ES.get_expression_options(expression_spec)
        resolved_node_type = ES.get_node_type(expression_spec)
    else
        resolved_expression_type = something(expression_type, TemplateExpression)
        resolved_expression_options = expression_options
        resolved_node_type = something(node_type, Node)
    end

    # COV_EXCL_START
    @assert resolved_expression_type <: TemplateExpression
    @assert(
        resolved_expression_options !== nothing &&
            resolved_expression_options.structure isa TemplateStructure,
        "NamedTuple expressions require expression_options with a TemplateStructure"
    )
    # COV_EXCL_STOP

    eval_context_kws = if eval_context !== nothing
        (; eval_context)
    else
        NamedTuple()
    end
    inner_expression_type =
        if hasproperty(resolved_expression_options, :inner_expression_type)
            resolved_expression_options.inner_expression_type
        else
            ComposableExpression
        end
    inner_expression_options =
        if hasproperty(resolved_expression_options, :inner_expression_options)
            resolved_expression_options.inner_expression_options
        else
            NamedTuple()
        end

    inner_expressions = NamedTuple{keys(ex)}(
        map(values(ex)) do expr_str
            max_var_index = 0
            for m in eachmatch(r"#(\d+)", expr_str)
                capture = m.captures[1]
                if capture !== nothing
                    var_idx = parse(Int, capture)
                    max_var_index = max(max_var_index, var_idx)
                end
            end

            placeholder_variable_names = ["__arg_$i" for i in 1:max_var_index]
            expr_str = replace(expr_str, r"#(\d+)" => s"__arg_\1")

            parsed_expr = DE.parse_expression(
                expr_str;
                operators,
                binary_operators,
                unary_operators,
                variable_names=placeholder_variable_names,
                expression_type=DE.Expression,
                node_type=resolved_node_type,
                kws...,
            )

            DE.constructorof(inner_expression_type)(
                parsed_expr.tree;
                operators,
                variable_names=nothing,
                eval_context_kws...,
                inner_expression_options...,
            )
        end,
    )

    return DE.constructorof(resolved_expression_type)(
        inner_expressions;
        structure=resolved_expression_options.structure,
        operators,
        variable_names=nothing,
        kws...,
    )
end

end
