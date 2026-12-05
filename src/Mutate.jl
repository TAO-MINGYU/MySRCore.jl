# Modified from SymbolicRegression.jl 2.0.0-beta.8 for MySRCore.
module MutateModule

using Random: AbstractRNG, default_rng, rand
using StatsBase: sample
using LossFunctions: L2DistLoss
using DispatchDoctor: @unstable
using DynamicExpressions:
    AbstractExpression,
    Expression,
    Node,
    copy_into!,
    get_tree,
    preserve_sharing,
    count_constant_nodes,
    count_scalar_constants,
    simplify_tree!,
    combine_operators,
    allocate_container
using ..CoreModule:
    AbstractOptions,
    AbstractMutation,
    ConstantMutation,
    OperatorMutation,
    FeatureMutation,
    SwapOperandsMutation,
    AddNodeMutation,
    InsertNodeMutation,
    DeleteNodeMutation,
    FormConnectionMutation,
    BreakConnectionMutation,
    RotateTreeMutation,
    BacksolveMutation,
    SemanticBackpropMutation,
    SimplifyMutation,
    RandomizeMutation,
    OptimizeMutation,
    DoNothingMutation,
    BUILTIN_MUTATION_TYPES,
    BasicDataset,
    Dataset,
    batch,
    MaybeTrace,
    max_features,
    dataset_fraction,
    dimension_policy,
    use_batching,
    AbstractPlugin,
    MutationEvent,
    on_mutation_end!,
    mutation_acceptance_multiplier,
    MutationAcceptanceContext,
    ConstantMutationContext,
    prepare_mutation_context,
    condition_mutation!
using ..ComplexityModule: compute_complexity
using ..LossFunctionsModule: eval_loss, loss_to_cost
using ..CoreModule.ExponentPolicyModule: exponent_policy, check_exponents
using ..CheckConstraintsModule: check_constraints
using ..PopMemberModule: AbstractPopMember, PopMember, create_child
using ..UtilsModule: strictmap
using ..MutationFunctionsModule:
    mutate_constant,
    mutate_operator,
    mutate_feature,
    swap_operands,
    append_random_op,
    prepend_random_op,
    insert_random_op,
    delete_random_op!,
    form_random_connection!,
    break_random_connection!,
    randomly_rotate_tree!,
    randomize_tree,
    backsolve_rewrite_random_node,
    configured_semantic_rewrite,
    semantic_backprop_rewrite_random_node,
    get_contents_for_mutation,
    with_contents_for_mutation,
    get_nfeatures_for_mutation
using ..MutationFunctionsModule: get_options_for_mutation
using ..DimensionGenerationModule: gen_random_tree_dimensional
using ..DimensionalAnalysisModule:
    is_dimensional_scale_wrapper,
    unwrap_dimensional_scale,
    wrap_dimensional_scale,
    rewrap_dimensional_scale,
    dimensional_scale_coefficient,
    dimensional_scale_identity
using ..ConstantOptimizationModule: optimize_constants
using ..ChildOptimizationModule: refine_child
using ..SurrogateModule:
    SurrogateState,
    consider_surrogate!,
    observe_surrogate!,
    surrogate_features
using ..SurrogateModule: approximate_search_enabled, offspring_gate, RefinementOnlyState, score_surrogate_candidate!, surrogate_parent_cost, observe_surrogate_member!,
    record_surrogate_evaluation!, finish_surrogate_evaluation!, record_surrogate_skip!
using ..TracingModule:
    trace_identity_mutation!, trace_mutation_result!, trace_mutation_type!

function _with_generated_tree_for_mutation(
    contents::AbstractExpression, generated_tree, rng::AbstractRNG
)
    inner_contents, context = get_contents_for_mutation(contents, rng)
    new_inner = _with_generated_tree_for_mutation(inner_contents, generated_tree, rng)
    return with_contents_for_mutation(contents, new_inner, context)
end

_with_generated_tree_for_mutation(_, generated_tree, ::AbstractRNG) = generated_tree

abstract type AbstractMutationResult{N<:AbstractExpression,P<:AbstractPopMember} end

"""
    MutationResult{N<:AbstractExpression,P<:AbstractPopMember}

Represents the result of a mutation operation in the genetic programming algorithm. This struct is used to return values from `mutate!` functions.

# Fields

- `tree::Union{N, Nothing}`: The mutated expression tree, if applicable. Either `tree` or `member` must be set, but not both.
- `member::Union{P, Nothing}`: The mutated population member, if applicable. Either `member` or `tree` must be set, but not both.
- `num_evals::Float64`: The number of evaluations performed during the mutation, which is automatically set to `0.0`. Only used for things like `optimize`.
- `return_immediately::Bool`: If `true`, the mutation process should return immediately, bypassing further checks, used for things like `simplify` or `optimize` where you already know the loss value of the result.

# Usage

This struct encapsulates the result of a mutation operation. Either a new expression tree or a new population member is returned, but not both.

Return the `member` if you want to return immediately, and have
computed the loss value as part of the mutation.
"""
struct MutationResult{N<:AbstractExpression,P<:AbstractPopMember} <:
       AbstractMutationResult{N,P}
    tree::Union{N,Nothing}
    member::Union{P,Nothing}
    num_evals::Float64
    return_immediately::Bool

    # Explicit constructor with keyword arguments
    function MutationResult{_N,_P}(;
        tree::Union{_N,Nothing}=nothing,
        member::Union{_P,Nothing}=nothing,
        num_evals::Float64=0.0,
        return_immediately::Bool=false,
    ) where {_N<:AbstractExpression,_P<:AbstractPopMember}
        @assert(
            (tree === nothing) ⊻ (member === nothing),
            "Mutation result must return either a tree or a pop member, not both"
        )
        return new{_N,_P}(tree, member, num_evals, return_immediately)
    end
end

"""
    _update_weight!(op, weights, ::Type{M})

For every entry whose mutation is `<: M`, replace its weight with `op(weight)`.
Core helper used by `condition_mutation_weights!` plugin authors via the
`_set_weight!` / `_scale_weight!` wrappers below.
"""
function _update_weight!(
    op::F, weights::AbstractVector, ::Type{M}
) where {F,M<:AbstractMutation}
    for i in eachindex(weights)
        m, w = weights[i]
        if m isa M
            weights[i] = m => op(w)
        end
    end
    return nothing
end

"""Set the weight of every `<: M` entry to `value` (in place)."""
function _set_weight!(
    weights::AbstractVector, ::Type{M}, value::Real
) where {M<:AbstractMutation}
    return _update_weight!(Returns(Float64(value)), weights, M)
end

"""Multiply the weight of every `<: M` entry by `factor` (in place)."""
function _scale_weight!(
    weights::AbstractVector, ::Type{M}, factor::Real
) where {M<:AbstractMutation}
    return _update_weight!(w -> w * Float64(factor), weights, M)
end

"""
    condition_mutation_weights!(weights, member::AbstractPopMember, options, curmaxsize, nfeatures)

Adjust the mutation `weights` (a `Vector{Pair{AbstractMutation,Float64}}`)
based on the properties of the current member and options — e.g. disable
operator-mutation when the tree has no operators, disable simplify when
`options.should_simplify` is false, etc.

Plugin overloads should use `_set_weight!(weights, MyMutation, w)` to
modify the per-mutation weight in place.
"""
function condition_mutation_weights!(
    weights::AbstractVector,
    member::P,
    options::AbstractOptions,
    curmaxsize::Int,
    nfeatures::Int,
) where {T,L,N<:AbstractExpression,P<:AbstractPopMember{T,L,N}}
    tree = get_tree(member.tree)
    if hasproperty(options, :semantic_backprop_controls) && preserve_sharing(tree)
        _set_weight!(weights, SemanticBackpropMutation, 0.0)
        _set_weight!(weights, BacksolveMutation, 0.0)
    end
    if !preserve_sharing(typeof(member.tree))
        _set_weight!(weights, FormConnectionMutation, 0.0)
        _set_weight!(weights, BreakConnectionMutation, 0.0)
    end
    if tree.degree == 0
        _set_weight!(weights, OperatorMutation, 0.0)
        _set_weight!(weights, SwapOperandsMutation, 0.0)
        _set_weight!(weights, DeleteNodeMutation, 0.0)
        _set_weight!(weights, SimplifyMutation, 0.0)
        if !tree.constant
            _set_weight!(weights, OptimizeMutation, 0.0)
            _set_weight!(weights, ConstantMutation, 0.0)
        else
            _set_weight!(weights, FeatureMutation, 0.0)
        end
        return nothing
    end

    if !any(node -> node.degree == 2, tree)
        _set_weight!(weights, SwapOperandsMutation, 0.0)
    end

    condition_mutate_constant!(typeof(member.tree), weights, member, options, curmaxsize)

    if nfeatures <= 1
        _set_weight!(weights, FeatureMutation, 0.0)
    end

    complexity = compute_complexity(member, options)
    if complexity >= curmaxsize
        _set_weight!(weights, AddNodeMutation, 0.0)
        _set_weight!(weights, InsertNodeMutation, 0.0)
    end

    if !options.should_simplify
        _set_weight!(weights, SimplifyMutation, 0.0)
    end

    return nothing
end

"""
    condition_mutation_weights!(weights, state, plugin, member, options, curmaxsize, nfeatures)

Plugin-dispatched method: called once per plugin in tuple order after the
engine's legality conditioning. Default is a no-op.

!!! warning "Experimental"
"""
function condition_mutation_weights!(
    weights::AbstractVector, _, ::AbstractPlugin, member, options, curmaxsize, nfeatures
)
    return nothing
end

"""
Use this to modify how `mutate_constant` changes for an expression type.
"""
function condition_mutate_constant!(
    ::Type{<:AbstractExpression},
    weights::AbstractVector,
    member::AbstractPopMember,
    options::AbstractOptions,
    curmaxsize::Int,
)
    n_constants = max(
        count_constant_nodes(member.tree), count_scalar_constants(member.tree)
    )
    _scale_weight!(weights, ConstantMutation, min(8, n_constants) / 8.0)
    return nothing
end

@unstable function _sample_mutation(
    mutations::AbstractVector{<:Pair{<:Any,<:Real}};
    rng::AbstractRNG=default_rng(),
)
    total_weight = 0.0
    for (_, weight) in mutations
        weight >= 0.0 || throw(ArgumentError("Weights must be nonnegative."))
        total_weight += weight
    end
    total_weight > 0.0 || throw(ArgumentError("At least one weight must be positive."))

    threshold = rand(rng) * total_weight
    cumulative_weight = 0.0
    for (i, (_, weight)) in enumerate(mutations)
        cumulative_weight += weight
        threshold < cumulative_weight && return i
    end
    return lastindex(mutations)
end

# Go through one simulated options.annealing mutation cycle
@inline function _fire_on_mutation_end!(
    options::AbstractOptions,
    plugin_states::Tuple,
    mutation::AbstractMutation,
    event::MutationEvent,
    dataset,
)
    strictmap(options.plugins, plugin_states) do plugin, pstate
        on_mutation_end!(pstate, plugin, mutation, event, dataset, options)
    end
    return nothing
end

let mutation_types = BUILTIN_MUTATION_TYPES
    @eval @inline function _dispatch_next_generation(mutation::AbstractMutation, args...)
        Base.Cartesian.@nif(
            $(length(mutation_types) + 1),
            i -> mutation isa $(mutation_types)[i],  # COV_EXCL_LINE
            i -> _next_generation(mutation::$(mutation_types)[i], args...),  # COV_EXCL_LINE
            i -> _next_generation(mutation, args...),  # COV_EXCL_LINE
        )
    end
end

@unstable function next_generation(
    dataset::D,
    member::P,
    curmaxsize::Int,
    options::AbstractOptions;
    tmp_trace::MaybeTrace,
    plugin_states::Tuple,
    eval_context=nothing,
    population_for_backsolve=nothing,
    surrogate_state::Union{Nothing,SurrogateState,RefinementOnlyState}=nothing,
    rng::AbstractRNG=default_rng(),
)::Tuple{
    P,Bool,Float64
} where {T,L,D<:Dataset{T,L},N<:AbstractExpression{T},P<:AbstractPopMember{T,L,N}}
    parent_ref = member.ref
    num_evals = 0.0

    #TODO - reconsider this
    before_cost, before_loss = member.cost, member.loss

    nfeatures = max_features(dataset, options)

    weights = copy(options.mutations)

    condition_mutation_weights!(weights, member, options, curmaxsize, nfeatures)
    strictmap(options.plugins, plugin_states) do plugin, pstate
        condition_mutation_weights!(
            weights, pstate, plugin, member, options, curmaxsize, nfeatures
        )
    end

    if (hasproperty(options, :effective_profile_search_controls) || hasproperty(options, :semantic_backprop_controls)) &&
        !any(pair -> last(pair) > 0, weights)
        # A profile can disable every operation available for this expression.
        # Report failure so skip_mutation_failures keeps its normal meaning.
        return (create_child(member, copy(member.tree), before_cost, before_loss, options;
            parent_ref), false, num_evals)
    end
    mutation_idx = _sample_mutation(weights; rng)
    mutation_choice = weights[mutation_idx].first

    # Preserve concrete mutation dispatch through the hot path.
    return _dispatch_next_generation(
        mutation_choice,
        mutation_idx,
        dataset,
        member,
        curmaxsize,
        nfeatures,
        before_cost,
        before_loss,
        parent_ref,
        options,
        tmp_trace,
        plugin_states,
        eval_context,
        population_for_backsolve,
        surrogate_state,
        num_evals,
        rng,
    )
end

function _next_generation(
    mutation_choice::M,
    mutation_idx::Int,
    dataset::D,
    member::P,
    curmaxsize::Int,
    nfeatures::Int,
    before_cost,
    before_loss,
    parent_ref,
    options::AbstractOptions,
    tmp_trace::MaybeTrace,
    plugin_states::Tuple,
    eval_context,
    population_for_backsolve,
    surrogate_state::Union{Nothing,SurrogateState,RefinementOnlyState},
    num_evals::Float64,
    rng::AbstractRNG,
)::Tuple{
    P,Bool,Float64
} where {
    T,
    L,
    D<:Dataset{T,L},
    N<:AbstractExpression{T},
    P<:AbstractPopMember{T,L,N},
    M<:AbstractMutation,
}
    refinement_state = surrogate_state
    surrogate_state = offspring_gate(refinement_state)
    successful_mutation = false
    attempts = 0
    max_attempts = 10
    mutation_base = unwrap_dimensional_scale(member.tree, options)
    dimensional_coefficient = dimensional_scale_coefficient(member.tree, options)
    dimensional_coefficient === nothing &&
        (dimensional_coefficient = dimensional_scale_identity(T))
    node_storage = allocate_container(mutation_base)

    mut_context = prepare_mutation_context(mutation_choice)
    if !isnothing(mut_context)
        strictmap(options.plugins, plugin_states) do plugin, pstate
            return condition_mutation!(
                mut_context, pstate, plugin, mutation_choice, options
            )
        end
    end

    #############################################
    # Mutations
    #############################################
    # local tree
    rtree = Ref{N}()
    while (!successful_mutation) && attempts < max_attempts
        rtree[] = copy_into!(node_storage, mutation_base)

        mutation_result = mutate!(
            rtree[],
            member,
            mutation_choice,
            options;
            trace=tmp_trace,
            context=mut_context,
            attempt=attempts + 1,
            dataset,
            cost=before_cost,
            loss=before_loss,
            parent_ref,
            curmaxsize,
            nfeatures,
            plugin_states,
            population_for_backsolve,
            rng,
        )
        mutation_result::AbstractMutationResult{N,P}
        num_evals += mutation_result.num_evals::Float64

        if mutation_result.return_immediately
            @assert(
                mutation_result.member isa P,
                "Mutation result must return a `PopMember` if `return_immediately` is true"
            )
            # Simplify/optimize mutations bypass the ordinary tree-return path.
            # They must still pass the same dimensional gate before becoming a
            # population member.
            immediate_member = mutation_result.member::P
            if dimension_policy(options) === :compatible
                immediate_tree = wrap_dimensional_scale(
                    immediate_member.tree, options; coefficient=dimensional_coefficient
                )
                immediate_member = create_child(
                    member,
                    immediate_tree,
                    immediate_member.cost,
                    immediate_member.loss,
                    options;
                    complexity=compute_complexity(immediate_tree, options),
                    parent_ref=parent_ref,
                )::P
            end
            if !check_constraints(
                immediate_member.tree, dataset, options, curmaxsize
            )
                trace_mutation_result!(tmp_trace, "reject", "failed_constraint_check")
                _fire_on_mutation_end!(
                    options,
                    plugin_states,
                    mutation_choice,
                    MutationEvent(
                        false, before_cost, nothing, before_loss, nothing, mutation_idx
                    ),
                    dataset,
                )
                return (
                    create_child(
                        member,
                        member.tree,
                        before_cost,
                        before_loss,
                        options;
                        parent_ref=parent_ref,
                    ),
                    false,
                    num_evals,
                )
            end
            if surrogate_state !== nothing
                observe_surrogate_member!(surrogate_state, immediate_member, dataset, options)
            end
            _fire_on_mutation_end!(
                options,
                plugin_states,
                mutation_choice,
                MutationEvent(
                    true,
                    before_cost,
                    immediate_member.cost,
                    before_loss,
                    immediate_member.loss,
                    mutation_idx,
                ),
                dataset,
            )
            return immediate_member, true, num_evals
        else
            @assert(
                mutation_result.tree isa N,
                "Mutation result must return a tree if `return_immediately` is false"
            )
            rtree[] = rewrap_dimensional_scale(
                mutation_result.tree::N, options; coefficient=dimensional_coefficient
            )
            successful_mutation = check_constraints(
                rtree[], dataset, options, curmaxsize
            )
            attempts += 1
        end
    end

    tree = rtree[]

    if !successful_mutation
        trace_mutation_result!(tmp_trace, "reject", "failed_constraint_check")
        mutation_accepted = false
        _fire_on_mutation_end!(
            options,
            plugin_states,
            mutation_choice,
            MutationEvent(false, before_cost, nothing, before_loss, nothing, mutation_idx),
            dataset,
        )
        return (
            create_child(
                member,
                member.tree,
                before_cost,
                before_loss,
                options;
                parent_ref=parent_ref,
                mutation_choice=mutation_choice,
            ),
            mutation_accepted,
            num_evals,
        )
    end

    after_size = compute_complexity(tree, options)
    surrogate_decision = consider_surrogate!(
        surrogate_state,
        tree,
        dataset,
        options,
        after_size,
        surrogate_parent_cost(surrogate_state, member, dataset, options),
        rng=rng,
    )
    if !surrogate_decision.evaluate
        record_surrogate_skip!(surrogate_state)
        trace_mutation_result!(tmp_trace, "reject", "surrogate_rejected")
        _fire_on_mutation_end!(
            options,
            plugin_states,
            mutation_choice,
            MutationEvent(false, before_cost, nothing, before_loss, nothing, mutation_idx),
            dataset,
        )
        return (
            create_child(
                member,
                member.tree,
                before_cost,
                before_loss,
                options;
                parent_ref=parent_ref,
                mutation_choice=mutation_choice,
            ),
            false,
            num_evals,
        )
    end

    after_cost, after_loss, score_work = score_surrogate_candidate!(
        surrogate_state, dataset, tree, options, after_size, eval_context
    )
    num_evals += score_work
    record_surrogate_evaluation!(surrogate_state, surrogate_decision, after_cost, after_loss, tree)

    if isnan(after_cost)
        finish_surrogate_evaluation!(surrogate_state, surrogate_decision, tree, dataset,
            options, after_size, after_cost, after_loss)
        trace_mutation_result!(tmp_trace, "reject", "nan_loss")
        mutation_accepted = false
        _fire_on_mutation_end!(
            options,
            plugin_states,
            mutation_choice,
            MutationEvent(false, before_cost, nothing, before_loss, nothing, mutation_idx),
            dataset,
        )
        return (
            create_child(
                member,
                member.tree,
                before_cost,
                before_loss,
                options;
                parent_ref=parent_ref,
                mutation_choice=mutation_choice,
            ),
            mutation_accepted,
            num_evals,
        )
    end

    surrogate_raw_cost = after_cost
    refined_member, refinement_evals = refine_child(
        dataset,
        member,
        tree,
        after_cost,
        after_loss,
        options;
        complexity=after_size,
        curmaxsize=curmaxsize,
        parent_ref=parent_ref,
        eval_context=eval_context,
        surrogate_state=refinement_state,
        rng=rng,
    )
    num_evals += refinement_evals
    tree = refined_member.tree
    after_size = compute_complexity(refined_member, options)
    after_cost = refined_member.cost
    after_loss = refined_member.loss
    finish_surrogate_evaluation!(surrogate_state, surrogate_decision, tree, dataset,
        options, after_size, after_cost, after_loss, surrogate_raw_cost)

    acceptance_ctx = MutationAcceptanceContext(member, tree, before_cost, after_cost)
    probChange = prod(
        strictmap(options.plugins, plugin_states) do plugin, pstate
            return mutation_acceptance_multiplier(pstate, plugin, acceptance_ctx, options)
        end,
    )

    if probChange < rand(rng)
        trace_mutation_result!(tmp_trace, "reject", "acceptance")
        _fire_on_mutation_end!(
            options,
            plugin_states,
            mutation_choice,
            MutationEvent(
                false, before_cost, after_cost, before_loss, after_loss, mutation_idx
            ),
            dataset,
        )
        return (
            create_child(
                member,
                member.tree,
                before_cost,
                before_loss,
                options;
                parent_ref=parent_ref,
            ),
            false,
            num_evals,
        )
    end

    trace_mutation_result!(tmp_trace, "accept", "pass")
    new_member = refined_member
    _fire_on_mutation_end!(
        options,
        plugin_states,
        mutation_choice,
        MutationEvent(true, before_cost, after_cost, before_loss, after_loss, mutation_idx),
        dataset,
    )
    return (new_member, true, num_evals)
end

"""
    mutate!(
        new_tree::N,
        parent_member::P,
        mutation::AbstractMutation,
        options::AbstractOptions;
        kws...,
    ) where {N<:AbstractExpression,P<:AbstractPopMember}

Perform `mutation` on the offspring `new_tree` (a fresh scratch copy of the
parent's tree). `parent_member` carries parent metadata (cost, loss, ref, etc.)
that some mutations need.

Add a new mutation by defining a struct subtyping
[`AbstractMutation`](@ref) and a matching `mutate!` method.

# Keywords

- `dataset::Dataset`: The dataset used for scoring.
- `cost`: The cost of `parent_member` before mutation.
- `loss`: The loss of `parent_member` before mutation.
- `curmaxsize`: The current maximum size constraint, which may differ from `options.maxsize`.
- `nfeatures`: The number of features in the dataset.
- `parent_ref`: Reference to `parent_member`'s parent (used for lineage logging).
- `attempt::Int`: 1-based attempt number within the engine's constraint-retry
  loop. Expensive mutations can use this to behave differently on retries.
- `trace::MaybeTrace`: Mutation tracing state, or `nothing` when tracing is disabled.
- `context`: per-call mutable context for the selected mutation type (built by
  [`prepare_mutation_context`](@ref) and conditioned by plugins via
  [`condition_mutation!`](@ref)); `nothing` for mutations without one.
- `plugin_states::Tuple`: The active worker plugin states, in tuple order matching
  `options.plugins`.

# Returns

A `MutationResult{N,P}` object containing the mutated tree or member (but not both),
the number of evaluations performed, if any, and whether to return immediately from
the mutation function, or to let the `next_generation` function handle accepting or
rejecting the mutation. For example, a `simplify` operation will not change the loss,
so it can always return immediately.
"""
function mutate!(new_tree, parent_member, m::AbstractMutation, options; kws...)
    return error("Unknown mutation type: $(typeof(m))")
end

function mutate!(
    new_tree::N,
    parent_member::P,
    m::ConstantMutation,
    options::AbstractOptions;
    trace::MaybeTrace,
    context::Union{Nothing,ConstantMutationContext}=nothing,
    rng::AbstractRNG=default_rng(),
    kws...,
) where {N<:AbstractExpression,P<:AbstractPopMember}
    scale = isnothing(context) ? 1.0 : context.scale
    new_tree = mutate_constant(new_tree, scale, options, m, rng)
    trace_mutation_type!(trace, "mutate_constant")
    return MutationResult{N,P}(; tree=new_tree)
end

function mutate!(
    new_tree::N,
    parent_member::P,
    ::OperatorMutation,
    options::AbstractOptions;
    trace::MaybeTrace,
    rng::AbstractRNG=default_rng(),
    dataset=nothing,
    kws...,
) where {N<:AbstractExpression,P<:AbstractPopMember}
    scope = dimension_policy(options) === :compatible ? :internal : :full
    new_tree = mutate_operator(new_tree, options, rng; dataset, scope)
    trace_mutation_type!(trace, "mutate_operator")
    return MutationResult{N,P}(; tree=new_tree)
end

_feature_probe_supported(tree, dataset, options) = false

function _feature_probe_supported(tree::Expression, dataset::BasicDataset{T,L}, options) where {T,L}
    T <: Union{Float32,Float64} && L <: Union{Float32,Float64} || return false
    dataset.n > 0 && dataset.y !== nothing && dataset.weights === nothing || return false
    options.loss_function === nothing && options.loss_function_expression === nothing || return false
    options.uncertainty_mode === :none &&
        (options.loss_preset === :l2 ||
         (options.loss_preset === :default && options.elementwise_loss isa L2DistLoss)) || return false
    return get_tree(tree) isa Node && options.child_refinement === :safe &&
        options.population_profiles === nothing && exponent_policy(options) === nothing &&
        dimension_policy(options) === :ignore && !approximate_search_enabled(options) && !use_batching(options, dataset)
end

function _screen_feature_mutation(tree, nfeatures, dataset, options, curmaxsize, rng)
    original = copy(tree)
    first = mutate_feature(tree, nfeatures, rng; dataset, options)
    check_constraints(first, dataset, options, curmaxsize) || return first, 0.0
    alternate = mutate_feature(original, nfeatures, rng; dataset, options)
    first == alternate && return first, 0.0
    check_constraints(alternate, dataset, options, curmaxsize) || return first, 0.0
    probe = dataset.n <= 16 ? dataset : batch(dataset, sample(rng, 1:dataset.n, 16; replace=false))
    first_loss = eval_loss(first, probe, options)
    alternate_loss = eval_loss(alternate, probe, options)
    selected = isfinite(alternate_loss) && (!isfinite(first_loss) || alternate_loss < first_loss) ?
        alternate : first
    return selected, 2 * dataset_fraction(probe)
end

function mutate!(
    new_tree::N,
    parent_member::P,
    ::FeatureMutation,
    options::AbstractOptions;
    trace::MaybeTrace,
    rng::AbstractRNG=default_rng(),
    nfeatures,
    dataset=nothing,
    curmaxsize=options.maxsize,
    kws...,
) where {N<:AbstractExpression,P<:AbstractPopMember}
    tree, work = if nfeatures > 1 && _feature_probe_supported(new_tree, dataset, options)
        _screen_feature_mutation(new_tree, nfeatures, dataset, options, curmaxsize, rng)
    else
        scope = dimension_policy(options) === :compatible ? :internal : :full
        (mutate_feature(new_tree, nfeatures, rng; dataset, options, scope), 0.0)
    end
    trace_mutation_type!(trace, "mutate_feature")
    return MutationResult{N,P}(; tree, num_evals=work)
end

function mutate!(
    new_tree::N,
    parent_member::P,
    ::SwapOperandsMutation,
    options::AbstractOptions;
    trace::MaybeTrace,
    rng::AbstractRNG=default_rng(),
    kws...,
) where {N<:AbstractExpression,P<:AbstractPopMember}
    new_tree = swap_operands(new_tree, rng)
    trace_mutation_type!(trace, "swap_operands")
    return MutationResult{N,P}(; tree=new_tree)
end

function mutate!(
    new_tree::N,
    parent_member::P,
    ::AddNodeMutation,
    options::AbstractOptions;
    trace::MaybeTrace,
    rng::AbstractRNG=default_rng(),
    nfeatures,
    kws...,
) where {N<:AbstractExpression,P<:AbstractPopMember}
    if rand(rng) < 0.5
        new_tree = append_random_op(new_tree, options, nfeatures, rng)
        trace_mutation_type!(trace, "add_node:append")
    else
        new_tree = prepend_random_op(new_tree, options, nfeatures, rng)
        trace_mutation_type!(trace, "add_node:prepend")
    end
    return MutationResult{N,P}(; tree=new_tree)
end

function mutate!(
    new_tree::N,
    parent_member::P,
    ::InsertNodeMutation,
    options::AbstractOptions;
    trace::MaybeTrace,
    rng::AbstractRNG=default_rng(),
    nfeatures,
    kws...,
) where {N<:AbstractExpression,P<:AbstractPopMember}
    new_tree = insert_random_op(new_tree, options, nfeatures, rng)
    trace_mutation_type!(trace, "insert_node")
    return MutationResult{N,P}(; tree=new_tree)
end

function mutate!(
    new_tree::N,
    parent_member::P,
    ::DeleteNodeMutation,
    options::AbstractOptions;
    trace::MaybeTrace,
    rng::AbstractRNG=default_rng(),
    kws...,
) where {N<:AbstractExpression,P<:AbstractPopMember}
    new_tree = delete_random_op!(new_tree, rng)
    trace_mutation_type!(trace, "delete_node")
    return MutationResult{N,P}(; tree=new_tree)
end

function mutate!(
    new_tree::N,
    parent_member::P,
    ::FormConnectionMutation,
    options::AbstractOptions;
    trace::MaybeTrace,
    rng::AbstractRNG=default_rng(),
    kws...,
) where {N<:AbstractExpression,P<:AbstractPopMember}
    new_tree = form_random_connection!(new_tree, rng)
    trace_mutation_type!(trace, "form_connection")
    return MutationResult{N,P}(; tree=new_tree)
end

function mutate!(
    new_tree::N,
    parent_member::P,
    ::BreakConnectionMutation,
    options::AbstractOptions;
    trace::MaybeTrace,
    rng::AbstractRNG=default_rng(),
    kws...,
) where {N<:AbstractExpression,P<:AbstractPopMember}
    new_tree = break_random_connection!(new_tree, rng)
    trace_mutation_type!(trace, "break_connection")
    return MutationResult{N,P}(; tree=new_tree)
end

function mutate!(
    new_tree::N,
    parent_member::P,
    ::RotateTreeMutation,
    options::AbstractOptions;
    trace::MaybeTrace,
    rng::AbstractRNG=default_rng(),
    kws...,
) where {N<:AbstractExpression,P<:AbstractPopMember}
    new_tree = randomly_rotate_tree!(new_tree, rng)
    trace_mutation_type!(trace, "rotate_tree")
    return MutationResult{N,P}(; tree=new_tree)
end

function mutate!(
    new_tree::N,
    parent_member::P,
    m::BacksolveMutation,
    options::AbstractOptions;
    trace::MaybeTrace,
    rng::AbstractRNG=default_rng(),
    dataset::Dataset,
    population_for_backsolve=nothing,
    curmaxsize=options.maxsize,
    kws...,
) where {N<:AbstractExpression,P<:AbstractPopMember}
    new_tree = if hasproperty(options, :semantic_backprop_controls) &&
        !options.semantic_library_is_default &&
        is_dimensional_scale_wrapper(get_tree(parent_member.tree), options)
        configured_semantic_rewrite(copy(parent_member.tree), dataset, options, rng;
            operation=:backsolve, population=population_for_backsolve, curmaxsize)
    else
        backsolve_rewrite_random_node(
            new_tree,
            dataset,
            options,
            rng;
            backsolve_options=m,
            population_for_backsolve=population_for_backsolve,
        )
    end
    trace_mutation_type!(trace, "backsolve")
    return MutationResult{N,P}(; tree=new_tree)
end

function mutate!(
    new_tree::N,
    parent_member::P,
    ::SemanticBackpropMutation,
    options::AbstractOptions;
    trace::MaybeTrace,
    rng::AbstractRNG=default_rng(),
    dataset::Dataset,
    population_for_backsolve=nothing,
    curmaxsize=options.maxsize,
    kws...,
) where {N<:AbstractExpression,P<:AbstractPopMember}
    if hasproperty(options, :semantic_backprop_controls) &&
        is_dimensional_scale_wrapper(get_tree(parent_member.tree), options)
        new_tree = copy(parent_member.tree)
    end
    new_tree = semantic_backprop_rewrite_random_node(new_tree, dataset, options, rng;
        population_for_backsolve,curmaxsize)
    trace_mutation_type!(trace, "semantic_backprop")
    return MutationResult{N,P}(; tree=new_tree)
end

# Handle mutations that require early return
function mutate!(
    new_tree::N,
    parent_member::P,
    ::SimplifyMutation,
    options::AbstractOptions;
    trace::MaybeTrace,
    rng::AbstractRNG=default_rng(),
    dataset::Dataset,
    parent_ref,
    kws...,
) where {N<:AbstractExpression,P<:AbstractPopMember}
    @assert options.should_simplify
    original_tree = exponent_policy(options) === nothing ? nothing : copy(new_tree)
    simplify_tree!(new_tree, options.operators)
    new_tree = combine_operators(new_tree, options.operators)
    if original_tree !== nothing && !check_exponents(new_tree, options)
        new_tree = original_tree
    end
    simplified_complexity = compute_complexity(new_tree, options)
    simplified_cost = loss_to_cost(
        parent_member.loss,
        dataset.use_baseline,
        dataset.baseline_loss,
        new_tree,
        options,
        simplified_complexity,
    )
    trace_mutation_type!(trace, "simplify")
    new_member = create_child(
        parent_member,
        new_tree,
        simplified_cost,
        parent_member.loss,
        options;
        complexity=simplified_complexity,
        parent_ref=parent_ref,
    )
    return MutationResult{N,P}(; member=new_member, return_immediately=true)
end

function mutate!(
    new_tree::N,
    ::P,
    ::RandomizeMutation,
    options::AbstractOptions;
    trace::MaybeTrace,
    rng::AbstractRNG=default_rng(),
    dataset::Dataset,
    curmaxsize,
    nfeatures,
    kws...,
) where {T,N<:AbstractExpression{T},P<:AbstractPopMember}
    dimensional_coefficient = dimension_policy(options) === :compatible ?
        dimensional_scale_coefficient(new_tree, options) : nothing
    mutation_base = dimensional_coefficient === nothing ?
        new_tree : unwrap_dimensional_scale(new_tree, options)
    mutation_contents, mutation_context = get_contents_for_mutation(mutation_base, rng)
    local_nfeatures = get_nfeatures_for_mutation(
        mutation_base, mutation_context, nfeatures
    )
    local_options = get_options_for_mutation(
        mutation_base, mutation_context, options
    )
    typed_tree = gen_random_tree_dimensional(
        dataset, local_options, 1, local_nfeatures, T, rng; max_nodes=curmaxsize
    )
    new_contents = if typed_tree === nothing
        randomize_tree(mutation_contents, curmaxsize, local_options, local_nfeatures, rng)
    else
        _with_generated_tree_for_mutation(mutation_contents, typed_tree, rng)
    end
    new_tree = with_contents_for_mutation(mutation_base, new_contents, mutation_context)
    dimensional_coefficient === nothing || (new_tree = rewrap_dimensional_scale(
        new_tree, options; coefficient=dimensional_coefficient
    ))
    trace_mutation_type!(trace, "randomize")
    return MutationResult{N,P}(; tree=new_tree)
end

function mutate!(
    new_tree::N,
    parent_member::P,
    ::OptimizeMutation,
    options::AbstractOptions;
    trace::MaybeTrace,
    dataset::Dataset,
    rng::AbstractRNG=default_rng(),
    kws...,
) where {N<:AbstractExpression,P<:AbstractPopMember}
    cur_member, new_num_evals = optimize_constants(dataset, parent_member, options; rng)
    trace_mutation_type!(trace, "optimize")
    return MutationResult{N,P}(;
        member=cur_member, num_evals=new_num_evals, return_immediately=true
    )
end

function mutate!(
    new_tree::N,
    parent_member::P,
    ::DoNothingMutation,
    options::AbstractOptions;
    trace::MaybeTrace,
    parent_ref,
    kws...,
) where {N<:AbstractExpression,P<:AbstractPopMember}
    trace_identity_mutation!(trace)
    return MutationResult{N,P}(;
        member=create_child(
            parent_member,
            new_tree,
            parent_member.cost,
            parent_member.loss,
            options;
            parent_ref=parent_ref,
        ),
        return_immediately=true,
    )
end

end  # module MutateModule
