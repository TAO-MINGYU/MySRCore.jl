# Modified from SymbolicRegression.jl 2.0.0-beta.8 for MySRCore.
module CrossoverModule

using Random: AbstractRNG, default_rng
using StatsBase: sample
using LossFunctions: L2DistLoss
using DispatchDoctor: @unstable
using DynamicExpressions: AbstractExpression, Expression, Node, preserve_sharing, get_tree
using DynamicExpressions: get_child, set_child!, with_contents
using ..CoreModule:
    AbstractOptions,
    AbstractCrossover,
    SubtreeCrossover,
    SizeMatchedCrossover,
    SemanticSubtreeCrossover,
    BUILTIN_CROSSOVER_TYPES,
    BasicDataset,
    Dataset,
    MaybeTrace,
    batch,
    dimension_policy,
    max_features,
    dataset_fraction,
    use_batching
using ..CoreModule.CrossoversModule: BroodSubtreeCrossover
using ..CoreModule.ExponentPolicyModule: exponent_policy
using ..ComplexityModule: compute_complexity
using ..LossFunctionsModule: eval_loss
using ..CheckConstraintsModule: check_constraints
using ..PopMemberModule: AbstractPopMember, create_child
using ..MutationFunctionsModule: crossover_trees, size_matched_crossover_trees
using ..DimensionalAnalysisModule:
    unwrap_dimensional_scale,
    wrap_dimensional_scale,
    dimensional_scale_coefficient,
    dimensional_scale_identity
using ..MutateModule: _sample_mutation
using ..ChildOptimizationModule: refine_child
using ..SurrogateModule: consider_surrogate!, observe_surrogate!, surrogate_features
using ..SurrogateModule: approximate_search_enabled, offspring_gate, RefinementOnlyState, score_surrogate_candidate!, surrogate_parent_cost, record_surrogate_evaluation!,
    finish_surrogate_evaluation!, record_surrogate_skip!, record_surrogate_pair!
using ..TracingModule: trace_mutation_result!, trace_mutation_type!

"""
    CrossoverResult{N<:AbstractExpression}

Represents the result of a crossover operation. This struct is used to return
values from [`crossover`](@ref) functions.

# Fields

- `child1::N`: The first child expression tree.
- `child2::N`: The second child expression tree.
- `num_evals::Float64`: The number of evaluations performed during the
  crossover, which is automatically set to `0.0`.
"""
struct CrossoverResult{N<:AbstractExpression}
    child1::N
    child2::N
    num_evals::Float64

    function CrossoverResult{_N}(;
        child1::_N, child2::_N, num_evals::Float64=0.0
    ) where {_N<:AbstractExpression}
        return new{_N}(child1, child2, num_evals)
    end
end

"""
    crossover(
        member1::P,
        member2::P,
        c::AbstractCrossover,
        options::AbstractOptions;
        kws...,
    ) where {P<:AbstractPopMember}

Combine the two parents into a pair of child trees. Called by
`crossover_generation` with the crossover kind sampled by weight from
`options.crossovers`.

Add a new crossover by defining a struct subtyping
[`AbstractCrossover`](@ref) and a matching `crossover` method.

# Keywords

- `dataset::Dataset`: The dataset used for scoring.
- `curmaxsize`: The current maximum size constraint, which may differ from `options.maxsize`.
- `nfeatures`: The number of features in the dataset.
- `attempt::Int`: 1-based attempt number within the engine's constraint-retry
  loop. Expensive crossovers can behave differently on retries, e.g. return
  copies of the parents' trees instead of re-running.
- `trace::MaybeTrace`: Crossover tracing state, or `nothing` when tracing is disabled.
- `plugin_states::Tuple`: The active worker plugin states, in tuple order matching
  `options.plugins`.

# Returns

A `CrossoverResult{N}` holding the two child trees and the number of
evaluations performed, if any. The engine owns constraint checking (retrying
this method up to its attempt limit), evaluation, and population replacement.
"""
function crossover(member1, member2, c::AbstractCrossover, options; kws...)
    return error("Unknown crossover type: $(typeof(c))")
end

function _crossover_with_tree_operator(
    member1::P,
    member2::P,
    options::AbstractOptions,
    tree_operator::F,
    trace_name::AbstractString;
    trace::MaybeTrace,
    rng::AbstractRNG,
) where {T,L,N<:AbstractExpression,P<:AbstractPopMember{T,L,N},F<:Function}
    parent_tree1 = unwrap_dimensional_scale(member1.tree, options)
    parent_tree2 = unwrap_dimensional_scale(member2.tree, options)
    coefficient1 = dimensional_scale_coefficient(member1.tree, options)
    coefficient1 === nothing && (coefficient1 = dimensional_scale_identity(T))
    coefficient2 = dimensional_scale_coefficient(member2.tree, options)
    coefficient2 === nothing && (coefficient2 = dimensional_scale_identity(T))
    child_tree1, child_tree2 = tree_operator(parent_tree1, parent_tree2, rng)
    child_tree1 = wrap_dimensional_scale(child_tree1, options; coefficient=coefficient1)
    child_tree2 = wrap_dimensional_scale(child_tree2, options; coefficient=coefficient2)
    trace_mutation_type!(trace, trace_name)
    return CrossoverResult{N}(; child1=child_tree1, child2=child_tree2)
end

function crossover(
    member1::P,
    member2::P,
    ::Union{SubtreeCrossover,BroodSubtreeCrossover},
    options::AbstractOptions;
    trace::MaybeTrace,
    rng::AbstractRNG=default_rng(),
    kws...,
) where {T,L,N<:AbstractExpression,P<:AbstractPopMember{T,L,N}}
    return _crossover_with_tree_operator(
        member1, member2, options, crossover_trees, "subtree_crossover"; trace, rng
    )
end

function crossover(
    member1::P,
    member2::P,
    crossover::SizeMatchedCrossover,
    options::AbstractOptions;
    trace::MaybeTrace,
    rng::AbstractRNG=default_rng(),
    kws...,
) where {T,L,N<:AbstractExpression,P<:AbstractPopMember{T,L,N}}
    operator = (tree1, tree2, rng) -> size_matched_crossover_trees(
        tree1, tree2, crossover.size_tolerance, rng
    )
    return _crossover_with_tree_operator(
        member1, member2, options, operator, "size_matched_crossover"; trace, rng
    )
end

function _brood_supported(dataset::Dataset{T,L}, member1, member2, options, surrogate_state) where {T,L}
    T <: Union{Float32,Float64} && L <: Union{Float32,Float64} || return false
    dataset isa BasicDataset && !use_batching(options, dataset) && dataset.n > 0 || return false
    dataset.y !== nothing && dataset.weights === nothing && options.uncertainty_mode === :none || return false
    options.loss_function === nothing && options.loss_function_expression === nothing || return false
    (options.loss_preset === :l2 ||
     (options.loss_preset === :default && options.elementwise_loss isa L2DistLoss)) || return false
    options.child_refinement === :safe && dimension_policy(options) === :ignore || return false
    options.population_profiles === nothing && length(options.crossovers) == 1 || return false
    exponent_policy(options) === nothing || return false
    surrogate_state === nothing && !approximate_search_enabled(options) || return false
    member1.tree isa Expression && member2.tree isa Expression || return false
    return get_tree(member1.tree) isa Node && get_tree(member2.tree) isa Node
end

function _brood_loss_ratio(loss, parent_loss, child, parent1, parent2)
    isfinite(parent_loss) || return Inf
    iszero(parent_loss) && return iszero(loss) ? 1.0 : Inf
    return loss / parent_loss
end

# Stop at the first difference on each aligned branch so all sites are disjoint.
function _aligned_sites!(sites, left, right)
    for i in 1:left.degree
        a, b = get_child(left, i), get_child(right, i)
        if a.degree == b.degree && a.degree > 0 && a.op == b.op
            _aligned_sites!(sites, a, b)
        elseif a.degree != 0 || b.degree != 0 || a != b
            constants = a.degree == b.degree == 0 && a.constant && b.constant
            push!(sites, (left, right, i, constants))
        end
    end
    return sites
end

function _coupled_exchange(first, second, rng)
    a, b = get_tree(first), get_tree(second)
    a.degree == b.degree && a.degree > 0 && a.op == b.op || return nothing
    left, right = copy(a), copy(b)
    sites = _aligned_sites!(Tuple{typeof(a),typeof(b),Int,Bool}[], left, right)
    length(sites) >= 3 || return nothing
    structural = findall(site -> !site[4], sites)
    isempty(structural) && return nothing
    first_index = rand(rng, structural)
    other_index = rand(rng, 1:(length(sites) - 1))
    other_index >= first_index && (other_index += 1)
    for index in (first_index, other_index)
        p, q, i, _ = sites[index]
        x, y = get_child(p, i), get_child(q, i)
        set_child!(p, y, i)
        set_child!(q, x, i)
    end
    return with_contents(first, left), with_contents(second, right)
end

function _brood_crossover(member1, member2, dataset, curmaxsize, options, trace, rng)
    nrows = min(16, max(3, dataset.n ÷ 3), dataset.n)
    probe = batch(dataset, sample(rng, 1:dataset.n, nrows; replace=false))
    probe_work = 2 * dataset_fraction(probe)
    parent1, parent2 = get_tree(member1.tree), get_tree(member2.tree)
    parent_loss1 = parent_loss2 = Inf
    evaluations = 0.0
    first_legal = nothing
    best1 = best2 = nothing
    best_score1 = best_score2 = Inf
    trace_mutation_type!(trace, "brood_subtree_crossover")
    for slot in 1:4
        pair = slot == 4 ? _coupled_exchange(member1.tree, member2.tree, rng) : nothing
        child1, child2 = isnothing(pair) ? crossover_trees(member1.tree, member2.tree, rng) : pair
        size1 = compute_complexity(child1, options)
        size2 = compute_complexity(child2, options)
        check_constraints(child1, dataset, options, curmaxsize, size1) &&
            check_constraints(child2, dataset, options, curmaxsize, size2) || continue
        if first_legal === nothing
            first_legal = (child1, child2, size1, size2)
            parent_loss1 = eval_loss(member1.tree, probe, options)
            parent_loss2 = eval_loss(member2.tree, probe, options)
            evaluations += probe_work
        end
        loss1 = eval_loss(child1, probe, options)
        loss2 = eval_loss(child2, probe, options)
        evaluations += probe_work
        isfinite(loss1) && isfinite(loss2) || continue
        score1 = _brood_loss_ratio(loss1, parent_loss1, child1, parent1, parent2)
        score2 = _brood_loss_ratio(loss2, parent_loss2, child2, parent1, parent2)
        if best1 === nothing || score1 < best_score1
            best1, best_score1 = (child1, size1), score1
        end
        if best2 === nothing || score2 < best_score2
            best2, best_score2 = (child2, size2), score2
        end
    end
    best1 === nothing && return first_legal, evaluations
    return (best1[1], best2[1], best1[2], best2[2]), evaluations
end

let crossover_types = BUILTIN_CROSSOVER_TYPES
    @eval @inline function _dispatch_crossover_generation(c::AbstractCrossover, args...)
        Base.Cartesian.@nif(
            $(length(crossover_types) + 1),
            i -> c isa $(crossover_types)[i],  # COV_EXCL_LINE
            i -> _crossover_generation(c::$(crossover_types)[i], args...),  # COV_EXCL_LINE
            i -> _crossover_generation(c, args...),  # COV_EXCL_LINE
        )
    end
end

"""Generate a generation via crossover of two members."""
@unstable function crossover_generation(
    member1::P,
    member2::P,
    dataset::D,
    curmaxsize::Int,
    options::AbstractOptions;
    trace::MaybeTrace=nothing,
    eval_context=nothing,
    plugin_states::Tuple=ntuple(Returns(nothing), length(options.plugins)),
    surrogate_state=nothing,
    population_for_backsolve=nothing,
    rng::AbstractRNG=default_rng(),
)::Tuple{P,P,Bool,Float64} where {T,L,D<:Dataset{T,L},N,P<:AbstractPopMember{T,L,N}}
    crossovers = options.crossovers
    if hasproperty(options, :semantic_backprop_controls)
        # Padding for a sibling's optional crossover must not consume an extra
        # RNG draw when this population still has one effective crossover.
        crossovers = filter(pair -> last(pair)>0, crossovers)
        if !(member1.tree isa Expression) || preserve_sharing(get_tree(member1.tree))
            crossovers=filter(pair -> !(first(pair) isa SemanticSubtreeCrossover),crossovers)
        end
        isempty(crossovers) && return member1,member2,false,0.0
    end
    # Skip sampling for a single entry so the default configuration consumes
    # no extra RNG draws.
    crossover_choice = if length(crossovers) == 1
        first(crossovers).first
    else
        crossovers[_sample_mutation(crossovers; rng)].first
    end
    # Preserve concrete crossover dispatch through the hot path.
    return _dispatch_crossover_generation(
        crossover_choice,
        member1,
        member2,
        dataset,
        curmaxsize,
        options,
        trace,
        eval_context,
        plugin_states,
        surrogate_state,
        rng,
        population_for_backsolve,
    )
end

function _crossover_generation(
    crossover_choice::C,
    member1::P,
    member2::P,
    dataset::D,
    curmaxsize::Int,
    options::AbstractOptions,
    trace::MaybeTrace,
    eval_context,
    plugin_states::Tuple,
    surrogate_state,
    rng::AbstractRNG,
    population_for_backsolve,
)::Tuple{
    P,P,Bool,Float64
} where {T,L,D<:Dataset{T,L},N,P<:AbstractPopMember{T,L,N},C<:AbstractCrossover}
    refinement_state = surrogate_state
    surrogate_state = offspring_gate(refinement_state)
    crossover_accepted = false
    nfeatures = max_features(dataset, options)

    num_evals = 0.0
    local child_tree1::N, child_tree2::N
    afterSize1 = -1
    afterSize2 = -1
    if crossover_choice isa BroodSubtreeCrossover &&
       _brood_supported(dataset, member1, member2, options, surrogate_state)
        pair, num_evals = _brood_crossover(member1, member2, dataset, curmaxsize, options, trace, rng)
        if pair === nothing
            trace_mutation_result!(trace, "reject", "failed_constraint_check")
            return member1, member2, false, num_evals
        end
        child_tree1, child_tree2, afterSize1, afterSize2 = pair
    else
        for attempt in 1:10
            result = crossover(
                member1,
                member2,
                crossover_choice,
                options;
                trace,
                dataset,
                curmaxsize,
                nfeatures,
                attempt,
                plugin_states,
                population_for_backsolve,
                rng,
            )::CrossoverResult{N}
            num_evals += result.num_evals
            child_tree1, child_tree2 = result.child1, result.child2
            afterSize1 = compute_complexity(child_tree1, options)
            afterSize2 = compute_complexity(child_tree2, options)
            if check_constraints(child_tree1, dataset, options, curmaxsize, afterSize1) &&
                check_constraints(child_tree2, dataset, options, curmaxsize, afterSize2)
                break
            end
            if attempt == 10
                trace_mutation_result!(trace, "reject", "failed_constraint_check")
                return member1, member2, false, num_evals
            end
        end
    end
    surrogate_decision1 = consider_surrogate!(
        surrogate_state,
        child_tree1,
        dataset,
        options,
        afterSize1,
        surrogate_parent_cost(surrogate_state, member1, dataset, options),
        rng=rng,
    )
    surrogate_decision2 = consider_surrogate!(
        surrogate_state,
        child_tree2,
        dataset,
        options,
        afterSize2,
        surrogate_parent_cost(surrogate_state, member2, dataset, options),
        rng=rng,
    )
    if !surrogate_decision1.evaluate && !surrogate_decision2.evaluate
        record_surrogate_skip!(surrogate_state, 2)
        trace_mutation_result!(trace, "reject", "surrogate_rejected")
        return member1, member2, false, num_evals
    end

    record_surrogate_pair!(surrogate_state, surrogate_decision1, surrogate_decision2)

    after_cost1, after_loss1, score_work1 = score_surrogate_candidate!(
        surrogate_state, dataset, child_tree1, options, afterSize1, eval_context
    )
    after_cost2, after_loss2, score_work2 = score_surrogate_candidate!(
        surrogate_state, dataset, child_tree2, options, afterSize2, eval_context
    )
    num_evals += score_work1 + score_work2
    record_surrogate_evaluation!(surrogate_state, surrogate_decision1, after_cost1, after_loss1, child_tree1)
    record_surrogate_evaluation!(surrogate_state, surrogate_decision2, after_cost2, after_loss2, child_tree2)

    if isnan(after_cost1) || isnan(after_cost2)
        finish_surrogate_evaluation!(surrogate_state, surrogate_decision1, child_tree1,
            dataset, options, afterSize1, after_cost1, after_loss1)
        finish_surrogate_evaluation!(surrogate_state, surrogate_decision2, child_tree2,
            dataset, options, afterSize2, after_cost2, after_loss2)
        trace_mutation_result!(trace, "reject", "nan_loss")
        return member1, member2, false, num_evals
    end

    surrogate_raw_cost1, surrogate_raw_cost2 = after_cost1, after_cost2
    refined1, refinement_evals1 = refine_child(
        dataset,
        member1,
        child_tree1,
        after_cost1,
        after_loss1,
        options;
        complexity=afterSize1,
        curmaxsize=curmaxsize,
        parent_ref=member1.ref,
        eval_context=eval_context,
        surrogate_state=refinement_state,
        rng=rng,
    )
    refined2, refinement_evals2 = refine_child(
        dataset,
        member2,
        child_tree2,
        after_cost2,
        after_loss2,
        options;
        complexity=afterSize2,
        curmaxsize=curmaxsize,
        parent_ref=member2.ref,
        eval_context=eval_context,
        surrogate_state=refinement_state,
        rng=rng,
    )
    num_evals += refinement_evals1 + refinement_evals2
    child_tree1 = refined1.tree
    child_tree2 = refined2.tree
    afterSize1 = compute_complexity(refined1, options)
    afterSize2 = compute_complexity(refined2, options)
    after_cost1, after_loss1 = refined1.cost, refined1.loss
    after_cost2, after_loss2 = refined2.cost, refined2.loss
    finish_surrogate_evaluation!(surrogate_state, surrogate_decision1, child_tree1,
        dataset, options, afterSize1, after_cost1, after_loss1, surrogate_raw_cost1)
    finish_surrogate_evaluation!(surrogate_state, surrogate_decision2, child_tree2,
        dataset, options, afterSize2, after_cost2, after_loss2, surrogate_raw_cost2)

    baby1 = create_child(
        (member1, member2),
        child_tree1::AbstractExpression,
        after_cost1,
        after_loss1,
        options;
        complexity=afterSize1,
        parent_ref=member1.ref,
    )::P
    baby2 = create_child(
        (member1, member2),
        child_tree2::AbstractExpression,
        after_cost2,
        after_loss2,
        options;
        complexity=afterSize2,
        parent_ref=member2.ref,
    )::P

    trace_mutation_result!(trace, "accept", "pass")

    crossover_accepted = true
    return baby1, baby2, crossover_accepted, num_evals
end

end  # module CrossoverModule
