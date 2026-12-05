# Modified from SymbolicRegression.jl 2.0.0-beta.8 for MySRCore.
module SingleIterationModule

using Random: AbstractRNG, default_rng, rand, Xoshiro
using LinearAlgebra: SingularException, LAPACKException
using StatsBase: sample
using ADTypes: AutoEnzyme
using DynamicExpressions: AbstractExpression, Expression, Node, get_tree
using LossFunctions: SupervisedLoss, L2DistLoss
using ..UtilsModule: @threads_if, strictmap
using ..CoreModule:
    AbstractOptions,
    Dataset,
    MaybeTrace,
    batch,
    get_batch_size,
    batching_required,
    use_batching,
    is_weighted,
    on_cycle_start!,
    on_cycle_end!
using ..CoreModule: get_full_dataset
using ..CoreModule.OptionsModule: FrontierLeastSquaresBFGSOptimizer
using ..CoreModule.ExponentPolicyModule: exponent_policy
using ..PopMemberModule: generate_reference
using ..PopulationModule: Population, finalize_costs
using ..ParentSelectionModule: make_parent_selection_context, parent_selection_diagnostic
using ..HallOfFameModule: HallOfFame, update_hall_of_fame!, calculate_pareto_frontier
using ..RegularizedEvolutionModule: reg_evol_cycle
using ..SurrogateModule: offspring_gate, create_surrogate_state, observe_surrogate_member!, surrogate_extra_evals
using ..ParentSurrogateModule: parent_surrogate_enabled, parent_surrogate_supported,
    SurrogateDispatchState
using ..LossFunctionsModule: create_eval_context, eval_cost
using ..CheckConstraintsModule: check_constraints
using ..ConstantOptimizationModule: optimize_constants, bounded_optimizer_options,
    get_search_parameters, RestrictedParameterRefs, OptimizerCallLedger, optimizer_evaluations,
    optimize_hof_constants
using ..ChildOptimizationModule: simplify_child_tree
using ..TracingModule: trace_optimization!

"""Bounded coefficient-only refinement of the best full-training native elites.

This opt-in residual-optimizer stage uses no validation/test observations or
structural library. Its calls enter the dispatch budget; lineage stays intact.
"""
function refine_hof_constants!(hof, dataset, options; rng::AbstractRNG=default_rng())
    options.optimizer_algorithm isa FrontierLeastSquaresBFGSOptimizer || return 0.0
    options.should_optimize_constants || return 0.0
    options.autodiff_backend === nothing || return 0.0
    options.loss_function === nothing && options.loss_function_expression === nothing || return 0.0
    options.uncertainty_mode === :none || return 0.0
    options.loss_preset in (:default, :l2) || return 0.0
    options.loss_preset === :l2 || options.elementwise_loss isa L2DistLoss || return 0.0
    exponent_policy(options) === nothing || return 0.0
    options.optimizer_options.callback === nothing || return 0.0
    options.optimizer_options.iterations > 0 || return 0.0
    full = get_full_dataset(dataset)
    full.y !== nothing && eltype(full.y) <: Real && eltype(full.X) <: Real || return 0.0
    elites = sort(calculate_pareto_frontier(hof); by=member -> member.loss)
    requested_calls = options.optimizer_options.f_calls_limit
    bounded = bounded_optimizer_options(options;
        iterations=min(8, options.optimizer_options.iterations),
        f_calls_limit=requested_calls > 0 ? min(128, requested_calls) : 128)
    work = 0.0
    for member in Iterators.take(elites, 2)
        isfinite(member.loss) && !iszero(member.loss) || continue
        member.tree isa Expression && get_tree(member.tree) isa Node || continue
        values, refs = get_search_parameters(member.tree, options)
        refs isa RestrictedParameterRefs && continue
        eltype(values) <: Union{Float32,Float64} || continue
        isempty(values) && continue
        full.n * (length(values) + 1) <= 2^22 || continue
        candidate = copy(member)
        ledger = OptimizerCallLedger()
        try
            refined = optimize_hof_constants(full, candidate, options, bounded, ledger)
            isfinite(refined.loss) && refined.loss < member.loss || continue
            update_hall_of_fame!(hof, refined, full, options)
        catch err
            err isa Union{DomainError,OverflowError,SingularException,LAPACKException} || rethrow()
            # Numerical proposals are private until native acceptance.
        finally
            # Exactly once, including rejected/failed numerical proposals.
            work += optimizer_evaluations(ledger, full)
        end
    end
    return work
end

# Shared by evolution and subsequent coefficient fitting. Subsets stay tied
# to the population RNG and never have an empty weighted objective.
function _iteration_dataset(dataset, options, rng)
    return if batching_required(options, dataset)
        batch_size = get_batch_size(options, dataset.n)
        indices = if parent_selection_diagnostic(options, dataset).effective === :epsilon_lexicase
            sample(rng, 1:dataset.n, batch_size; replace=false)
        else
            rand(rng, 1:dataset.n, batch_size)
        end
        # Both selectors need a nonempty weighted objective. Preserve their
        # existing draws whenever the sampled batch already has positive weight.
        if is_weighted(dataset) && !any(i -> dataset.weights[i] > 0, indices)
            indices[end] = rand(rng, findall(>(0), dataset.weights))
        end
        batch(dataset, indices)
    else
        dataset
    end
end

# Cycle through regularized evolution many times,
# printing the fittest equation every 10% through
function s_r_cycle(
    dataset::D,
    pop::P,
    ncycles::Int,
    curmaxsize::Int;
    verbosity::Int=0,
    options::AbstractOptions,
    trace::MaybeTrace,
    plugin_states::Tuple,
    surrogate_snapshot=nothing,
    return_surrogate_state::Bool=false,
    trusted_parent_scores::Bool=false,
    rng::AbstractRNG=default_rng(),
) where {T,L,D<:Dataset{T,L},N<:AbstractExpression{T},P<:Population{T,L,N}}
    best_examples_seen = HallOfFame(options, dataset)
    num_evals = 0.0

    batched_dataset = _iteration_dataset(dataset, options, rng)
    eval_context = create_eval_context(batched_dataset, options, curmaxsize)
    trusted_members = trusted_parent_scores && batched_dataset === dataset && options.population_profiles === nothing &&
        parent_surrogate_supported(options) ? pop.members : nothing
    selection_context = options.parent_selection === :epsilon_lexicase || parent_surrogate_enabled(options) ?
        make_parent_selection_context(batched_dataset, options; rng, trusted_members) : nothing
    surrogate_state = create_surrogate_state(
        batched_dataset,
        options;
        snapshot=surrogate_snapshot,
    )
    if offspring_gate(surrogate_state) !== nothing && !parent_surrogate_enabled(options)
        for member in pop.members
            observe_surrogate_member!(surrogate_state, member, batched_dataset, options;
                trusted_scores=trusted_members !== nothing)
        end
    end

    for cycle_idx in 1:ncycles
        strictmap(options.plugins, plugin_states) do plugin, pstate
            return on_cycle_start!(pstate, plugin, cycle_idx, ncycles, options)
        end
        pop, tmp_num_evals = reg_evol_cycle(
            batched_dataset,
            pop,
            curmaxsize,
            options,
            trace;
            plugin_states,
            best_seen=best_examples_seen,
            eval_context,
            surrogate_state=surrogate_state,
            selection_context,
            rng,
        )
        num_evals += tmp_num_evals
        update_hall_of_fame!(best_examples_seen, pop.members, batched_dataset, options)
        strictmap(options.plugins, plugin_states) do plugin, pstate
            return on_cycle_end!(
                pstate, plugin, pop, batched_dataset, best_examples_seen, options
            )
        end
    end

    num_evals += surrogate_extra_evals(offspring_gate(surrogate_state))
    if return_surrogate_state
        state = selection_context !== nothing && selection_context.parent_surrogate !== nothing ?
            SurrogateDispatchState(surrogate_state, selection_context.parent_surrogate) : surrogate_state
        return (pop, best_examples_seen, num_evals, state)
    end
    return (pop, best_examples_seen, num_evals)
end

"""Simplify a member while keeping its full-data score tied to its actual tree.

The batched path retains its existing final full-data replay. Unbatched members
already carry full-data truth, so only a changed expression needs evaluation.
Algebraic rewrites can change floating-point predictions; keep the raw member
when the true candidate cost worsens or becomes nonfinite.
"""
function _simplify_population_member!(dataset, member, options, curmaxsize)
    original = member.tree
    simplified = try
        simplify_child_tree(original, options)
    catch err
        err isa InterruptException && rethrow()
        # Custom expressions may not expose the node interface.
        return 0.0
    end
    (simplified === original || isequal(simplified, original)) && return 0.0
    if use_batching(options, dataset)
        member.tree = simplified
        return 0.0
    end
    check_constraints(simplified, dataset, options, curmaxsize) || return 0.0
    num_evals = 0.0
    # Custom objectives may be mutable. Do not treat an earlier raw score as
    # a reusable label when comparing their newly simplified expression.
    if options.loss_function !== nothing || options.loss_function_expression !== nothing ||
        !(options.elementwise_loss isa SupervisedLoss)
        member.cost, member.loss = eval_cost(dataset, member, options)
        num_evals += 1.0
    end
    cost, loss = eval_cost(dataset, simplified, options)
    num_evals += 1.0
    if isfinite(cost) && isfinite(loss) && (isnan(member.cost) || cost <= member.cost)
        member.tree = simplified
        member.cost, member.loss = cost, loss
    end
    return num_evals
end

function optimize_and_simplify_population(
    dataset::D,
    pop::P,
    options::AbstractOptions,
    curmaxsize::Int,
    trace::MaybeTrace;
    rng::AbstractRNG=default_rng(),
)::Tuple{P,Float64} where {T,L,D<:Dataset{T,L},P<:Population{T,L}}
    array_num_evals = zeros(Float64, pop.n)
    do_optimization = rand(rng, pop.n) .< options.optimizer_probability
    # Note: we have to turn off this threading loop due to Enzyme, since we need
    # to manually allocate a new task with a larger stack for Enzyme.
    should_thread = !(options.deterministic) && !(isa(options.autodiff_backend, AutoEnzyme))

    batched_dataset = _iteration_dataset(dataset, options, rng)

    # The serial path uses the population RNG. Threaded fitting needs private
    # streams so optimizer restarts neither race on that RNG nor depend on
    # the scheduler's task-local random state.
    optimization_rngs = should_thread && options.should_optimize_constants ?
        [Xoshiro(rand(rng, UInt64)) for _ in 1:pop.n] : nothing

    @threads_if should_thread for j in 1:(pop.n)
        if options.should_simplify
            array_num_evals[j] += _simplify_population_member!(
                dataset, pop.members[j], options, curmaxsize
            )
        end
        if options.should_optimize_constants && do_optimization[j]
            # TODO: Might want to do full batch optimization here?
            pop.members[j], optimization_evals = optimize_constants(
                batched_dataset, pop.members[j], options;
                rng=optimization_rngs === nothing ? rng : optimization_rngs[j],
            )
            array_num_evals[j] += optimization_evals
        end
    end
    num_evals = sum(array_num_evals)
    pop, tmp_num_evals = finalize_costs(dataset, pop, options)
    num_evals += tmp_num_evals

    # Now, we create new references for every member.
    for j in 1:(pop.n)
        old_ref = pop.members[j].ref
        new_ref = generate_reference()
        pop.members[j].parent = old_ref
        pop.members[j].ref = new_ref

        trace_optimization!(
            trace, pop.members[j], old_ref, new_ref, do_optimization[j], options
        )
    end
    return (pop, num_evals)
end

end
