module ParentSelectionModule
using ..CoreModule.OptionsStructModule: feature_scope_valid

using Random: AbstractRNG, default_rng, rand
using Statistics: median!
using DispatchDoctor: @unstable
using LossFunctions: SupervisedLoss

using ..CoreModule:
    AbstractOptions, Dataset, DATA_TYPE, LOSS_TYPE, get_full_dataset,
    dataset_fraction, is_weighted, _tournament_log_penalty, use_batching, get_batch_size
using ..LossFunctionsModule: eval_case_losses
using ..PopMemberModule: AbstractPopMember
using ..ParentSurrogateModule: ParentSurrogateState, create_parent_surrogate_state,
    parent_surrogate_enabled, parent_surrogate_supported, prepare_parent_surrogate!,
    parent_values!, verify_parent!, parent_surrogate_evals
using ..SurrogateModule: _option

"""System defaults for epsilon-lexicase thresholding."""
const DEFAULT_EPSILON = nothing
const DEFAULT_EPSILON_MODE = :mad

"""Transient cache for one s_r_cycle, bound to its dataset and options.

Input data and options are read-only during that cycle. Member identity and
expression content hashes guard cached losses, including in-place tree edits.
The context is not stored in search checkpoints or shared between workers.
"""
mutable struct ParentSelectionContext{D,R,O}
    dataset::D
    rng::R
    options::O
    case_losses::IdDict{Any,Any}
    signatures::IdDict{Any,UInt}
    epsilon_cache::Dict{Int,Float64}
    population_signature::Vector{Tuple{UInt,UInt}}
    case_indices::Vector{Int}
    log_weights::Union{Nothing,Vector{Float64}}
    order_scratch::Vector{Float64}
    candidates::Vector{Int}
    values::Vector{Float64}
    fallback_reason::Union{Nothing,Symbol}
    last_fallback_reason::Union{Nothing,Symbol}
    num_evals::Float64
    cache_hits::Int
    cache_misses::Int
    parent_surrogate::Union{Nothing,ParentSurrogateState}
end

function _parent_selection_diagnostic(options; case_count, full_case_count, weighted)
    requested = options.parent_selection
    reason = if requested !== :epsilon_lexicase
        :not_requested
    elseif !isnothing(options.loss_function)
        :custom_aggregate_loss
    elseif !isnothing(options.loss_function_expression)
        :custom_expression_loss
    elseif !(options.elementwise_loss isa SupervisedLoss)
        :custom_elementwise_loss
    else
        :supported
    end
    effective = reason === :supported ? :epsilon_lexicase : :tournament
    diagnostic = (; requested, effective, reason, case_count, full_case_count,
        subset=case_count < full_case_count, epsilon_mode=options.epsilon_mode, weighted)
    parent_surrogate_enabled(options) || return diagnostic
    return merge(diagnostic, (;
        surrogate_parent_enabled=true,
        surrogate_stages=_option(options, :surrogate_stages, (:offspring,)),
        surrogate_parent_mode=_option(options, :surrogate_parent_mode, :current_surrogate),
        surrogate_parent_supported=parent_surrogate_supported(options),
        surrogate_parent_fallback_reason=parent_surrogate_supported(options) ? nothing : :unsupported_objective))
end

"""Report configured selection policy, including the batch used by a search iteration.

This is a configuration diagnostic, not a count of draws or runtime fallbacks.
"""
function parent_selection_diagnostic(options::AbstractOptions, dataset::Dataset)
    full = get_full_dataset(dataset)
    case_count = dataset !== full ? dataset.n :
        use_batching(options, dataset) ? get_batch_size(options, dataset.n) : dataset.n
    return _parent_selection_diagnostic(options; case_count,
        full_case_count=full.n, weighted=is_weighted(dataset))
end

# Python uses BasicDataset; this overload avoids allocating a duplicate X/y.
function parent_selection_diagnostic(options::AbstractOptions, nrows::Integer; weighted=false)
    nrows > 0 || throw(ArgumentError("nrows must be positive"))
    batching = options.batching === true || (options.batching === :auto && nrows > 1000)
    case_count = batching ? get_batch_size(options, nrows) : nrows
    return _parent_selection_diagnostic(options; case_count, full_case_count=nrows, weighted)
end

function make_parent_selection_context(
    dataset::Dataset, options::AbstractOptions; rng::AbstractRNG=default_rng(),
    trusted_members=nothing,
)
    diagnostic = parent_selection_diagnostic(options, dataset)
    fallback = diagnostic.effective === :tournament ? diagnostic.reason : nothing
    cases = is_weighted(dataset) ? findall(>(0), dataset.weights) : collect(1:dataset.n)
    # Equal positive weights use the same uniform shuffle as unweighted data.
    log_weights = if is_weighted(dataset) && !isempty(cases) &&
        !all(i -> dataset.weights[i] == dataset.weights[first(cases)], cases)
        [w > 0 ? log(Float64(w)) : -Inf for w in dataset.weights]
    else
        nothing
    end
    return ParentSelectionContext(dataset, rng, options, IdDict{Any,Any}(),
        IdDict{Any,UInt}(), Dict{Int,Float64}(), Tuple{UInt,UInt}[], cases,
        log_weights, Float64[], Int[], Float64[], fallback, fallback, 0.0, 0, 0,
        create_parent_surrogate_state(dataset, options; trusted_members))
end

function prepare_parent_selection!(context::ParentSelectionContext, members, options)
    context.options === options || throw(ArgumentError("parent cache cannot be reused with different options"))
    live = IdDict(member => nothing for member in members)
    for member in collect(keys(context.case_losses))
        haskey(live, member) && continue
        delete!(context.case_losses, member)
        delete!(context.signatures, member)
    end
    if options.epsilon_mode === :mad_population
        signature = [(objectid(member), hash(member.tree)) for member in members]
        if signature != context.population_signature
            empty!(context.epsilon_cache)
            context.population_signature = signature
        end
    end
    context.last_fallback_reason = context.fallback_reason
    prepare_parent_surrogate!(context.parent_surrogate, members)
    return nothing
end

function _case_losses!(context::ParentSelectionContext, member, options::AbstractOptions)
    feature_scope_valid(member.tree, options) || return nothing
    signature = hash(member.tree)
    if haskey(context.case_losses, member) && context.signatures[member] == signature
        context.cache_hits += 1
        return context.case_losses[member]
    end
    losses = eval_case_losses(member.tree, context.dataset, options; weighted=false)
    if losses !== nothing
        context.num_evals += dataset_fraction(context.dataset)
        context.cache_misses += 1
    end
    context.case_losses[member] = losses
    context.signatures[member] = signature
    return losses
end

function _selection_log_penalty(member, options::AbstractOptions, plugin_states::Tuple)
    length(options.plugins) == length(plugin_states) || throw(DimensionMismatch("plugin states"))
    penalty = 0.0
    for (plugin, state) in zip(options.plugins, plugin_states)
        penalty += _tournament_log_penalty(state, plugin, member, options)
    end
    # Conflicting zero/infinite custom multipliers are treated as worst rank.
    return isnan(penalty) ? Inf : penalty
end

"""Ascending signed-log key: nonnegative costs use c*m, negative costs c/m.

Increasing a penalty cannot improve a candidate, and equal penalties preserve
raw-cost ordering, including negative likelihoods. Zero stays zero. No exp is
formed, so even extreme finite penalties retain their mathematical ranking.
"""
function _penalized_cost_key(cost::Real, penalty::Real)
    c, p = Float64(cost), Float64(penalty)
    isfinite(c) && !isnan(p) || return (2, Inf)
    c == 0 && return (0, 0.0)
    c > 0 && return p == -Inf ? (0, 0.0) : (1, log(c) + p)
    return p == Inf ? (0, 0.0) : (-1, p - log(-c))
end

function _penalty_tie_break(indices, members, options, states, rng)
    length(indices) == 1 && return first(indices)
    penalties = [_selection_log_penalty(members[i], options, states) for i in indices]
    minimum_penalty = minimum(penalties)
    if !isfinite(minimum_penalty)
        return rand(rng, [i for (i, p) in zip(indices, penalties) if p == minimum_penalty])
    end
    all(==(minimum_penalty), penalties) && return rand(rng, indices)
    weights = exp.(minimum_penalty .- penalties)
    target = rand(rng) * sum(weights)
    accumulated = 0.0
    for (i, weight) in zip(indices, weights)
        accumulated += weight
        target < accumulated && return i
    end
    return indices[findlast(>(0), weights)]
end

@inline function _mad(values::AbstractVector{T}) where {T<:Real}
    finite_values = Float64[value for value in values if isfinite(value)]
    isempty(finite_values) && return Inf
    center = median!(finite_values)
    for i in eachindex(finite_values)
        finite_values[i] = abs(finite_values[i] - center)
    end
    return max(0.0, median!(finite_values))
end

function _epsilon_value(values::AbstractVector, best::Real;
    epsilon::Union{Nothing,Real}=DEFAULT_EPSILON,
    epsilon_mode::Symbol=DEFAULT_EPSILON_MODE,
)
    epsilon_mode in (:mad, :mad_population, :absolute, :relative) ||
        throw(ArgumentError("epsilon_mode must be :mad, :mad_population, :absolute, or :relative"))
    if epsilon !== nothing
        isfinite(epsilon) && epsilon >= 0 || throw(ArgumentError("epsilon must be finite and non-negative"))
    end
    if epsilon_mode in (:mad, :mad_population)
        adaptive = _mad(values)
        return epsilon === nothing ? adaptive : max(adaptive, Float64(epsilon))
    end
    epsilon === nothing && throw(ArgumentError("epsilon is required for epsilon_mode=$(epsilon_mode)"))
    epsilon == 0 && return 0.0
    return epsilon_mode === :absolute ? Float64(epsilon) :
        Float64(epsilon) * max(abs(Float64(best)), _mad(values))
end

function _epsilon_lexicase_index(
    candidate_indices::Vector{Int}, case_indices::Vector{Int}, value_at::F,
    rng::AbstractRNG;
    epsilon::Union{Nothing,Real}=DEFAULT_EPSILON,
    epsilon_mode::Symbol=DEFAULT_EPSILON_MODE,
    log_weights=nothing, order_scratch=Float64[], candidate_scratch=Int[],
    value_scratch=Float64[], population_epsilon_at=nothing,
    tie_break=indices -> rand(rng, indices),
) where {F}
    epsilon_mode in (:mad, :mad_population, :absolute, :relative) ||
        throw(ArgumentError("unknown epsilon_mode: $epsilon_mode"))
    if epsilon === nothing
        epsilon_mode in (:mad, :mad_population) || throw(ArgumentError("epsilon is required"))
    else
        isfinite(epsilon) && epsilon >= 0 || throw(ArgumentError("epsilon must be finite and non-negative"))
    end
    isempty(candidate_indices) && throw(ArgumentError("epsilon-lexicase needs at least one candidate"))
    isempty(case_indices) && return nothing
    candidates = candidate_scratch
    empty!(candidates)
    append!(candidates, candidate_indices)
    # Weighted exponential races give a size-biased permutation. Log keys
    # retain relative importance even for weights close to floating limits.
    if log_weights !== nothing
        resize!(order_scratch, length(case_indices))
        for (j, i) in enumerate(case_indices)
            order_scratch[j] = log(randexp_compatible(rng)) - log_weights[i]
        end
        permutation = sortperm(order_scratch)
        case_indices[:] = case_indices[permutation]
    end
    had_finite_case = false
    for position in eachindex(case_indices)
        if log_weights === nothing
            # Partial Fisher-Yates on a reusable permutation: no allocation
            # proportional to unseen cases, and early exit remains exact.
            other = rand(rng, position:length(case_indices))
            case_indices[position], case_indices[other] = case_indices[other], case_indices[position]
        end
        case_index = case_indices[position]
        resize!(value_scratch, length(candidates))
        for (j, candidate) in enumerate(candidates)
            value_scratch[j] = Float64(value_at(candidate, case_index))
        end
        best = Inf
        for value in value_scratch
            isfinite(value) && (best = min(best, value))
        end
        isfinite(best) || continue
        had_finite_case = true
        tolerance = if epsilon_mode === :mad_population
            if population_epsilon_at === nothing
                _epsilon_value([value_at(i, case_index) for i in candidate_indices], best; epsilon, epsilon_mode)
            else
                population_epsilon_at(case_index)
            end
        else
            _epsilon_value(value_scratch, best; epsilon, epsilon_mode)
        end
        threshold = best + tolerance
        kept = 0
        for j in eachindex(value_scratch)
            value = value_scratch[j]
            if isfinite(value) && value <= threshold
                kept += 1
                candidates[kept] = candidates[j]
            end
        end
        resize!(candidates, kept)
        length(candidates) == 1 && break
    end
    return had_finite_case ? tie_break(candidates) : nothing
end

# Uniform U in (0,1], so the exponential race has neither an infinite key nor
# a log(0) caused by rand() returning zero. A zero exponential is harmless.
randexp_compatible(rng) = -log1p(-rand(rng))

"""Pure selector. Returns nothing when no case has any finite candidate loss."""
function epsilon_lexicase_index(errors::AbstractMatrix{T};
    rng::AbstractRNG=default_rng(), epsilon::Union{Nothing,Real}=DEFAULT_EPSILON,
    epsilon_mode::Symbol=DEFAULT_EPSILON_MODE, weights=nothing,
) where {T<:Real}
    n_candidates, n_cases = size(errors)
    n_candidates > 0 || throw(ArgumentError("errors must contain at least one candidate"))
    if weights !== nothing
        length(weights) == n_cases || throw(DimensionMismatch("case weights"))
        all(w -> isfinite(w) && w >= 0, weights) || throw(ArgumentError("invalid case weights"))
    end
    cases = weights === nothing ? collect(1:n_cases) : findall(>(0), weights)
    log_weights = weights === nothing || isempty(cases) || all(i -> weights[i] == weights[first(cases)], cases) ?
        nothing : [w > 0 ? log(Float64(w)) : -Inf for w in weights]
    return _epsilon_lexicase_index(collect(1:n_candidates), cases,
        (candidate, case_index) -> errors[candidate, case_index], rng;
        epsilon, epsilon_mode, log_weights)
end

"""Select from current population using the context's actual data subset."""
function epsilon_lexicase_parent(
    members::AbstractVector{P}, dataset::Dataset{T,L}, options::AbstractOptions;
    plugin_states::Tuple, context::ParentSelectionContext,
) where {T,L,N,P<:AbstractPopMember{T,L,N}}
    context.fallback_reason === nothing || return nothing
    dataset === context.dataset || throw(ArgumentError("parent cache dataset mismatch"))
    isempty(members) && throw(ArgumentError("cannot select a parent from an empty population"))
    prepare_parent_selection!(context, members, options)
    if isempty(context.case_indices)
        context.last_fallback_reason = :no_positive_weight_cases
        return nothing
    end
    cached_losses = if context.parent_surrogate === nothing
        [_case_losses!(context, member, options) for member in members]
    else
        before = parent_surrogate_evals(context.parent_surrogate)
        values = [parent_values!(context.parent_surrogate, member, dataset, options, context.rng) for member in members]
        context.num_evals += parent_surrogate_evals(context.parent_surrogate) - before
        values
    end
    value_at = function (candidate, case_index)
        losses = cached_losses[candidate]
        return losses === nothing ? Inf : losses[case_index]
    end
    population_epsilon_at = function (case_index)
        get!(context.epsilon_cache, case_index) do
            _epsilon_value([value_at(i, case_index) for i in eachindex(members)], 0.0;
                epsilon=options.epsilon, epsilon_mode=:mad_population)
        end
    end
    remaining = collect(eachindex(members))
    while !isempty(remaining)
        # Each retry removes a verified invalid winner. It cannot loop forever.
        context.parent_surrogate === nothing || empty!(context.epsilon_cache)
        selected_index = _epsilon_lexicase_index(remaining,
            context.case_indices, value_at, context.rng;
            epsilon=options.epsilon, epsilon_mode=options.epsilon_mode,
            log_weights=context.log_weights, order_scratch=context.order_scratch,
            candidate_scratch=context.candidates, value_scratch=context.values,
            population_epsilon_at,
            tie_break=indices -> _penalty_tie_break(indices, members, options, plugin_states, context.rng))
        if selected_index === nothing
            context.last_fallback_reason = :no_finite_case_losses
            return nothing
        end
        if context.parent_surrogate === nothing
            return members[selected_index]
        end
        before = parent_surrogate_evals(context.parent_surrogate)
        selected = verify_parent!(context.parent_surrogate, members[selected_index], dataset,
            options, context.rng, context.case_indices)
        context.num_evals += parent_surrogate_evals(context.parent_surrogate) - before
        selected === nothing || return selected
        cached_losses[selected_index] = nothing
        deleteat!(remaining, findfirst(==(selected_index), remaining))
    end
    context.last_fallback_reason = :no_valid_surrogate_parent
    return nothing
end

@inline function _afp_cost(member)
    value = member.cost
    return isfinite(value) ? value : oftype(value, Inf)
end

@inline function _dominates(a, b)
    cost_a, cost_b = _afp_cost(a), _afp_cost(b)
    age_a, age_b = a.birth, b.birth
    return (cost_a <= cost_b && age_a >= age_b) &&
           (cost_a < cost_b || age_a > age_b)
end

function _afp_worse_index(
    members,
    active::Vector{Int};
    dominance_counts=nothing,
)
    worst = first(active)
    worst_dominance = -1
    for candidate in active
        dominance_count = if dominance_counts === nothing
            count(
                other -> other != candidate &&
                    _dominates(members[other], members[candidate]),
                active,
            )
        else
            dominance_counts[candidate]
        end
        candidate_cost = _afp_cost(members[candidate])
        worst_cost = _afp_cost(members[worst])
        same_rank = dominance_count == worst_dominance
        same_cost = candidate_cost == worst_cost
        same_age = members[candidate].birth == members[worst].birth
        should_replace = dominance_count > worst_dominance ||
            (same_rank && candidate_cost > worst_cost) ||
            (same_rank && same_cost && members[candidate].birth < members[worst].birth) ||
            (same_rank && same_cost && same_age && candidate > worst)
        if should_replace
            worst = candidate
            worst_dominance = dominance_count
        end
    end
    return worst
end

"""Compute AFP dominance counts once for the current active pool."""
function _afp_dominance_counts(members, active::Vector{Int})
    counts = zeros(Int, length(members))
    for candidate in active
        for other in active
            other == candidate && continue
            _dominates(members[other], members[candidate]) && (counts[candidate] += 1)
        end
    end
    return counts
end

"""Return survivors from a parent-plus-offspring pool using AFP pressure.

`birth` is MySRCore's monotonic creation order.  Larger values are younger,
so the two Pareto objectives are lower scalar cost and greater recency.
"""
function age_fitness_pareto_survivor_indices(
    members::AbstractVector,
    capacity::Int,
)
    0 <= capacity <= length(members) ||
        throw(ArgumentError("AFP capacity must be between zero and pool size"))
    active = collect(eachindex(members))
    length(active) == capacity && return active
    dominance_counts = _afp_dominance_counts(members, active)
    while length(active) > capacity
        worst = _afp_worse_index(members, active; dominance_counts)
        deleteat!(active, findfirst(==(worst), active))
        length(active) == capacity && break
        # Removing one member changes only its own contribution to the
        # remaining dominance counts. Preserve the exact deletion/tie order.
        for other in active
            _dominates(members[worst], members[other]) &&
                (dominance_counts[other] -= 1)
        end
    end
    return active
end

end
