module SurrogateModule

using Random: AbstractRNG, default_rng, rand
using Statistics: mean
using Serialization: serialize
using SHA: sha256
using Optim: Optim
using LineSearches: LineSearches
import LossFunctions
using ..CoreModule: OperatorsModule
using DynamicExpressions: AbstractExpression, AbstractExpressionNode
using ..CoreModule: AbstractOptions, Dataset, batch, get_full_dataset, get_indices, dataset_fraction
using ..LossFunctionsModule: eval_cost, loss_to_cost, eval_tree_dispatch, SupervisedLoss

const ContextKey = NTuple{32,UInt8}

"""Bounded true observations, tagged with their data/objective context."""
struct SurrogateSnapshot
    probe_indices::Vector{Int}
    features::Vector{Vector{Float64}}
    costs::Vector{Float64}
    losses::Vector{Float64}
    max_samples::Int
    generation::Int
    contexts::Vector{ContextKey}
end

"""One dispatch's bounded new observations and local diagnostic counters."""
struct SurrogateReport
    output::Int
    population::Int
    iteration::Int
    base_generation::Int
    probe_indices::Vector{Int}
    max_samples::Int
    features::Vector{Vector{Float64}}
    costs::Vector{Float64}
    losses::Vector{Float64}
    proposals::Int
    true_evaluations::Int
    predictions::Int
    rejected::Int
    model_failures::Int
    context::ContextKey
    diagnostics::NamedTuple
end

struct RefinedChild{N,L}
    input::N
    tree::N
    cost::L
    loss::L
    complexity::Int
    created_second::Bool
    selected_second::Bool
    birth_offset::Int
    clock_steps::Int
    work::Float64
end

const ChildRefinementCache = Dict{Tuple{UInt,Float64,Float64,Int,Int},RefinedChild}
Base.@kwdef mutable struct RefinementOnlyState
    max_samples::Int
    refined_children::ChildRefinementCache = ChildRefinementCache()
    refinement_cache_hits::Int = 0
    saved_evals::Float64 = 0.0
end

const DEFAULT_BFGS = Optim.BFGS(; linesearch=LineSearches.BackTracking())

function _can_reuse_refinement(options)
    options.child_refinement === :safe &&
        options.optimizer_algorithm === DEFAULT_BFGS && options.autodiff_backend === nothing &&
        options.optimizer_options.callback === nothing && !isfinite(options.optimizer_options.time_limit) &&
        !options.optimizer_options.show_trace && !(options.complexity_mapping isa Function) &&
        parentmodule(typeof(options.elementwise_loss)) === LossFunctions &&
        all(ops -> all(op -> parentmodule(typeof(op)) in (Base, Base.Math, OperatorsModule), ops),
            options.operators.ops)
end

Base.@kwdef mutable struct SurrogateState
    probe_indices::Vector{Int}
    probe_weights::Vector{Float64}
    context::ContextKey
    shareable::Bool
    center::ComplexF64
    scale::Float64
    complex_features::Bool
    bypass::Bool
    max_samples::Int
    base_generation::Int = 0
    features::Vector{Vector{Float64}} = Vector{Float64}[]
    costs::Vector{Float64} = Float64[]
    losses::Vector{Float64} = Float64[]
    fresh::BitVector = BitVector()
    next_slot::Int = 1
    proposals::Int = 0
    true_evaluations::Int = 0
    candidate_evaluations::Int = 0
    candidate_cache_hits::Int = 0
    predictions::Int = 0
    rejected::Int = 0
    skipped::Int = 0
    model_failures::Int = 0
    quota_admissions::Int = 0
    exploration_admissions::Int = 0
    distant_admissions::Int = 0
    bypass_admissions::Int = 0
    pair_overrides::Int = 0
    audited_rejections::Int = 0
    false_rejections::Int = 0
    probe_evaluations::Int = 0
    reference_evaluations::Int = 0
    extra_evals::Float64 = 0.0
    residuals::Vector{Float64} = Float64[]
    refined_children::Union{Nothing,ChildRefinementCache} = nothing
    refinement_cache_hits::Int = 0
    residual_scratch::Vector{Float64} = Float64[]
    residual_slot::Int = 1
    error_bound::Float64 = Inf
    distances::Vector{Float64} = Float64[]
    neighbor_indices::Vector{Int} = Int[]
    neighbor_weights::Vector{Float64} = Float64[]
    known_costs::Dict{UInt,Tuple{Any,Float64,Float64}} = Dict{UInt,Tuple{Any,Float64,Float64}}()
    parents::IdDict{Any,Tuple{UInt,Float64,Float64}} = IdDict{Any,Tuple{UInt,Float64,Float64}}()
end

"""Pre-evaluation prediction, also retained for independent true-label auditing."""
struct SurrogateDecision
    evaluate::Bool
    features::Union{Nothing,Vector{Float64}}
    predicted_cost::Union{Nothing,Float64}
    uncertainty::Union{Nothing,Float64}
    would_reject::Bool
    threshold::Float64
    tree_signature::UInt
end
SurrogateDecision(e, f, p, u) = SurrogateDecision(e, f, p, u, false, NaN, zero(UInt))
SurrogateDecision(e, f, p, u, w, t) = SurrogateDecision(e, f, p, u, w, t, zero(UInt))

@inline function _option(options, name::Symbol, default)
    return hasproperty(options, name) ? getproperty(options, name) : default
end
@inline surrogate_enabled(options::AbstractOptions) =
    (_option(options, :surrogate_enabled, false)::Bool) &&
    :offspring in _option(options, :surrogate_stages, (:offspring,))

@inline refinement_only(options) =
    options.surrogate_enabled && _option(options, :surrogate_stages, (:offspring,)) === (:refinement,)
@inline approximate_search_enabled(options) = options.surrogate_enabled && !refinement_only(options)
@inline offspring_gate(state) = state
@inline offspring_gate(::RefinementOnlyState) = nothing

# Full content, including SubDataset indices and uncertainty metadata. Serialization
# is only an in-search fingerprint, never a persistent/cross-version cache format.
function _context(dataset, options)
    io = IOBuffer()
    serialize(io, (dataset, options))
    return Tuple(sha256(take!(io)))::ContextKey
end

function _probes(dataset, requested)
    n = dataset.n
    if dataset.weights === nothing
        indices = unique(round.(Int, range(1, n; length=min(requested, n))))
        return indices, fill(inv(sqrt(length(indices))), length(indices))
    end
    positive = findall(>(0), dataset.weights)
    isempty(positive) && return Int[], Float64[]
    # Stratify in cumulative objective weight; a heavy observation cannot be
    # missed merely because its row lies between two evenly spaced probes.
    cumulative = cumsum(Float64.(dataset.weights[positive]))
    probe_count = min(requested, length(positive))
    positions = [(i - 0.5) * last(cumulative) / probe_count for i in 1:probe_count]
    chosen = [positive[searchsortedfirst(cumulative, value)] for value in positions]
    indices = unique(chosen)
    weights = [sqrt(count(==(i), chosen) / length(chosen)) for i in indices]
    return indices, weights
end

function create_surrogate_state(dataset::Dataset, options::AbstractOptions;
    snapshot::Union{Nothing,SurrogateSnapshot}=nothing)
    if refinement_only(options)
        eligible = isnothing(options.loss_function) && isnothing(options.loss_function_expression) &&
            options.elementwise_loss isa SupervisedLoss && _can_reuse_refinement(options)
        return eligible ? RefinementOnlyState(; max_samples=options.surrogate_max_samples) : nothing
    end
    surrogate_enabled(options) || return nothing
    dataset.n > 0 || return nothing
    requested = Int(_option(options, :surrogate_probe_size, 64))
    max_samples = Int(_option(options, :surrogate_max_samples, 2048))
    requested > 0 && max_samples > 0 || throw(ArgumentError("surrogate sizes must be positive"))
    indices, weights = _probes(dataset, requested)
    y = dataset.y
    center = y === nothing ? 0.0 : mean(y)
    scale = y === nothing ? 1.0 : sqrt(sum(abs2(v - center) for v in y) / length(y))
    if !isfinite(scale) || scale <= eps(Float64) * abs(center)
        scale = isfinite(abs(center)) && abs(center) > 0 ? Float64(abs(center)) : 1.0
    end
    # A custom loss may depend on hidden mutable state. It can still learn in a
    # dispatch, but cannot safely share labels with other processes/dispatches.
    shareable = isnothing(options.loss_function) && isnothing(options.loss_function_expression) &&
        options.elementwise_loss isa SupervisedLoss
    context = try
        _context(dataset, options)
    catch
        shareable = false
        ntuple(_ -> UInt8(0), 32)
    end
    bypass = isempty(indices) || length(indices) >= dataset.n ||
        _option(options, :surrogate_true_eval_fraction, 0.25) == 1.0
    state = SurrogateState(; probe_indices=indices, probe_weights=weights, context,
        shareable, center=ComplexF64(center), scale=Float64(scale),
        complex_features=!(eltype(dataset.X) <: Real), bypass, max_samples,
        base_generation=snapshot === nothing ? 0 : snapshot.generation)
    if shareable && !bypass && _can_reuse_refinement(options)
        state.refined_children = ChildRefinementCache()
    end
    if snapshot !== nothing && shareable && !bypass
        matching = findall(==(context), snapshot.contexts)
        for i in Iterators.drop(matching, max(0, length(matching) - max_samples))
            _store!(state, copy(snapshot.features[i]), snapshot.costs[i], snapshot.losses[i], false)
        end
    end
    return state
end

# This method makes the default-off hot path a no-op, rather than a caught
# MethodError for every ordinary mutation and both crossover children.
@inline surrogate_features(tree, dataset, options, ::Nothing, complexity) = nothing
function surrogate_features(tree::Union{AbstractExpression,AbstractExpressionNode},
    dataset::Dataset, options::AbstractOptions, state::SurrogateState, complexity::Integer)
    state.bypass && return nothing
    full = get_full_dataset(dataset)
    local_indices = get_indices(dataset)
    indices = local_indices === nothing ? state.probe_indices : local_indices[state.probe_indices]
    probe = batch(full, indices)
    state.probe_evaluations += 1
    state.extra_evals += dataset_fraction(probe)
    prediction, complete = eval_tree_dispatch(tree, probe, options, nothing)
    (!complete || prediction === nothing || !all(isfinite, prediction)) && return nothing
    features = Float64[]
    sizehint!(features, (state.complex_features ? 2 : 1) * length(prediction) + 1)
    for (v, weight) in zip(prediction, state.probe_weights)
        z = (v - state.center) / state.scale * weight
        push!(features, real(z))
        state.complex_features && push!(features, imag(z))
    end
    push!(features, Float64(complexity) / options.maxsize)
    return all(isfinite, features) ? features : nothing
end

function _distance2(a, b)
    length(a) == length(b) || return Inf
    total = 0.0
    @inbounds @simd for i in eachindex(a, b)
        total += abs2(a[i] - b[i])
    end
    return total
end

"""Normalized, distance-weighted top-k prediction and conservative disagreement.

The radius guard and empirical error band are heuristics, not confidence bounds.
"""
function surrogate_predict(state::SurrogateState, features::Vector{Float64}, options::AbstractOptions)
    n = length(state.costs)
    n >= _option(options, :surrogate_warmup_evals, 32) || return nothing
    n > 0 || return nothing
    resize!(state.distances, n)
    @inbounds for i in 1:n
        state.distances[i] = _distance2(features, state.features[i])
    end
    all(isfinite, state.distances) || return nothing
    exact_count = 0
    exact_mean = 0.0
    low, high = Inf, -Inf
    @inbounds for i in 1:n
        state.distances[i] == 0.0 || continue
        exact_count += 1
        c = state.costs[i]
        exact_mean += (c - exact_mean) / exact_count
        low, high = min(low, c), max(high, c)
    end
    if exact_count > 0
        return exact_mean, max(exact_mean - low, high - exact_mean)
    end
    k = min(Int(_option(options, :surrogate_neighbors, 8)), n)
    selected = partialsortperm!(resize!(state.neighbor_indices, n), state.distances, 1:k)
    nearest = state.distances[first(selected)]
    # Relative weights avoid overflow near a training observation.
    weights = resize!(state.neighbor_weights, k)
    @inbounds for j in eachindex(selected)
        weights[j] = sqrt(nearest / state.distances[selected[j]])
    end
    weight_sum = sum(weights)
    prediction = sum(weights[j] * state.costs[selected[j]] for j in eachindex(selected)) / weight_sum
    disagreement = sum(weights[j] * abs(state.costs[selected[j]] - prediction)
        for j in eachindex(selected)) / weight_sum
    return prediction, nearest > 1.0 ? Inf : disagreement
end

function _store!(state, features, cost, loss, fresh)
    if length(state.features) < state.max_samples
        push!(state.features, features)
        push!(state.costs, cost)
        push!(state.losses, loss)
        push!(state.fresh, fresh)
    else
        i = state.next_slot
        state.features[i], state.costs[i], state.losses[i], state.fresh[i] = features, cost, loss, fresh
        state.next_slot = mod1(i + 1, state.max_samples)
    end
    return nothing
end

observe_surrogate!(::Nothing, features, cost, loss) = nothing
function observe_surrogate!(state::SurrogateState, features, cost::Real, loss::Real)
    state.true_evaluations += 1
    (features === nothing || !isfinite(cost) || !isfinite(loss)) && return nothing
    _store!(state, copy(features), Float64(cost), Float64(loss), true)
    return nothing
end

function _remember_cost!(state, tree, cost, loss)
    (state.bypass || !isfinite(cost) || !isfinite(loss)) && return nothing
    signature = hash(tree)
    cached = get(state.known_costs, signature, nothing)
    if cached === nothing || !isequal(cached[1], tree)
        length(state.known_costs) >= 2 * state.max_samples && empty!(state.known_costs)
        state.known_costs[signature] = (copy(tree), Float64(cost), Float64(loss))
    else
        state.known_costs[signature] = (cached[1], Float64(cost), Float64(loss))
    end
    return nothing
end

function score_surrogate_candidate!(state::Union{Nothing,SurrogateState}, dataset::Dataset{T,L},
    tree, options, complexity, eval_context) where {T,L}
    if state !== nothing && !state.bypass && state.shareable && L <: Union{Float16,Float32,Float64}
        known = get(state.known_costs, hash(tree), nothing)
        if known !== nothing && isequal(known[1], tree)
            loss = L(known[3])
            cost = loss_to_cost(loss, dataset.use_baseline, dataset.baseline_loss, tree, options, complexity)
            state.candidate_cache_hits += 1
            return cost, loss, 0.0
        end
    end
    cost, loss = eval_cost(dataset, tree, options; complexity, eval_context)
    return cost, loss, dataset_fraction(dataset)
end

@inline surrogate_parent_cost(::Nothing, member, dataset, options) = member.cost
function surrogate_parent_cost(state::SurrogateState, member, dataset, options)
    state.bypass && return member.cost
    signature = hash(member.tree)
    cached = get(state.parents, member, nothing)
    cached !== nothing && cached[1] == signature && return cached[2]
    known = get(state.known_costs, signature, nothing)
    cost, loss = if known !== nothing && isequal(known[1], member.tree)
        known[2], known[3]
    else
        state.reference_evaluations += 1
        state.extra_evals += dataset_fraction(dataset)
        values = eval_cost(dataset, member, options)
        _remember_cost!(state, member.tree, values...)
        values
    end
    # Bound retained dead members even if a custom population changes wholesale.
    length(state.parents) >= 2 * state.max_samples && empty!(state.parents)
    state.parents[member] = (signature, Float64(cost), Float64(loss))
    return cost
end

function observe_surrogate_member!(state::SurrogateState, member, dataset, options; trusted_scores=false)
    state.bypass && return nothing
    complexity = getfield(member, :complexity)
    complexity < 0 && return nothing
    if trusted_scores
        _remember_cost!(state, member.tree, member.cost, member.loss)
    end
    cost = surrogate_parent_cost(state, member, dataset, options)
    loss = state.parents[member][3]
    features = _safe_features(state, member.tree, dataset, options, complexity)
    observe_surrogate!(state, features, cost, loss)
    return nothing
end

function _safe_features(state, tree, dataset, options, complexity)
    try
        return surrogate_features(tree, dataset, options, state, complexity)
    catch
        state === nothing || (state.model_failures += 1)
        return nothing
    end
end

@inline record_surrogate_evaluation!(::Nothing, decision, cost, loss, tree=nothing) = nothing
function record_surrogate_evaluation!(state::SurrogateState, decision, cost, loss, tree=nothing)
    state.candidate_evaluations += 1
    tree === nothing || _remember_cost!(state, tree, cost, loss)
    observe_surrogate!(state, decision.features, cost, loss)
    return nothing
end

@inline finish_surrogate_evaluation!(::Nothing, decision, tree, dataset, options, complexity, cost, loss, raw_cost=nothing) = nothing
function finish_surrogate_evaluation!(state::SurrogateState, decision, tree, dataset, options, complexity, cost, loss, raw_cost=nothing)
    _remember_cost!(state, tree, cost, loss)
    # Never train a changed tree against the old phenotype. A failed feature
    # extraction discards this extra sample while preserving the raw observation.
    if !state.bypass && isfinite(cost) && isfinite(loss)
        features = decision.tree_signature != 0 && hash(tree) == decision.tree_signature ?
            decision.features : _safe_features(state, tree, dataset, options, complexity)
        if features !== nothing && (features != decision.features || raw_cost === nothing || cost != raw_cost)
            observe_surrogate!(state, features, cost, loss)
        end
    end
    if decision.predicted_cost !== nothing && isfinite(cost)
        residual = max(0.0, decision.predicted_cost - Float64(cost))
        if isfinite(residual)
            if length(state.residuals) < 128
                push!(state.residuals, residual)
            else
                state.residuals[state.residual_slot] = residual
                state.residual_slot = mod1(state.residual_slot + 1, 128)
            end
            n = length(state.residuals)
            scratch = copyto!(resize!(state.residual_scratch, n), state.residuals)
            state.error_bound = partialsort!(scratch, ceil(Int, 0.9 * n))
        end
    end
    if decision.would_reject
        state.audited_rejections += 1
        state.false_rejections += isfinite(cost) && cost <= decision.threshold
    end
    return nothing
end

@inline record_surrogate_skip!(::Nothing, n=1) = nothing
@inline record_surrogate_skip!(state::SurrogateState, n=1) = (state.skipped += n; nothing)
@inline record_surrogate_pair!(::Nothing, a, b) = nothing
@inline record_surrogate_pair!(state::SurrogateState, a, b) =
    (state.pair_overrides += a.evaluate != b.evaluate; nothing)
@inline surrogate_extra_evals(::Nothing) = 0.0
@inline surrogate_extra_evals(state::SurrogateState) = state.extra_evals

function surrogate_report(::Nothing; output::Int, population::Int, iteration::Int)
    return nothing
end
surrogate_stats(state::RefinementOnlyState) = merge(surrogate_stats(nothing),
    (; refinement_cache_hits=state.refinement_cache_hits, refinement_saved_evals=state.saved_evals))
function surrogate_report(state::RefinementOnlyState; output::Int, population::Int, iteration::Int)
    return SurrogateReport(output, population, iteration, 0, Int[], state.max_samples,
        Vector{Float64}[], Float64[], Float64[], 0, 0, 0, 0, 0, ntuple(_ -> UInt8(0), 32),
        surrogate_stats(state))
end
function surrogate_report(state::SurrogateState; output::Int, population::Int, iteration::Int)
    n = length(state.features)
    order = n < state.max_samples ? collect(1:n) :
        [mod1(state.next_slot + i, n) for i in 0:(n - 1)]
    selected = state.shareable ? filter(i -> state.fresh[i], order) : Int[]
    return SurrogateReport(output, population, iteration, state.base_generation,
        copy(state.probe_indices), state.max_samples, [copy(state.features[i]) for i in selected],
        state.costs[selected], state.losses[selected], state.proposals,
        state.true_evaluations, state.predictions, state.rejected, state.model_failures,
        state.context, surrogate_stats(state))
end

function merge_surrogate_reports(snapshot::Union{Nothing,SurrogateSnapshot},
    reports::AbstractVector{<:SurrogateReport}; generation::Int)
    isempty(reports) && return snapshot
    ordered = sort(reports; by=r -> (r.iteration, r.population))
    first_report = first(ordered)
    max_samples = first_report.max_samples
    features = snapshot === nothing ? Vector{Float64}[] : copy(snapshot.features)
    costs = snapshot === nothing ? Float64[] : copy(snapshot.costs)
    losses = snapshot === nothing ? Float64[] : copy(snapshot.losses)
    contexts = snapshot === nothing ? ContextKey[] : copy(snapshot.contexts)
    # Feature vectors are read-only for the lifetime of this merge-local set.
    seen = Set{Tuple{ContextKey,Vector{Float64},Float64,Float64}}()
    for i in eachindex(features)
        push!(seen, (contexts[i], features[i], costs[i], losses[i]))
    end
    for report in ordered
        length(report.features) == length(report.costs) == length(report.losses) ||
            throw(DimensionMismatch("surrogate report sample arrays have different lengths"))
        for i in eachindex(report.features)
            key = (report.context, report.features[i], report.costs[i], report.losses[i])
            old_size = length(seen)
            push!(seen, key)
            length(seen) == old_size && continue
            push!(features, copy(report.features[i]))
            push!(costs, report.costs[i])
            push!(losses, report.losses[i])
            push!(contexts, report.context)
        end
    end
    keep = max(1, length(features) - max_samples + 1):length(features)
    return SurrogateSnapshot(copy(first_report.probe_indices), features[keep], costs[keep],
        losses[keep], max_samples, generation, contexts[keep])
end

function consider_surrogate!(state::Union{Nothing,SurrogateState}, tree,
    dataset::Dataset, options::AbstractOptions, complexity::Integer, parent_cost::Real;
    rng::AbstractRNG=default_rng())
    state === nothing && return SurrogateDecision(true, nothing, nothing, nothing)
    decision(e, f, p, u, w=false, t=NaN) = SurrogateDecision(
        e, f, p, u, w, t, f === nothing ? zero(UInt) : hash(tree))
    state.proposals += 1
    if state.bypass
        state.bypass_admissions += 1
        return decision(true, nothing, nothing, nothing)
    end
    features = _safe_features(state, tree, dataset, options, complexity)
    features === nothing && return decision(true, nothing, nothing, nothing)
    prediction = try
        surrogate_predict(state, features, options)
    catch
        state.model_failures += 1
        nothing
    end
    prediction === nothing && return decision(true, features, nothing, nothing)
    state.predictions += 1
    predicted, local_error = prediction
    if !isfinite(predicted) || !isfinite(parent_cost)
        return decision(true, features, nothing, nothing)
    end
    min_calibration = clamp(Int(_option(options, :surrogate_warmup_evals, 32)), 8, 32)
    calibrated = length(state.residuals) >= min_calibration
    uncertainty = max(local_error, state.error_bound)
    scale = max(abs(predicted), abs(Float64(parent_cost)), eps(Float64))
    threshold = Float64(parent_cost) + _option(options, :surrogate_reject_margin, 0.05) * abs(Float64(parent_cost))
    would_reject = calibrated && isfinite(uncertainty) &&
        uncertainty <= _option(options, :surrogate_uncertainty_scale, 0.25) * scale &&
        predicted - uncertainty > threshold
    !isfinite(local_error) && (state.distant_admissions += 1)
    required = ceil(Int, _option(options, :surrogate_true_eval_fraction, 0.25) * state.proposals)
    quota = state.candidate_evaluations < required
    explore = !quota && would_reject && rand(rng) < _option(options, :surrogate_exploration_fraction, 0.15)
    quota && (state.quota_admissions += 1)
    explore && (state.exploration_admissions += 1)
    evaluate = !would_reject || quota || explore
    !evaluate && (state.rejected += 1)
    return decision(evaluate, features, predicted, uncertainty, would_reject, threshold)
end

function surrogate_stats(state::Union{Nothing,SurrogateState})
    value(name) = state === nothing ? 0 : getproperty(state, name)
    return (; proposals=value(:proposals), true_evaluations=value(:true_evaluations),
        candidate_evaluations=value(:candidate_evaluations), candidate_cache_hits=value(:candidate_cache_hits),
        refinement_cache_hits=value(:refinement_cache_hits),
        predictions=value(:predictions),
        rejected=value(:rejected), skipped=value(:skipped), model_failures=value(:model_failures),
        samples=state === nothing ? 0 : length(state.features),
        calibration_samples=state === nothing ? 0 : length(state.residuals),
        quota_admissions=value(:quota_admissions), exploration_admissions=value(:exploration_admissions),
        distant_admissions=value(:distant_admissions), bypass_admissions=value(:bypass_admissions),
        pair_overrides=value(:pair_overrides), audited_rejections=value(:audited_rejections),
        false_rejections=value(:false_rejections), probe_evaluations=value(:probe_evaluations),
        reference_evaluations=value(:reference_evaluations), extra_evals=value(:extra_evals))
end

end
