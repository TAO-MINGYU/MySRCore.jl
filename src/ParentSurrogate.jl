module ParentSurrogateModule

using Random: rand
using LossFunctions: SupervisedLoss
using ..CoreModule: AbstractOptions, Dataset, dataset_fraction, get_full_dataset
using ..CoreModule.OptionsStructModule: feature_scope_valid
using ..LossFunctionsModule: eval_cost, eval_case_losses
using ..ComplexityModule: compute_complexity
using ..SurrogateModule: SurrogateState, _option, _probes, _safe_features, _distance2
import ..SurrogateModule: surrogate_report, surrogate_stats
using ..SurrogateModule: SurrogateReport

parent_surrogate_enabled(options) = options.surrogate_enabled &&
    :parent in _option(options, :surrogate_stages, (:offspring,))
parent_surrogate_supported(options) = isnothing(options.loss_function) &&
    isnothing(options.loss_function_expression) && options.elementwise_loss isa SupervisedLoss

mutable struct ParentRequest
    signature::UInt
    tree::Any
    features::Union{Nothing,Vector{Float64}}
    prediction::Union{Nothing,Vector{Float64}}
    disagreement::Float64
    truth::Any
    scalar_truth::Any
end

"""Dispatch-local parent labels. No predicted value is written to a member.

The byte cap covers retained dense training features/labels. Exact member
caches are pruned to the live population; the separate request FIFO is bounded
by max_samples. Neither this object nor its labels are checkpointed/shared.
"""
Base.@kwdef mutable struct ParentSurrogateState
    kind::Symbol
    mode::Symbol
    supported::Bool
    max_samples::Int
    max_bytes::Int
    feature_state::Union{Nothing,SurrogateState} = nothing
    features::Vector{Vector{Float64}} = Vector{Float64}[]
    labels::Vector{Vector{Float64}} = Vector{Float64}[]
    requests::Vector{ParentRequest} = ParentRequest[]
    exact::IdDict{Any,Tuple{UInt,Any,Any}} = IdDict{Any,Tuple{UInt,Any,Any}}()
    scalar::IdDict{Any,Tuple{UInt,Any,Any}} = IdDict{Any,Tuple{UInt,Any,Any}}()
    trusted::IdDict{Any,UInt} = IdDict{Any,UInt}()
    residuals::Vector{Float64} = Float64[]
    error_bound::Float64 = Inf
    cache_bytes::Int = 0
    latest_scalar::Any = nothing
    queries::Int = 0
    true_evaluations::Int = 0
    scalar_evaluations::Int = 0
    case_evaluations::Int = 0
    predictions::Int = 0
    used_predictions::Int = 0
    request_evictions::Int = 0
    training_evictions::Int = 0
    cache_hits::Int = 0
    stored_cost_hits::Int = 0
    selected_checks::Int = 0
    invalid_selected::Int = 0
    nonfinite_fallbacks::Int = 0
    last_fallback_reason::Union{Nothing,Symbol} = nothing
    quota_evaluations::Int = 0
    exploration_evaluations::Int = 0
    model_failures::Int = 0
    invalid_audits::Int = 0
    warmup_evaluations::Int = 0
    calibration_evaluations::Int = 0
    uncertainty_evaluations::Int = 0
    distant_evaluations::Int = 0
    feature_failures::Int = 0
    physical_evals::Float64 = 0.0
    fallback_reason::Union{Nothing,Symbol} = nothing
end

function create_parent_surrogate_state(dataset, options; trusted_members=nothing)
    parent_surrogate_enabled(options) || return nothing
    kind = options.parent_selection === :epsilon_lexicase &&
        parent_surrogate_supported(options) ? :cases : :scalar
    state = ParentSurrogateState(; kind,
        mode=_option(options, :surrogate_parent_mode, :current_surrogate),
        supported=parent_surrogate_supported(options),
        max_samples=Int(_option(options, :surrogate_parent_max_samples, 128)),
        max_bytes=Int(_option(options, :surrogate_parent_max_bytes, 67108864)))
    if !state.supported
        state.fallback_reason = :unsupported_objective
    elseif state.mode === :current_exact
        state.fallback_reason = :current_exact
    elseif options.surrogate_true_eval_fraction == 1.0
        state.fallback_reason = :full_evaluation
    else
        indices, weights = _probes(dataset, Int(options.surrogate_probe_size))
        label_count = kind === :cases ? dataset.n : 1
        feature_count = (eltype(dataset.X) <: Real ? 1 : 2) * length(indices) + 1
        sample_bytes = 8 * (label_count + feature_count)
        if options.surrogate_warmup_evals > state.max_samples ||
            state.max_bytes ÷ sample_bytes <= options.surrogate_warmup_evals
            state.fallback_reason = :warmup_capacity
        elseif isempty(indices) || length(indices) >= dataset.n
            state.fallback_reason = :full_evaluation
        else
            center = dataset.y === nothing ? 0.0 : sum(dataset.y) / dataset.n
            scale = dataset.y === nothing ? 1.0 :
                sqrt(sum(abs2(v-center) for v in dataset.y) / dataset.n)
            (!isfinite(scale) || scale <= eps(Float64)*abs(center)) &&
                (scale = isfinite(abs(center)) && abs(center) > 0 ? Float64(abs(center)) : 1.0)
            state.feature_state = SurrogateState(; probe_indices=indices,
                probe_weights=weights, context=ntuple(_ -> UInt8(0), 32),
                shareable=false, center=ComplexF64(center), scale=Float64(scale),
                complex_features=!(eltype(dataset.X) <: Real), bypass=false,
                max_samples=state.max_samples)
        end
    end
    # Only the engine may certify original full-data, unprofiled scalar scores.
    # Standalone contexts deliberately have no implicit provenance assumption.
    if kind === :scalar && state.supported && trusted_members !== nothing
        for member in trusted_members
            tree = copy(member.tree)
            state.exact[member] = (hash(tree), tree, (member.cost, member.loss))
            state.scalar[member] = (hash(tree), tree, (member.cost, member.loss))
            state.trusted[member] = hash(tree)
        end
    end
    return state
end

function prepare_parent_surrogate!(state::ParentSurrogateState, members)
    live = IdDict(member => nothing for member in members)
    if state.supported
        # Rebind an identical replacement before pruning its previous member
        # identity, so exact comparison and proxy mode retain equal reuse.
        for cache in (state.exact, state.scalar), member in members
            _cached(cache, member)
        end
    end
    for cache in (state.exact, state.scalar), member in collect(keys(cache))
        haskey(live, member) || delete!(cache, member)
    end
    for member in collect(keys(state.trusted))
        haskey(live, member) || delete!(state.trusted, member)
    end
    # Requests may retain scalar metadata and a tree key across generations,
    # but a dead member's full exact vector belongs to no live cache anymore.
    for request in state.requests
        live_match = any(m -> hash(m.tree) == request.signature && isequal(m.tree, request.tree), members)
        live_truth = request.truth === nothing ||
            any(entry -> entry[3] === request.truth, values(state.exact))
        if !live_match || !live_truth
            request.truth = nothing
            request.scalar_truth = nothing
        end
    end
    filter!(request -> request.truth !== nothing || request.prediction !== nothing ||
        request.features !== nothing, state.requests)
    # Hidden mutable custom objectives cannot justify even a per-cycle cache.
    if !state.supported
        empty!(state.exact)
        empty!(state.scalar)
    end
    return nothing
end
prepare_parent_surrogate!(::Nothing, members) = nothing

function _cached(cache, member)
    entry = get(cache, member, nothing)
    signature = hash(member.tree)
    if entry !== nothing && entry[1] == signature && isequal(entry[2], member.tree)
        return entry[3]
    end
    # Exact and approximate modes share the same bounded content cache. Copies
    # of an already evaluated tree never manufacture extra exact-mode work.
    for known in values(cache)
        if known[1] == signature && isequal(known[2], member.tree)
            cache[member] = known
            return known[3]
        end
    end
    return nothing
end
function remember_current_scalar!(state::ParentSurrogateState, member)
    state.supported || return nothing
    tree = copy(member.tree)
    scores = (member.cost, member.loss)
    state.scalar[member] = (hash(tree), tree, scores)
    state.kind === :scalar && (state.exact[member] = (hash(tree), tree, scores))
    return nothing
end
remember_current_scalar!(::Nothing, member) = nothing

function current_scalar!(state, member, dataset, options)
    scores = state.supported ? _cached(state.scalar, member) : nothing
    if scores === nothing
        scores = eval_cost(dataset, member, options)
        state.scalar_evaluations += 1
        state.physical_evals += dataset_fraction(dataset)
        state.latest_scalar = scores
        state.supported && (state.scalar[member] = (hash(member.tree), copy(member.tree), scores))
        request = _request(state, member)
        request === nothing || (request.scalar_truth = scores)
    end
    return scores
end

function verify_scalar_parent!(state, member, dataset, options)
    state.selected_checks += 1
    scores = current_scalar!(state, member, dataset, options)
    if !feature_scope_valid(member.tree, options) || !all(isfinite, scores)
        state.invalid_selected += 1
        return nothing
    end
    parent = copy(member)
    parent.cost, parent.loss = scores
    return parent
end
function _request(state, member)
    signature = hash(member.tree)
    index = findfirst(r -> r.signature == signature && isequal(r.tree, member.tree), state.requests)
    return index === nothing ? nothing : state.requests[index]
end

@inline _normalized_error(a, b) = abs(a-b) / max(abs(a), abs(b), eps(Float64))
function _refresh_bytes!(state)
    request_bytes = sum(request ->
        (request.features === nothing ? 0 : length(request.features)) +
        (request.prediction === nothing ? 0 : length(request.prediction)),
        state.requests; init=0)
    state.cache_bytes = 8 * (sum(length, state.features; init=0) +
        sum(length, state.labels; init=0) + request_bytes)
    return state.cache_bytes
end
function _evict_training!(state)
    popfirst!(state.features)
    popfirst!(state.labels)
    state.training_evictions += 1
end
function _reserve_payload!(state, bytes; protected=nothing)
    _refresh_bytes!(state)
    while state.cache_bytes + bytes > state.max_bytes
        index = findfirst(request -> request !== protected, state.requests)
        if index !== nothing
            deleteat!(state.requests, index)
            state.request_evictions += 1
        elseif !isempty(state.labels)
            _evict_training!(state)
        else
            return false
        end
        _refresh_bytes!(state)
    end
    return true
end
function _predict(state, features, options)
    n = length(state.labels)
    if n < options.surrogate_warmup_evals
        state.warmup_evaluations += 1
        return nothing
    end
    distances = [_distance2(features, f) for f in state.features]
    if !all(isfinite, distances)
        state.distant_evaluations += 1
        return nothing
    end
    nearest = minimum(distances)
    if nearest > 1.0
        state.distant_evaluations += 1
        return nothing
    end
    selected = nearest == 0 ? findall(==(0.0), distances) :
        partialsortperm(distances, 1:min(Int(options.surrogate_neighbors), n))
    weights = nearest == 0 ? ones(length(selected)) :
        [sqrt(nearest / distances[i]) for i in selected]
    weight_sum = sum(weights)
    prediction = zeros(Float64, length(first(state.labels)))
    for (i, w) in zip(selected, weights)
        @inbounds for j in eachindex(prediction)
            prediction[j] += w * state.labels[i][j] / weight_sum
        end
    end
    all(isfinite, prediction) || return nothing
    disagreement = 0.0
    for j in eachindex(prediction)
        local_error = sum(w * _normalized_error(prediction[j], state.labels[i][j])
            for (i, w) in zip(selected, weights)) / weight_sum
        disagreement = max(disagreement, local_error)
    end
    return prediction, disagreement
end

function _observe!(state, request, values)
    request === nothing && return nothing
    labels = Float64.(values)
    if request.prediction !== nothing
        finite = all(isfinite, labels)
        error = finite ? maximum(_normalized_error(p, y) for (p, y) in zip(request.prediction, labels)) : Inf
        finite || (state.invalid_audits += 1)
        push!(state.residuals, error)
        length(state.residuals) > 128 && popfirst!(state.residuals)
        state.error_bound = partialsort(copy(state.residuals), ceil(Int, 0.9*length(state.residuals)))
    end
    features = request.features
    request.features = nothing
    request.prediction = nothing
    _refresh_bytes!(state)
    if features !== nothing && all(isfinite, labels)
        bytes = 8 * (length(features) + length(labels))
        while length(state.labels) >= state.max_samples
            _evict_training!(state)
        end
        if _reserve_payload!(state, bytes; protected=request)
            push!(state.features, features)
            push!(state.labels, labels)
        end
    end
    _refresh_bytes!(state)
    return nothing
end

function _exact!(state, member, dataset, options, request=nothing)
    cached = state.supported ? _cached(state.exact, member) : nothing
    if cached !== nothing
        state.cache_hits += 1
        return state.kind === :cases ? cached : [first(cached)]
    end
    state.true_evaluations += 1
    state.physical_evals += dataset_fraction(dataset)
    values = if state.kind === :cases
        state.case_evaluations += 1
        eval_case_losses(member.tree, dataset, options; weighted=false)
    else
        state.scalar_evaluations += 1
        scores = eval_cost(dataset, member, options)
        state.latest_scalar = scores
        state.supported && (state.scalar[member] = (hash(member.tree), copy(member.tree), scores))
        scores
    end
    state.supported && (state.exact[member] = (hash(member.tree), copy(member.tree), values))
    if request !== nothing
        request.truth = values
        state.kind === :scalar && (request.scalar_truth = values)
    end
    labels = state.kind === :cases ? values : [first(values)]
    labels === nothing || _observe!(state, request, labels)
    return labels
end

"""Return exact or explicitly approximate current-context parent scores."""
function parent_values!(state::ParentSurrogateState, member, dataset, options, rng; exact=false)
    feature_scope_valid(member.tree, options) || return nothing
    cached = state.supported ? _cached(state.exact, member) : nothing
    if cached !== nothing
        state.cache_hits += 1
        get(state.trusted, member, nothing) == hash(member.tree) && (state.stored_cost_hits += 1)
        return state.kind === :cases ? cached : [first(cached)]
    end
    request = _request(state, member)
    if request !== nothing && request.truth !== nothing
        state.cache_hits += 1
        state.exact[member] = (hash(member.tree), request.tree, request.truth)
        request.scalar_truth === nothing ||
            (state.scalar[member] = (hash(member.tree), request.tree, request.scalar_truth))
        return state.kind === :cases ? request.truth : [first(request.truth)]
    end
    if exact
        return _exact!(state, member, dataset, options, request)
    elseif request !== nothing && request.prediction !== nothing
        state.cache_hits += 1
        min_calibration = clamp(Int(options.surrogate_warmup_evals), 8, 32)
        if length(state.residuals) >= min_calibration &&
            max(request.disagreement, state.error_bound) <= options.surrogate_uncertainty_scale
            state.used_predictions += 1
            return request.prediction
        end
        state.uncertainty_evaluations += 1
        return _exact!(state, member, dataset, options, request)
    end
    if request !== nothing
        deleteat!(state.requests, findfirst(r -> r === request, state.requests))
    end
    state.queries += 1
    if state.feature_state === nothing
        return _exact!(state, member, dataset, options)
    end
    features = _safe_features(state.feature_state, member.tree, dataset, options,
        compute_complexity(member, options))
    features === nothing && (state.feature_failures += 1)
    prediction = features === nothing ? nothing : try
        _predict(state, features, options)
    catch
        state.model_failures += 1
        nothing
    end
    request = ParentRequest(hash(member.tree), copy(member.tree), features,
        prediction === nothing ? nothing : first(prediction),
        prediction === nothing ? Inf : last(prediction), nothing, nothing)
    if length(state.requests) >= state.max_samples
        popfirst!(state.requests)
        state.request_evictions += 1
    end
    bytes = 8 * ((features === nothing ? 0 : length(features)) +
        (request.prediction === nothing ? 0 : length(request.prediction)))
    if !_reserve_payload!(state, bytes)
        state.fallback_reason = :memory_pressure
        return _exact!(state, member, dataset, options)
    end
    push!(state.requests, request)
    _refresh_bytes!(state)
    prediction === nothing && return _exact!(state, member, dataset, options, request)
    state.predictions += 1
    min_calibration = clamp(Int(options.surrogate_warmup_evals), 8, 32)
    calibrated = length(state.residuals) >= min_calibration
    !calibrated && (state.calibration_evaluations += 1)
    uncertain = !calibrated || max(last(prediction), state.error_bound) > options.surrogate_uncertainty_scale
    calibrated && uncertain && (state.uncertainty_evaluations += 1)
    quota = state.true_evaluations < ceil(Int, options.surrogate_true_eval_fraction * state.queries)
    explore = !quota && !uncertain && rand(rng) < options.surrogate_exploration_fraction
    quota && (state.quota_evaluations += 1)
    explore && (state.exploration_evaluations += 1)
    if uncertain || quota || explore
        return _exact!(state, member, dataset, options, request)
    end
    state.used_predictions += 1
    return first(prediction)
end

"""Verify the winner and return a copy carrying its true scalar cost/loss."""
function verify_parent!(state::ParentSurrogateState, member, dataset, options, rng, cases)
    state.selected_checks += 1
    values = parent_values!(state, member, dataset, options, rng; exact=true)
    valid = values !== nothing && (state.kind === :cases ?
        any(i -> isfinite(values[i]), cases) : isfinite(first(values)))
    if !valid
        state.invalid_selected += 1
        return nothing
    end
    scores = state.supported ? current_scalar!(state, member, dataset, options) : state.latest_scalar
    if !all(isfinite, scores)
        state.invalid_selected += 1
        return nothing
    end
    parent = copy(member)
    parent.cost, parent.loss = scores
    return parent
end

function parent_surrogate_evals(state::ParentSurrogateState)
    return state.physical_evals + (state.feature_state === nothing ? 0.0 : state.feature_state.extra_evals)
end
parent_surrogate_evals(::Nothing) = 0.0
function parent_surrogate_stats(state::ParentSurrogateState)
    feature_state = state.feature_state
    live_case_cache_bytes = sum(entry -> entry[3] isa AbstractVector ?
        sizeof(eltype(entry[3])) * length(entry[3]) : 0, values(state.exact); init=0)
    return (; kind=state.kind, mode=state.mode, supported=state.supported,
        queries=state.queries, true_evaluations=state.true_evaluations,
        scalar_evaluations=state.scalar_evaluations, case_evaluations=state.case_evaluations,
        predictions=state.predictions, used_predictions=state.used_predictions,
        scalar_requests=state.kind === :scalar ? state.queries : 0,
        case_requests=state.kind === :cases ? state.queries : 0,
        request_evictions=state.request_evictions, training_evictions=state.training_evictions,
        cache_hits=state.cache_hits,
        stored_cost_hits=state.stored_cost_hits, selected_checks=state.selected_checks,
        invalid_selected=state.invalid_selected, quota_evaluations=state.quota_evaluations,
        nonfinite_fallbacks=state.nonfinite_fallbacks, last_fallback_reason=state.last_fallback_reason,
        exploration_evaluations=state.exploration_evaluations,
        probe_evaluations=feature_state === nothing ? 0 : feature_state.probe_evaluations,
        model_failures=state.model_failures + (feature_state === nothing ? 0 : feature_state.model_failures),
        invalid_audits=state.invalid_audits,
        warmup_evaluations=state.warmup_evaluations,
        calibration_evaluations=state.calibration_evaluations,
        uncertainty_evaluations=state.uncertainty_evaluations,
        distant_evaluations=state.distant_evaluations, feature_failures=state.feature_failures,
        error_bound=state.error_bound,
        extra_evals=parent_surrogate_evals(state), samples=length(state.labels),
        request_cache_size=length(state.requests), exact_cache_size=length(state.exact),
        cache_bytes=state.cache_bytes, max_bytes=state.max_bytes,
        live_case_cache_bytes,
        max_samples=state.max_samples, calibration_samples=length(state.residuals),
        fallback_reason=state.fallback_reason)
end
parent_surrogate_stats(::Nothing) = nothing

struct SurrogateDispatchState
    offspring::Union{Nothing,SurrogateState}
    parent::ParentSurrogateState
end
surrogate_stats(state::SurrogateDispatchState) =
    merge(surrogate_stats(state.offspring), (; parent=parent_surrogate_stats(state.parent)))
function surrogate_report(state::SurrogateDispatchState; output::Int, population::Int, iteration::Int)
    original = surrogate_report(state.offspring; output, population, iteration)
    parent = parent_surrogate_stats(state.parent)
    if original === nothing
        return SurrogateReport(output, population, iteration, 0, Int[],
            state.parent.max_samples, Vector{Float64}[], Float64[], Float64[],
            0, 0, 0, 0, 0, ntuple(_ -> UInt8(0), 32), (; parent))
    end
    return SurrogateReport(original.output, original.population, original.iteration,
        original.base_generation, original.probe_indices, original.max_samples,
        original.features, original.costs, original.losses, original.proposals,
        original.true_evaluations, original.predictions, original.rejected,
        original.model_failures, original.context, merge(original.diagnostics, (; parent)))
end

end
