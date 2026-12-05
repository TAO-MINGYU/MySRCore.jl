module OperatorGenerationModule

using Random: AbstractRNG
using ..OptionsStructModule: AbstractOptions, IslandProfile, WarmStartIncompatibleError
using ..DatasetModule: Dataset
import ..OptionsStructModule: specialized_options, check_warm_start_compatibility,
    _peel_warm_start_sampling_views
import ..ExponentPolicyModule: exponent_policy
import ..DatasetModule: max_features

const GenerationValues = NamedTuple{
    (:operator_generation_weights, :operator_generation_exploration),
    Tuple{Dict{Int,Vector{Float64}},Float64},
}

"""Explicit operator birth priors, without changing serialized base option layouts."""
struct OperatorGenerationOptions{O<:AbstractOptions} <: AbstractOptions
    base::O
    global_values::GenerationValues
    resolved::Dict{Symbol,GenerationValues}
    profile_name::Union{Nothing,Symbol}
end

function Base.getproperty(options::OperatorGenerationOptions, key::Symbol)
    key in fieldnames(typeof(options)) && return getfield(options, key)
    key === :operator_generation_controls &&
        return (options.global_values, options.resolved)
    key === :effective_operator_generation && return options.profile_name !== nothing
    values = options.profile_name === nothing ? options.global_values :
        options.resolved[options.profile_name]
    hasproperty(values, key) && return getproperty(values, key)
    return getproperty(getfield(options, :base), key)
end
Base.propertynames(options::OperatorGenerationOptions; private=false) =
    (fieldnames(typeof(options))..., :operator_generation_controls,
        :effective_operator_generation, keys(options.global_values)...,
        propertynames(options.base)...)
Base.propertynames(options::OperatorGenerationOptions, private::Bool) =
    propertynames(options; private)
exponent_policy(options::OperatorGenerationOptions) = exponent_policy(options.base)
max_features(dataset::Dataset, options::OperatorGenerationOptions) =
    max_features(dataset, options.base)

function generation_exploration(value)
    value isa Real && !(value isa Bool) && isfinite(value) && 0 <= value <= 1 ||
        throw(ArgumentError("operator_generation_exploration must be finite in [0, 1]."))
    return Float64(value)
end

function generation_weights(weights, options)
    result = Dict{Int,Vector{Float64}}()
    weights === nothing && return result
    weights isa AbstractDict ||
        throw(ArgumentError("operator_generation_weights must map arities to vectors."))
    for (arity, supplied) in weights
        arity isa Integer && !(arity isa Bool) && 1 <= arity <= length(options.nops) ||
            throw(ArgumentError("operator_generation_weights contains an unconfigured arity."))
        supplied isa AbstractVector && all(w -> w isa Real && !(w isa Bool), supplied) ||
            throw(ArgumentError("operator_generation_weights must contain real vectors."))
        length(supplied) == options.nops[arity] || throw(ArgumentError(
            "operator_generation_weights[$arity] must match the configured operator count."))
        values = Float64.(supplied)
        all(w -> isfinite(w) && w >= 0, values) || throw(ArgumentError(
            "operator_generation_weights must be finite and nonnegative."))
        isempty(values) && continue
        maximum(values) > 0 || throw(ArgumentError(
            "operator_generation_weights must have positive total weight for each arity."))
        # Scale before summing so large finite user weights cannot overflow.
        values ./= maximum(values)
        values ./= sum(values)
        result[Int(arity)] = values
    end
    return result
end

"""
    with_operator_generation(options; operator_generation_weights=nothing,
        operator_generation_exploration=0.2, profile_controls=Dict())

Attach explicit within-arity operator birth weights. Unspecified arities retain
uniform draws. Profiles inherit global values; an empty local weight mapping
clears the global prior. Exploration mixes uniform and weighted draws. This does
not alter arity selection, replacement affinity, or dimensional legality.
Calling this helper on its own unresolved global view replaces that complete
configuration using fresh defaults; absent/empty weights clear the direct view.
It does not unwrap unrelated wrappers or already resolved profile views.
"""
function with_operator_generation(options::AbstractOptions;
    operator_generation_weights=nothing, operator_generation_exploration=0.2,
    profile_controls=Dict())
    if options isa OperatorGenerationOptions && options.profile_name === nothing
        options = options.base
    end
    global_values = GenerationValues((generation_weights(operator_generation_weights, options),
        generation_exploration(operator_generation_exploration)))
    profiles = options.population_profiles
    names = profiles === nothing ? Set{Symbol}() : Set(p.name for p in profiles)
    resolved = Dict{Symbol,GenerationValues}(name => global_values for name in names)
    for (name, fields) in profile_controls
        name = Symbol(name)
        name in names || throw(ArgumentError("Unknown operator generation profile $name."))
        fields = Dict(Symbol(key) => value for (key, value) in fields if value !== nothing)
        all(key -> key in keys(global_values), keys(fields)) ||
            throw(ArgumentError("Unknown profile operator generation field."))
        weights = haskey(fields, :operator_generation_weights) ?
            generation_weights(fields[:operator_generation_weights], options) :
            global_values.operator_generation_weights
        exploration = haskey(fields, :operator_generation_exploration) ?
            generation_exploration(fields[:operator_generation_exploration]) :
            global_values.operator_generation_exploration
        resolved[name] = GenerationValues((weights, exploration))
    end
    isempty(global_values.operator_generation_weights) &&
        all(values -> isempty(values.operator_generation_weights), values(resolved)) &&
        return options
    return OperatorGenerationOptions(options, global_values, resolved, nothing)
end

function apply_operator_generation_controls(options::AbstractOptions, profile::IslandProfile)
    global_values, resolved = options.operator_generation_controls
    return OperatorGenerationOptions(options, global_values, resolved, profile.name)
end

"""Sample one operator index while preserving the legacy RNG path when inactive."""
@inline function sample_operator_birth(rng::AbstractRNG, arity::Integer, options::AbstractOptions)
    weights = hasproperty(options, :operator_generation_weights) ?
        get(options.operator_generation_weights, arity, nothing) : nothing
    weights === nothing && return rand(rng, 1:options.nops[arity])
    rand(rng) < options.operator_generation_exploration &&
        return rand(rng, 1:options.nops[arity])
    threshold = rand(rng)
    cumulative = 0.0
    last_positive = firstindex(weights)
    for index in eachindex(weights)
        weight = weights[index]
        weight > 0 || continue
        last_positive = index
        cumulative += weight
        threshold < cumulative && return index
    end
    return last_positive
end

specialized_options(options::OperatorGenerationOptions) = OperatorGenerationOptions(
    specialized_options(options.base), options.global_values,
    options.resolved, options.profile_name)
_peel_warm_start_sampling_views(options::OperatorGenerationOptions) =
    options.profile_name === nothing ? _peel_warm_start_sampling_views(options.base) : options
function check_warm_start_compatibility(old::OperatorGenerationOptions, new::OperatorGenerationOptions)
    isequal(old.operator_generation_controls, new.operator_generation_controls) &&
        old.profile_name == new.profile_name ||
        throw(WarmStartIncompatibleError([:operator_generation]))
    return check_warm_start_compatibility(old.base, new.base)
end

end
