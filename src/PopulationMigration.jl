module PopulationMigrationModule

using Random: default_rng, rand
using ..OptionsStructModule: AbstractOptions, IslandProfile, FeatureScopeOptions, ExponentOptions, RNNSeedOptions, SearchSurrogateOptions, FeatureSamplingOptions
using ..DatasetModule: Dataset
import ..DatasetModule: max_features
import ..OptionsStructModule: specialized_options
import ..ExponentPolicyModule: exponent_policy
using ..MutationsModule: AbstractMutation
using ..CrossoversModule: AbstractCrossover
using ..OperatorGenerationModule: apply_operator_generation_controls
"""
    ProfiledOptions

An `AbstractOptions` view that applies one `IslandProfile` to a population.
The base options remain shared, while soft preference fields are materialized
once so mutation and crossover hot paths do not repeatedly rebuild vectors.
"""
struct ProfiledOptions{O<:AbstractOptions} <: AbstractOptions
    base::O
    profile::IslandProfile
    operator_affinity::Vector{Matrix{Float64}}
    mutation_affinity::Symbol
    mutations::Vector{Pair{AbstractMutation,Float64}}
    crossovers::Vector{Pair{AbstractCrossover,Float64}}
    mutation_affinity_exploration::Float64
    allowed_features::Union{Nothing,Vector{Int}}
    feature_affinity::Union{Nothing,Matrix{Float64}}
end

max_features(dataset::Dataset, options::Union{FeatureScopeOptions,ExponentOptions,RNNSeedOptions,SearchSurrogateOptions,FeatureSamplingOptions,ProfiledOptions}) =
    max_features(dataset, options.base)

"""Attach current-column provenance and explicit profile visibility to the shared search options."""
function with_feature_scope(options::AbstractOptions, raw_indices, masks; afe_profile=nothing)
    raw = Int.(collect(raw_indices))
    isempty(raw) && throw(ArgumentError("Feature scope must contain at least one input."))
    all(>=(0), raw) || throw(ArgumentError("Raw feature indices must be nonnegative."))
    profiles = options.population_profiles
    profiles === nothing && throw(ArgumentError("Feature scope requires population profiles."))
    receiver = afe_profile === nothing ? nothing : Symbol(afe_profile)
    receiver === nothing || any(p -> p.name === receiver, profiles) ||
        throw(ArgumentError("AFE receiver must name a configured profile."))
    any(==(0), raw) && receiver === nothing &&
        throw(ArgumentError("AFE-generated inputs require an explicit receiving profile."))
    normalized = Dict{Symbol,BitVector}()
    for profile in profiles
        key = profile.name
        haskey(masks, key) || throw(ArgumentError("Missing feature scope for profile $key."))
        mask = BitVector(masks[key])
        length(mask) == length(raw) || throw(ArgumentError("Feature scope must match the input count."))
        any(mask) || throw(ArgumentError("Profile $key has no legal input features."))
        key !== receiver && any(mask .& (raw .== 0)) &&
            throw(ArgumentError("Only the selected AFE profile may reference generated inputs."))
        normalized[key] = mask
    end
    if options.feature_affinity !== nothing
        maximum(raw) <= size(options.feature_affinity, 1) ||
            throw(ArgumentError("feature_affinity does not cover the original input indices."))
    end
    return FeatureScopeOptions(options, raw, normalized, receiver)
end

exponent_policy(options::ProfiledOptions) = exponent_policy(getfield(options, :base))

function Base.getproperty(options::ProfiledOptions, key::Symbol)
    if key in (:rnn_gpsr_seeding, :rnn_gpsr_seed_fraction, :rnn_gpsr_diversity_fraction)
        base = getfield(options, :base)
        if hasproperty(base, :rnn_profile_controls)
            local_values = get(base.rnn_profile_controls, getfield(options, :profile).name, Dict{Symbol,Any}())
            value = get(local_values, key, getproperty(base, key))
            return key === :rnn_gpsr_seeding ? base.rnn_gpsr_seeding && value : value
        end
    end
    key === :base && return getfield(options, :base)
    key === :profile && return getfield(options, :profile)
    key === :operator_affinity && return getfield(options, :operator_affinity)
    key === :mutation_affinity && return getfield(options, :mutation_affinity)
    key === :mutations && return getfield(options, :mutations)
    key === :crossovers && return getfield(options, :crossovers)
    key === :mutation_affinity_exploration &&
        return getfield(options, :mutation_affinity_exploration)
    key === :allowed_features && return getfield(options, :allowed_features)
    key === :feature_affinity && return getfield(options, :feature_affinity)
    return getproperty(getfield(options, :base), key)
end

@inline Base.hasproperty(o::ProfiledOptions, key::Symbol) =
    hasfield(typeof(o), key) || hasproperty(getfield(o, :base), key)

function Base.propertynames(options::ProfiledOptions; private::Bool=false)
    base_names = propertynames(getfield(options, :base))
    derived = (:base, :profile, :operator_affinity, :mutation_affinity, :mutations, :crossovers,
        :mutation_affinity_exploration, :allowed_features, :feature_affinity)
    return (derived..., base_names...)
end

function _validate_profile(profile::IslandProfile, options::AbstractOptions)
    operators = options.operators.ops
    if profile.operator_affinity !== nothing
        length(profile.operator_affinity) == length(operators) ||
            throw(ArgumentError("IslandProfile operator_affinity must contain one matrix per arity."))
        for (degree, matrix) in enumerate(profile.operator_affinity)
            expected = length(operators[degree])
            size(matrix) == (expected, expected) ||
                throw(ArgumentError(
                    "IslandProfile operator_affinity[$degree] must have size " *
                    "($expected, $expected).",
                ))
            all(isfinite, matrix) && all(>=(0), matrix) ||
                throw(ArgumentError("IslandProfile operator affinity entries must be finite and nonnegative."))
            (isempty(matrix) || all(any(>(0), row) for row in eachrow(matrix))) ||
                throw(ArgumentError(
                    "IslandProfile operator affinity must leave every source operator with a positive destination weight."
                ))
        end
    end
    return nothing
end

function apply_profile_search_controls end
function apply_semantic_profile_controls end
function apply_profile_migration_controls end

function profiled_options(options::AbstractOptions, profile::IslandProfile)
    if hasproperty(options, :operator_generation_controls) && !options.effective_operator_generation
        options = apply_operator_generation_controls(options, profile)
    end
    if hasproperty(options, :profile_search_controls) &&
        !hasproperty(options, :effective_profile_search_controls)
        options = apply_profile_search_controls(options, profile)
    end
    if hasproperty(options, :semantic_backprop_controls) &&
        !hasproperty(options, :effective_semantic_controls)
        options = apply_semantic_profile_controls(options, profile)
    end
    if hasproperty(options, :profile_migration_controls) &&
        !hasproperty(options, :effective_profile_migration_controls)
        options = apply_profile_migration_controls(options, profile)
    end
    _validate_profile(profile, options)
    operator_affinity = profile.operator_affinity === nothing ?
        options.operator_affinity : profile.operator_affinity
    # Inherit the resolved global or explicitly selected profile controls.
    mutations, crossovers = options.mutations, options.crossovers
    exploration = options.mutation_affinity_exploration
    scope = hasproperty(options, :profile_feature_masks) ? options.profile_feature_masks : nothing
    allowed = scope === nothing ? nothing : findall(scope[profile.name])
    is_afe = hasproperty(options, :afe_profile) && options.afe_profile === profile.name
    feature_affinity = if is_afe
        # Uniform unless an explicit local matrix is configured. The Python
        # bridge resolves receiving-profile priors in final column order.
        profile.feature_affinity
    else
        base_affinity = profile.feature_affinity === nothing ? options.feature_affinity : profile.feature_affinity
        if scope === nothing || base_affinity === nothing
            base_affinity
        else
            raw = options.raw_feature_indices
            maximum(raw) <= size(base_affinity, 1) ||
                throw(ArgumentError("Profile feature_affinity does not cover the input indices."))
            matrix = zeros(Float64, length(raw), length(raw))
            for i in eachindex(raw), j in eachindex(raw)
                raw[i] > 0 && raw[j] > 0 &&
                    (matrix[i, j] = base_affinity[raw[i], raw[j]])
            end
            matrix
        end
    end
    return ProfiledOptions(
        options,
        profile,
        operator_affinity,
        options.mutation_affinity,
        mutations,
        crossovers,
        exploration,
        allowed,
        feature_affinity,
    )
end

function profile_for_population(options::AbstractOptions, population::Integer)
    hasproperty(options, :population_profiles) || return nothing
    profiles = options.population_profiles
    profiles === nothing && return nothing
    1 <= population <= length(profiles) ||
        throw(BoundsError(profiles, population))
    return profiles[population]
end

"""Return the effective migration profile, or `nothing` for unprofiled runs."""
function migration_profile(options::AbstractOptions, population::Integer)
    profile = profile_for_population(options, population)
    return profile === nothing ? nothing : profiled_options(options, profile)
end

"""Return the population indices that share the destination's profile."""
function population_profile_indices(options::AbstractOptions, population::Integer)
    1 <= population <= options.populations ||
        throw(BoundsError(1:options.populations, population))
    profiles = hasproperty(options, :population_profiles) ?
        options.population_profiles : nothing
    profiles === nothing && return collect(1:options.populations)
    profile = profiles[population]
    return findall(==(profile.name), getfield.(profiles, :name))
end

"""Resolve channel weights for the destination, even through composed option views."""
function migration_channel_weights(options::AbstractOptions,destination::Integer)
    hasproperty(options,:profile_migration_controls) || return (0.6,0.4)
    container=options.profile_migration_controls
    profile=profile_for_population(options,destination)
    values=profile===nothing ? container.global_values : container.resolved[profile.name]
    return (values.migration_intra_profile_weight,values.migration_inter_profile_weight)
end

"""Choose an enabled intra/inter channel, then a uniformly random source peer.

Empty channels are excluded before normalizing relative weights. With no Profiles,
all peers are intra-profile. A disabled/unavailable pair leaves the RNG untouched.
"""
function random_migration_source(
    options::AbstractOptions,
    destination::Integer;
    rng=default_rng(),
)
    intra = filter(!=(destination),population_profile_indices(options,destination))
    profiles=hasproperty(options,:population_profiles) ? options.population_profiles : nothing
    inter = profiles===nothing ? Int[] : findall(p->p.name!==profiles[destination].name,profiles)
    wi,we=migration_channel_weights(options,destination)
    use_intra=wi>0 && !isempty(intra)
    use_inter=we>0 && !isempty(inter)
    candidates=if use_intra && use_inter
        scale=max(wi,we)
        probability=(wi/scale)/((wi/scale)+(we/scale))
        rand(rng)<probability ? intra : inter
    elseif use_intra
        intra
    elseif use_inter
        inter
    else
        return nothing
    end
    return rand(rng, candidates)
end

function profiled_options(options::AbstractOptions, population::Integer)
    profile = profile_for_population(options, population)
    return profile === nothing ? options : profiled_options(options, profile)
end

function specialized_options(options::ProfiledOptions)
    specialized_base = specialized_options(options.base)
    return profiled_options(specialized_base, options.profile)
end

end
