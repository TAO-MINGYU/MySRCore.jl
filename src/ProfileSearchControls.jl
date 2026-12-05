module ProfileSearchControlsModule

using ..CoreModule: AbstractOptions, IslandProfile, AbstractMutation, ConstantMutation
using ..CoreModule.OptionsStructModule: ExponentOptions, FeatureScopeOptions, WarmStartIncompatibleError
using ..CoreModule.MutationAffinityModule: build_operator_affinity
using ..CoreModule.MutationsModule: AddNodeMutation, InsertNodeMutation, DeleteNodeMutation,
    DoNothingMutation, OperatorMutation, FeatureMutation, SwapOperandsMutation,
    RotateTreeMutation, RandomizeMutation, SimplifyMutation, OptimizeMutation, BacksolveMutation
using ..SimulatedAnnealingModule: SimulatedAnnealingPlugin
import ..CoreModule.OptionsStructModule: specialized_options, check_warm_start_compatibility
import ..CoreModule.ExponentPolicyModule: exponent_policy
import ..CoreModule.PopulationMigrationModule: apply_profile_search_controls
import ..CoreModule.DatasetModule: max_features
using ..CoreModule.DatasetModule: Dataset

const WEIGHT_TYPES = (
    :weight_add_node => AddNodeMutation, :weight_insert_node => InsertNodeMutation,
    :weight_delete_node => DeleteNodeMutation, :weight_do_nothing => DoNothingMutation,
    :weight_mutate_constant => ConstantMutation, :weight_mutate_operator => OperatorMutation,
    :weight_mutate_feature => FeatureMutation, :weight_swap_operands => SwapOperandsMutation,
    :weight_rotate_tree => RotateTreeMutation, :weight_randomize => RandomizeMutation,
    :weight_simplify => SimplifyMutation, :weight_optimize => OptimizeMutation,
    :weight_backsolve => BacksolveMutation,
)
const SCALAR_FIELDS = (:crossover_probability, :annealing, :alpha, :perturbation_factor,
    :probability_negate_constant, :skip_mutation_failures, :mutation_affinity,
    :mutation_affinity_strength, :mutation_affinity_exploration)

# Keep serialized Options, IslandProfile and ProfiledOptions layouts unchanged.
struct ProfileSearchOptions{O<:AbstractOptions,V} <: AbstractOptions
    base::O
    global_values::V
    resolved::Dict{Symbol,V}
end
struct EffectiveProfileSearchOptions{O<:AbstractOptions,V} <: AbstractOptions
    base::O
    values::V
end
const SearchView = Union{ProfileSearchOptions,EffectiveProfileSearchOptions}

function Base.getproperty(o::ProfileSearchOptions, key::Symbol)
    key in fieldnames(typeof(o)) && return getfield(o, key)
    key === :profile_search_controls && return o
    values = getfield(o, :global_values)
    hasproperty(values, key) && return getproperty(values, key)
    return getproperty(getfield(o, :base), key)
end
function Base.getproperty(o::EffectiveProfileSearchOptions, key::Symbol)
    key in fieldnames(typeof(o)) && return getfield(o, key)
    key === :effective_profile_search_controls && return true
    values = getfield(o, :values)
    hasproperty(values, key) && return getproperty(values, key)
    return getproperty(getfield(o, :base), key)
end
Base.propertynames(o::ProfileSearchOptions; private=false) =
    (fieldnames(typeof(o))..., :profile_search_controls, keys(o.global_values)..., propertynames(o.base)...)
Base.propertynames(o::EffectiveProfileSearchOptions; private=false) =
    (:base, :values, :effective_profile_search_controls, keys(o.values)..., propertynames(o.base)...)
Base.propertynames(o::SearchView, private::Bool) = propertynames(o; private)
exponent_policy(o::SearchView) = exponent_policy(o.base)
max_features(d::Dataset, o::SearchView) = max_features(d, o.base)

function normalize_controls(controls, options)
    names = Set(p.name for p in options.population_profiles)
    result = Dict{Symbol,Dict{Symbol,Any}}()
    for (name, fields) in controls
        name = Symbol(name)
        name in names || throw(ArgumentError("Unknown profile $name."))
        local_values = Dict{Symbol,Any}()
        for (key, value) in fields
            key = Symbol(key)
            key in SCALAR_FIELDS || any(p -> first(p) === key, WEIGHT_TYPES) ||
                throw(ArgumentError("Unsupported profile search field $key."))
            value === nothing && continue
            if key in (:annealing, :skip_mutation_failures)
                value isa Bool || throw(ArgumentError("Profile $key must be Bool."))
            elseif key === :mutation_affinity
                value = Symbol(value)
                value in (:family, :none) || throw(ArgumentError("Invalid profile mutation_affinity."))
            else
                value isa Real && !(value isa Bool) || throw(ArgumentError("Profile $key must be real."))
                value = Float64(value)
                isfinite(value) && value >= 0 || throw(ArgumentError("Profile $key must be finite and nonnegative."))
                key in (:alpha, :mutation_affinity_strength) && value == 0 &&
                    throw(ArgumentError("Profile $key must be positive."))
                key in (:crossover_probability, :probability_negate_constant, :mutation_affinity_exploration) && value > 1 &&
                    throw(ArgumentError("Profile $key must be in [0, 1]."))
            end
            local_values[key] = value
        end
        result[name] = local_values
    end
    return result
end

function resolve_values(base, fields, operator_affinity_overrides)
    value(key) = get(fields, key, getproperty(base, key))
    # Copy the already resolved global weights. Constructing MutationWeights from
    # the local subset would silently select a different legacy default family.
    mutations = Pair{AbstractMutation,Float64}[]
    for (mutation, weight) in base.mutations
        for (key, kind) in WEIGHT_TYPES
            mutation isa kind && haskey(fields, key) && (weight = fields[key])
        end
        if mutation isa ConstantMutation
            mutation = ConstantMutation(
                perturbation_factor=get(fields, :perturbation_factor, mutation.perturbation_factor),
                probability_negate=get(fields, :probability_negate_constant, mutation.probability_negate))
        end
        push!(mutations, mutation => weight)
    end
    plugins = map(base.plugins) do plugin
        plugin isa SimulatedAnnealingPlugin ? SimulatedAnnealingPlugin(alpha=value(:alpha)) : plugin
    end
    affinity = haskey(fields, :mutation_affinity_strength) ?
        convert(Vector{Matrix{Float64}}, build_operator_affinity(
            base.operators, value(:mutation_affinity_strength), operator_affinity_overrides)) :
        base.operator_affinity
    return (; mutations, plugins, operator_affinity=affinity,
        crossover_probability=value(:crossover_probability), annealing=value(:annealing),
        alpha=value(:alpha), perturbation_factor=value(:perturbation_factor),
        probability_negate_constant=value(:probability_negate_constant),
        skip_mutation_failures=value(:skip_mutation_failures),
        mutation_affinity=value(:mutation_affinity), mutation_affinity_strength=value(:mutation_affinity_strength),
        mutation_affinity_exploration=value(:mutation_affinity_exploration))
end

"""Resolve independent per-profile overrides on the effective global search settings."""
function with_profile_search_controls(options::AbstractOptions, controls;
    annealing::Bool, alpha::Real, operator_affinity_overrides=nothing)
    options.population_profiles === nothing && throw(ArgumentError("Profile search controls require population profiles."))
    fields = normalize_controls(controls, options)
    all(isempty, values(fields)) && return options
    # All worker plugin-state tuples must have the same structure. Install a
    # dormant annealing slot globally when any profile needs it, and gate its
    # hooks per population rather than adding/removing tuple entries locally.
    plugins = options.plugins
    if !any(p -> p isa SimulatedAnnealingPlugin, plugins) &&
        any(f -> get(f, :annealing, annealing), values(fields))
        plugins = (SimulatedAnnealingPlugin(; alpha), plugins...)
    end
    mutations = copy(options.mutations)
    for (key, kind) in WEIGHT_TYPES
        if !any(pair -> first(pair) isa kind, mutations) &&
            any(f -> get(f, key, 0.0) > 0, values(fields))
            push!(mutations, kind() => 0.0)
        end
    end
    base = (; mutations, plugins, operators=options.operators,
        operator_affinity=options.operator_affinity, annealing, alpha=Float64(alpha),
        (key => getproperty(options, key) for key in SCALAR_FIELDS if key ∉ (:annealing, :alpha))...)
    global_values = resolve_values(base, Dict{Symbol,Any}(), operator_affinity_overrides)
    resolved = Dict(p.name => resolve_values(base, get(fields, p.name, Dict{Symbol,Any}()), operator_affinity_overrides)
        for p in options.population_profiles)
    all(v -> v == global_values, values(resolved)) && return options
    return ProfileSearchOptions(options, global_values, resolved)
end

function apply_profile_search_controls(options::AbstractOptions, profile::IslandProfile)
    container = options.profile_search_controls
    return EffectiveProfileSearchOptions(options, container.resolved[profile.name])
end
specialized_options(o::ProfileSearchOptions) =
    ProfileSearchOptions(specialized_options(o.base), o.global_values, o.resolved)
specialized_options(o::EffectiveProfileSearchOptions) =
    EffectiveProfileSearchOptions(specialized_options(o.base), o.values)

function check_warm_start_compatibility(old::ProfileSearchOptions, new::ProfileSearchOptions)
    old.resolved == new.resolved && old.global_values == new.global_values ||
        throw(WarmStartIncompatibleError([:profile_search_controls]))
    return check_warm_start_compatibility(old.base, new.base)
end
check_warm_start_compatibility(::ProfileSearchOptions, ::AbstractOptions) =
    throw(WarmStartIncompatibleError([:profile_search_controls]))
check_warm_start_compatibility(::AbstractOptions, ::ProfileSearchOptions) =
    throw(WarmStartIncompatibleError([:profile_search_controls]))
for T in (ExponentOptions, FeatureScopeOptions)
    @eval check_warm_start_compatibility(::ProfileSearchOptions, ::$T) =
        throw(WarmStartIncompatibleError([:profile_search_controls]))
    @eval check_warm_start_compatibility(::$T, ::ProfileSearchOptions) =
        throw(WarmStartIncompatibleError([:profile_search_controls]))
end

end
