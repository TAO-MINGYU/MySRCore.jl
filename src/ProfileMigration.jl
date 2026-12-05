module ProfileMigrationModule

using ..CoreModule: AbstractOptions, IslandProfile, Dataset
using ..CoreModule.OptionsStructModule: ExponentOptions, FeatureScopeOptions, WarmStartIncompatibleError
using ..ProfileSearchControlsModule: ProfileSearchOptions
using ..SemanticBackpropModule: SemanticOptions
import ..CoreModule.OptionsStructModule: specialized_options, check_warm_start_compatibility
import ..CoreModule.ExponentPolicyModule: exponent_policy
import ..CoreModule.DatasetModule: max_features
import ..CoreModule.PopulationMigrationModule: apply_profile_migration_controls

const DEFAULTS = (migration_intra_profile_weight=0.6,migration_inter_profile_weight=0.4)

function migration_weight(value)
    value isa Real && !(value isa Bool) && isfinite(value) && value>=0 ||
        throw(ArgumentError("Migration channel weights must be finite nonnegative real numbers."))
    result=Float64(value)
    isfinite(result) || throw(ArgumentError("Migration channel weights must fit Float64."))
    return result
end

# Preserve the serialized layouts of legacy option/profile types.
struct ProfileMigrationOptions{O<:AbstractOptions,V} <: AbstractOptions
    base::O
    global_values::V
    resolved::Dict{Symbol,V}
end
struct EffectiveProfileMigrationOptions{O<:AbstractOptions,V} <: AbstractOptions
    base::O
    values::V
end
const MigrationView=Union{ProfileMigrationOptions,EffectiveProfileMigrationOptions}
function Base.getproperty(o::ProfileMigrationOptions,key::Symbol)
    key in fieldnames(typeof(o)) && return getfield(o,key)
    key===:profile_migration_controls && return o
    hasproperty(o.global_values,key) && return getproperty(o.global_values,key)
    return getproperty(o.base,key)
end
function Base.getproperty(o::EffectiveProfileMigrationOptions,key::Symbol)
    key in (:base,:values) && return getfield(o,key)
    key===:effective_profile_migration_controls && return true
    hasproperty(o.values,key) && return getproperty(o.values,key)
    return getproperty(o.base,key)
end
Base.propertynames(o::ProfileMigrationOptions;private=false)=
    (:base,:global_values,:resolved,:profile_migration_controls,keys(o.global_values)...,propertynames(o.base)...)
Base.propertynames(o::EffectiveProfileMigrationOptions;private=false)=
    (:base,:values,:effective_profile_migration_controls,keys(o.values)...,propertynames(o.base)...)
Base.propertynames(o::MigrationView,private::Bool)=propertynames(o;private)
exponent_policy(o::MigrationView)=exponent_policy(o.base)
max_features(d::Dataset,o::MigrationView)=max_features(d,o.base)

function with_profile_migration(options::AbstractOptions;
    migration_intra_profile_weight=0.6,migration_inter_profile_weight=0.4,
    profile_controls=Dict())
    globals=(migration_intra_profile_weight=migration_weight(migration_intra_profile_weight),
             migration_inter_profile_weight=migration_weight(migration_inter_profile_weight))
    profiles=options.population_profiles
    names=profiles===nothing ? Set{Symbol}() : Set(p.name for p in profiles)
    resolved=Dict{Symbol,typeof(globals)}(name=>globals for name in names)
    for (name,fields) in profile_controls
        name=Symbol(name)
        name in names || throw(ArgumentError("Unknown migration Profile $name."))
        fields=Dict(Symbol(key)=>value for (key,value) in fields)
        all(key->key in keys(DEFAULTS),keys(fields)) ||
            throw(ArgumentError("Unknown Profile migration field."))
        resolved[name]=NamedTuple{keys(DEFAULTS)}(Tuple(
            get(fields,key,nothing)===nothing ? getproperty(globals,key) : migration_weight(fields[key])
            for key in keys(DEFAULTS)))
    end
    globals==DEFAULTS && all(==(globals),values(resolved)) && return options
    return ProfileMigrationOptions(options,globals,resolved)
end
function apply_profile_migration_controls(options::AbstractOptions,profile::IslandProfile)
    return EffectiveProfileMigrationOptions(options,options.profile_migration_controls.resolved[profile.name])
end
specialized_options(o::ProfileMigrationOptions)=
    ProfileMigrationOptions(specialized_options(o.base),o.global_values,o.resolved)
specialized_options(o::EffectiveProfileMigrationOptions)=
    EffectiveProfileMigrationOptions(specialized_options(o.base),o.values)
function check_warm_start_compatibility(old::ProfileMigrationOptions,new::ProfileMigrationOptions)
    old.global_values==new.global_values && old.resolved==new.resolved ||
        throw(WarmStartIncompatibleError([:profile_migration]))
    return check_warm_start_compatibility(old.base,new.base)
end
check_warm_start_compatibility(::ProfileMigrationOptions,::AbstractOptions)=throw(WarmStartIncompatibleError([:profile_migration]))
check_warm_start_compatibility(::AbstractOptions,::ProfileMigrationOptions)=throw(WarmStartIncompatibleError([:profile_migration]))
for T in (ExponentOptions,FeatureScopeOptions,ProfileSearchOptions,SemanticOptions)
    @eval check_warm_start_compatibility(::ProfileMigrationOptions,::$T)=throw(WarmStartIncompatibleError([:profile_migration]))
    @eval check_warm_start_compatibility(::$T,::ProfileMigrationOptions)=throw(WarmStartIncompatibleError([:profile_migration]))
end

end
