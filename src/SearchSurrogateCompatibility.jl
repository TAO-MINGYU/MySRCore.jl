module SearchSurrogateCompatibilityModule

using ..CoreModule.OptionsStructModule: AbstractOptions, Options, SearchSurrogateOptions,
    SEARCH_SURROGATE_DEFAULTS, ExponentOptions, FeatureScopeOptions, RNNSeedOptions,
    WarmStartIncompatibleError
using ..ProfileSearchControlsModule: ProfileSearchOptions
using ..SemanticBackpropModule: SemanticOptions
using ..ProfileMigrationModule: ProfileMigrationOptions
import ..CoreModule.OptionsStructModule: check_warm_start_compatibility

function effective_controls(options)
    options.surrogate_enabled || return SEARCH_SURROGATE_DEFAULTS
    controls = hasproperty(options, :surrogate_controls) ? options.surrogate_controls :
        SEARCH_SURROGATE_DEFAULTS
    :parent in controls.surrogate_stages && return controls
    return merge(SEARCH_SURROGATE_DEFAULTS, (; surrogate_stages=controls.surrogate_stages))
end
unwrap(o::SearchSurrogateOptions) = o.base
unwrap(o::AbstractOptions) = o
function check_surrogate_compatibility(old, new)
    effective_controls(old) == effective_controls(new) ||
        throw(WarmStartIncompatibleError([:search_surrogate_stages]))
    return check_warm_start_compatibility(unwrap(old), unwrap(new))
end
check_warm_start_compatibility(old::SearchSurrogateOptions, new::SearchSurrogateOptions) =
    check_surrogate_compatibility(old, new)
check_warm_start_compatibility(old::SearchSurrogateOptions, new::AbstractOptions) =
    check_surrogate_compatibility(old, new)
check_warm_start_compatibility(old::AbstractOptions, new::SearchSurrogateOptions) =
    check_surrogate_compatibility(old, new)
for T in (Options, ExponentOptions, FeatureScopeOptions, RNNSeedOptions,
    ProfileSearchOptions, SemanticOptions, ProfileMigrationOptions)
    @eval check_warm_start_compatibility(old::SearchSurrogateOptions, new::$T) =
        check_surrogate_compatibility(old, new)
    @eval check_warm_start_compatibility(old::$T, new::SearchSurrogateOptions) =
        check_surrogate_compatibility(old, new)
end

end
