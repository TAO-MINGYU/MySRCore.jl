# Modified from SymbolicRegression.jl 2.0.0-beta.8 for MySRCore.
module OptionsStructModule

using DispatchDoctor: @unstable
using Random: AbstractRNG, rand
using Optim: Optim
using DynamicExpressions:
    AbstractOperatorEnum, AbstractExpressionNode, AbstractExpression, OperatorEnum, get_tree
using LossFunctions: SupervisedLoss

using ..ExponentPolicyModule: ExponentPolicy
import ..ExponentPolicyModule: exponent_policy

using ..DatasetModule: Dataset, batch
using ..MutationsModule: AbstractMutation
using ..CrossoversModule: AbstractCrossover

"""
    IslandProfile(; name, operator_affinity=nothing, feature_affinity=nothing)

A user-named population profile with independent operator and feature replacement
priors. Names never select built-in preferences. Optional per-profile search
controls are attached through `with_profile_search_controls`; objectives and
expression constraints remain global.
"""
struct IslandProfile
    name::Symbol
    operator_affinity::Union{Nothing,Vector{Matrix{Float64}}}
    feature_affinity::Union{Nothing,Matrix{Float64}}
end

function IslandProfile(; name::Union{Symbol,AbstractString}, operator_affinity=nothing,
    feature_affinity=nothing)
    isempty(strip(string(name))) && throw(ArgumentError("Profile name must be nonempty."))
    affinity = if operator_affinity === nothing
        nothing
    else
        matrices = Matrix{Float64}[]
        for matrix in operator_affinity
            matrix isa AbstractMatrix ||
                throw(ArgumentError("Each operator affinity entry must be a matrix."))
            push!(matrices, Matrix{Float64}(matrix))
        end
        matrices
    end
    feature = if feature_affinity === nothing
        nothing
    else
        feature_affinity isa AbstractMatrix{<:Real} ||
            throw(ArgumentError("Profile feature_affinity must be a real matrix."))
        matrix = Matrix{Float64}(feature_affinity)
        size(matrix, 1) == size(matrix, 2) && size(matrix, 1) > 0 ||
            throw(ArgumentError("Profile feature_affinity must be a nonempty square matrix."))
        all(w -> isfinite(w) && w >= 0, matrix) ||
            throw(ArgumentError("Profile feature_affinity must be finite and nonnegative."))
        matrix
    end
    return IslandProfile(Symbol(name), affinity, feature)
end

Base.:(==)(a::IslandProfile, b::IslandProfile) =
    a.name == b.name && a.operator_affinity == b.operator_affinity &&
    a.feature_affinity == b.feature_affinity
Base.isequal(a::IslandProfile, b::IslandProfile) =
    isequal(a.name, b.name) && isequal(a.operator_affinity, b.operator_affinity) &&
    isequal(a.feature_affinity, b.feature_affinity)
Base.hash(profile::IslandProfile, h::UInt) =
    hash((profile.name, profile.operator_affinity, profile.feature_affinity), h)

"""
    PopulationProfileGroup(profile, share)

Describe the fraction of populations assigned to one `IslandProfile`.  The
`share` values are normalized into concrete population counts by `Options`.
"""
struct PopulationProfileGroup
    profile::IslandProfile
    share::Float64
    function PopulationProfileGroup(profile::IslandProfile, share::Real)
        normalized_share = Float64(share)
        isfinite(normalized_share) && normalized_share > 0 ||
            throw(ArgumentError("population profile group share must be finite and positive."))
        return new(profile, normalized_share)
    end
end

PopulationProfileGroup(profile::IslandProfile; share::Real) =
    PopulationProfileGroup(profile, share)

Base.:(==)(a::PopulationProfileGroup, b::PopulationProfileGroup) =
    a.share == b.share && a.profile == b.profile
Base.isequal(a::PopulationProfileGroup, b::PopulationProfileGroup) =
    isequal(a.share, b.share) && isequal(a.profile, b.profile)
Base.hash(group::PopulationProfileGroup, h::UInt) = hash((group.profile, group.share), h)

"""
This struct defines how complexity is calculated.

# Fields
- `use`: Shortcut indicating whether we use custom complexities,
    or just use 1 for everything.
- `op_complexities`: Tuple of vectors, where each vector contains
    the complexities for operators of that degree.
- `variable_complexity`: Complexity of using a variable.
- `constant_complexity`: Complexity of using a constant.
"""
struct ComplexityMapping{T<:Real,VC<:Union{T,AbstractVector{T}},D}
    use::Bool
    op_complexities::NTuple{D,Vector{T}}
    variable_complexity::VC
    constant_complexity::T
end

Base.eltype(::ComplexityMapping{T}) where {T} = T

function Base.:(==)(a::ComplexityMapping, b::ComplexityMapping)
    return a.use == b.use &&
           a.op_complexities == b.op_complexities &&
           a.variable_complexity == b.variable_complexity &&
           a.constant_complexity == b.constant_complexity
end

"""Promote type when defining complexity mapping."""
function ComplexityMapping(;
    op_complexities::Tuple{Vararg{Vector,D}},
    variable_complexity::Union{T2,AbstractVector{T2}},
    constant_complexity::T3,
) where {T2<:Real,T3<:Real,D}
    T = promote_type(map(eltype, op_complexities)..., T2, T3)
    vc = map(T, variable_complexity)
    return ComplexityMapping{T,typeof(vc),D}(
        true, map(Base.Fix1(map, T), op_complexities), vc, T(constant_complexity)
    )
end

function ComplexityMapping(::Nothing, ::Nothing, ::Nothing, operators::Tuple)
    # If no customization provided, then we simply
    # turn off the complexity mapping
    use = false
    return ComplexityMapping{Int,Int,length(operators)}(
        use, ntuple(i -> Int[], Val(length(operators))), 0, 0
    )
end

function ComplexityMapping(
    complexity_of_operators,
    complexity_of_variables,
    complexity_of_constants,
    operators::Tuple,
)
    _complexity_of_operators = if complexity_of_operators === nothing
        Dict{Any,Int64}()
    else
        # Convert to dict:
        Dict(complexity_of_operators)
    end

    VAR_T = if (complexity_of_variables !== nothing)
        if complexity_of_variables isa AbstractVector
            eltype(complexity_of_variables)
        else
            typeof(complexity_of_variables)
        end
    else
        Int
    end
    CONST_T = if (complexity_of_constants !== nothing)
        typeof(complexity_of_constants)
    else
        Int
    end
    OP_T = eltype(_complexity_of_operators).parameters[2]

    T = promote_type(VAR_T, CONST_T, OP_T)

    # Build operator complexities for each degree as vectors
    op_complexities = ntuple(
        i -> T[get(_complexity_of_operators, op, one(T)) for op in operators[i]],
        Val(length(operators)),
    )

    variable_complexity = if complexity_of_variables !== nothing
        map(T, complexity_of_variables)
    else
        one(T)
    end
    constant_complexity = if complexity_of_constants !== nothing
        map(T, complexity_of_constants)
    else
        one(T)
    end

    return ComplexityMapping(; op_complexities, variable_complexity, constant_complexity)
end

"""
Controls level of specialization we compile into `Options`.

Overload if needed for custom expression types.
"""
function operator_specialization(
    ::Type{O}, ::Type{<:AbstractExpression}
) where {O<:AbstractOperatorEnum}
    return O
end
@unstable operator_specialization(::Type{<:OperatorEnum}, ::Type{<:AbstractExpression}) =
    OperatorEnum

"""
    AbstractOptions

An abstract type that stores all search hyperparameters for SymbolicRegression.jl.
The standard implementation is [`Options`](@ref).

You may wish to create a new subtypes of `AbstractOptions` to override certain functions
or create new behavior. Ensure that this new type has all properties of [`Options`](@ref).

For example, if we have new options that we want to add to `Options`:

```julia
Base.@kwdef struct MyNewOptions
    a::Float64 = 1.0
    b::Int = 3
end
```

we can create a combined options type that forwards properties to each corresponding type:

```julia
struct MyOptions{O<:SymbolicRegression.Options} <: SymbolicRegression.AbstractOptions
    new_options::MyNewOptions
    sr_options::O
end
const NEW_OPTIONS_KEYS = fieldnames(MyNewOptions)

# Constructor with both sets of parameters:
function MyOptions(; kws...)
    new_options_keys = filter(k -> k in NEW_OPTIONS_KEYS, keys(kws))
    new_options = MyNewOptions(; NamedTuple(new_options_keys .=> Tuple(kws[k] for k in new_options_keys))...)
    sr_options_keys = filter(k -> !(k in NEW_OPTIONS_KEYS), keys(kws))
    sr_options = SymbolicRegression.Options(; NamedTuple(sr_options_keys .=> Tuple(kws[k] for k in sr_options_keys))...)
    return MyOptions(new_options, sr_options)
end

# Make all `Options` available while also making `new_options` accessible
function Base.getproperty(options::MyOptions, k::Symbol)
    if k in NEW_OPTIONS_KEYS
        return getproperty(getfield(options, :new_options), k)
    else
        return getproperty(getfield(options, :sr_options), k)
    end
end

Base.propertynames(options::MyOptions) = (NEW_OPTIONS_KEYS..., fieldnames(SymbolicRegression.Options)...)
```

which would let you access `a` and `b` from `MyOptions` objects, as well as making
all properties of `Options` available for internal methods in SymbolicRegression.jl
"""
abstract type AbstractOptions end

"""Validate survival at construction and when restored options reenter search."""
function validate_survival_strategy(strategy)
    if strategy === :competitive_age_fitness
        throw(ArgumentError(
            "`survival_strategy=:competitive_age_fitness` has been removed. " *
            "Choose `:regularized_evolution` or `:age_fitness_pareto` and start a new search.",
        ))
    end
    strategy in (:regularized_evolution, :age_fitness_pareto) || throw(ArgumentError(
        "`survival_strategy` must be `:regularized_evolution` or `:age_fitness_pareto`.",
    ))
    return nothing
end

struct Options{
    CM<:Union{ComplexityMapping,Function},
    OP<:AbstractOperatorEnum,
    NOPS<:Tuple,
    OP_CONSTRAINTS<:Tuple{Vararg{Vector{<:Union{Int,Tuple{Vararg{Int}}}}}},
    N<:AbstractExpressionNode,
    E<:AbstractExpression,
    EO<:NamedTuple,
    PT<:Tuple,
    PM,
    _turbo,
    _bumper,
    _return_state,
    AD,
    print_precision,
    _use_tracing,
    B<:Union{Bool,Symbol},
    BS<:Union{Nothing,Int},
} <: AbstractOptions
    operators::OP
    op_constraints::OP_CONSTRAINTS
    nested_constraints::Union{Vector{Tuple{Int,Int,Vector{Tuple{Int,Int,Int}}}},Nothing}
    complexity_mapping::CM
    tournament_selection_n::Int
    tournament_selection_p::Float64
    parent_selection::Symbol
    # Epsilon-lexicase uses adaptive MAD by default. A numeric epsilon is an
    # optional floor for the MAD threshold (or the scale for other modes).
    epsilon::Union{Nothing,Float64}
    epsilon_mode::Symbol
    survival_strategy::Symbol
    parsimony::Float64
    # MySR formula type controls the dimensional contract.
    formula_type::Symbol
    # Static destination affinity for point mutation.
    mutation_affinity::Symbol
    mutation_affinity_strength::Float64
    mutation_affinity_exploration::Float64
    operator_affinity::Vector{Matrix{Float64}}
    feature_affinity::Union{Nothing,Matrix{Float64}}
    maxsize::Int
    maxdepth::Int
    turbo::Val{_turbo}
    bumper::Val{_bumper}
    migration::Bool
    hof_migration::Bool
    migration_policy::Symbol
    should_simplify::Bool
    should_optimize_constants::Bool
    # Refine newly generated children before the evolutionary acceptance gate.
    # `:safe` uses a bounded optimizer and semantics-preserving simplification;
    # `:thorough` uses the configured optimizer budget; `:none` preserves the
    # historical evaluate-then-optimize timing.
    child_refinement::Symbol
    output_directory::Union{String,Nothing}
    populations::Int
    population_profiles::Union{Nothing,Vector{IslandProfile}}
    population_profile_groups::Union{Nothing,Vector{PopulationProfileGroup}}
    perturbation_factor::Float64
    batching::B
    batch_size::BS
    # Optional local surrogate gate for candidate cost evaluations.
    surrogate_enabled::Bool
    surrogate_model::Symbol
    surrogate_warmup_evals::Int
    surrogate_true_eval_fraction::Float64
    surrogate_exploration_fraction::Float64
    surrogate_uncertainty_scale::Float64
    surrogate_reject_margin::Float64
    surrogate_probe_size::Int
    surrogate_neighbors::Int
    surrogate_max_samples::Int
    mutations::Vector{Pair{AbstractMutation,Float64}}
    crossovers::Vector{Pair{AbstractCrossover,Float64}}
    crossover_probability::Float64
    warmup_maxsize_by::Float64
    use_frequency::Bool
    use_frequency_in_tournament::Bool
    adaptive_parsimony_scaling::Float64
    population_size::Int
    ncycles_per_iteration::Int
    fraction_replaced::Float64
    fraction_replaced_hof::Float64
    fraction_replaced_guesses::Float64
    rnn_gpsr_seeding::Bool
    rnn_gpsr_seed_fraction::Float64
    rnn_gpsr_candidate_count::Int
    rnn_gpsr_proposal_count::Int
    rnn_gpsr_populations::Int
    rnn_gpsr_population_size::Int
    rnn_gpsr_niterations::Int
    rnn_gpsr_ncycles_per_iteration::Int
    rnn_gpsr_cycles::Int
    rnn_gpsr_rounds::Int
    rnn_gpsr_feedback_fraction::Float64
    rnn_gpsr_quality_gate::Bool
    rnn_gpsr_maxsize::Int
    topn::Int
    verbosity::Union{Int,Nothing}
    v_print_precision::Val{print_precision}
    save_to_file::Bool
    probability_negate_constant::Float64
    nops::NOPS
    seed::Union{Int,Nothing}
    elementwise_loss::Union{SupervisedLoss,Function}
    loss_function::Union{Nothing,Function}
    loss_function_expression::Union{Nothing,Function}
    loss_scale::Symbol
    loss_preset::Symbol
    uncertainty_mode::Symbol
    robust_delta::Float64
    student_nu::Float64
    node_type::Type{N}
    expression_type::Type{E}
    expression_options::EO
    progress::Union{Bool,Nothing}
    terminal_width::Union{Int,Nothing}
    optimizer_algorithm::Optim.AbstractOptimizer
    optimizer_probability::Float64
    optimizer_nrestarts::Int
    optimizer_options::Optim.Options
    autodiff_backend::AD
    tracing_file::String
    prob_pick_first::Float64
    early_stop_condition::Union{Function,Nothing}
    return_state::Val{_return_state}
    timeout_in_seconds::Union{Float64,Nothing}
    max_evals::Union{Int,Nothing}
    input_stream::IO
    skip_mutation_failures::Bool
    deterministic::Bool
    define_helper_functions::Bool
    use_tracing::Val{_use_tracing}
    popmember_type::Type{PM}
    plugins::PT
end

const SEARCH_SURROGATE_DEFAULTS = (
    surrogate_stages=(:offspring,), surrogate_parent_mode=:current_surrogate,
    surrogate_parent_max_samples=128, surrogate_parent_max_bytes=67108864,
)

"""Additional surrogate stages around the unchanged legacy Options layout."""
struct SearchSurrogateOptions{O<:AbstractOptions,V} <: AbstractOptions
    base::O
    surrogate_controls::V
end
@inline Base.hasproperty(o::SearchSurrogateOptions, key::Symbol) =
    hasfield(typeof(o), key) || haskey(getfield(o, :surrogate_controls), key) ||
    hasproperty(getfield(o, :base), key)
@inline function Base.getproperty(o::SearchSurrogateOptions, key::Symbol)
    key in (:base, :surrogate_controls) && return getfield(o, key)
    controls = getfield(o, :surrogate_controls)
    hasproperty(controls, key) && return getproperty(controls, key)
    return getproperty(getfield(o, :base), key)
end
Base.propertynames(o::SearchSurrogateOptions; private=false) =
    (:base, :surrogate_controls, keys(o.surrogate_controls)..., propertynames(o.base)...)
Base.propertynames(o::SearchSurrogateOptions, private::Bool) = propertynames(o; private)
exponent_policy(o::SearchSurrogateOptions) = exponent_policy(o.base)
specialized_options(o::SearchSurrogateOptions) =
    SearchSurrogateOptions(specialized_options(o.base), o.surrogate_controls)

"""Attach a complete surrogate-stage configuration.

Reattaching to this view replaces its controls; omitted controls use defaults.
"""
function with_search_surrogate(options::AbstractOptions;
    surrogate_stages=(:offspring,), surrogate_parent_mode=:current_surrogate,
    surrogate_parent_max_samples=128, surrogate_parent_max_bytes=67108864,
)
    surrogate_stages isa Union{Tuple,AbstractVector} ||
        throw(ArgumentError("surrogate_stages must be a nonempty tuple/vector of stage symbols."))
    !isempty(surrogate_stages) && all(s -> s in (:offspring, :parent, :refinement), surrogate_stages) ||
        throw(ArgumentError("surrogate_stages allows :offspring, :parent, or standalone :refinement."))
    length(unique(surrogate_stages)) == length(surrogate_stages) ||
        throw(ArgumentError("surrogate_stages must not contain duplicates."))
    :refinement in surrogate_stages && length(surrogate_stages) != 1 &&
        throw(ArgumentError(":refinement must be used alone."))
    stages = Tuple(s for s in (:offspring, :parent, :refinement) if s in surrogate_stages)
    surrogate_parent_mode in (:current_surrogate, :current_exact) ||
        throw(ArgumentError("surrogate_parent_mode must be :current_surrogate or :current_exact."))
    for (name, value) in ((:surrogate_parent_max_samples, surrogate_parent_max_samples),
        (:surrogate_parent_max_bytes, surrogate_parent_max_bytes))
        value isa Integer && !(value isa Bool) && value > 0 && value <= typemax(Int) ||
            throw(ArgumentError("$name must be a positive integer fitting Int."))
    end
    controls = (; surrogate_stages=stages, surrogate_parent_mode,
        surrogate_parent_max_samples=Int(surrogate_parent_max_samples),
        surrogate_parent_max_bytes=Int(surrogate_parent_max_bytes))
    # Inactive parent controls must not alter offspring context fingerprints or
    # the default serialized layout. Python retains the caller configuration.
    (!options.surrogate_enabled || stages == (:offspring,)) && return options
    controls == SEARCH_SURROGATE_DEFAULTS && return options
    return SearchSurrogateOptions(options, controls)
end
with_search_surrogate(options::SearchSurrogateOptions; kwargs...) =
    with_search_surrogate(options.base; kwargs...)

"""Opt-in exponent constraints without changing the serialized legacy Options layout."""
struct ExponentOptions{O<:AbstractOptions} <: AbstractOptions
    base::O
    exponent_policy::ExponentPolicy
end

@inline function Base.getproperty(options::ExponentOptions, key::Symbol)
    key === :base && return getfield(options, :base)
    key === :exponent_policy && return getfield(options, :exponent_policy)
    return getproperty(getfield(options, :base), key)
end
Base.propertynames(options::ExponentOptions; private::Bool=false) =
    (propertynames(options.base)..., :exponent_policy)
Base.propertynames(options::ExponentOptions, private::Bool) = propertynames(options; private)
exponent_policy(::Options) = nothing
exponent_policy(options::ExponentOptions) = getfield(options, :exponent_policy)

"""RNN policy configuration composed around the unchanged serialized Options layout."""
struct RNNSeedOptions{O<:AbstractOptions,V} <: AbstractOptions
    base::O
    rnn_seed_controls::V
end
@inline Base.hasproperty(o::RNNSeedOptions, key::Symbol) =
    hasfield(typeof(o), key) || haskey(getfield(o, :rnn_seed_controls), key) ||
    hasproperty(getfield(o, :base), key)
@inline function Base.getproperty(o::RNNSeedOptions, key::Symbol)
    key in (:base, :rnn_seed_controls) && return getfield(o, key)
    v = getfield(o, :rnn_seed_controls)
    hasproperty(v, key) && return getproperty(v, key)
    return getproperty(getfield(o, :base), key)
end
Base.propertynames(o::RNNSeedOptions; private=false) =
    (:base, :rnn_seed_controls, keys(o.rnn_seed_controls)..., propertynames(o.base)...)
Base.propertynames(o::RNNSeedOptions, private::Bool) = propertynames(o; private)
exponent_policy(o::RNNSeedOptions) = exponent_policy(o.base)
specialized_options(o::RNNSeedOptions) = RNNSeedOptions(specialized_options(o.base), o.rnn_seed_controls)

"""Frozen input provenance and population-local feature visibility without changing Options layout."""
struct FeatureScopeOptions{O<:AbstractOptions} <: AbstractOptions
    base::O
    raw_feature_indices::Vector{Int}
    profile_feature_masks::Dict{Symbol,BitVector}
    afe_profile::Union{Nothing,Symbol}
end
# The scope view advertises its three public controls and its base's properties.
@inline Base.hasproperty(o::FeatureScopeOptions, key::Symbol) =
    key in (:raw_feature_indices, :profile_feature_masks, :afe_profile) ||
    hasproperty(getfield(o, :base), key)
@inline function Base.getproperty(options::FeatureScopeOptions, key::Symbol)
    key in (:base, :raw_feature_indices, :profile_feature_masks, :afe_profile) && return getfield(options, key)
    return getproperty(getfield(options, :base), key)
end
Base.propertynames(options::FeatureScopeOptions; private::Bool=false) =
    (propertynames(options.base)..., :raw_feature_indices, :profile_feature_masks, :afe_profile)
Base.propertynames(options::FeatureScopeOptions, private::Bool) = propertynames(options; private)
exponent_policy(options::FeatureScopeOptions) = exponent_policy(options.base)

"""An explicit variable prior without changing the base Options layout."""
struct FeatureSamplingOptions{O<:AbstractOptions} <: AbstractOptions
    base::O
    feature_sampling_weights::Vector{Float64}
end
function Base.getproperty(options::FeatureSamplingOptions, key::Symbol)
    key in (:base, :feature_sampling_weights) && return getfield(options, key)
    return getproperty(getfield(options, :base), key)
end
Base.propertynames(options::FeatureSamplingOptions; private::Bool=false) =
    (propertynames(options.base)..., :feature_sampling_weights)
Base.propertynames(options::FeatureSamplingOptions, private::Bool) = propertynames(options; private)
exponent_policy(options::FeatureSamplingOptions) = exponent_policy(options.base)

function with_feature_sampling(options::AbstractOptions, weights::AbstractVector{<:Real})
    values = Vector{Float64}(weights)
    !isempty(values) && all(w -> isfinite(w) && w > 0, values) ||
        throw(ArgumentError("Feature sampling weights must be finite and strictly positive."))
    values ./= maximum(values)
    values ./= sum(values)
    all(>(0), values) || throw(ArgumentError("Feature sampling weights have an unrepresentable range."))
    base = options isa FeatureSamplingOptions ? options.base : options
    return FeatureSamplingOptions(base, values)
end
with_feature_sampling(options::AbstractOptions, ::Nothing) =
    options isa FeatureSamplingOptions ? options.base : options

# Explicit relevance fallbacks retain the prior view's type without a prior.
function _with_uniform_feature_sampling_view(options::AbstractOptions)
    base = options isa FeatureSamplingOptions ? options.base : options
    return FeatureSamplingOptions(base, Float64[])
end

# Normalize only the outer no-prior representation for the existing checker.
_feature_sampling_compatibility_view(options::AbstractOptions) = options
_feature_sampling_compatibility_view(options::FeatureSamplingOptions) =
    isempty(options.feature_sampling_weights) ? options.base : options

function feature_sampling_weights(options, nfeatures::Int)
    hasproperty(options, :feature_sampling_weights) || return nothing
    weights = options.feature_sampling_weights
    isempty(weights) && return nothing
    length(weights) == nfeatures ||
        throw(DimensionMismatch("Feature sampling weights must match the input feature count."))
    return weights
end

function sample_feature_target(rng::AbstractRNG, targets, options, nfeatures::Int)
    weights = feature_sampling_weights(options, nfeatures)
    weights === nothing && return rand(rng, targets)
    total = sum(feature -> weights[feature], targets)
    threshold = rand(rng) * total
    for feature in targets
        threshold -= weights[feature]
        threshold < 0 && return feature
    end
    return last(targets)
end

function allowed_feature_indices(options::AbstractOptions, nfeatures::Int)
    allowed = hasproperty(options, :allowed_features) ? options.allowed_features : nothing
    return allowed === nothing ? (1:nfeatures) : filter(i -> i <= nfeatures, allowed)
end
function feature_allowed(options, feature::Integer)
    allowed = hasproperty(options, :allowed_features) ? options.allowed_features : nothing
    return allowed === nothing || feature in allowed
end
is_feature_leaf(node) = node.degree == 0 && !node.constant &&
    !(hasproperty(node, :is_parameter) && node.is_parameter)
function feature_scope_valid(tree, options)
    hasproperty(options, :allowed_features) && options.allowed_features !== nothing || return true
    return all(node -> !is_feature_leaf(node) || feature_allowed(options, node.feature), get_tree(tree))
end

@inline function use_batching(options::AbstractOptions, dataset::Dataset)
    return options.batching === true || (
        options.batching === :auto &&
        dataset.n > 1000 &&
        hasmethod(batch, Tuple{typeof(dataset),Int})
    )
end

@inline function get_batch_size(options::AbstractOptions, n::Integer)
    options.batch_size !== nothing && return min(options.batch_size, n)
    n <= 1000 && return n
    n < 5000 && return 128
    n < 50000 && return 256
    return 512
end

@inline function batching_required(options::AbstractOptions, dataset::Dataset)
    return use_batching(options, dataset) && get_batch_size(options, dataset.n) < dataset.n
end

function Base.print(io::IO, @nospecialize(options::Options))
    return print(
        io,
        "Options(" *
        "operators=$(options.operators), "
        # Fill in remaining fields automatically:
        *
        join(
            [
                if fieldname in
                    (:optimizer_algorithm, :optimizer_options, :plugins, :backsolve)
                    "$(fieldname)=..."
                else
                    "$(fieldname)=$(getfield(options, fieldname))"
                end for
                fieldname in fieldnames(Options) if fieldname ∉ [:operators, :nuna, :nbin]
            ],
            ", ",
        ) *
        ")",
    )
end
function Base.show(io::IO, ::MIME"text/plain", @nospecialize(options::Options))
    return Base.print(io, options)
end

specialized_options(options::AbstractOptions) = options
specialized_options(options::ExponentOptions) =
    ExponentOptions(specialized_options(options.base), options.exponent_policy)
specialized_options(options::FeatureScopeOptions) = FeatureScopeOptions(
    specialized_options(options.base), copy(options.raw_feature_indices), deepcopy(options.profile_feature_masks), options.afe_profile
)
specialized_options(options::FeatureSamplingOptions) = FeatureSamplingOptions(
    specialized_options(options.base), copy(options.feature_sampling_weights)
)
@unstable function specialized_options(options::Options)
    return _specialized_options(options, options.operators)
end

"""Return the normalized dimensional policy for an options object."""
@inline function dimension_policy(options::AbstractOptions)::Symbol
    formula_type = getproperty(options, :formula_type)
    formula_type === :empirical && return :ignore
    formula_type === :theoretical && return :strict
    formula_type === :semi_theoretical && return :compatible
    throw(ArgumentError("Unsupported formula_type: $(formula_type)"))
end
@generated function _specialized_options(
    options::O, operators::OP
) where {O<:Options,OP<:AbstractOperatorEnum}
    # Return an options struct with concrete operators
    type_parameters = O.parameters
    fields = Any[:(getfield(options, $(QuoteNode(k)))) for k in fieldnames(O)]
    quote
        Options{$(type_parameters[1]),$(OP),$(type_parameters[3:end]...)}($(fields...))
    end
end

struct WarmStartIncompatibleError <: Exception
    fields::Vector{Symbol}
end

function Base.showerror(io::IO, e::WarmStartIncompatibleError)
    print(io, "Warm start incompatible due to changed field(s): ")
    join(io, e.fields, ", ")
    return print(io, ". Use `fit!(mach, force=true)` to restart training.")
end

_peel_warm_start_sampling_views(options::AbstractOptions) = options
_peel_warm_start_sampling_views(options::FeatureSamplingOptions) =
    _peel_warm_start_sampling_views(options.base)

function check_warm_start_compatibility(old::AbstractOptions, new::AbstractOptions)
    old_generation = hasproperty(old, :operator_generation_controls) ? old.operator_generation_controls : nothing
    new_generation = hasproperty(new, :operator_generation_controls) ? new.operator_generation_controls : nothing
    isequal(old_generation, new_generation) || throw(WarmStartIncompatibleError([:operator_generation]))
    old_weights = hasproperty(old, :feature_sampling_weights) ? old.feature_sampling_weights : nothing
    new_weights = hasproperty(new, :feature_sampling_weights) ? new.feature_sampling_weights : nothing
    isequal(old_weights, new_weights) || throw(WarmStartIncompatibleError([:feature_sampling]))
    # Peel only the sampling views checked above, then let the remaining
    # wrappers enforce their own contracts before reaching base Options.
    old_base = _peel_warm_start_sampling_views(old)
    new_base = _peel_warm_start_sampling_views(new)
    if old_base !== old || new_base !== new
        return check_warm_start_compatibility(old_base, new_base)
    end
    return nothing
end
function check_warm_start_compatibility(old::FeatureSamplingOptions, new::FeatureSamplingOptions)
    isequal(old.feature_sampling_weights, new.feature_sampling_weights) ||
        throw(WarmStartIncompatibleError([:feature_sampling]))
    return check_warm_start_compatibility(old.base, new.base)
end

function check_warm_start_compatibility(old_options::Options, new_options::Options)
    incompatible_fields = (
        :operators,
        :op_constraints,
        :nested_constraints,
        :complexity_mapping,
        :parent_selection,
        :epsilon,
        :epsilon_mode,
        :survival_strategy,
        :formula_type,
        :mutation_affinity,
        :mutation_affinity_strength,
        :mutation_affinity_exploration,
        :operator_affinity,
        :feature_affinity,
        :migration_policy,
        :maxsize,
        :maxdepth,
        :populations,
        :population_profiles,
        :population_profile_groups,
        :population_size,
        :rnn_gpsr_seeding,
        :rnn_gpsr_seed_fraction,
        :rnn_gpsr_candidate_count,
        :rnn_gpsr_proposal_count,
        :rnn_gpsr_populations,
        :rnn_gpsr_population_size,
        :rnn_gpsr_niterations,
        :rnn_gpsr_ncycles_per_iteration,
        :rnn_gpsr_cycles,
        :rnn_gpsr_rounds,
        :rnn_gpsr_feedback_fraction,
        :rnn_gpsr_quality_gate,
        :rnn_gpsr_maxsize,
        :surrogate_enabled,
        :surrogate_model,
        :surrogate_warmup_evals,
        :surrogate_true_eval_fraction,
        :surrogate_exploration_fraction,
        :surrogate_uncertainty_scale,
        :surrogate_reject_margin,
        :surrogate_probe_size,
        :surrogate_neighbors,
        :surrogate_max_samples,
        :elementwise_loss,
        :loss_function,
        :loss_function_expression,
        :loss_scale,
        :loss_preset,
        :uncertainty_mode,
        :robust_delta,
        :student_nu,
        :child_refinement,
        :node_type,
        :expression_type,
        :expression_options,
    )

    changed = [
        f for f in incompatible_fields if
        getproperty(old_options, f) != getproperty(new_options, f)
    ]
    isempty(changed) || throw(WarmStartIncompatibleError(changed))
    return nothing
end

function check_warm_start_compatibility(old::ExponentOptions, new::ExponentOptions)
    old.exponent_policy == new.exponent_policy || throw(WarmStartIncompatibleError([:exponent_policy]))
    return check_warm_start_compatibility(old.base, new.base)
end
check_warm_start_compatibility(::ExponentOptions, ::AbstractOptions) =
    throw(WarmStartIncompatibleError([:exponent_policy]))
check_warm_start_compatibility(::AbstractOptions, ::ExponentOptions) =
    throw(WarmStartIncompatibleError([:exponent_policy]))

function check_warm_start_compatibility(old::FeatureScopeOptions, new::FeatureScopeOptions)
    old.raw_feature_indices == new.raw_feature_indices && old.profile_feature_masks == new.profile_feature_masks && old.afe_profile == new.afe_profile ||
        throw(WarmStartIncompatibleError([:feature_scope]))
    return check_warm_start_compatibility(old.base, new.base)
end
check_warm_start_compatibility(::FeatureScopeOptions, ::AbstractOptions) =
    throw(WarmStartIncompatibleError([:feature_scope]))
check_warm_start_compatibility(::AbstractOptions, ::FeatureScopeOptions) =
    throw(WarmStartIncompatibleError([:feature_scope]))
check_warm_start_compatibility(::ExponentOptions, ::FeatureScopeOptions) =
    throw(WarmStartIncompatibleError([:feature_scope]))
check_warm_start_compatibility(::FeatureScopeOptions, ::ExponentOptions) =
    throw(WarmStartIncompatibleError([:feature_scope]))

function check_warm_start_compatibility(old::RNNSeedOptions, new::RNNSeedOptions)
    old.rnn_seed_controls == new.rnn_seed_controls || throw(WarmStartIncompatibleError([:rnn_seed_controls]))
    return check_warm_start_compatibility(old.base, new.base)
end
check_warm_start_compatibility(old::RNNSeedOptions, new::Options) =
    old.rnn_gpsr_seed_strategy === :legacy && isempty(old.rnn_profile_controls) ?
        check_warm_start_compatibility(old.base, new) : throw(WarmStartIncompatibleError([:rnn_seed_controls]))
check_warm_start_compatibility(old::Options, new::RNNSeedOptions) =
    new.rnn_gpsr_seed_strategy === :legacy && isempty(new.rnn_profile_controls) ?
        check_warm_start_compatibility(old, new.base) : throw(WarmStartIncompatibleError([:rnn_seed_controls]))
for T in (ExponentOptions, FeatureScopeOptions)
    @eval check_warm_start_compatibility(::RNNSeedOptions, ::$T) = throw(WarmStartIncompatibleError([:rnn_seed_controls]))
    @eval check_warm_start_compatibility(::$T, ::RNNSeedOptions) = throw(WarmStartIncompatibleError([:rnn_seed_controls]))
end

end
