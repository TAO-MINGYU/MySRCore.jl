# Modified from SymbolicRegression.jl 2.0.0-beta.8 for MySRCore.
module CoreModule

function create_expression end

include("Utils.jl")
include("ProgramConstants.jl")
include("Dataset.jl")
include("Mutations.jl")
include("Crossovers.jl")
include("MutationWeights.jl")
include("ExponentPolicy.jl")
include("OptionsStruct.jl")
include("Operators.jl")
include("MutationAffinity.jl")
include("OperatorGeneration.jl")
include("ExpressionSpec.jl")
include("Plugin.jl")
include("Options.jl")
include("PopulationMigration.jl")
include("InterfaceDataTypes.jl")

using .OptionsModule: DEFAULT_PARENT_SELECTION, DEFAULT_SURVIVAL_STRATEGY
using .ProgramConstantsModule: MaybeTrace, TraceType, DATA_TYPE, LOSS_TYPE
using .DatasetModule:
    Dataset,
    BasicDataset,
    SubDataset,
    is_weighted,
    has_dimensions,
    max_features,
    batch,
    get_indices,
    get_full_dataset,
    dataset_fraction
using .MutationWeightsModule: MutationWeights, sample_mutation
using .MutationsModule:
    AbstractMutation,
    ConstantMutation,
    OperatorMutation,
    FeatureMutation,
    SwapOperandsMutation,
    AddNodeMutation,
    InsertNodeMutation,
    DeleteNodeMutation,
    FormConnectionMutation,
    BreakConnectionMutation,
    RotateTreeMutation,
    BacksolveMutation,
    SemanticBackpropMutation,
    SimplifyMutation,
    RandomizeMutation,
    OptimizeMutation,
    DoNothingMutation,
    ConstantMutationContext,
    BUILTIN_MUTATION_TYPES,
    default_mutations
using .CrossoversModule:
    AbstractCrossover,
    SubtreeCrossover,
    SizeMatchedCrossover,
    SemanticSubtreeCrossover,
    BUILTIN_CROSSOVER_TYPES,
    default_crossovers
using .OptionsStructModule:
    AbstractOptions,
    Options,
    IslandProfile,
    PopulationProfileGroup,
    ComplexityMapping,
    specialized_options,
    operator_specialization,
    use_batching,
    get_batch_size,
    batching_required,
    validate_survival_strategy,
    dimension_policy,
    WarmStartIncompatibleError,
    with_feature_sampling,
    check_warm_start_compatibility
using .PopulationMigrationModule:
    ProfiledOptions,
    profiled_options,
    with_feature_scope,
    profile_for_population,
    migration_profile,
    population_profile_indices,
    random_migration_source
using .OperatorsModule:
    get_safe_op,
    plus,
    sub,
    mult,
    square,
    cube,
    pow,
    safe_pow,
    safe_log,
    safe_log2,
    safe_log10,
    safe_log1p,
    safe_sqrt,
    safe_asin,
    safe_acos,
    safe_acosh,
    safe_atanh,
    neg,
    greater,
    less,
    greater_equal,
    less_equal,
    cond,
    relu,
    logical_or,
    logical_and,
    gamma,
    erf,
    erfc,
    atanh_clip
using .MutationAffinityModule:
    build_operator_affinity,
    build_feature_affinity,
    sample_affinity_target
using .OperatorGenerationModule: with_operator_generation
using .ExpressionSpecModule:
    AbstractExpressionSpec,
    ExpressionSpec,
    get_expression_type,
    get_expression_options,
    get_node_type
using .InterfaceDataTypesModule: init_value, sample_value, mutate_value
using .PluginModule:
    AbstractPlugin,
    MutationEvent,
    init_plugin_state,
    init_plugin_states,
    on_search_start!,
    on_search_end!,
    on_generation_end!,
    on_cycle_end!,
    on_mutation_end!,
    init_member,
    tournament_cost_multiplier,
    _tournament_log_penalty,
    mutation_acceptance_multiplier,
    MutationAcceptanceContext,
    fork_plugin_state,
    refresh_worker_plugin_state,
    resolve_init_member,
    MutationStepResult,
    wrap_mutation_step,
    on_cycle_start!,
    prepare_mutation_context,
    condition_mutation!,
    plugin_mutations,
    plugin_crossovers,
    default_adaptive_parsimony_plugin,
    default_simulated_annealing_plugin,
    default_adaptive_mutation_weights_plugin

end
