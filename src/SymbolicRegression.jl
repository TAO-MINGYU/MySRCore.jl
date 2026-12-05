# Modified from SymbolicRegression.jl 2.0.0-beta.8 for MySRCore.
module SymbolicRegression

# Types
export Population,
    PopMember,
    SurrogateState,
    SurrogateDecision,
    SurrogateSnapshot,
    SurrogateReport,
    FinalRefinementOptions,
    FinalRefinementLibrary,
    FinalRefinementLibraryEntry,
    FinalRefinementReport,
    FinalRefinementResult,
    HallOfFame,
    Options,
    IslandProfile,
    PopulationProfileGroup,
    OperatorEnum,
    Dataset,
    MutationWeights,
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
    AbstractCrossover,
    SubtreeCrossover,
    SizeMatchedCrossover,
    SemanticSubtreeCrossover,
    with_semantic_backprop,
    ProfiledOptions,
    population_profile_indices,
    random_migration_source,
    AdaptiveParsimonyPlugin,
    AdaptiveMutationWeightsPlugin,
    MutationBurstPlugin,
    SimulatedAnnealingPlugin,
    with_profile_search_controls,
    with_profile_migration,
    with_search_surrogate,
    search_statistics_schema_version,
    Node,
    GraphNode,
    Expression,
    ExpressionSpec,
    TemplateExpression,
    TemplateStructure,
    TemplateExpressionSpec,
    @template_spec,
    ValidVector,
    ComposableExpression,
    NodeSampler,
    AbstractExpression,
    AbstractExpressionNode,
    AbstractExpressionSpec,
    EvalContext,
    EvalOptions,
    SRRegressor,
    MultitargetSRRegressor,
    SRLogger,

    #Functions:
    equation_search,
    finalize_search,
    parent_selection_diagnostic,
    epsilon_lexicase_index,
    DEFAULT_EPSILON,
    DEFAULT_EPSILON_MODE,
    DEFAULT_PARENT_SELECTION,
    DEFAULT_SURVIVAL_STRATEGY,
    age_fitness_pareto_survivor_indices,
    profiled_options,
    with_feature_scope,
    with_feature_sampling,
    with_operator_generation,
    s_r_cycle,
    calculate_pareto_frontier,
    count_nodes,
    compute_complexity,
    dimension_policy,
    DimensionCheckResult,
    infer_dimension_static,
    validate_search_candidate,
    @parse_expression,
    parse_expression,
    @declare_expression_operator,
    print_tree,
    string_tree,
    eval_tree_array,
    eval_diff_tree_array,
    eval_grad_tree_array,
    differentiable_eval_tree_array,
    set_node!,
    copy_node,
    node_to_symbolic,
    symbolic_to_node,
    simplify_tree!,
    tree_mapreduce,
    combine_operators,
    gen_random_tree,
    gen_random_tree_fixed_size,
    gen_random_tree_dimensional,
    @extend_operators,
    get_tree,
    get_contents,
    get_metadata,
    with_contents,
    with_metadata,
    default_mutations,
    plugin_mutations,
    plugin_crossovers,
    surrogate_stats,
    add_final_refinement_term!,
    add_final_refinement_string!,

    #Operators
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
    safe_asin,
    safe_acos,
    safe_acosh,
    safe_atanh,
    safe_sqrt,
    neg,
    greater,
    cond,
    relu,
    logical_or,
    logical_and,

    # special operators
    gamma,
    erf,
    erfc,
    atanh_clip

using Distributed
using Printf: @printf, @sprintf
using Pkg: Pkg
using TOML: parsefile
using Random: seed!, shuffle!, default_rng, MersenneTwister
using Reexport
using ProgressMeter: finish!
using DynamicExpressions:
    Node,
    GraphNode,
    Expression,
    NodeSampler,
    AbstractExpression,
    AbstractExpressionNode,
    ExpressionInterface,
    OperatorEnum,
    GenericOperatorEnum,
    @parse_expression,
    parse_expression,
    @declare_expression_operator,
    copy_node,
    set_node!,
    string_tree,
    print_tree,
    count_nodes,
    get_constants,
    get_scalar_constants,
    set_constants!,
    set_scalar_constants!,
    index_constants,
    NodeIndex,
    eval_tree_array,
    EvalContext,
    differentiable_eval_tree_array,
    eval_diff_tree_array,
    eval_grad_tree_array,
    node_to_symbolic,
    symbolic_to_node,
    combine_operators,
    simplify_tree!,
    tree_mapreduce,
    set_default_variable_names!,
    node_type,
    get_tree,
    get_contents,
    get_metadata,
    with_contents,
    with_metadata
using DynamicExpressions: with_type_parameters
@reexport using LossFunctions:
    MarginLoss,
    DistanceLoss,
    SupervisedLoss,
    ZeroOneLoss,
    LogitMarginLoss,
    PerceptronLoss,
    HingeLoss,
    L1HingeLoss,
    L2HingeLoss,
    SmoothedL1HingeLoss,
    ModifiedHuberLoss,
    L2MarginLoss,
    ExpLoss,
    SigmoidLoss,
    DWDMarginLoss,
    LPDistLoss,
    L1DistLoss,
    L2DistLoss,
    PeriodicLoss,
    HuberLoss,
    EpsilonInsLoss,
    L1EpsilonInsLoss,
    L2EpsilonInsLoss,
    LogitDistLoss,
    QuantileLoss,
    LogCoshLoss
using DynamicDiff: D
using Compat: @compat, Fix

#! format: off
@compat(
    public,
    (
        AbstractOptions, AbstractRuntimeOptions, RuntimeOptions,
        mutate!, condition_mutation_weights!, crossover, CrossoverResult,
        sample_mutation, MutationResult, AbstractPopMember, AbstractSearchState, SearchState,
        LOSS_TYPE, DATA_TYPE, node_type,
        AbstractComposableExpression,
        optimize_constants, get_constants_for_optimization,
        set_constants_for_optimization!, extract_gradient_for_optimization,
        get_optimizable_parameters,
        set_optimizable_parameters!, extract_optimizable_gradient,
        AbstractPlugin, MutationEvent,
        init_plugin_state,
        on_search_start!, on_search_end!,
        on_generation_end!, on_cycle_end!, on_mutation_end!, init_member,
        fork_plugin_state,
    )
)
#! format: on
# ^ We can add new functions here based on requests from users.
# However, I don't want to add many functions without knowing what
# users will actually want to overload.

# https://discourse.julialang.org/t/how-to-find-out-the-version-of-a-package-from-its-module/37755/15
const PACKAGE_VERSION = try
    root = pkgdir(@__MODULE__)
    if root == String
        let project = parsefile(joinpath(root, "Project.toml"))
            VersionNumber(project["version"])
        end
    else
        VersionNumber(0, 0, 0)
    end
catch
    VersionNumber(0, 0, 0)
end

using DispatchDoctor: @stable, @unstable

@stable default_mode = "disable" begin
    include("Utils.jl")
    include("InterfaceDynamicQuantities.jl")
    include("Core.jl")
    include("InterfaceDynamicExpressions.jl")
    include("Complexity.jl")
    include("DimensionalAnalysis.jl")
    include("CheckConstraints.jl")
    include("DimensionGeneration.jl")
    include("InverseFunctions.jl")
    include("EvaluateInverse.jl")
    include("Backsolve.jl")
    include("MutationFunctions.jl")
    include("LossFunctions.jl")
    include("PopMember.jl")
    include("Surrogate.jl")
    include("ParentSurrogate.jl")
    include("ParentSelection.jl")
    include("ConstantOptimization.jl")
    include("ChildOptimization.jl")
    include("Population.jl")
    include("HallOfFame.jl")
    include("Tracing.jl")
    include("ExpressionBuilder.jl")
    include("Mutate.jl")
    include("Crossover.jl")
    include("RegularizedEvolution.jl")
    include("SingleIteration.jl")
    include("PopulationSeeding.jl")
    include("ProgressBars.jl")
    include("Migration.jl")
    include("SearchUtils.jl")
    include("Logging.jl")
    include("ComposableExpression.jl")
    include("TemplateExpression.jl")
    include("TemplateExpressionMacro.jl")
    include("plugins/AdaptiveParsimony.jl")
    include("plugins/AdaptiveMutationWeights.jl")
    include("plugins/MutationBurst.jl")
    include("plugins/SimulatedAnnealing.jl")

    __dispatch_doctor_unsable_test() = Val(rand(1:10))
end

# Final refinement is an opt-in master-side pass. Keep it outside the
# DispatchDoctor include block so its bounded, dynamic proposal loop does not
# affect the compilation of the ordinary worker path.
include("FinalRefinement.jl")
include("StableAffineFinalization.jl")
include("StableRationalFinalization.jl")
include("CompactLinkFinalization.jl")
include("RationalCoordinateOptimization.jl")
include("ProfileSearchControls.jl")
using .ProfileSearchControlsModule: with_profile_search_controls
include("SemanticBackprop.jl")
using .SemanticBackpropModule: with_semantic_backprop
include("ProfileMigration.jl")
using .ProfileMigrationModule: with_profile_migration
include("SearchSurrogateCompatibility.jl")
using .CoreModule.OptionsStructModule: with_search_surrogate

using .CoreModule:
    DATA_TYPE,
    LOSS_TYPE,
    TraceType,
    Dataset,
    BasicDataset,
    use_batching,
    SubDataset,
    AbstractOptions,
    Options,
    DEFAULT_PARENT_SELECTION,
    DEFAULT_SURVIVAL_STRATEGY,
    IslandProfile,
    PopulationProfileGroup,
    ProfiledOptions,
    migration_profile,
    population_profile_indices,
    random_migration_source,
    ComplexityMapping,
    dimension_policy,
    WarmStartIncompatibleError,
    MutationWeights,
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
    default_mutations,
    AbstractCrossover,
    SubtreeCrossover,
    SizeMatchedCrossover,
    default_crossovers,
    SemanticSubtreeCrossover,
    AbstractExpressionSpec,
    ExpressionSpec,
    init_value,
    sample_value,
    mutate_value,
    get_safe_op,
    max_features,
    is_weighted,
    sample_mutation,
    batch,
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
    atanh_clip,
    create_expression,
    has_dimensions,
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
    resolve_init_member,
    tournament_cost_multiplier,
    mutation_acceptance_multiplier,
    MutationAcceptanceContext,
    fork_plugin_state,
    profiled_options,
    profile_for_population,
    with_feature_scope,
    with_feature_sampling,
    with_operator_generation,
    refresh_worker_plugin_state,
    MutationStepResult,
    wrap_mutation_step,
    on_cycle_start!,
    prepare_mutation_context,
    condition_mutation!,
    plugin_mutations,
    plugin_crossovers,
    ConstantMutationContext
using .UtilsModule: is_anonymous_function, strictmap, @ignore
using .ComplexityModule: compute_complexity
using .DimensionalAnalysisModule:
    DimensionCheckResult,
    infer_dimension_static,
    validate_search_candidate,
    dimensional_scale_operator_index,
    wrap_dimensional_scale,
    unwrap_dimensional_scale,
    dimensional_scale_coefficient
using .DimensionGenerationModule: gen_random_tree_dimensional
using .CoreModule.ExponentPolicyModule: validate_exponent_precision
using .CheckConstraintsModule: check_constraints
using .MutationFunctionsModule:
    gen_random_tree, gen_random_tree_fixed_size, random_node, crossover_trees
using .InterfaceDynamicExpressionsModule:
    @extend_operators, require_copy_to_workers, make_example_inputs
using .LossFunctionsModule:
    eval_loss,
    eval_cost,
    update_baseline_loss!,
    score_func
using .ParentSelectionModule:
    parent_selection_diagnostic,
    epsilon_lexicase_index,
    DEFAULT_EPSILON,
    DEFAULT_EPSILON_MODE,
    age_fitness_pareto_survivor_indices
using .ConstantOptimizationModule:
    optimize_constants,
    get_constants_for_optimization,
    set_constants_for_optimization!,
    extract_gradient_for_optimization,
    get_optimizable_parameters,
    set_optimizable_parameters!,
    extract_optimizable_gradient
using .ChildOptimizationModule: refine_child
using .PopMemberModule:
    AbstractPopMember, PopMember, reset_birth!, popmember_type, expression_type
using .SurrogateModule:
    SurrogateState,
    SurrogateDecision,
    SurrogateSnapshot,
    SurrogateReport,
    create_surrogate_state,
    observe_surrogate!,
    observe_surrogate_member!,
    consider_surrogate!,
    surrogate_stats,
    surrogate_report,
    merge_surrogate_reports
using .FinalRefinementModule:
    FinalRefinementOptions,
    FinalRefinementLibrary,
    FinalRefinementLibraryEntry,
    FinalRefinementReport,
    FinalRefinementResult,
    finalize_search,
    add_final_refinement_term!,
    add_final_refinement_string!
using .CoreModule.UtilsModule: get_birth_order
using .PopulationModule: Population, best_sub_pop, best_of_sample
using .HallOfFameModule:
    HallOfFame,
    calculate_pareto_frontier,
    string_dominating_pareto_curve,
    update_hall_of_fame!
using .MutateModule: mutate!, condition_mutation_weights!, MutationResult
using .CrossoverModule: crossover, CrossoverResult
using .SingleIterationModule: s_r_cycle, optimize_and_simplify_population
using .PopulationSeedingModule:
    build_rnn_gpsr_seed_pool,
    inject_initial_seeds!,
    inject_rnn_gpsr_seeds!
using .ProgressBarsModule: WrappedProgressBar
using .TracingModule:
    initialize_trace!, new_trace, next_trace_iteration, trace_iteration_start!, write_trace
using .MigrationModule:
    migrate!,
    migration_candidates,
    compatible_migration_candidates
using .SearchUtilsModule:
    AbstractSearchState,
    SearchState,
    AbstractRuntimeOptions,
    RuntimeOptions,
    WorkerAssignments,
    DefaultWorkerOutputType,
    assign_next_worker!,
    get_worker_output_type,
    extract_from_worker,
    @sr_spawner,
    @filtered_async,
    StdinReader,
    watch_stream,
    close_reader!,
    check_for_user_quit,
    check_for_loss_threshold,
    check_for_timeout,
    check_max_evals,
    ResourceMonitor,
    record_channel_state!,
    estimate_work_fraction,
    update_progress_bar!,
    print_search_state,
    load_saved_hall_of_fame,
    load_saved_population,
    construct_datasets,
    save_to_file,
    get_cur_maxsize,
    init_dummy_pops,
    parse_guesses,
    logging_callback!,
    infer_popmember_type
using .LoggingModule: AbstractSRLogger, SRLogger, get_logger
using .TemplateExpressionModule:
    TemplateExpression, TemplateStructure, TemplateExpressionSpec, ParamVector, has_params
using .TemplateExpressionModule: ValidVector, TemplateReturnError
using .ComposableExpressionModule:
    AbstractComposableExpression,
    ComposableExpression,
    ValidVectorMixError,
    ValidVectorAccessError
using .ExpressionBuilderModule: embed_metadata, strip_metadata
using .TemplateExpressionMacroModule: @template_spec
using .AdaptiveParsimonyModule: AdaptiveParsimonyPlugin
using .AdaptiveMutationWeightsModule: AdaptiveMutationWeightsPlugin
using .MutationBurstModule: MutationBurstPlugin
using .SimulatedAnnealingModule: SimulatedAnnealingPlugin

@stable default_mode = "disable" begin
    include("deprecates.jl")
    include("Configure.jl")
end

"""
    equation_search(X, y[; kws...])

Perform a distributed equation search for functions `f_i` which
describe the mapping `f_i(X[:, j]) ≈ y[i, j]`. Options are
configured using SymbolicRegression.Options(...),
which should be passed as a keyword argument to options.
One can turn off parallelism with `numprocs=0`,
which is useful for debugging and profiling.

# Arguments
- `X::AbstractMatrix{T}`:  The input dataset to predict `y` from.
    The first dimension is features, the second dimension is rows.
- `y::Union{AbstractMatrix{T}, AbstractVector{T}}`: The values to predict. The first dimension
    is the output feature to predict with each equation, and the
    second dimension is rows.
- `niterations::Int=100`: The number of iterations to perform the search.
    More iterations will improve the results.
- `weights::Union{AbstractMatrix{T}, AbstractVector{T}, Nothing}=nothing`: Optionally
    weight the loss for each `y` by this value (same shape as `y`).
- `sigma`, `sigma_minus`, `sigma_plus`: Optional positive measurement uncertainty
    arrays. `sigma` is used by `uncertainty_mode=:symmetry`; the two side-specific
    arrays are used by `uncertainty_mode=:asymmetry`. They have the same shape as `y`.
- `options::AbstractOptions=Options()`: The options for the search, such as
    which operators to use, evolution hyperparameters, etc.
- `variable_names::Union{Vector{String}, Nothing}=nothing`: The names
    of each feature in `X`, which will be used during printing of equations.
- `display_variable_names::Union{Vector{String}, Nothing}=variable_names`: Names
    to use when printing expressions during the search, but not when saving
    to an equation file.
- `y_variable_names::Union{String,AbstractVector{String},Nothing}=nothing`: The
    names of each output feature in `y`, which will be used during printing
    of equations.
- `parallelism=:multithreading`: What parallelism mode to use.
    The options are `:multithreading`, `:multiprocessing`, and `:serial`.
    By default, multithreading will be used. Multithreading uses less memory,
    but multiprocessing can handle multi-node compute. If using `:multithreading`
    mode, the number of threads available to julia are used. If using
    `:multiprocessing`, `numprocs` processes will be created dynamically if
    `procs` is unset. If you have already allocated processes, pass them
    to the `procs` argument and they will be used.
    You may also pass a string instead of a symbol, like `"multithreading"`.
- `numprocs::Union{Int, Nothing}=nothing`:  The number of processes to use,
    if you want `equation_search` to set this up automatically. By default
    this will be `4`, but can be any number (you should pick a number <=
    the number of cores available).
- `procs::Union{Vector{Int}, Nothing}=nothing`: If you have set up
    a distributed run manually with `procs = addprocs()` and `@everywhere`,
    pass the `procs` to this keyword argument.
- `addprocs_function::Union{Function, Nothing}=nothing`: If using multiprocessing
    (`parallelism=:multiprocessing`), and are not passing `procs` manually,
    then they will be allocated dynamically using `addprocs`. However,
    you may also pass a custom function to use instead of `addprocs`.
    This function should take a single positional argument,
    which is the number of processes to use, as well as the `lazy` keyword argument.
    For example, if set up on a slurm cluster, you could pass
    `addprocs_function = addprocs_slurm`, which will set up slurm processes.
- `heap_size_hint_in_bytes::Union{Int,Nothing}=nothing`: On Julia 1.9+, you may set the `--heap-size-hint`
    flag on Julia processes, recommending garbage collection once a process
    is close to the recommended size. This is important for long-running distributed
    jobs where each process has an independent memory, and can help avoid
    out-of-memory errors. By default, this is set to `Sys.free_memory() / numprocs`.
- `worker_timeout::Union{Real,Nothing}=nothing`: Timeout in seconds for worker processes
    to establish connection with the master process. If `JULIA_WORKER_TIMEOUT` is already set,
    that value is used. Otherwise defaults to `max(60, numprocs^2)`.
- `worker_imports::Union{Vector{Symbol},Nothing}=nothing`: If you want to import
    additional modules on each worker, pass them here as a vector of symbols.
    By default some of the extensions will automatically be loaded when needed.
- `runtests::Bool=true`: Whether to run (quick) tests before starting the
    search, to see if there will be any problems during the equation search
    related to the host environment.
- `saved_state=nothing`: If you have already
    run `equation_search` and want to resume it, pass the state here.
    To get this to work, you need to have set return_state=true,
    which will cause `equation_search` to return the state. The second
    element of the state is the regular return value with the hall of fame.
    Note that you cannot change the operators or dataset, but most other options
    should be changeable.
- `return_state::Union{Bool, Nothing}=nothing`: Whether to return the
    state of the search for warm starts. By default this is false.
- `return_statistics::Bool=false`: Return `(result=..., statistics=...)` with
    invocation-local timing, stopping and received-work diagnostics. `result`
    has the unchanged ordinary return shape, including `return_state`. The
    versioned report is separate from native checkpoints. Initial population
    search is real search work; reported evaluations cover native received
    bookkeeping and are not a complete physical-work total. No additional
    results are fetched or incorporated to produce the report.
- `run_id::Union{String,Nothing}=nothing`: A unique identifier for the run.
    This will be used to store outputs from the run in the `outputs` directory.
    If not specified, a unique ID will be generated.
- `loss_type::Type=Nothing`: If you would like to use a different type
    for the loss than for the data you passed, specify the type here.
    Note that if you pass complex data `::Complex{L}`, then the loss
    type will automatically be set to `L`.
- `verbosity`: Whether to print debugging statements or not.
- `logger::Union{AbstractSRLogger,Nothing}=nothing`: An optional logger to record
    the progress of the search. You can use an `SRLogger` to wrap a custom logger,
    or pass `nothing` to disable logging.
- `progress`: Whether to use a progress bar output. Only available for
    single target output.
- `X_dimensions::Union{AbstractVector,Nothing}=nothing`: The seven-component
    exponent-vector dimensions of the dataset, in the order length, mass, time,
    current, temperature, luminosity, amount.
- `y_dimensions=nothing`: The dimension vector of the output. If `y` is a matrix,
    pass one dimension specification per output feature.
- `extra::NamedTuple=NamedTuple()`: Extra information to pass to a custom
    evaluation function. Since this is an arbitrary named tuple, you could pass
    any sort of dataset you wish to here.
- `guesses::Union{AbstractVector,AbstractVector{<:AbstractVector},Nothing}=nothing`: User
    equations to inject at the front of formal initial populations. They have priority
    over RNN-GPSR and random seeds, while still passing structural and dimensional checks.
    Examples:
    - Single output: `["x1^2 + x2", "sin(x1) * x2"]`
    - Multi-output: `[["x1 + x2"], ["x1 * x2", "x1 - x2"]]`
    Constants will be automatically optimized.
- `rnn_generator=nothing`: Optional recurrent-policy callback used when
    `options.rnn_gpsr_seeding=true`. It receives training token sequences, their costs,
    token arities, proposal count, maximum length, deterministic seed, formula type,
    feedback round, training-source label, and whether backend costs are being used;
    it returns prefix-token expression sequences. MySR supplies a PyTorch implementation.

# Returns
- `hallOfFame::HallOfFame`: The best equations seen during the search.
    hallOfFame.members gives an array of `PopMember` objects, which
    have their tree (equation) stored in `.tree`. Their loss
    is given in `.loss`. The array of `PopMember` objects
    is enumerated by size from `1` to `options.maxsize`.
"""
function equation_search(
    X::AbstractMatrix{T},
    y::AbstractMatrix;
    niterations::Int=100,
    weights::Union{AbstractMatrix{T},AbstractVector{T},Nothing}=nothing,
    sigma::Union{AbstractMatrix{T},AbstractVector{T},Nothing}=nothing,
    sigma_minus::Union{AbstractMatrix{T},AbstractVector{T},Nothing}=nothing,
    sigma_plus::Union{AbstractMatrix{T},AbstractVector{T},Nothing}=nothing,
    options::AbstractOptions=Options(),
    variable_names::Union{AbstractVector{String},Nothing}=nothing,
    display_variable_names::Union{AbstractVector{String},Nothing}=variable_names,
    y_variable_names::Union{String,AbstractVector{String},Nothing}=nothing,
    parallelism=:multithreading,
    numprocs::Union{Int,Nothing}=nothing,
    procs::Union{Vector{Int},Nothing}=nothing,
    addprocs_function::Union{Function,Nothing}=nothing,
    heap_size_hint_in_bytes::Union{Integer,Nothing}=nothing,
    worker_timeout::Union{Real,Nothing}=nothing,
    worker_imports::Union{Vector{Symbol},Nothing}=nothing,
    runtests::Bool=true,
    saved_state=nothing,
    return_state::Union{Bool,Nothing,Val}=nothing,
    return_statistics::Bool=false,
    run_id::Union{String,Nothing}=nothing,
    loss_type::Type{L}=Nothing,
    verbosity::Union{Integer,Nothing}=nothing,
    logger::Union{AbstractSRLogger,Nothing}=nothing,
    progress::Union{Bool,Nothing}=nothing,
    X_dimensions::Union{AbstractVector,Nothing}=nothing,
    y_dimensions=nothing,
    extra::NamedTuple=NamedTuple(),
    guesses::Union{AbstractVector,AbstractVector{<:AbstractVector},Nothing}=nothing,
    rnn_generator=nothing,
    final_refinement=nothing,
    final_refinement_library=nothing,
    validation_dataset=nothing,
    v_dim_out::Val{DIM_OUT}=Val(nothing),
    # Deprecated:
    multithreaded=nothing,
) where {T<:DATA_TYPE,L,DIM_OUT}
    if multithreaded !== nothing
        error(
            "`multithreaded` is deprecated. Use the `parallelism` argument instead. " *
            "Choose one of :multithreaded, :multiprocessing, or :serial.",
        )
    end

    if weights !== nothing
        @assert length(weights) == length(y)
        weights = reshape(weights, size(y))
    end
    for (name, values) in ((:sigma, sigma), (:sigma_minus, sigma_minus), (:sigma_plus, sigma_plus))
        values === nothing && continue
        length(values) == length(y) ||
            throw(DimensionMismatch("$(name) must have the same number of entries as y."))
        all(v -> isfinite(v) && v > zero(v), values) ||
            throw(ArgumentError("$(name) values must be finite and strictly positive."))
    end
    if weights !== nothing && (sigma !== nothing || sigma_minus !== nothing || sigma_plus !== nothing)
        throw(ArgumentError("`weights` cannot be combined with measurement uncertainty arrays."))
    end
    if options.uncertainty_mode == :symmetry && (sigma_minus !== nothing || sigma_plus !== nothing)
        throw(ArgumentError("uncertainty_mode=:symmetry accepts `sigma`, not sigma_minus/sigma_plus."))
    end
    if options.uncertainty_mode == :symmetry && sigma === nothing
        throw(ArgumentError("uncertainty_mode=:symmetry requires sigma."))
    end
    if options.uncertainty_mode == :asymmetry &&
       (sigma_minus === nothing || sigma_plus === nothing)
        throw(ArgumentError("uncertainty_mode=:asymmetry requires sigma_minus and sigma_plus."))
    end
    if options.uncertainty_mode == :none &&
       (sigma !== nothing || sigma_minus !== nothing || sigma_plus !== nothing)
        throw(ArgumentError("Measurement uncertainty arrays require uncertainty_mode=:symmetry or :asymmetry."))
    end
    if sigma !== nothing
        sigma = reshape(sigma, size(y))
    end
    if sigma_minus !== nothing
        sigma_minus = reshape(sigma_minus, size(y))
    end
    if sigma_plus !== nothing
        sigma_plus = reshape(sigma_plus, size(y))
    end

    extra = merge(
        extra,
        (sigma=sigma, sigma_minus=sigma_minus, sigma_plus=sigma_plus),
    )

    datasets = construct_datasets(
        X,
        y,
        weights,
        variable_names,
        display_variable_names,
        y_variable_names,
        X_dimensions,
        y_dimensions,
        extra,
        L,
    )

    return equation_search(
        datasets;
        niterations=niterations,
        options=options,
        parallelism=parallelism,
        numprocs=numprocs,
        procs=procs,
        addprocs_function=addprocs_function,
        heap_size_hint_in_bytes=heap_size_hint_in_bytes,
        worker_timeout=worker_timeout,
        worker_imports=worker_imports,
        runtests=runtests,
        saved_state=saved_state,
        return_state=return_state,
        return_statistics=return_statistics,
        run_id=run_id,
        verbosity=verbosity,
        logger=logger,
        progress=progress,
        guesses=guesses,
        rnn_generator=rnn_generator,
        final_refinement=final_refinement,
        final_refinement_library=final_refinement_library,
        validation_dataset=validation_dataset,
        v_dim_out=Val(DIM_OUT),
    )
end

function equation_search(
    X::AbstractMatrix{T}, y::AbstractVector; kw...
) where {T<:DATA_TYPE}
    return equation_search(X, reshape(y, (1, size(y, 1))); kw..., v_dim_out=Val(1))
end

function equation_search(dataset::Dataset; kws...)
    return equation_search([dataset]; kws..., v_dim_out=Val(1))
end

function equation_search(
    datasets::Vector{D};
    options::AbstractOptions=Options(),
    saved_state=nothing,
    guesses::Union{AbstractVector,AbstractVector{<:AbstractVector},Nothing}=nothing,
    rnn_generator=nothing,
    final_refinement=nothing,
    final_refinement_library=nothing,
    validation_dataset=nothing,
    runtime_options::Union{AbstractRuntimeOptions,Nothing}=nothing,
    return_statistics::Bool=false,
    runtime_options_kws...,
) where {T<:DATA_TYPE,L<:LOSS_TYPE,D<:Dataset{T,L}}
    _runtime_options = @something(
        runtime_options,
        RuntimeOptions(;
            options_return_state=options.return_state,
            options_verbosity=options.verbosity,
            options_progress=options.progress,
            nout=length(datasets),
            runtime_options_kws...,
        )
    )

    # Underscores here mean that we have mutated the variable
    return _equation_search(
        datasets,
        _runtime_options,
        options,
        saved_state,
        guesses,
        rnn_generator,
        final_refinement,
        final_refinement_library,
        validation_dataset,
        return_statistics,
    )
end

include("SearchStatistics.jl")

"""Per-invocation completed dispatch counts; checkpoints retain populations/HOF only."""
struct SearchProgression
    completed::Matrix{Int}
end
SearchProgression(outputs::Int, populations::Int) = SearchProgression(zeros(Int, outputs, populations))
@inline _search_iteration(progression::SearchProgression, output::Int, population::Int) =
    progression.completed[output, population]
@inline function _complete_search_iteration!(progression::SearchProgression, output::Int, population::Int)
    iteration = progression.completed[output, population]
    progression.completed[output, population] = iteration + 1
    return iteration
end

@noinline function _equation_search(
    datasets::Vector{D},
    ropt::AbstractRuntimeOptions,
    options::AbstractOptions,
    saved_state,
    guesses,
    rnn_generator,
    final_refinement,
    final_refinement_library,
    validation_dataset,
    return_statistics::Bool=false,
) where {D<:Dataset}
    search_started_ns = time_ns()
    statistics = return_statistics ? SearchStatisticsObserver(length(datasets), options.populations) : nothing
    # Saved states contain no stream counters. Each invocation, including warm
    # continuation, starts local event indices at zero independently of tracing.
    progression = SearchProgression(length(datasets), options.populations)
    phase_started = _statistics_start(statistics)
    for dataset in datasets
        validate_exponent_precision(options, eltype(dataset.X))
    end
    _validate_options(datasets, ropt, options)
    _statistics_phase!(statistics, 1, phase_started)
    phase_started = _statistics_start(statistics)
    state = _create_workers(datasets, ropt, options)
    search_completed = false
    local initial_loss_stop, refinement_results
    try
        _statistics_phase!(statistics, 2, phase_started)
        phase_started = _statistics_start(statistics)
        _initialize_search!(
            state, datasets, ropt, options, saved_state, guesses, rnn_generator;
            search_started_ns,
        )
        _statistics_phase!(statistics, 3, phase_started)
        phase_started = _statistics_start(statistics)
        initial_loss_stop = _warmup_search!(state, datasets, ropt, options, statistics, progression)
        _statistics_phase!(statistics, 4, phase_started)
        phase_started = _statistics_start(statistics)
        initial_loss_stop || _main_search_loop!(state, datasets, ropt, options, statistics, progression)
        _statistics_phase!(statistics, 5, phase_started)
        phase_started = _statistics_start(statistics)
        refinement_results = _run_final_refinement!(
            state,
            datasets,
            options,
            final_refinement,
            final_refinement_library,
            validation_dataset,
        )
        _statistics_phase!(statistics, 6, phase_started)
        phase_started = _statistics_start(statistics)
        search_completed = true
    finally
        if search_completed
            _tear_down!(state, datasets, ropt, options)
        else
            try
                _tear_down!(state, datasets, ropt, options; normal_completion=false)
            catch cleanup_error
                @warn "Search cleanup failed after an earlier error" exception=(cleanup_error, catch_backtrace())
            end
        end
    end
    _statistics_phase!(statistics, 7, phase_started)
    phase_started = _statistics_start(statistics)
    numerical_finalization = StableAffineFinalizationModule.stabilize_search_hofs!(
        state.halls_of_fame, datasets, options;
        expression_repair=StableRationalFinalizationModule.stable_numerical_expression,
    )
    CompactLinkFinalizationModule.publish_concise!(state.halls_of_fame, datasets, options)
    _info_dump(state, datasets, ropt, options)
    result = _format_output(state, datasets, ropt, options, refinement_results)
    _statistics_phase!(statistics, 8, phase_started)
    statistics === nothing && return result
    report = _format_search_statistics(statistics, ropt, options)
    if initial_loss_stop
        report = (; report..., stop_scope=:initial_population_search)
    end
    if numerical_finalization.loss_evaluations > 0
        report = (;report...,numerical_finalization)
    end
    return (;result,statistics=report)
end

function _validate_options(
    datasets::Vector{D}, ropt::AbstractRuntimeOptions, options::AbstractOptions
) where {T,L,D<:Dataset{T,L}}
    # Deserialization bypasses the Options keyword constructor. Validate even
    # with runtests=false, before creating workers or mutating search state.
    CoreModule.validate_survival_strategy(options.survival_strategy)
    example_dataset = first(datasets)
    nout = length(datasets)
    @assert nout >= 1
    @assert (nout == 1 || ropt.dim_out == 2)
    @assert options.populations >= 1
    if ropt.progress
        @assert(nout == 1, "You cannot display a progress bar for multi-output searches.")
        @assert(ropt.verbosity > 0, "You cannot display a progress bar with `verbosity=0`.")
    end
    if options.node_type <: GraphNode && ropt.verbosity > 0
        @warn "The `GraphNode` interface and mutation operators are experimental and will change in future versions."
    end
    if ropt.runtests
        test_option_configuration(ropt.parallelism, datasets, options, ropt.verbosity)
        test_dataset_configuration(example_dataset, options, ropt.verbosity)
    end
    for dataset in datasets
        update_baseline_loss!(dataset, options)
    end
    if options.define_helper_functions
        set_default_variable_names!(first(datasets).variable_names)
    end
    if options.seed !== nothing
        seed!(options.seed)
    end
    return nothing
end

"""Create an independent reproducible RNG stream for one search slot."""
function _search_rng(
    options::AbstractOptions,
    output::Integer,
    population::Integer,
    iteration::Integer,
    stream::Integer,
)
    base = options.seed === nothing ? rand(default_rng(), Int) : options.seed
    value = UInt64(mod(Int(base), typemax(Int)))
    for component in (output, population, iteration, stream)
        value ⊻= UInt64(component) * UInt64(0x9e3779b97f4a7c15)
        value = (value << 7) ⊻ (value >> 3) ⊻ UInt64(0x517cc1b727220a95)
    end
    return MersenneTwister(Int(mod(value, UInt64(typemax(Int)))))
end
@stable default_mode = "disable" function _create_workers(
    datasets::Vector{D}, ropt::AbstractRuntimeOptions, options::AbstractOptions
) where {T,L,D<:Dataset{T,L}}
    stdin_reader = watch_stream(options.input_stream)
    procs, we_created_procs = Int[], false
    state_created = false
    try
        example_dataset = first(datasets)
        trace = new_trace(options)
        initialize_trace!(trace, options, options.tracing_file)

        nout = length(datasets)
        PMType = infer_popmember_type(T, L, example_dataset, options)
        NT = expression_type(PMType)
        PopType = Population{T,L,NT,PMType}
        HallOfFameType = HallOfFame{T,L,NT,PMType}
        plugin_states = [init_plugin_states(options, datasets[j]) for j in 1:nout]
        for j in eachindex(datasets, plugin_states)
            strictmap(options.plugins, plugin_states[j]) do plugin, pstate
                on_search_start!(pstate, plugin, datasets[j], options, ropt)
                return nothing
            end
        end
        PluginStatesType = eltype(plugin_states)
        worker_plugin_state_prototype = strictmap(
            (plugin, head_state) -> fork_plugin_state(head_state, plugin, first(datasets)),
            options.plugins,
            first(plugin_states),
        )
        WorkerPluginStatesType = typeof(worker_plugin_state_prototype)
        worker_plugin_states = [
            WorkerPluginStatesType[
                if j == 1 && i == 1
                    worker_plugin_state_prototype
                else
                    strictmap(
                        (plugin, head_state) ->
                            fork_plugin_state(head_state, plugin, datasets[j]),
                        options.plugins,
                        plugin_states[j],
                    )::WorkerPluginStatesType
                end for i in 1:(options.populations)
            ] for j in 1:nout
        ]
        WorkerOutputType = get_worker_output_type(
            Val(ropt.parallelism),
            PopType,
            HallOfFameType,
            typeof(trace),
            WorkerPluginStatesType,
        )
        ChannelType = ropt.parallelism == :multiprocessing ? RemoteChannel : Channel

        # Pointers to populations on each worker:
        worker_output = Vector{WorkerOutputType}[WorkerOutputType[] for j in 1:nout]
        # Initialize storage for workers
        tasks = [Task[] for j in 1:nout]
        # Set up a channel to send finished populations back to head node
        channels = [[ChannelType(1) for i in 1:(options.populations)] for j in 1:nout]
        (procs, we_created_procs) = if ropt.parallelism == :multiprocessing
            configure_workers(;
                procs=ropt.init_procs,
                ropt.numprocs,
                ropt.addprocs_function,
                ropt.worker_timeout,
                options,
                worker_imports=ropt.worker_imports,
                project_path=splitdir(Pkg.project().path)[1],
                file=@__FILE__,
                ropt.exeflags,
                ropt.verbosity,
                example_dataset,
                ropt.runtests,
                test_head_plugin_states=first(plugin_states),
                test_worker_plugin_states=first(first(worker_plugin_states)),
            )
        else
            Int[], false
        end
        # Get the next worker process to give a job:
        worker_assignment = WorkerAssignments()
        # Randomly order which order to check populations:
        # This is done so that we do work on all nout equally.
        task_order = [(j, i) for j in 1:nout for i in 1:(options.populations)]
        shuffle!(_search_rng(options, 0, 0, 0, 6), task_order)

        # Persistent storage of last-saved population for final return:
        last_pops = init_dummy_pops(options.populations, datasets, options)
        # A source is unavailable until it publishes real candidates. Random dummy
        # populations are only type/storage prototypes, not migration donors.
        best_sub_pops = [
            [Population(eltype(pop.members)[]) for pop in output_pops]
            for output_pops in last_pops
        ]
        # Records the number of evaluations:
        # Real numbers indicate use of batching.
        num_evals = [[0.0 for i in 1:(options.populations)] for j in 1:nout]

        halls_of_fame = Vector{HallOfFameType}(undef, nout)

        total_cycles = ropt.niterations * options.populations
        cycles_remaining = [total_cycles for j in 1:nout]
        cur_maxsizes = [
            get_cur_maxsize(; options, total_cycles, cycles_remaining=cycles_remaining[j]) for
            j in 1:nout
        ]

        seed_members = [Vector{PMType}() for j in 1:nout]
        surrogate_snapshots = Union{Nothing,SurrogateSnapshot}[nothing for _ in 1:nout]
        surrogate_round_reports = [
            Dict{Int,Dict{Int,SurrogateReport}}() for _ in 1:nout
        ]

        state = SearchState{
            T,
            L,
            NT,
            PMType,
            WorkerOutputType,
            ChannelType,
            typeof(trace),
            PluginStatesType,
            WorkerPluginStatesType,
        }(;
            procs=procs,
            we_created_procs=we_created_procs,
            worker_output=worker_output,
            tasks=tasks,
            channels=channels,
            worker_assignment=worker_assignment,
            task_order=task_order,
            halls_of_fame=halls_of_fame,
            last_pops=last_pops,
            best_sub_pops=best_sub_pops,
            num_evals=num_evals,
            cycles_remaining=cycles_remaining,
            cur_maxsizes=cur_maxsizes,
            stdin_reader=stdin_reader,
            trace_prototype=trace,
            seed_members=seed_members,
            plugin_states=plugin_states,
            worker_plugin_states=worker_plugin_states,
            surrogate_snapshots=surrogate_snapshots,
            surrogate_round_reports=surrogate_round_reports,
        )
        state_created = true
        return state
    finally
        if !state_created
            try
                close_reader!(stdin_reader)
            catch cleanup_error
                @warn "Input reader cleanup failed after worker setup error" exception=(cleanup_error, catch_backtrace())
            end
            if we_created_procs
                try
                    rmprocs(procs)
                catch cleanup_error
                    @warn "Owned worker cleanup failed after setup error" exception=(cleanup_error, catch_backtrace())
                end
            end
        end
    end
end
function _initialize_search!(
    state::AbstractSearchState{T,L,N},
    datasets,
    ropt::AbstractRuntimeOptions,
    options::AbstractOptions,
    saved_state,
    guesses::Union{AbstractVector,AbstractVector{<:AbstractVector},Nothing},
    rnn_generator;
    search_started_ns=time_ns(),
) where {T,L,N}
    nout = length(datasets)
    use_diverse = options.rnn_gpsr_seeding && PopulationSeedingModule.seed_strategy(options) === :profile_diverse
    guess_evaluations = zeros(Float64, nout)

    init_hall_of_fame = load_saved_hall_of_fame(saved_state)
    if init_hall_of_fame === nothing
        for j in 1:nout
            state.halls_of_fame[j] = HallOfFame(options, datasets[j])
        end
    else
        # Recompute losses for the hall of fame, in
        # case the dataset changed:
        for j in eachindex(init_hall_of_fame, datasets, state.halls_of_fame)
            hof = strip_metadata(init_hall_of_fame[j], options, datasets[j])
            for member in hof.members[hof.exists]
                cost, result_loss = eval_cost(datasets[j], member, options)
                member.cost = cost
                member.loss = result_loss
            end
            state.halls_of_fame[j] = hof
        end
    end

    if !isnothing(guesses)
        parsed = parse_guesses(eltype(state.halls_of_fame[1]), guesses, datasets, options;
            return_evaluations=use_diverse)
        parsed_seed_members = if use_diverse
            members, counts = parsed
            guess_evaluations .= counts
            members
        else
            parsed
        end
        for j in 1:nout
            state.seed_members[j] = copy(parsed_seed_members[j])
            update_hall_of_fame!(
                state.halls_of_fame[j], parsed_seed_members[j], datasets[j], options
            )
        end
    end

    rnn_gpsr_seed_pools = [eltype(state.seed_members[j])[] for j in 1:nout]
    diverse_pools = nothing
    diverse_guesses = nothing
    initialization_reports = Dict{String,Any}[]
    if use_diverse && saved_state === nothing
        diverse_pools = []
        diverse_guesses = []
    end
    rnn_gpsr_seed_evals = copy(guess_evaluations)
    if (options.rnn_gpsr_seeding || use_diverse) && saved_state === nothing
        seed_options = if hasproperty(options, :afe_profile) && options.afe_profile !== nothing
            profiled_options(options, findfirst(p -> p.name === options.afe_profile, options.population_profiles))
        else
            options
        end
        for j in 1:nout
            seed_plugin_states = strictmap(
                (plugin, head_state) ->
                    fork_plugin_state(head_state, plugin, datasets[j]),
                options.plugins,
                state.plugin_states[j],
            )
            if use_diverse
                pools, evaluations, reports, local_guesses = PopulationSeedingModule.build_profile_diverse_pools(
                    datasets[j], options, seed_plugin_states, state.seed_members[j]; rnn_generator, output=j)
                push!(diverse_pools, pools)
                push!(diverse_guesses, local_guesses)
                append!(initialization_reports, reports)
                rnn_gpsr_seed_evals[j] += evaluations
                for pool in pools
                    update_hall_of_fame!(state.halls_of_fame[j], pool, datasets[j], options)
                end
                continue
            end
            pool, evaluations = build_rnn_gpsr_seed_pool(
                datasets[j],
                seed_options,
                seed_plugin_states;
                rnn_generator,
                seed_offset=100_003 * j,
            )
            rnn_gpsr_seed_pools[j] = pool
            rnn_gpsr_seed_evals[j] = evaluations
            update_hall_of_fame!(state.halls_of_fame[j], pool, datasets[j], options)
        end
    end

    initialization_seed = nothing
    initialization_alternates = eltype(state.seed_members[1])[]
    if saved_state === nothing && nout == 1 && ropt.niterations > 0
        dataset = only(datasets)
        timeout = options.timeout_in_seconds
        projection_deadline = timeout !== nothing && timeout > 0 ?
            search_started_ns + 1.0e9 * timeout : Inf
        initialization_seed, evaluations = PopulationSeedingModule.rounding_correction_seed(dataset, options)
        if initialization_seed === nothing
            initialization_seed, multiplicative_evaluations =
                PopulationSeedingModule.multiplicative_seed(dataset, options)
            evaluations += multiplicative_evaluations
        end
        if initialization_seed === nothing
            initialization_seed, polynomial_evaluations =
                PopulationSeedingModule.sparse_polynomial_seed(dataset, options)
            evaluations += polynomial_evaluations
        end
        if initialization_seed === nothing
            initialization_seed, temporal_evaluations =
                PopulationSeedingModule.temporal_polynomial_seed(dataset, options)
            evaluations += temporal_evaluations
        end
        if initialization_seed === nothing
            initialization_seed, oscillation_evaluations =
                PopulationSeedingModule.oscillation_seed(dataset, options)
            evaluations += oscillation_evaluations
        end
        if initialization_seed === nothing && guesses === nothing
            initialization_seed, dimension_evaluations =
                PopulationSeedingModule.dimensional_structure_seed(
                    dataset, options; remaining_evaluations=
                        something(options.max_evals, Inf) - sum(sum, state.num_evals) - evaluations,
                )
            evaluations += dimension_evaluations
        end
        if initialization_seed === nothing
            initialization_seed, rational_evaluations =
                PopulationSeedingModule.sparse_rational_seed(dataset, options)
            evaluations += rational_evaluations
        end
        if initialization_seed === nothing
            remaining = options.max_evals === nothing ? Inf :
                options.max_evals - sum(sum, state.num_evals) - evaluations
            initialization_seed, link_evaluations =
                PopulationSeedingModule.exponential_link_seed(dataset, options; remaining)
            evaluations += link_evaluations
        end
        if initialization_seed === nothing
            remaining = options.max_evals === nothing ? Inf :
                options.max_evals - sum(sum, state.num_evals) - evaluations
            initialization_seed, projection_evaluations =
                PopulationSeedingModule.short_term_projection_seed(dataset, options; remaining,
                    alternates=initialization_alternates, deadline_ns=projection_deadline)
            evaluations += projection_evaluations
        end
        # This proposal was scored on the head, independently of worker results.
        state.num_evals[1][1] += evaluations
        if initialization_seed !== nothing
            update_hall_of_fame!(only(state.halls_of_fame), initialization_seed, dataset, options)
        end
        update_hall_of_fame!(only(state.halls_of_fame), initialization_alternates, dataset, options)
    end

    for j in 1:nout, i in 1:(options.populations)
        worker_idx = assign_next_worker!(
            state.worker_assignment; out=j, pop=i, parallelism=ropt.parallelism, state.procs
        )
        saved_pop = load_saved_population(saved_state; out=j, pop=i)
        new_pop = let
            _plugin_states = state.plugin_states[j]
            _worker_plugin_states = state.worker_plugin_states[j][i]
            _dataset = datasets[j]
            _user_seed_members = diverse_guesses !== nothing && !isempty(diverse_guesses) ? diverse_guesses[j][i] :
                use_diverse ? PopulationSeedingModule.destination_user_members(state.seed_members[j], datasets[j], profiled_options(options, i), options, i) : state.seed_members[j]
            _seed_pool = diverse_pools !== nothing && !isempty(diverse_pools) ? diverse_pools[j][i] : rnn_gpsr_seed_pools[j]
            _seed_evals = i == 1 ? rnn_gpsr_seed_evals[j] : 0.0
            alternate_index = i - (initialization_seed !== nothing)
            _initialization_seed = i == 1 && initialization_seed !== nothing ? initialization_seed :
                1 <= alternate_index <= length(initialization_alternates) ?
                initialization_alternates[alternate_index] : nothing
            _population_index = i
            _local_population_index = findfirst(==(i), CoreModule.population_profile_indices(options, i))
            _population_options = profiled_options(options, _population_index)
            if saved_pop !== nothing && length(saved_pop.members) == options.population_size
                _saved_pop = strip_metadata(saved_pop, options, _dataset)
                ## Update losses:
                for member in _saved_pop.members
                    if hasproperty(_population_options, :allowed_features) && _population_options.allowed_features !== nothing
                        check_constraints(member.tree, _dataset, _population_options, options.maxsize) ||
                            throw(ArgumentError("Saved population contains a feature forbidden by its profile."))
                    end
                    cost, result_loss = eval_cost(_dataset, member, options)
                    member.cost = cost
                    member.loss = result_loss
                end
                copy_pop = copy(_saved_pop)
                @sr_spawner(
                    begin
                        (
                            copy_pop,
                            HallOfFame(options, _dataset),
                            new_trace(options),
                            _seed_evals,
                            _worker_plugin_states,
                            nothing,
                        )
                    end,
                    parallelism = ropt.parallelism,
                    worker_idx = worker_idx
                )
            else
                if saved_pop !== nothing && ropt.verbosity > 0
                    @warn "Recreating population (output=$(j), population=$(i)), as the saved one doesn't have the correct number of members."
                end
                @sr_spawner(
                    begin
                        initial_population = Population(
                            _dataset;
                            population_size=options.population_size,
                            nlength=3,
                            options=_population_options,
                            nfeatures=max_features(_dataset, _population_options),
                            plugin_states=_plugin_states,
                            rng=_search_rng(options, j, i, 0, 0),
                        )
                        if _initialization_seed !== nothing
                            initial_population.members[end] = copy(_initialization_seed)
                        end
                        injection_report = if use_diverse
                            PopulationSeedingModule.inject_profile_diverse_seeds!(initial_population,
                                _user_seed_members, _seed_pool, _dataset, _population_options; population_index=_population_index, local_population_index=_local_population_index)
                        else
                            inject_initial_seeds!(
                            initial_population,
                            _user_seed_members,
                            _seed_pool,
                            _population_options;
                            population_index=_population_index,
                            )
                            nothing
                        end
                        (
                            initial_population,
                            HallOfFame(options, _dataset),
                            new_trace(options),
                            _seed_evals + Float64(options.population_size),
                            _worker_plugin_states,
                            injection_report,
                        )
                    end,
                    parallelism = ropt.parallelism,
                    worker_idx = worker_idx
                )
                # This involves population_size evaluations, on the full dataset:
            end
        end
        push!(state.worker_output[j], new_pop)
    end
    hook = PopulationSeedingModule.INITIALIZATION_SNAPSHOT_HOOK[]
    if use_diverse || hook !== nothing
        _preserve_loaded_state!(state, ropt, options)
        for report in initialization_reports
            j = report["output"]
            report["guess_evaluations_output"] = guess_evaluations[j]
            report["formal_random_evaluations"] = 0.0
            for i in 1:options.populations
                o = profiled_options(options, i)
                name = hasproperty(o, :profile) ? string(o.profile.name) : "default"
                name == report["profile"] || continue
                # Retrieve the immutable initialization receipt from the worker;
                # reporting never reruns selection, birth updates, or tail repairs.
                entry = extract_from_worker(state.worker_output[j][i], eltype(eltype(state.last_pops)),
                    typeof(state.halls_of_fame[j]), typeof(state.trace_prototype),
                    eltype(eltype(state.worker_plugin_states)))[6]
                entry === nothing && continue
                source_by_key = Dict(zip(get(report, "pool_exact_keys", String[]), get(report, "pool_sources", String[])))
                entry["rnn_sources"] = [get(source_by_key, key, "archive") for key in entry["rnn_exact_keys"]]
                first_seen_by_key = Dict(zip(get(report, "pool_exact_keys", String[]), get(report, "pool_first_seen", Int[])))
                entry["rnn_first_seen"] = [first_seen_by_key[key] for key in entry["rnn_exact_keys"]]
                push!(report["populations"], entry)
                report["formal_random_evaluations"] += options.population_size
            end
        end
        if rnn_generator !== nothing && applicable(rnn_generator, Val(:initialization_report), initialization_reports) &&
            !which(rnn_generator, Tuple{Val{:initialization_report},typeof(initialization_reports)}).isva
            Base.invokelatest(rnn_generator, Val(:initialization_report), initialization_reports)
        end
        if hook !== nothing
            per_population_evaluations = [[extract_from_worker(state.worker_output[j][i],
                eltype(eltype(state.last_pops)), typeof(state.halls_of_fame[j]),
                typeof(state.trace_prototype), eltype(eltype(state.worker_plugin_states)))[4]
                for i in 1:options.populations] for j in 1:nout]
            evals = sum.(per_population_evaluations)
            Base.invokelatest(hook, (; version=1, stage=:initialized,
                populations=deepcopy(state.last_pops), halls_of_fame=deepcopy(state.halls_of_fame), datasets, options,
                reports=deepcopy(initialization_reports), evaluations=evals, per_population_evaluations))
        end
    end
    return nothing
end

function _preserve_loaded_state!(
    state::AbstractSearchState{T,L,N},
    ropt::AbstractRuntimeOptions,
    options::AbstractOptions,
) where {T,L,N}
    nout = length(state.worker_output)
    # Get the prototype to extract types
    PopType = eltype(eltype(state.last_pops))
    PM = popmember_type(PopType)
    HallType = HallOfFame{T,L,N,PM}

    for j in 1:nout, i in 1:(options.populations)
        (pop, _, _, _, _, _) = extract_from_worker(
            state.worker_output[j][i],
            PopType,
            HallType,
            typeof(state.trace_prototype),
            eltype(eltype(state.worker_plugin_states)),
        )
        state.last_pops[j][i] = copy(pop)
    end
    return nothing
end

"""Collect one worker report and publish a snapshot at a population barrier."""
function _record_surrogate_report!(
    state::AbstractSearchState,
    report,
    output::Int,
    options::AbstractOptions,
)
    report === nothing && return nothing
    report isa SurrogateReport ||
        throw(ArgumentError("worker returned an invalid surrogate report"))
    report.output == output ||
        throw(ArgumentError("surrogate report output does not match worker slot"))
    # Exact-only reports carry counters but no observations to publish.
    haskey(report.diagnostics, :refinement_saved_evals) && return nothing
    pending_by_iteration = state.surrogate_round_reports[output]
    pending = get!(pending_by_iteration, report.iteration) do
        Dict{Int,SurrogateReport}()
    end
    pending[report.population] = report
    if length(pending) >= options.populations
        reports = collect(values(pending))
        snapshot = state.surrogate_snapshots[output]
        next_generation = snapshot === nothing ? 1 : snapshot.generation + 1
        state.surrogate_snapshots[output] = merge_surrogate_reports(
            snapshot,
            reports;
            generation=next_generation,
        )
        delete!(pending_by_iteration, report.iteration)
    end
    return nothing
end

"""Honor a global loss callback at a completed serial initial-search barrier."""
function _serial_initial_loss_stop!(state, ropt, options, statistics, started_at)
    ropt.parallelism === :serial || return false
    options.early_stop_condition === nothing && return false
    # Do not invoke user callbacks against a partially populated output set.
    all(hof -> any(hof.exists), state.halls_of_fame) || return false
    check_for_loss_threshold(state.halls_of_fame, options) || return false
    # Completed serial results remain unreceived, as in other pending initial
    # checkpoints. Preserve their known HOF without fabricating received cycles,
    # plugin feedback, migration donors or complete physical-work accounting.
    # Retain eager secondary predicates at this stopping barrier. Timeout is
    # relative to initial-search entry; max_evals retains received bookkeeping.
    flags = (
        true,
        check_for_user_quit(state.stdin_reader),
        check_for_timeout(started_at, options),
        check_max_evals(state.num_evals, options),
    )
    _statistics_stop!(statistics, flags)
    _statistics_loop_finished!(statistics, state)
    return true
end

function _warmup_search!(
    state::AbstractSearchState{T,L,N},
    datasets,
    ropt::AbstractRuntimeOptions,
    options::AbstractOptions,
    statistics=nothing,
    progression::SearchProgression=SearchProgression(length(datasets), options.populations),
) where {T,L,N}
    if ropt.niterations == 0
        _preserve_loaded_state!(state, ropt, options)
        return false
    end

    nout = length(datasets)
    # Guesses and restored members already have full-data native scores.
    # Publish them before the potentially long serial initial population pass.
    if options.save_to_file
        for j in 1:nout
            hof = state.halls_of_fame[j]
            any(hof.exists) || continue
            save_to_file(calculate_pareto_frontier(hof), nout, j, datasets[j], options, ropt)
        end
    end
    serial_loss_checks = ropt.parallelism === :serial &&
        options.early_stop_condition !== nothing
    initial_started_at = serial_loss_checks ? time() : 0.0
    if serial_loss_checks
        # A stop can precede any initial dispatch. Keep independent initialized
        # populations for every output/island, including all unstarted slots.
        _preserve_loaded_state!(state, ropt, options)
        _serial_initial_loss_stop!(state, ropt, options, statistics, initial_started_at) &&
            return true
    end
    for j in 1:nout, i in 1:(options.populations)
        dataset = datasets[j]
        cur_maxsize = state.cur_maxsizes[j]
        worker_idx = assign_next_worker!(
            state.worker_assignment; out=j, pop=i, parallelism=ropt.parallelism, state.procs
        )

        last_pop = state.worker_output[j][i]

        PopType = eltype(eltype(state.last_pops))
        PM = popmember_type(PopType)
        HallType = HallOfFame{T,L,N,PM}
        TraceStateType = typeof(state.trace_prototype)

        (in_pop, _, _, initial_num_evals, worker_plugin_states, _) = extract_from_worker(
            last_pop,
            PopType,
            HallType,
            TraceStateType,
            eltype(eltype(state.worker_plugin_states)),
        )
        # Keep a valid checkpoint even if stopping leaves this first dispatch
        # unreceived. Workers mutate their input, so retain an independent copy.
        # Received results still replace it in the main loop; this does not
        # publish migration donors or count unreceived work as received.
        state.last_pops[j][i] = copy(in_pop)
        # Capture only the worker input, not SearchState (which owns Tasks/channels).
        surrogate_snapshot = state.surrogate_snapshots[j]
        iteration = _search_iteration(progression, j, i)
        _statistics_submitted!(statistics, j, i, true)
        updated_pop = @sr_spawner(
            begin
                _dispatch_s_r_cycle(
                    in_pop,
                    dataset,
                    options;
                    pop=i,
                    out=j,
                    iteration,
                    ropt.verbosity,
                    cur_maxsize,
                    plugin_states=worker_plugin_states,
                    initial_num_evals,
                    surrogate_snapshot,
                )::DefaultWorkerOutputType{
                    Population{T,L,N},
                    HallOfFame{T,L,N},
                    TraceStateType,
                    typeof(worker_plugin_states),
                }
            end,
            parallelism = ropt.parallelism,
            worker_idx = worker_idx
        )
        state.worker_output[j][i] = updated_pop
        if ropt.parallelism === :serial
            # Serial dispatch has already finished. Its population and best
            # examples were replayed on the full dataset by _dispatch_s_r_cycle.
            # Keep this known frontier even when a deadline interrupts later
            # initial populations; native evaluation accounting still happens
            # exactly once when the main loop receives this output.
            cur_pop, best_seen = updated_pop[1], updated_pop[2]
            hof = state.halls_of_fame[j]
            update_hall_of_fame!(hof, cur_pop.members, dataset, options)
            update_hall_of_fame!(hof, best_seen.members[best_seen.exists], dataset, options)
            if options.save_to_file
                save_to_file(calculate_pareto_frontier(hof), nout, j, dataset, options, ropt)
            end
            if serial_loss_checks &&
                _serial_initial_loss_stop!(state, ropt, options, statistics, initial_started_at)
                return true
            end
        end
    end
    return false
end

function _publish_completed_serial_frontier!(
    state::AbstractSearchState,
    completed_output,
    output::Int,
    dataset::Dataset,
    options::AbstractOptions,
    ropt::AbstractRuntimeOptions,
)
    cur_pop, best_seen = completed_output[1], completed_output[2]
    hof = state.halls_of_fame[output]
    # These scores already include dispatch finalization/full-data replay.
    # Keep unusable scores out of this new publication boundary; the existing
    # initial/receive archival policies remain unchanged.
    for members in (cur_pop.members, best_seen.members[best_seen.exists]), member in members
        isfinite(member.loss) && isfinite(member.cost) || continue
        update_hall_of_fame!(hof, member, dataset, options)
    end
    if options.save_to_file
        save_to_file(
            calculate_pareto_frontier(hof), length(state.halls_of_fame), output,
            dataset, options, ropt,
        )
    end
    return nothing
end

function _main_search_loop!(
    state::AbstractSearchState{T,L,N},
    datasets,
    ropt::AbstractRuntimeOptions,
    options::AbstractOptions,
    statistics=nothing,
    progression::SearchProgression=SearchProgression(length(datasets), options.populations),
) where {T,L,N}
    ropt.verbosity > 0 && @info "Started!"
    nout = length(datasets)

    start_time = time()
    progress_bar = if ropt.progress
        #TODO: need to iterate this on the max cycles remaining!
        WrappedProgressBar(
            ropt.niterations * nout, ropt.niterations; barlen=options.terminal_width
        )
    else
        nothing
    end

    last_print_time = time()
    last_speed_recording_time = time()
    num_evals_last = sum(sum, state.num_evals)
    num_evals_since_last = sum(sum, state.num_evals) - num_evals_last  # i.e., start at 0
    print_every_n_seconds = 5
    equation_speed = Float32[]

    if ropt.parallelism in (:multiprocessing, :multithreading)
        for j in 1:nout, i in 1:(options.populations)
            # Start listening for each population to finish:
            t = @filtered_async put!(state.channels[j][i], fetch(state.worker_output[j][i]))
            push!(state.tasks[j], t)
        end
    end
    kappa = 0
    resource_monitor = ResourceMonitor(;
        # Storing n times as many monitoring intervals as populations seems like it will
        # help get accurate resource estimates:
        max_recordings=(options.populations * 100 * nout),
        start_reporting_at=(options.populations * 3 * nout),
        window_size=(options.populations * 2 * nout),
    )
    while sum(state.cycles_remaining) > 0
        kappa += 1
        if kappa > options.populations * nout
            kappa = 1
        end
        # nout, populations:
        j, i = state.task_order[kappa]

        # Check if error on population:
        if ropt.parallelism in (:multiprocessing, :multithreading)
            if istaskfailed(state.tasks[j][i])
                fetch(state.tasks[j][i])
                error("Task failed for population")
            end
        end
        # Non-blocking check if a population is ready:
        population_ready = if ropt.parallelism in (:multiprocessing, :multithreading)
            # TODO: Implement type assertions based on parallelism.
            isready(state.channels[j][i])
        else
            true
        end
        record_channel_state!(resource_monitor, population_ready)

        # Don't start more if this output has finished its cycles:
        # TODO - this might skip extra cycles?
        population_ready &= (state.cycles_remaining[j] > 0)
        if population_ready
            # Take the fetch operation from the channel since its ready
            (cur_pop, best_seen, cur_trace, cur_num_evals, returned_plugin_states, surrogate_report) =
                if ropt.parallelism in
                    (
                    :multiprocessing, :multithreading
                )
                    take!(
                        state.channels[j][i]
                    )
                else
                    state.worker_output[j][i]
                end::DefaultWorkerOutputType{
                    Population{T,L,N},
                    HallOfFame{T,L,N},
                    typeof(state.trace_prototype),
                    eltype(eltype(state.worker_plugin_states)),
                }
            # Each slot has one in-flight result. Advance only after extraction,
            # never while polling or for unreceived/cancelled work.
            completed_iteration = _complete_search_iteration!(progression, j, i)
            _statistics_received!(statistics, j, i)
            state.last_pops[j][i] = copy(cur_pop)
            state.best_sub_pops[j][i] = best_sub_pop(cur_pop; topn=options.topn)
            write_trace(cur_trace, options.tracing_file)
            state.num_evals[j][i] += cur_num_evals
            _record_surrogate_report!(state, surrogate_report, j, options)
            dataset = datasets[j]
            cur_maxsize = state.cur_maxsizes[j]

            #! format: off
            update_hall_of_fame!(state.halls_of_fame[j], cur_pop.members, dataset, options)
            update_hall_of_fame!(
                state.halls_of_fame[j], best_seen.members[best_seen.exists], dataset, options
            )
            #! format: on
            cycle_hook = PopulationSeedingModule.CYCLE_SNAPSHOT_HOOK[]
            cycle_hook === nothing || Base.invokelatest(cycle_hook,
                (; version=1, stage=:cycle, output=j, population=i,
                    evaluations=deepcopy(state.num_evals), cycle_evaluations=cur_num_evals, datasets, options,
                    halls_of_fame=deepcopy(state.halls_of_fame),
                    populations=deepcopy(state.last_pops)))

            # Dominating pareto curve - must be better than all simpler equations
            dominating = calculate_pareto_frontier(state.halls_of_fame[j])

            if options.save_to_file
                save_to_file(dominating, nout, j, dataset, options, ropt)
            end

            # Update plugin state (e.g. parsimony frequency table) from the
            # population the worker actually produced, before migration mixes
            # in pareto/seed/best-of-each members from outside this cycle.
            strictmap(options.plugins, state.plugin_states[j]) do plugin, pstate
                return on_generation_end!(
                    pstate, plugin, state, dataset, options, ropt, cur_pop
                )
            end

            ###################################################################
            # Migration #######################################################
            if options.migration
                migration_rng = _search_rng(options, j, i, completed_iteration, 3)
                source = random_migration_source(options, i; rng=migration_rng)
                if source !== nothing
                    destination_profile = migration_profile(options, i)
                    candidates = migration_candidates(
                        state.best_sub_pops[j], source;
                        policy=options.migration_policy,
                        destination_pop=cur_pop,
                        profile=destination_profile,
                    )
                    migrate!(
                        candidates => cur_pop,
                        options;
                        frac=options.fraction_replaced,
                        rng=migration_rng,
                    )
                end
            end
            if options.hof_migration && length(dominating) > 0
                migration_rng = _search_rng(options, j, i, completed_iteration, 4)
                destination_profile = migration_profile(options, i)
                hof_candidates = compatible_migration_candidates(
                    dominating, destination_profile
                )
                if !isempty(hof_candidates)
                    migrate!(
                        hof_candidates => cur_pop,
                        options;
                        frac=options.fraction_replaced_hof,
                        rng=migration_rng,
                    )
                end
            end
            if !isempty(state.seed_members[j])
                migration_rng = _search_rng(options, j, i, completed_iteration, 5)
                migrate!(
                    compatible_migration_candidates(state.seed_members[j], migration_profile(options, i)) => cur_pop,
                    options;
                    frac=options.fraction_replaced_guesses,
                    rng=migration_rng,
                )
            end
            ###################################################################

            state.cycles_remaining[j] -= 1
            if state.cycles_remaining[j] > 0
                total_cycles = ropt.niterations * options.populations
                state.cur_maxsizes[j] = get_cur_maxsize(;
                    options, total_cycles, cycles_remaining=state.cycles_remaining[j]
                )
                if !isnothing(progress_bar)
                    head_node_occupation = estimate_work_fraction(resource_monitor)
                    cycles_elapsed = total_cycles * nout - sum(state.cycles_remaining)
                    iterations_elapsed = cycles_elapsed ÷ options.populations
                    update_progress_bar!(
                        progress_bar,
                        iterations_elapsed,
                        only(state.halls_of_fame),
                        only(datasets),
                        options,
                        equation_speed,
                        head_node_occupation,
                        ropt.parallelism,
                    )
                end
            end
            if ropt.logger !== nothing
                logging_callback!(ropt.logger; state, datasets, ropt, options)
            end
        end
        yield()

        ################################################################
        ## Search statistics
        elapsed_since_speed_recording = time() - last_speed_recording_time
        if elapsed_since_speed_recording > 1.0
            num_evals_since_last, num_evals_last = let s = sum(sum, state.num_evals)
                s - num_evals_last, s
            end
            current_speed = num_evals_since_last / elapsed_since_speed_recording
            push!(equation_speed, current_speed)
            average_over_m_measurements = 20 # 20 second running average
            if length(equation_speed) > average_over_m_measurements
                deleteat!(equation_speed, 1)
            end
            last_speed_recording_time = time()
        end
        ################################################################

        ################################################################
        ## Printing code
        elapsed = time() - last_print_time
        # Update if time has passed
        if elapsed > print_every_n_seconds
            if ropt.verbosity > 0 && !ropt.progress && length(equation_speed) > 0

                # Dominating pareto curve - must be better than all simpler equations
                head_node_occupation = estimate_work_fraction(resource_monitor)
                total_cycles = ropt.niterations * options.populations
                print_search_state(
                    state.halls_of_fame,
                    datasets;
                    options,
                    equation_speed,
                    total_cycles,
                    state.cycles_remaining,
                    head_node_occupation,
                    parallelism=ropt.parallelism,
                    width=options.terminal_width,
                )
            end
            last_print_time = time()
        end
        ################################################################

        ################################################################
        ## Early stopping code
        stop_flags = (
            check_for_loss_threshold(state.halls_of_fame, options),
            check_for_user_quit(state.stdin_reader),
            check_for_timeout(start_time, options),
            check_max_evals(state.num_evals, options),
        )
        if any(stop_flags)
            _statistics_stop!(statistics, stop_flags)
            break
        end
        # Stop before starting work whose result cannot be received. All
        # initialized islands and their serial frontiers remain intact.
        # Use the cycle-local cur_maxsize captured before the progress update.
        # Other populations already own up to populations - 1 pending
        # results. Drain those when they cover the remaining iteration
        # budget instead of evolving results that cannot be received.
        if population_ready && state.cycles_remaining[j] >= options.populations
            worker_idx = assign_next_worker!(
                state.worker_assignment;
                out=j,
                pop=i,
                parallelism=ropt.parallelism,
                state.procs,
            )
            iteration = _search_iteration(progression, j, i)

            in_pop = copy(cur_pop::Population{T,L,N})
            worker_plugin_states = strictmap(
                options.plugins, returned_plugin_states, state.plugin_states[j]
            ) do plugin, worker_state, latest_head_state
                refresh_worker_plugin_state(
                    worker_state, latest_head_state, plugin, dataset
                )
            end
            _statistics_submitted!(statistics, j, i, false)
            state.worker_output[j][i] = let surrogate_snapshot = state.surrogate_snapshots[j]
                @sr_spawner(
                    begin
                        _dispatch_s_r_cycle(
                            in_pop,
                            dataset,
                            options;
                            pop=i,
                            out=j,
                            iteration,
                            ropt.verbosity,
                            cur_maxsize,
                            plugin_states=worker_plugin_states,
                            surrogate_snapshot,
                        )
                    end,
                    parallelism = ropt.parallelism,
                    worker_idx = worker_idx
                )
            end
            if ropt.parallelism === :serial
                _publish_completed_serial_frontier!(
                    state, state.worker_output[j][i], j, dataset, options, ropt
                )
            elseif ropt.parallelism in (:multiprocessing, :multithreading)
                state.tasks[j][i] = @filtered_async put!(
                    state.channels[j][i], fetch(state.worker_output[j][i])
                )
            end
        end
        ################################################################
    end
    if !isnothing(progress_bar)
        finish!(progress_bar)
    end
    _statistics_loop_finished!(statistics, state)
    return nothing
end

function _coerce_final_refinement_options(value)
    value === nothing && return nothing
    value === true && return FinalRefinementOptions()
    value isa FinalRefinementOptions ||
        throw(ArgumentError("final_refinement must be nothing, true, or FinalRefinementOptions."))
    return value
end

function _validation_dataset_for(validation_dataset, index, nout)
    validation_dataset === nothing && return nothing
    if validation_dataset isa Dataset
        nout == 1 || throw(ArgumentError("multi-output validation_dataset must be a vector of Dataset objects."))
        return validation_dataset
    elseif validation_dataset isa AbstractVector
        length(validation_dataset) == nout ||
            throw(DimensionMismatch("validation_dataset must have one Dataset per output."))
        validation_dataset[index] isa Dataset || throw(ArgumentError("validation_dataset entries must be Dataset objects."))
        return validation_dataset[index]
    end
    throw(ArgumentError("validation_dataset must be nothing, a Dataset, or a vector of Dataset objects."))
end

function _library_for_output(library, index, nout)
    library === nothing && return FinalRefinementLibrary()
    if library isa FinalRefinementLibrary
        return library
    elseif library isa AbstractVector
        length(library) == nout || throw(DimensionMismatch("final_refinement_library must have one library per output."))
        library[index] isa FinalRefinementLibrary || throw(ArgumentError("final_refinement_library entries must be FinalRefinementLibrary objects."))
        return library[index]
    end
    throw(ArgumentError("final_refinement_library must be nothing, a FinalRefinementLibrary, or a vector of libraries."))
end

@noinline function _run_final_refinement!(
    state::AbstractSearchState,
    datasets,
    options::AbstractOptions,
    final_refinement,
    final_refinement_library,
    validation_dataset,
)
    refinement = _coerce_final_refinement_options(final_refinement)
    refinement === nothing && return nothing
    nout = length(datasets)
    results = Vector{Any}(undef, nout)
    for j in 1:nout
        result = finalize_search(
            state.halls_of_fame[j],
            datasets[j];
            options,
            populations=state.last_pops[j],
            refinement,
            library=_library_for_output(final_refinement_library, j, nout),
            validation_dataset=_validation_dataset_for(validation_dataset, j, nout),
            rng=_search_rng(options, j, 0, 0, 19),
        )
        state.halls_of_fame[j] = result.hall_of_fame
        results[j] = result
    end
    return results
end

function _finish_search!(
    state::AbstractSearchState,
    datasets,
    ropt::AbstractRuntimeOptions,
    options::AbstractOptions,
)
    if ropt.parallelism in (:multiprocessing, :multithreading)
        outputs = Iterators.flatten(state.worker_output)
        if ropt.parallelism == :multiprocessing
            timedwait(() -> all(isready, outputs), 5.0; pollint=0.01)
        else
            for output in outputs
                wait(output)
            end
        end
    end
    for j in eachindex(datasets, state.plugin_states)
        strictmap(options.plugins, state.plugin_states[j]) do plugin, pstate
            return on_search_end!(pstate, plugin, state, datasets[j], options, ropt)
        end
    end
    return nothing
end

function _tear_down!(
    state::AbstractSearchState,
    datasets,
    ropt::AbstractRuntimeOptions,
    options::AbstractOptions;
    normal_completion::Bool=true,
)
    finished = false
    try
        close_reader!(state.stdin_reader)
        normal_completion && _finish_search!(state, datasets, ropt, options)
        finished = true
    finally
        if ropt.parallelism == :multiprocessing && state.we_created_procs
            if finished
                rmprocs(state.procs)
            else
                # Preserve the wait/hook error if process removal also fails.
                try
                    rmprocs(state.procs)
                catch cleanup_error
                    @warn "Owned worker cleanup failed after teardown error" exception=(cleanup_error, catch_backtrace())
                end
            end
        end
    end
    return nothing
end
@noinline function _format_output(
    state::AbstractSearchState,
    datasets,
    ropt::AbstractRuntimeOptions,
    options::AbstractOptions,
    refinement_results=nothing,
)
    nout = length(datasets)
    out_hof = if ropt.dim_out == 1
        embed_metadata(only(state.halls_of_fame), options, only(datasets))
    else
        map(Fix{2}(embed_metadata, options), state.halls_of_fame, datasets)
    end
    if refinement_results === nothing
        if ropt.return_state
            return (map(Fix{2}(embed_metadata, options), state.last_pops, datasets), out_hof)
        else
            return out_hof
        end
    end
    formatted_results = map(refinement_results, datasets) do result, dataset
        return FinalRefinementResult(
            embed_metadata(result.hall_of_fame, options, dataset),
            embed_metadata(result.original_hall_of_fame, options, dataset),
            result.library,
            result.report,
        )
    end
    out_result = ropt.dim_out == 1 ? only(formatted_results) : formatted_results
    if ropt.return_state
        return (map(Fix{2}(embed_metadata, options), state.last_pops, datasets), out_result)
    else
        return out_result
    end
end

@stable default_mode = "disable" function _dispatch_s_r_cycle(
    in_pop::Population{T,L,N},
    dataset::Dataset,
    options::AbstractOptions;
    pop::Int,
    out::Int,
    iteration::Int,
    verbosity,
    cur_maxsize::Int,
    plugin_states::Tuple,
    initial_num_evals::Float64=0.0,
    surrogate_snapshot=nothing,
) where {T,L,N}
    population_options = profiled_options(options, pop)
    trace = new_trace(population_options)
    trace_iteration_start!(trace, out, pop, iteration, in_pop, population_options)
    num_evals = initial_num_evals
    out_pop, best_seen, evals_from_cycle, surrogate_state = s_r_cycle(
        dataset,
        in_pop,
        options.ncycles_per_iteration,
        cur_maxsize;
        verbosity=verbosity,
        options=population_options,
        trace=trace,
        plugin_states,
        surrogate_snapshot=surrogate_snapshot,
        return_surrogate_state=true,
        trusted_parent_scores=true,
        rng=_search_rng(options, out, pop, iteration, 1),
    )
    num_evals += evals_from_cycle
    out_pop, evals_from_optimize = optimize_and_simplify_population(
        dataset,
        out_pop,
        population_options,
        cur_maxsize,
        trace;
        rng=_search_rng(options, out, pop, iteration, 2),
    )
    num_evals += evals_from_optimize
    if use_batching(options, dataset)
        for i_member in 1:(options.maxsize)
            if best_seen.exists[i_member]
                cost, result_loss = eval_cost(
                    dataset, best_seen.members[i_member], population_options
                )
                best_seen.members[i_member].cost = cost
                best_seen.members[i_member].loss = result_loss
                num_evals += 1
            end
        end
    end
    if population_options.should_optimize_constants &&
       population_options.optimizer_algorithm isa CoreModule.OptionsModule.FrontierLeastSquaresBFGSOptimizer
        num_evals += SingleIterationModule.refine_hof_constants!(
            best_seen, dataset, population_options;
            rng=_search_rng(options, out, pop, iteration, 9),
        )
    end
    report = surrogate_report(
        surrogate_state;
        output=out,
        population=pop,
        iteration=iteration,
    )
    execution_hook = PopulationSeedingModule.POPULATION_EXECUTION_HOOK[]
    execution_hook === nothing || Base.invokelatest(execution_hook,
        (; version=1, stage=:execution, population=pop, output=out, iteration,
            evaluations=num_evals, initial_evaluations=initial_num_evals,
            population_result=deepcopy(out_pop), best_seen=deepcopy(best_seen)))
    return (out_pop, best_seen, trace, num_evals, plugin_states, report)
end
function _info_dump(
    state::AbstractSearchState,
    datasets::Vector{D},
    ropt::AbstractRuntimeOptions,
    options::AbstractOptions,
) where {D<:Dataset}
    nout = length(state.halls_of_fame)

    # Ensure files are saved even when niterations=0, regardless of verbosity
    if options.save_to_file
        for j in 1:nout
            hall_of_fame = state.halls_of_fame[j]
            dataset = datasets[j]
            dominating = calculate_pareto_frontier(hall_of_fame)
            save_to_file(dominating, nout, j, dataset, options, ropt)
        end
    end

    ropt.verbosity <= 0 && return nothing

    if nout > 1
        @info "Final populations:"
    else
        @info "Final population:"
    end
    for (j, (hall_of_fame, dataset)) in enumerate(zip(state.halls_of_fame, datasets))
        if nout > 1
            @info "Output $j:"
        end
        equation_strings = string_dominating_pareto_curve(
            hall_of_fame,
            dataset,
            options;
            width=@something(
                options.terminal_width,
                ropt.progress ? displaysize(stdout)[2] : nothing,
                Some(nothing)
            )
        )
        println(equation_strings)
    end

    if options.save_to_file
        output_directory = joinpath(
            something(options.output_directory, "outputs"), ropt.run_id
        )
        @info "Results saved to:"
        for j in 1:nout
            filename = nout > 1 ? "hall_of_fame_output$(j).csv" : "hall_of_fame.csv"
            output_file = joinpath(output_directory, filename)
            println("  - ", output_file)
        end
    end
    return nothing
end

include("MLJInterface.jl")
using .MLJInterfaceModule:
    get_options,
    SRRegressor,
    MultitargetSRRegressor,
    SRTestRegressor,
    MultitargetSRTestRegressor,
    machine,
    fit!,
    predict,
    report

# Hack to get static analysis to work from within tests:
@ignore include("../test/runtests.jl")

# TODO: Hack to force ConstructionBase version
using ConstructionBase: ConstructionBase as _

include("precompile.jl")
redirect_stdout(devnull) do
    redirect_stderr(devnull) do
        return do_precompilation(Val(:precompile))
    end
end

end #module SR
