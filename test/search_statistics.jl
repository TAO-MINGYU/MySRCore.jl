using Random: Random
using Distributed: Distributed

# A real readable stream whose first drain is empty and next read supplies quit.
# This tests the existing user predicate without modifying search stopping code.
mutable struct SearchStatisticsQuitStream <: IO
    reads::Int
end
Base.isreadable(::SearchStatisticsQuitStream) = true
Base.start_reading(::SearchStatisticsQuitStream) = nothing
Base.stop_reading(::SearchStatisticsQuitStream) = nothing
function MySRCore.SymbolicRegression.SearchUtilsModule.read_available_nonblocking(
    stream::SearchStatisticsQuitStream
)
    stream.reads += 1
    return stream.reads == 1 ? UInt8[] : UInt8[0x71, 0x0a]
end

@testset "Opt-in search statistics preserve native results" begin
    SR = MySRCore.SymbolicRegression
    X = reshape(collect(range(-1.0, 1.0; length=12)), 1, :)
    y = vec(X) .^ 2 .+ 0.3
    make_options(; kws...) = SR.Options(;
        binary_operators=(+, *), unary_operators=(), default_plugins=(),
        populations=3, population_size=6, tournament_selection_n=2,
        ncycles_per_iteration=1, maxsize=8, seed=113, deterministic=true,
        parent_selection=:tournament, should_optimize_constants=false,
        should_simplify=false, child_refinement=:none, save_to_file=false,
        input_stream=devnull, kws...,
    )
    run_search(options; kws...) = SR.equation_search(
        X, y; options, niterations=2, parallelism=:serial,
        runtests=false, verbosity=0, progress=false, return_state=true, kws...,
    )
    member_key(member, options) = (
        SR.string_tree(member.tree, options),
        copy(first(SR.get_scalar_constants(member.tree))),
        member.loss, member.cost, member.birth, member.ref, member.parent,
        getfield(member, :complexity),
    )
    function state_key(result, options)
        populations, hall = result
        halls = hall isa AbstractVector ? hall : [hall]
        return (
            [[[member_key(m, options) for m in pop.members] for pop in output]
                for output in populations],
            [(copy(hof.exists), [member_key(m, options) for m in hof.members])
                for hof in halls],
        )
    end
    @test SR.search_statistics_schema_version() === 1
    @test MySRCore.search_statistics_schema_version() === 1
    @test SR._statistics_start(nothing) === nothing
    @test SR._statistics_phase!(nothing, 1, nothing) === nothing
    linear_statistics = SR._format_search_statistics(
        SR.SearchStatisticsObserver(1, 3),
        SR.RuntimeOptions(parallelism=:serial, niterations=0, verbosity=0, progress=false),
        make_options(; optimizer_algorithm="LinearBFGS"),
    )
    @test linear_statistics.evaluation_accounting.optimizer_budget_basis ===
        :scalar_calls_plus_linear_basis_trees_plus_ad_request_proxy
    @test linear_statistics.evaluation_accounting.physical_work_complete === false
    residual_statistics = SR._format_search_statistics(
        SR.SearchStatisticsObserver(1, 3),
        SR.RuntimeOptions(parallelism=:serial, niterations=0, verbosity=0, progress=false),
        make_options(; optimizer_algorithm="LeastSquaresBFGS"),
    )
    @test residual_statistics.evaluation_accounting.optimizer_budget_basis ===
        :scalar_calls_plus_linear_basis_trees_plus_residual_trees_plus_ad_request_proxy
    @test residual_statistics.evaluation_accounting.physical_work_complete === false

    # Stateful callbacks are intentionally external to the report. Both runs
    # must execute the exact same true calls and callback sequence.
    events = Any[]
    objective = function (tree, data, options)
        push!(events, (:objective, SR.string_tree(tree, options)))
        prediction, complete = SR.eval_tree_array(tree, data.X, options)
        complete || return Inf
        return sum(abs2, prediction .- data.y) / data.n
    end
    stop = function (loss, complexity)
        push!(events, (:stop, loss, complexity))
        return false
    end
    options = make_options(; loss_function=objective, early_stop_condition=stop)
    previous_birth = SR.UtilsModule.pseudo_time[]
    try
        SR.UtilsModule.pseudo_time[] = 0
        Random.seed!(917)
        plain = run_search(options)
        plain_key = state_key(plain, options)
        plain_events = copy(events)
        plain_rng = rand(UInt64, 8)
        empty!(events)
        SR.UtilsModule.pseudo_time[] = 0
        Random.seed!(917)
        before = time_ns()
        observed = run_search(options; return_statistics=true)
        external_seconds = Float64(time_ns() - before) / 1.0e9
        @test isequal(state_key(observed.result, options), plain_key)
        @test isequal(events, plain_events)
        @test rand(UInt64, 8) == plain_rng
        @test !isempty(plain_events)
        @test any(event -> first(event) == :stop, plain_events)

        stats = observed.statistics
        @test stats.schema_version === 1
        @test stats.scope === :equation_search_invocation
        @test stats.parallelism === :serial
        @test stats.n_outputs == 1
        @test stats.populations == 3
        @test stats.stop_reason === :iterations
        @test !any(values(stats.stop_flags))
        @test stats.iterations_exhausted
        @test stats.requested_limits == (
            niterations=2, timeout_in_seconds=nothing, max_evals=nothing,
            early_stop_condition_enabled=true,
        )
        dispatches = stats.dispatches
        @test dispatches.scope === :search_cycles_only
        @test sum(sum, dispatches.initial_submitted) == 3
        @test sum(sum, dispatches.received) == 6
        @test sum(sum, dispatches.continuation_submitted) == 3
        @test sum(sum, dispatches.uncollected_at_stop) == 0
        @test !dispatches.uncollected_work_unmeasured
        @test stats.evaluation_accounting.physical_work_complete === false
        @test stats.evaluation_accounting.basis === :native_received_bookkeeping
        @test all(isfinite, values(stats.elapsed_seconds))
        @test all(>=(0.0), values(stats.elapsed_seconds))
        @test stats.elapsed_seconds.internal_search_envelope <= external_seconds + 1.0e-6
        phase_sum = sum(values(Base.structdiff(
            stats.elapsed_seconds, (; internal_search_envelope=nothing)
        )))
        @test phase_sum <= stats.elapsed_seconds.internal_search_envelope
        @test length(stats.reported_evaluations_by_output_population) == 1
        @test length(only(stats.reported_evaluations_by_output_population)) == 3
    finally
        SR.UtilsModule.pseudo_time[] = previous_birth
    end

    # Entry-point and legacy-format coverage includes no search iterations,
    # explicit RuntimeOptions and multioutput state. Initialization remains real.
    empty!(events)
    zero = SR.equation_search(
        X, y; options, niterations=0, parallelism=:serial, runtests=false,
        verbosity=0, progress=false, return_statistics=true,
    )
    @test zero.result isa SR.HallOfFame
    @test zero.statistics.stop_reason === :iterations
    @test zero.statistics.iterations_exhausted
    @test sum(sum, zero.statistics.dispatches.initial_submitted) == 0
    @test sum(sum, zero.statistics.dispatches.received) == 0
    @test !zero.statistics.dispatches.uncollected_work_unmeasured
    @test !any(event -> first(event) == :stop, events)
    data = SR.Dataset(X, y)
    runtime = SR.RuntimeOptions(;
        niterations=0, nout=1, parallelism=:serial, runtests=false,
        return_state=true, verbosity=0, progress=false,
    )
    direct = SR.equation_search([data]; options=make_options(), runtime_options=runtime,
        return_statistics=true)
    @test direct.result isa Tuple
    @test direct.statistics.requested_limits.niterations == 0
    single = SR.equation_search(data; options=make_options(), niterations=0,
        parallelism=:serial, runtests=false, verbosity=0, progress=false,
        return_statistics=true)
    @test single.result isa SR.HallOfFame
    multi = SR.equation_search(X, vcat(reshape(y, 1, :), reshape(2 .* y, 1, :));
        options=make_options(), niterations=1, parallelism=:serial, runtests=false,
        verbosity=0, progress=false, return_state=true, return_statistics=true)
    @test length(last(multi.result)) == 2
    @test multi.statistics.n_outputs == 2
    @test sum(sum, multi.statistics.dispatches.received) == 6
    @test sum(sum, multi.statistics.dispatches.uncollected_at_stop) == 0

    @testset "Early stops preserve trigger priority and initialization accounting" begin
        loss_stop = run_search(make_options(; early_stop_condition=(_, _) -> true);
            return_statistics=true)
        @test loss_stop.statistics.stop_reason === :loss_threshold
        @test loss_stop.statistics.stop_flags.loss_threshold
        @test !loss_stop.statistics.iterations_exhausted
        @test loss_stop.statistics.stop_scope === :initial_population_search
        @test sum(sum, loss_stop.statistics.dispatches.received) == 0
        @test sum(sum, loss_stop.statistics.dispatches.initial_submitted) == 0
        @test sum(sum, loss_stop.statistics.dispatches.uncollected_at_stop) == 0
        max_stop = run_search(make_options(; max_evals=1); return_statistics=true)
        @test max_stop.statistics.stop_reason === :max_evals
        timeout_stop = run_search(make_options(; timeout_in_seconds=0.0);
            return_statistics=true)
        @test timeout_stop.statistics.stop_reason === :timeout
        quit_stream = SearchStatisticsQuitStream(0)
        quit_options = SR.Options(;
            binary_operators=(+, *), unary_operators=(), default_plugins=(),
            populations=3, population_size=6, tournament_selection_n=2,
            ncycles_per_iteration=1, maxsize=8, seed=113, deterministic=true,
            parent_selection=:tournament, should_optimize_constants=false,
            should_simplify=false, child_refinement=:none, save_to_file=false,
            input_stream=quit_stream,
        )
        quit_stop = run_search(quit_options; return_statistics=true)
        @test quit_stop.statistics.stop_reason === :user_quit
        @test quit_stream.reads == 2
        all_stream = SearchStatisticsQuitStream(0)
        all_options = SR.Options(;
            binary_operators=(+, *), unary_operators=(), default_plugins=(),
            populations=3, population_size=6, tournament_selection_n=2,
            ncycles_per_iteration=1, maxsize=8, seed=113, deterministic=true,
            parent_selection=:tournament, should_optimize_constants=false,
            should_simplify=false, child_refinement=:none, save_to_file=false,
            input_stream=all_stream, early_stop_condition=(_, _) -> true,
            timeout_in_seconds=0.0, max_evals=1,
        )
        simultaneous = run_search(all_options; return_statistics=true)
        @test simultaneous.statistics.stop_reason === :loss_threshold
        @test simultaneous.statistics.stop_flags.loss_threshold
        @test simultaneous.statistics.stop_flags.user_quit
        @test simultaneous.statistics.stop_flags.timeout
        # Checking the polynomial fit and scoring its seed count as two
        # evaluations before the first population-search cycle is dispatched.
        @test simultaneous.statistics.stop_flags.max_evals
        @test simultaneous.statistics.stop_scope === :initial_population_search
        @test simultaneous.statistics.dispatches.initial_submitted == [[0, 0, 0]]
        @test simultaneous.statistics.reported_evaluations_by_output_population == [[2.0, 0.0, 0.0]]
        @test all_stream.reads == 2
        for enabled in (false, true)
            failed_options = make_options(;
                early_stop_condition=(_, _) -> error("S1 stop callback failure"))
            @test_throws ErrorException run_search(failed_options;
                return_statistics=enabled)
        end
    end

    warm_options = make_options()
    original = run_search(warm_options)
    warm = run_search(warm_options; saved_state=deepcopy(original), return_statistics=true)
    @test warm.result isa Tuple
    @test sum(sum, warm.statistics.dispatches.received) == 6
    refined = run_search(make_options(); return_statistics=true,
        final_refinement=SR.FinalRefinementOptions(max_evals=1, max_rounds=1))
    @test last(refined.result) isa SR.FinalRefinementResult

    # Actual concurrent smoke is opt-in for an allocation able to own workers.
    if get(ENV, "MYSR_S1_PARALLEL_TESTS", "0") == "1"
        for mode in (:multithreading, :multiprocessing)
            parallel_options = SR.Options(;
                binary_operators=(+, *), unary_operators=(), default_plugins=(),
                populations=3, population_size=6, tournament_selection_n=2,
                ncycles_per_iteration=1, maxsize=8, seed=113,
                parent_selection=:tournament, should_optimize_constants=false,
                should_simplify=false, child_refinement=:none, save_to_file=false,
                input_stream=devnull,
            )
            # The allocated runner can pin the two one-thread workers to its
            # separate physical cores without changing the test/search logic.
            addprocs_single = function (count; lazy, exeflags)
                Distributed.addprocs(count; lazy, exeflags=`$exeflags --threads=1`)
            end
            launcher = isdefined(Main, :MYSR_S1_ADDPROCS) ?
                getfield(Main, :MYSR_S1_ADDPROCS) : addprocs_single
            workers = mode === :multiprocessing ?
                (; numprocs=2, addprocs_function=launcher) : NamedTuple()
            observed = SR.equation_search(X, y; options=parallel_options, niterations=1,
                parallelism=mode, runtests=false, verbosity=0, progress=false,
                return_statistics=true, workers...)
            @test observed.statistics.parallelism === mode
            @test sum(sum, observed.statistics.dispatches.received) == 3
            @test sum(sum, observed.statistics.dispatches.uncollected_at_stop) == 0
        end
    end
end
