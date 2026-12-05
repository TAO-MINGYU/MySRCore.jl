using Distributed: Distributed

struct StopRedispatchCounter <: MySRCore.SymbolicRegression.AbstractPlugin
    cycles::Base.RefValue{Int}
end
function MySRCore.SymbolicRegression.on_cycle_start!(
    _, plugin::StopRedispatchCounter, cycle_idx::Int, ncycles::Int, options
)
    plugin.cycles[] += 1
    return nothing
end

if get(ENV, "MYSR_STOP_ONLY_PARALLEL", "0") != "1"
@testset "Terminating iterations start no unreceivable continuation" begin
    SR = MySRCore.SymbolicRegression
    X = reshape(collect(range(-1., 1.; length=12)), 1, :)
    y = vec(X).^2 .+ .3
    for populations in (1, 3), outputs in (1, 2), kind in (:loss, :max_evals, :timeout, :quit)
        counter = StopRedispatchCounter(Ref(0))
        stream = kind === :quit ? SearchStatisticsQuitStream(0) : devnull
        stop = kind === :loss ? (; early_stop_condition=(_, _) -> true) :
            kind === :max_evals ? (; max_evals=1) :
            kind === :timeout ? (; timeout_in_seconds=0.0) : NamedTuple()
        options = SR.Options(;
            binary_operators=(+, *), unary_operators=(), default_plugins=(),
            plugins=(counter,), populations, population_size=4, tournament_selection_n=2,
            ncycles_per_iteration=2, maxsize=8, seed=23020, deterministic=true,
            parent_selection=:tournament, should_optimize_constants=false,
            should_simplify=false, child_refinement=:none, save_to_file=false,
            input_stream=stream, stop...,
        )
        target = outputs == 1 ? y : permutedims(hcat(y, .4 .* y .+ .2))
        result = SR.equation_search(X, target; options, niterations=3,
            parallelism=:serial, runtests=false, verbosity=0, progress=false,
            return_state=true, return_statistics=true)
        stats = result.statistics
        expected = kind === :loss ? :loss_threshold : kind === :quit ? :user_quit : kind
        @test stats.stop_reason === expected
        initial = if kind !== :loss
            outputs * populations
        elseif outputs == 1
            # The built-in polynomial seed already gives the loss check a frontier.
            0
        else
            (outputs - 1) * populations + 1
        end
        received = kind === :loss ? 0 : 1
        @test sum(sum, stats.dispatches.initial_submitted) == initial
        @test sum(sum, stats.dispatches.continuation_submitted) == 0
        @test sum(sum, stats.dispatches.received) == received
        @test sum(sum, stats.dispatches.uncollected_at_stop) == initial - received
        @test counter.cycles[] == 2 * initial
        @test all(length(pop.members) == 4 for output in first(result.result) for pop in output)
        @test all(isfinite(m.loss) for output in first(result.result) for pop in output for m in pop.members)
        @test !stats.iterations_exhausted
    end
end
end

if get(ENV, "MYSR_STOP_PARALLEL_TESTS", "0") == "1"
@testset "Stop-before-redispatch preserves concurrent cleanup" begin
    SR = MySRCore.SymbolicRegression
    X = reshape(collect(range(-1., 1.; length=12)), 1, :)
    y = vec(X).^2 .+ .3
    for mode in (:multithreading, :multiprocessing)
        before = copy(Distributed.workers())
        options = SR.Options(;
            binary_operators=(+, *), unary_operators=(), default_plugins=(),
            populations=3, population_size=4, tournament_selection_n=2,
            ncycles_per_iteration=2, maxsize=8, seed=23020,
            parent_selection=:tournament, should_optimize_constants=false,
            should_simplify=false, child_refinement=:none, save_to_file=false,
            input_stream=devnull, early_stop_condition=(_, _) -> true,
        )
        launcher = function(count; lazy, exeflags)
            Distributed.addprocs(count; lazy, exeflags=`$exeflags --threads=1`)
        end
        workers = mode === :multiprocessing ? (; numprocs=1, addprocs_function=launcher) : NamedTuple()
        result = SR.equation_search(X, y; options, niterations=3,
            parallelism=mode, runtests=false, verbosity=0, progress=false,
            return_state=true, return_statistics=true, workers...)
        stats = result.statistics
        @test stats.stop_reason === :loss_threshold
        @test sum(sum, stats.dispatches.initial_submitted) == 3
        @test sum(sum, stats.dispatches.continuation_submitted) == 0
        @test sum(sum, stats.dispatches.received) == 1
        @test sum(sum, stats.dispatches.uncollected_at_stop) == 2
        @test all(length(pop.members) == 4 for output in first(result.result) for pop in output)
        @test all(isfinite(m.loss) for output in first(result.result) for pop in output for m in pop.members)
        @test Distributed.workers() == before
    end
end
end
