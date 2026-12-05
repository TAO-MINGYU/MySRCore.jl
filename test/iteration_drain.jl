using Distributed: Distributed

struct IterationDrainCounter <: MySRCore.SymbolicRegression.AbstractPlugin
    cycles::Base.RefValue{Int}
    generations::Base.RefValue{Int}
    ends::Base.RefValue{Int}
end
function MySRCore.SymbolicRegression.on_cycle_start!(
    _, plugin::IterationDrainCounter, cycle_idx::Int, ncycles::Int, options
)
    plugin.cycles[] += 1
    return nothing
end
function MySRCore.SymbolicRegression.on_generation_end!(
    _, plugin::IterationDrainCounter, state, dataset, options, ropt, pop
)
    plugin.generations[] += 1
    return nothing
end
function MySRCore.SymbolicRegression.on_search_end!(
    _, plugin::IterationDrainCounter, state, dataset, options, ropt
)
    plugin.ends[] += 1
    return nothing
end

function iteration_drain_options(populations; kws...)
    SR = MySRCore.SymbolicRegression
    return SR.Options(;
        binary_operators=(+, *), unary_operators=(), default_plugins=(),
        populations, population_size=4, tournament_selection_n=2,
        ncycles_per_iteration=2, maxsize=8, seed=22119, deterministic=true,
        parent_selection=:tournament, should_optimize_constants=false,
        should_simplify=false, child_refinement=:none, save_to_file=false,
        input_stream=devnull, kws...,
    )
end

if get(ENV, "MYSR_DRAIN_ONLY_PARALLEL", "0") != "1"
@testset "Iteration exhaustion drains exactly the requested native cycles" begin
    SR = MySRCore.SymbolicRegression
    X = reshape(collect(range(-1., 1.; length=16)), 1, :)
    y = vec(X).^2 .+ .3
    for (populations, niterations, outputs) in
        ((1, 1, 1), (3, 1, 1), (3, 2, 1), (3, 1, 2), (3, 2, 2), (2, 0, 1))
        plugin = IterationDrainCounter(Ref(0), Ref(0), Ref(0))
        options = iteration_drain_options(populations; plugins=(plugin,))
        target = outputs == 1 ? y : permutedims(hcat(y, .4 .* vec(X) .+ .2))
        result = SR.equation_search(X, target; options, niterations,
            parallelism=:serial, runtests=false, verbosity=0, progress=false,
            return_state=true, return_statistics=true)
        stats = result.statistics
        expected = outputs * niterations * populations
        @test sum(sum, stats.dispatches.initial_submitted) ==
            (niterations > 0 ? outputs * populations : 0)
        @test sum(sum, stats.dispatches.initial_submitted) +
            sum(sum, stats.dispatches.continuation_submitted) == expected
        @test sum(sum, stats.dispatches.received) == expected
        @test sum(sum, stats.dispatches.uncollected_at_stop) == 0
        @test !stats.dispatches.uncollected_work_unmeasured
        @test plugin.cycles[] == expected * options.ncycles_per_iteration
        @test plugin.generations[] == expected
        @test plugin.ends[] == outputs
        @test stats.iterations_exhausted && stats.stop_reason === :iterations
        @test sum(length(pop.members) for output in first(result.result) for pop in output) ==
            outputs * populations * 4
        @test all(isfinite(m.loss) for output in first(result.result) for pop in output for m in pop.members)
    end
end
end

if get(ENV, "MYSR_DRAIN_PARALLEL_TESTS", "0") == "1"
@testset "Iteration drain preserves concurrent completion and worker ownership" begin
    SR = MySRCore.SymbolicRegression
    X = reshape(collect(range(-1., 1.; length=16)), 1, :)
    y = vec(X).^2 .+ .3
    for mode in (:multithreading, :multiprocessing), niterations in (1, 2)
        before = copy(Distributed.workers())
        options = iteration_drain_options(3; deterministic=false)
        launcher = function(count; lazy, exeflags)
            Distributed.addprocs(count; lazy, exeflags=`$exeflags --threads=1`)
        end
        workers = mode === :multiprocessing ? (; numprocs=1, addprocs_function=launcher) : NamedTuple()
        result = SR.equation_search(X, y; options, niterations, parallelism=mode,
            runtests=false, verbosity=0, progress=false, return_state=true,
            return_statistics=true, workers...)
        stats = result.statistics
        @test sum(sum, stats.dispatches.received) == 3 * niterations
        @test sum(sum, stats.dispatches.initial_submitted) +
            sum(sum, stats.dispatches.continuation_submitted) == 3 * niterations
        @test sum(sum, stats.dispatches.uncollected_at_stop) == 0
        @test !stats.dispatches.uncollected_work_unmeasured
        @test stats.iterations_exhausted && stats.stop_reason === :iterations
        @test sum(length(pop.members) for output in first(result.result) for pop in output) == 12
        @test all(isfinite(m.loss) for output in first(result.result) for pop in output for m in pop.members)
        @test Distributed.workers() == before
    end
end
end
