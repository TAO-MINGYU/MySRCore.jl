using Random: Random
using Distributed: Distributed

struct InitialPopulationCounter <: MySRCore.SymbolicRegression.AbstractPlugin
    proposals::Base.RefValue{Int}
end
function MySRCore.SymbolicRegression.init_member(
    _, plugin::InitialPopulationCounter, dataset, options
)
    plugin.proposals[] += 1
    return nothing
end

function initial_population_options(; kws...)
    SR = MySRCore.SymbolicRegression
    return SR.Options(;
        binary_operators=(+, *), unary_operators=(), default_plugins=(),
        populations=3, population_size=4, tournament_selection_n=2,
        ncycles_per_iteration=1, maxsize=8, seed=22913, deterministic=true,
        parent_selection=:tournament, should_optimize_constants=false,
        should_simplify=false, child_refinement=:none, save_to_file=false,
        input_stream=devnull, kws...,
    )
end

function initial_population_key(member, options; identity=true)
    SR = MySRCore.SymbolicRegression
    scientific = (SR.string_tree(member.tree, options),
        copy(first(SR.get_scalar_constants(member.tree))),
        member.loss, member.cost, getfield(member, :complexity))
    return identity ? (scientific..., member.parent, member.birth, member.ref) : scientific
end

if get(ENV, "MYSR_INITIAL_POPULATION_ONLY_PARALLEL", "0") != "1"
@testset "Unreceived initial populations retain independent valid state" begin
    SR = MySRCore.SymbolicRegression
    @test SR.PopulationSeedingModule.INITIALIZATION_SNAPSHOT_HOOK[] === nothing
    X = reshape(collect(range(-1., 1.; length=16)), 1, :)
    y = .7 .* vec(X) .+ .2
    options = initial_population_options(; early_stop_condition=1e-20)
    datasets = [SR.Dataset(X, y)]
    ropt = SR.RuntimeOptions(; parallelism=:serial, niterations=2,
        verbosity=0, progress=false, runtests=false, return_state=true)
    SR._validate_options(datasets, ropt, options)
    state = SR._create_workers(datasets, ropt, options)
    try
        SR._initialize_search!(state, datasets, ropt, options, nothing,
            ["0.7*x1+0.2"], nothing)
        expected = [[initial_population_key(m, options) for m in entry[1].members]
            for entry in only(state.worker_output)]
        SR._warmup_search!(state, datasets, ropt, options)
        @test [length(p.members) for p in only(state.last_pops)] == [4, 4, 4]
        @test [[initial_population_key(m, options) for m in p.members]
            for p in only(state.last_pops)] == expected
        @test all(isempty(p.members) for p in only(state.best_sub_pops))
        # The polynomial seed is scored before any population-search cycle.
        @test only(state.num_evals) == [2.0, 0.0, 0.0]
        for i in 1:3
            retained = state.last_pops[1][i]
            returned = state.worker_output[1][i][1]
            @test retained !== returned && retained.members !== returned.members
            @test all(a !== b && a.tree !== b.tree
                for a in retained.members for b in returned.members)
        end
        # A worker-owned result can be modified without changing the checkpoint.
        state.worker_output[1][1][1].members[1].loss = 12345.
        @test [initial_population_key(m, options) for m in state.last_pops[1][1].members] == expected[1]
    finally
        SR._tear_down!(state, datasets, ropt, options)
    end
end

@testset "Early-stop checkpoints restore without regenerating populations" begin
    SR = MySRCore.SymbolicRegression
    X = reshape(collect(range(-1., 1.; length=16)), 1, :)
    y = .7 .* vec(X) .+ .2
    for outputs in (1, 2), batching in (false, true)
        plugin = InitialPopulationCounter(Ref(0))
        options = initial_population_options(; plugins=(plugin,),
            early_stop_condition=1e-20, batching, batch_size=8)
        target = outputs == 1 ? y : permutedims(hcat(y, -.2 .* vec(X) .+ .4))
        guesses = outputs == 1 ? ["0.7*x1+0.2"] : [["0.7*x1+0.2"], ["-0.2*x1+0.4"]]
        result = SR.equation_search(X, target; options, niterations=2,
            parallelism=:serial, guesses, runtests=false, verbosity=0,
            progress=false, return_state=true, return_statistics=true)
        stats = result.statistics
        @test stats.stop_flags.loss_threshold && !stats.iterations_exhausted
        @test sum(sum, stats.dispatches.received) == 0
        @test !stats.dispatches.uncollected_work_unmeasured
        @test all(length(p.members) == 4 for out in first(result.result) for p in out)
        @test all(isfinite(m.loss) for out in first(result.result) for p in out for m in p.members)
        @test plugin.proposals[] == outputs * 12
        before = deepcopy(result.result)
        plugin.proposals[] = 0
        restored = SR.equation_search(X, target; options, niterations=0,
            parallelism=:serial, saved_state=result.result, runtests=false,
            verbosity=0, progress=false, return_state=true, return_statistics=true)
        @test plugin.proposals[] == 0
        @test sum(sum, restored.statistics.dispatches.initial_submitted) == 0
        @test all(length(p.members) == 4 for out in first(restored.result) for p in out)
        for (out_before, out_after, out_saved) in zip(first(before), first(restored.result), first(result.result))
            @test [[initial_population_key(m, options; identity=false) for m in p.members]
                for p in out_before] ==
                [[initial_population_key(m, options; identity=false) for m in p.members]
                for p in out_after]
            # strip_metadata retains refs; the existing output wrapper creates
            # children whose parent is the restored member's original ref.
            @test [[m.parent for m in p.members] for p in out_after] ==
                [[m.ref for m in p.members] for p in out_before]
            @test [[initial_population_key(m, options) for m in p.members]
                for p in out_before] ==
                [[initial_population_key(m, options) for m in p.members]
                for p in out_saved]
        end
    end
end

@testset "Restored initial members receive current weighted losses" begin
    SR = MySRCore.SymbolicRegression
    X = reshape(collect(range(-1., 1.; length=16)), 1, :)
    y = .7 .* vec(X) .+ .2
    weights = collect(range(.2, 1.8; length=16))
    plugin = InitialPopulationCounter(Ref(0))
    options = initial_population_options(; plugins=(plugin,), early_stop_condition=1e-20)
    result = SR.equation_search(X, y; options, weights, niterations=2,
        parallelism=:serial, guesses=["0.7*x1+0.2"], runtests=false,
        verbosity=0, progress=false, return_state=true)
    plugin.proposals[] = 0
    shifted = y .+ .15
    restored = SR.equation_search(X, shifted; options, weights, niterations=0,
        parallelism=:serial, saved_state=result, runtests=false, verbosity=0,
        progress=false, return_state=true)
    @test plugin.proposals[] == 0
    for out in first(restored), population in out, member in population.members
        prediction, complete = SR.eval_tree_array(member.tree, X, options)
        @test complete
        @test member.loss ≈ sum(weights .* abs2.(prediction .- shifted)) / sum(weights)
    end
end
end

if get(ENV, "MYSR_INITIAL_POPULATION_PARALLEL_TESTS", "0") == "1"
@testset "Early-stop population retention preserves concurrent worker ownership" begin
    SR = MySRCore.SymbolicRegression
    X = reshape(collect(range(-1., 1.; length=16)), 1, :)
    y = .7 .* vec(X) .+ .2
    for mode in (:multithreading, :multiprocessing)
        before = copy(Distributed.workers())
        options = initial_population_options(; deterministic=false, early_stop_condition=1e-20)
        launcher = function(count; lazy, exeflags)
            Distributed.addprocs(count; lazy, exeflags=`$exeflags --threads=1`)
        end
        workers = mode === :multiprocessing ? (; numprocs=1, addprocs_function=launcher) : NamedTuple()
        result = SR.equation_search(X, y; options, niterations=2,
            parallelism=mode, guesses=["0.7*x1+0.2"], runtests=false,
            verbosity=0, progress=false, return_state=true, return_statistics=true,
            workers...)
        @test result.statistics.stop_flags.loss_threshold
        @test !result.statistics.iterations_exhausted
        @test all(length(p.members) == 4 for out in first(result.result) for p in out)
        @test all(isfinite(m.loss) for out in first(result.result) for p in out for m in p.members)
        @test Distributed.workers() == before
    end
end
end
