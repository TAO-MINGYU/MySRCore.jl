using MySRCore, Test, Distributed

const lifecycle_test_definition = :(module LifecycleCleanupTestSupport
    using MySRCore, Distributed
    const ENDS = Ref(0)
    struct Probe <: MySRCore.SymbolicRegression.AbstractPlugin
        failure::Symbol
    end
    function MySRCore.SymbolicRegression.on_cycle_start!(
        _, probe::Probe, cycle::Int, ncycles::Int, options
    )
        probe.failure === :cycle && error("lifecycle cycle sentinel")
        return nothing
    end
    function MySRCore.SymbolicRegression.on_search_end!(
        _, probe::Probe, state, dataset, options, ropt
    )
        ENDS[] += 1
        probe.failure === :end && error("lifecycle end sentinel")
        return nothing
    end
    function lifecycle_workers(count, definition; lazy=false, exeflags)
        pids = addprocs(count; lazy, exeflags=`$exeflags --threads=1`)
        try
            for pid in pids
                remotecall_wait(Core.eval, pid, Main, definition)
            end
        catch
            rmprocs(pids)
            rethrow()
        end
        return pids
    end
end)
Core.eval(Main, lifecycle_test_definition)

function lifecycle_options(; plugins=())
    SR = MySRCore.SymbolicRegression
    return SR.Options(;
        binary_operators=(+, *), unary_operators=(), default_plugins=(), plugins,
        populations=1, population_size=4, tournament_selection_n=2,
        ncycles_per_iteration=1, maxsize=8, seed=41,
        should_optimize_constants=false, should_simplify=false,
        child_refinement=:none, save_to_file=false, input_stream=devnull,
    )
end

function lifecycle_error(f)
    try
        f()
        return nothing
    catch exception
        return exception
    end
end

@testset "Search cleanup respects worker ownership and completion" begin
    SR = MySRCore.SymbolicRegression
    support = Main.LifecycleCleanupTestSupport
    X = reshape(collect(range(-1., 1.; length=8)), 1, :)
    y = vec(X) .+ 0.2

    # Import failure occurs after the configured launcher returns real IDs.
    created = Int[]
    launcher = function(count; lazy, exeflags)
        append!(created, support.lifecycle_workers(
            count, lifecycle_test_definition; lazy, exeflags))
        return copy(created)
    end
    try
        exception = lifecycle_error() do
            SR.equation_search(X, y; options=lifecycle_options(), niterations=0,
                parallelism=:multiprocessing, numprocs=1, addprocs_function=launcher,
                worker_imports=[:MySRLifecycleCleanupMissingWorkerModule20261106],
                runtests=false, verbosity=0, progress=false)
        end
        @test exception !== nothing
        @test occursin("MySRLifecycleCleanupMissingWorkerModule20261106", sprint(showerror, exception))
        @test length(created) == 1
        @test all(pid -> pid ∉ workers(), created)
    finally
        remaining = intersect(created, workers())
        isempty(remaining) || rmprocs(remaining)
    end

    # A search-body failure must clean owned workers without an end callback;
    # an end-callback failure must also clean them and preserve its root cause.
    for failure in (:cycle, :end)
        empty!(created)
        support.ENDS[] = 0
        try
            exception = lifecycle_error() do
                SR.equation_search(X, y;
                    options=lifecycle_options(plugins=(support.Probe(failure),)),
                    niterations=failure === :cycle ? 1 : 0,
                    parallelism=:multiprocessing, numprocs=1, addprocs_function=launcher,
                    runtests=false, verbosity=0, progress=false)
            end
            @test exception !== nothing
            @test occursin("lifecycle $failure sentinel", sprint(showerror, exception))
            @test support.ENDS[] == (failure === :end ? 1 : 0)
            @test length(created) == 1
            @test all(pid -> pid ∉ workers(), created)
        finally
            remaining = intersect(created, workers())
            isempty(remaining) || rmprocs(remaining)
        end
    end

    # The caller keeps ownership of explicitly supplied workers on failure.
    external = support.lifecycle_workers(1, lifecycle_test_definition;
        exeflags=`--project=$(dirname(Base.active_project()))`)
    support.ENDS[] = 0
    try
        exception = lifecycle_error() do
            SR.equation_search(X, y;
                options=lifecycle_options(plugins=(support.Probe(:end),)),
                niterations=0, parallelism=:multiprocessing, procs=external,
                runtests=false, verbosity=0, progress=false)
        end
        @test exception !== nothing
        @test occursin("lifecycle end sentinel", sprint(showerror, exception))
        @test support.ENDS[] == 1
        @test only(external) in workers()
        @test remotecall_fetch(myid, only(external)) == only(external)
    finally
        remaining = intersect(external, workers())
        isempty(remaining) || rmprocs(remaining)
    end
end
