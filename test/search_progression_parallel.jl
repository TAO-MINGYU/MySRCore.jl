using Test

struct ProgressionOverlap <: RNGProbeSR.AbstractPlugin
    entered::Threads.Atomic{Int}
    armed::Threads.Atomic{Bool}
    initialized::Threads.Atomic{Bool}
    event_lock::ReentrantLock
    threads::Vector{Int}
    intervals::Vector{NamedTuple}
end
function RNGProbeSR.on_cycle_start!(::Nothing,plugin::ProgressionOverlap,
    cycle::Int,ncycles::Int,options)
    cycle == 1 || return nothing
    plugin.initialized[] || error("A cycle started before the initialization marker.")
    entry = Threads.atomic_add!(plugin.entered,1)
    if !plugin.armed[]
        lock(plugin.event_lock) do
            push!(plugin.threads,Threads.threadid())
        end
        return nothing
    end
    if entry < 2
        # Initialization is already joined. Yielding here avoids imposing an
        # artificial scheduler dependency before the actual busy-work proof.
        deadline = time_ns() + UInt64(10_000_000_000)
        while plugin.entered[] < 2 && time_ns() < deadline
            yield()
        end
        plugin.entered[] >= 2 || error("Two engine worker tasks did not rendezvous within the test bound.")
        thread = Threads.threadid()
        started = time_ns()
        deadline = started + UInt64(100_000_000)
        while time_ns() < deadline
            GC.safepoint()
        end
        finished = time_ns()
        ending_thread = Threads.threadid()
        lock(plugin.event_lock) do
            push!(plugin.threads,thread)
            push!(plugin.intervals,(;thread,ending_thread,started,finished))
        end
    end
    if options.profile.name === :slow
        deadline = time_ns() + UInt64(20_000_000)
        while time_ns() < deadline
            GC.safepoint()
        end
    end
    return nothing
end

struct ProgressionRoundCapture <: RNGProbeSR.AbstractPlugin
    result::Base.RefValue{Any}
end
function RNGProbeSR.on_search_end!(::Nothing,plugin::ProgressionRoundCapture,
    state,dataset,options,ropt)
    snapshot = state.surrogate_snapshots[1]
    plugin.result[] = (
        generation=snapshot === nothing ? 0 : snapshot.generation,
        pending=Dict(round=>sort(collect(keys(reports)))
            for (round,reports) in state.surrogate_round_reports[1]),
    )
    return nothing
end

@testset "Concurrent engine slots and actual surrogate merge progression" begin
    @test Threads.nthreads() >= 2
    overlap = ProgressionOverlap(Threads.Atomic{Int}(0),Threads.Atomic{Bool}(false),
        Threads.Atomic{Bool}(false),ReentrantLock(),Int[],NamedTuple[])
    captured = ProgressionRoundCapture(Ref{Any}(nothing))
    profiles = [RNGProbeSR.IslandProfile(name=:fast),RNGProbeSR.IslandProfile(name=:slow)]
    hook = RNGProbeSR.PopulationSeedingModule.INITIALIZATION_SNAPSHOT_HOOK
    previous_hook = hook[]
    initializations = NamedTuple[]
    hook[] = record -> begin
        push!(initializations,(;phase=overlap.armed[] ? :armed : :unarmed,
            population_sizes=[length(pop.members) for pop in only(record.populations)]))
        overlap.initialized[] = true
        return nothing
    end
    try
        # This call returns only after its complete budget is received. The same
        # plugin/options types warm the head and worker paths without a barrier.
        warm = progression_probe(niterations=1,parallelism=:multithreading,surrogate_enabled=true,
            plugins=(overlap,captured),population_profiles=profiles)
        println((;phase=:unarmed,entries=overlap.entered[],threads=copy(overlap.threads),
            initialization=copy(initializations),received=sum(sum,warm.result.statistics.dispatches.received)))
        flush(stdout)
        @test overlap.entered[] == 2
        @test sum(sum,warm.result.statistics.dispatches.received) == 2
        @test length(initializations) == 1 && only(initializations).phase === :unarmed
        overlap.entered[] == 2 || error("Warm worker observations did not reach the original shared plugin.")
        overlap.entered[] = 0
        overlap.initialized[] = false
        empty!(overlap.threads)
        empty!(overlap.intervals)
        captured.result[] = nothing
        overlap.armed[] = true
        # Each invocation creates fresh options, populations and RNG event storage.
        probe = progression_probe(parallelism=:multithreading,surrogate_enabled=true,
            plugins=(overlap,captured),population_profiles=profiles)
        @test length(overlap.intervals) == 2
        @test length(Set(interval.thread for interval in overlap.intervals)) == 2
        @test all(interval.thread == interval.ending_thread for interval in overlap.intervals)
        first_interval,second_interval = overlap.intervals
        @test max(first_interval.started,second_interval.started) <
            min(first_interval.finished,second_interval.finished)
        assert_slot_progression(probe,nothing)
        counts = [count(event->event.population==population && event.stream==1,probe.events)
            for population in 1:2]
        @test sum(counts) == 6
        @test sum(sum,probe.result.statistics.dispatches.received) == 6
        @test all(>(0),counts)
        @test captured.result[] !== nothing
        @test captured.result[].generation == minimum(counts)
        expected_pending = Dict(round=>[population for population in 1:2 if counts[population]>round]
            for round in minimum(counts):maximum(counts)-1)
        @test captured.result[].pending == expected_pending
        @test [receipt.phase for receipt in initializations] == [:unarmed,:armed]
        @test all(receipt.population_sizes == [4,4] for receipt in initializations)
        println((;phase=:armed,entries=overlap.entered[],execution_threads=sort(unique(overlap.threads)),
            busy_intervals=copy(overlap.intervals),initializations=copy(initializations),
            slot_dispatch_counts=counts,surrogate_generation=captured.result[].generation,
            pending_rounds=captured.result[].pending))
        flush(stdout)
    finally
        hook[] = previous_hook
    end
    @test hook[] === previous_hook
end
