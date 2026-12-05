module InitialSerialStopTests
using MySRCore, Test, Random, Serialization
const SR = MySRCore.SymbolicRegression

struct Counter <: SR.AbstractPlugin
    initial::Base.RefValue{Int}
    cycles::Base.RefValue{Int}
end
function SR.init_member(_, plugin::Counter, dataset, options)
    plugin.initial[] += 1
    return nothing
end
function SR.on_cycle_start!(_, plugin::Counter, cycle_idx::Int, ncycles::Int, options)
    plugin.cycles[] += 1
    return nothing
end
counter() = Counter(Ref(0), Ref(0))
function options(; populations=3, plugins=(), ncycles_per_iteration=1,
    save_to_file=false, kws...)
    return SR.Options(;
        binary_operators=(+, *), unary_operators=(), default_plugins=(),
        plugins, populations, population_size=4, tournament_selection_n=2,
        ncycles_per_iteration, maxsize=10, seed=34913, deterministic=true,
        parent_selection=:tournament, should_optimize_constants=false,
        should_simplify=false, child_refinement=:none, save_to_file,
        input_stream=devnull, kws...,
    )
end
const X = reshape(collect(range(-1., 1.; length=16)), 1, :)
const Y = .7 .* vec(X) .+ .2
target(n) = n == 1 ? Y : permutedims(hcat(Y, 2 .* Y))
guesses(n) = n == 1 ? ["0.7*x1+0.2"] : [["0.7*x1+0.2"], ["1.4*x1+0.4"]]
function run(options; outputs=1, niterations=2, kws...)
    return SR.equation_search(X, target(outputs); options, niterations,
        parallelism=:serial, runtests=false, verbosity=0, progress=false,
        return_state=true, kws...)
end
function key(member, options)
    return (SR.string_tree(member.tree, options),
        copy(first(SR.get_scalar_constants(member.tree))), member.loss, member.cost,
        getfield(member, :complexity))
end
function state_key(result, options)
    populations, hall = result
    halls = hall isa AbstractVector ? hall : [hall]
    return ([[[key(m,options) for m in p.members] for p in output] for output in populations],
        [[key(m,options) for m in hof.members[hof.exists]] for hof in halls])
end
function valid_state(result, options, outputs)
    populations, hall = result
    @test length(populations) == outputs
    @test all(length(p.members) == 4 for output in populations for p in output)
    @test all(isfinite(m.loss) for output in populations for p in output for m in p.members)
    @test all(populations[j][i].members !== populations[j][k].members
        for j in 1:outputs for i in 1:3 for k in 1:3 if i != k)
    halls = hall isa AbstractVector ? hall : [hall]
    @test all(any(hof.exists) for hof in halls)
    for (j,hof) in enumerate(halls), member in hof.members[hof.exists]
        prediction, complete = SR.eval_tree_array(member.tree, X, options)
        @test complete
        y = outputs == 1 ? Y : vec(target(outputs)[j,:])
        @test sum(abs2, prediction .- y)/length(y) ≈ member.loss atol=1e-12 rtol=1e-12
    end
end

@testset "No callback and a pure false callback preserve scientific state and RNG" begin
    before = SR.UtilsModule.pseudo_time[]
    a, b = counter(), counter()
    try
        SR.UtilsModule.pseudo_time[] = 0
        plain_options = options(; plugins=(a,))
        plain = run(plain_options; return_statistics=true)
        plain_next = rand(UInt64,8)
        SR.UtilsModule.pseudo_time[] = 0
        false_options = options(; plugins=(b,), early_stop_condition=(_,_) -> false)
        never = run(false_options; return_statistics=true)
        @test rand(UInt64,8) == plain_next
        @test state_key(plain.result,plain_options) == state_key(never.result,false_options)
        @test a.initial[] == b.initial[]
        @test a.cycles[] == b.cycles[] == 6
        @test plain.statistics.stop_reason === never.statistics.stop_reason === :iterations
        @test plain.statistics.dispatches.initial_submitted == never.statistics.dispatches.initial_submitted
        @test plain.statistics.dispatches.received == never.statistics.dispatches.received
        @test !hasproperty(plain.statistics,:stop_scope)
        @test !hasproperty(never.statistics,:stop_scope)
    finally
        SR.UtilsModule.pseudo_time[] = before
    end
end

@testset "Known all-output targets stop without dispatch and retain every island" begin
    for outputs in (1,2), statistics in (false,true)
        counts = counter()
        opts = options(; plugins=(counts,), early_stop_condition=1e-20)
        result = run(opts; outputs, guesses=guesses(outputs), return_statistics=statistics)
        @test counts.cycles[] == 0
        native = statistics ? result.result : result
        valid_state(native,opts,outputs)
        if statistics
            s=result.statistics
            @test s.stop_reason === :loss_threshold
            @test s.stop_scope === :initial_population_search
            @test !s.iterations_exhausted
            @test sum(sum,s.dispatches.initial_submitted) == 0
            @test sum(sum,s.dispatches.received) == 0
            @test sum(sum,s.dispatches.uncollected_at_stop) == 0
            # Only the single-output fixture scores a built-in polynomial seed.
            expected_evaluations = outputs == 1 ? [[2.0, 0.0, 0.0]] : [zeros(3), zeros(3)]
            @test s.reported_evaluations_by_output_population == expected_evaluations
            @test !s.evaluation_accounting.physical_work_complete
        end
    end
end

@testset "Native completed prefix stops only after every output has a frontier" begin
    for outputs in (1,2)
        counts=counter();calls=Ref(0);events=Tuple{Int,Int}[]
        callback=(loss,complexity) -> begin
            @test isfinite(loss) && complexity > 0
            calls[] += 1
            true
        end
        opts=options(; plugins=(counts,), ncycles_per_iteration=2, early_stop_condition=callback)
        previous=SR.PopulationSeedingModule.POPULATION_EXECUTION_HOOK[]
        try
            SR.PopulationSeedingModule.POPULATION_EXECUTION_HOOK[] = event ->
                push!(events,(event.output,event.population))
            # Uniform weights keep least squares and suppress the built-in seed,
            # so the single-output frontier is first populated by a search cycle.
            weights = outputs == 1 ? ones(length(Y)) : nothing
            result=run(opts; outputs,weights,return_statistics=true)
            expected=outputs == 1 ? [(1,1)] : [(1,1),(1,2),(1,3),(2,1)]
            @test events == expected
            @test calls[] == outputs
            @test counts.cycles[] == 2*length(expected)
            s=result.statistics
            @test s.stop_scope === :initial_population_search
            @test sum(sum,s.dispatches.initial_submitted) == length(expected)
            @test sum(sum,s.dispatches.received) == 0
            @test sum(sum,s.dispatches.uncollected_at_stop) == length(expected)
            @test s.dispatches.uncollected_work_unmeasured
            @test all(iszero,Iterators.flatten(s.reported_evaluations_by_output_population))
            valid_state(result.result,opts,outputs)
        finally
            SR.PopulationSeedingModule.POPULATION_EXECUTION_HOOK[] = previous
        end
    end
end

@testset "A partially seeded output set cannot stop the whole search" begin
    counts=counter();calls=Ref(0)
    opts=options(; plugins=(counts,),early_stop_condition=(_,_) -> (calls[]+=1;true))
    result=run(opts; outputs=2,guesses=[["0.7*x1+0.2"],String[]],return_statistics=true)
    @test calls[] == 2
    @test counts.cycles[] == 4
    @test result.statistics.dispatches.initial_submitted == [[1,1,1],[1,0,0]]
    @test sum(sum,result.statistics.dispatches.received) == 0
    valid_state(result.result,opts,2)
end

@testset "Serialized zero-dispatch checkpoints restore without new proposals" begin
    counts=counter();opts=options(; plugins=(counts,),early_stop_condition=1e-20)
    first_result=run(opts;guesses=guesses(1),return_statistics=true)
    buffer=IOBuffer();serialize(buffer,first_result.result);seekstart(buffer)
    checkpoint=deserialize(buffer)
    expected=state_key(checkpoint,opts)
    counts.initial[]=0;counts.cycles[]=0
    restored=run(opts;saved_state=checkpoint,return_statistics=true)
    @test counts.initial[] == counts.cycles[] == 0
    @test state_key(restored.result,opts) == expected
    @test state_key(checkpoint,opts) == expected
    @test sum(sum,restored.statistics.dispatches.initial_submitted) == 0
    valid_state(restored.result,opts,1)
end

@testset "Zero iterations never invoke a loss callback" begin
    calls=Ref(0)
    opts=options(;early_stop_condition=(_,_) -> (calls[]+=1;true))
    result=run(opts;niterations=0,guesses=guesses(1),return_statistics=true)
    @test calls[] == 0
    @test result.statistics.stop_reason === :iterations
    @test result.statistics.iterations_exhausted
    @test !hasproperty(result.statistics,:stop_scope)
    valid_state(result.result,opts,1)
end

struct CallbackFailure <: Exception end
@testset "Callback failure sees the saved initial frontier without dispatch" begin
    mktempdir() do directory
        counts=counter()
        opts=options(;plugins=(counts,),save_to_file=true,output_directory=directory,
            early_stop_condition=(_,_) -> throw(CallbackFailure()))
        datasets=[SR.Dataset(X,Y)]
        ropt=SR.RuntimeOptions(;parallelism=:serial,niterations=2,runtests=false,
            verbosity=0,progress=false,return_state=true,run_id="callback-failure")
        SR._validate_options(datasets,ropt,opts)
        state=SR._create_workers(datasets,ropt,opts)
        try
            SR._initialize_search!(state,datasets,ropt,opts,nothing,guesses(1),nothing)
            @test_throws CallbackFailure SR._warmup_search!(state,datasets,ropt,opts)
            path=joinpath(directory,"callback-failure","hall_of_fame.csv")
            @test isfile(path)
            @test read(path,String) == read(path*".bak",String)
            @test counts.cycles[] == 0
            @test all(length(p.members)==4 for p in only(state.last_pops))
        finally
            SR._tear_down!(state,datasets,ropt,opts)
        end
    end
end
end
