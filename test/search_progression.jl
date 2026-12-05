using MySRCore, Random, Test

const RNGProbeSR = MySRCore.SymbolicRegression

"""Test instrumentation that records actual engine RNG requests without consuming them."""
struct RNGProbeOptions{O<:RNGProbeSR.AbstractOptions} <: RNGProbeSR.AbstractOptions
    base::O
    events::Vector{NamedTuple}
    event_lock::ReentrantLock
end
RNGProbeOptions(base,events) = RNGProbeOptions(base,events,ReentrantLock())
function Base.getproperty(options::RNGProbeOptions,key::Symbol)
    key in (:base,:events,:event_lock) && return getfield(options,key)
    return getproperty(getfield(options,:base),key)
end
Base.propertynames(options::RNGProbeOptions;private=false) =
    (:base,:events,:event_lock,propertynames(options.base)...)
Base.propertynames(options::RNGProbeOptions,private::Bool) = propertynames(options;private)
RNGProbeSR.CoreModule.ExponentPolicyModule.exponent_policy(options::RNGProbeOptions) =
    RNGProbeSR.CoreModule.ExponentPolicyModule.exponent_policy(options.base)
RNGProbeSR.CoreModule.OptionsStructModule.specialized_options(options::RNGProbeOptions) =
    RNGProbeOptions(RNGProbeSR.CoreModule.OptionsStructModule.specialized_options(options.base),options.events,options.event_lock)
function RNGProbeSR._search_rng(options::RNGProbeOptions,output::Integer,
    population::Integer,iteration::Integer,stream::Integer)
    rng = RNGProbeSR._search_rng(options.base,output,population,iteration,stream)
    lock(options.event_lock) do
        push!(options.events,(;output=Int(output),population=Int(population),
            iteration=Int(iteration),stream=Int(stream),fingerprint=rand(copy(rng),UInt64)))
    end
    return rng
end

function progression_probe(;tracing=false,niterations=3,parallelism=:serial,saved_state=nothing,outputs=1,
    plugins=(),population_profiles=nothing,surrogate_enabled=false)
    artifact = get(ENV,"MYSR_FOUNDATION_ARTIFACT_ROOT",tempdir())
    trace_dir = joinpath(artifact,"coding","rng-probe-"*string(time_ns()))
    mkpath(trace_dir)
    base = RNGProbeSR.Options(;binary_operators=(+,*),unary_operators=(),default_plugins=(),
        plugins,population_profiles,surrogate_enabled,
        populations=2,population_size=4,tournament_selection_n=2,ncycles_per_iteration=2,
        maxsize=8,seed=4581,deterministic=parallelism===:serial,
        parent_selection=:tournament,survival_strategy=:age_fitness_pareto,
        should_optimize_constants=false,should_simplify=false,child_refinement=:none,
        migration=true,hof_migration=true,fraction_replaced=0.5,fraction_replaced_hof=0.5,
        save_to_file=false,input_stream=devnull,use_tracing=tracing,
        tracing_file=joinpath(trace_dir,"trace.jsonl"))
    options = RNGProbeOptions(base,NamedTuple[])
    X = reshape(collect(range(-1.,1.;length=12)),1,:)
    y = vec(X).^2 .+ 0.3
    target = outputs==1 ? y : permutedims(hcat(y,0.4 .* vec(X) .+ 0.2))
    result = RNGProbeSR.equation_search(X,target;options,niterations,parallelism,
        runtests=false,verbosity=0,progress=false,return_state=true,return_statistics=true,saved_state)
    return (;result,events=options.events,options)
end

function mathematical_state(result,options)
    populations,hofs = result
    hofs = hofs isa AbstractVector ? hofs : [hofs]
    member_key(member) = (RNGProbeSR.string_tree(member.tree,options),member.loss,member.cost)
    return ([[member_key(member) for member in pop.members] for row in populations for pop in row],
        [[(index,member_key(hof.members[index])) for index in eachindex(hof.exists) if hof.exists[index]]
            for hof in hofs])
end

function assert_slot_progression(probe,niterations;outputs=1)
    for output in 1:outputs,population in 1:2
        evolution = [event for event in probe.events if event.output==output &&
            event.population==population && event.stream==1]
        optimization = [event for event in probe.events if event.output==output &&
            event.population==population && event.stream==2]
        migration = [event for event in probe.events if event.output==output &&
            event.population==population && event.stream==3]
        count = niterations === nothing ? length(evolution) : niterations
        println((;output,population,dispatch_indices=[event.iteration for event in evolution],
            migration_indices=[event.iteration for event in migration]))
        @test [event.iteration for event in evolution] == collect(0:count-1)
        @test [event.iteration for event in optimization] == collect(0:count-1)
        @test [event.iteration for event in migration] == collect(0:count-1)
        @test length(unique(event.fingerprint for event in evolution)) == count
        @test length(unique(event.fingerprint for event in migration)) == count
    end
end


@testset "Invocation event progression and unchanged checkpoint layout" begin
    SR = RNGProbeSR
    progression = SR.SearchProgression(2,3)
    @test SR._search_iteration(progression,1,1) == 0
    @test SR._complete_search_iteration!(progression,1,2) == 0
    @test SR._complete_search_iteration!(progression,1,2) == 1
    @test SR._search_iteration(progression,1,2) == 2
    @test SR._search_iteration(progression,1,1) == 0
    @test SR._search_iteration(progression,2,2) == 0
    untraced = progression_probe()
    assert_slot_progression(untraced,3)
    @test length(untraced.result.result) == 2
    warm = progression_probe(saved_state=untraced.result.result)
    assert_slot_progression(warm,3)
    replay = progression_probe(niterations=0,saved_state=untraced.result.result)
    @test isempty([event for event in replay.events if event.stream in (1,2,3,4,5,9)])
    @test mathematical_state(replay.result.result,replay.options) ==
        mathematical_state(untraced.result.result,untraced.options)
    multi = progression_probe(outputs=2)
    assert_slot_progression(multi,3;outputs=2)
end

@testset "Actual surrogate reports retain separate fast-population rounds" begin
    SR = RNGProbeSR
    options = SR.Options(binary_operators=(+,*),unary_operators=(),default_plugins=(),
        populations=2,population_size=4,tournament_selection_n=2,ncycles_per_iteration=1,
        maxsize=8,seed=489,deterministic=true,parent_selection=:tournament,
        should_optimize_constants=false,should_simplify=false,child_refinement=:none,
        surrogate_enabled=true,surrogate_true_eval_fraction=1.,
        save_to_file=false,input_stream=devnull)
    X = reshape(collect(range(-1.,1.;length=12)),1,:)
    datasets = [SR.Dataset(X,vec(X).^2)]
    ropt = SR.RuntimeOptions(parallelism=:serial,niterations=0,verbosity=0,
        progress=false,runtests=false,return_state=true)
    state = SR._create_workers(datasets,ropt,options)
    progression = SR.SearchProgression(1,2)
    try
        SR._initialize_search!(state,datasets,ropt,options,nothing,nothing,nothing)
        function publish(population)
            iteration = SR._search_iteration(progression,1,population)
            input = copy(state.worker_output[1][population][1])
            result = SR._dispatch_s_r_cycle(input,datasets[1],options;pop=population,
                out=1,iteration,verbosity=0,cur_maxsize=options.maxsize,
                plugin_states=state.worker_plugin_states[1][population])
            report = result[6]
            @test report !== nothing
            @test report.iteration == iteration
            @test report.population == population
            @test SR._complete_search_iteration!(progression,1,population) == iteration
            SR._record_surrogate_report!(state,report,1,options)
        end
        publish(1)
        publish(1)
        @test sort(collect(keys(state.surrogate_round_reports[1]))) == [0,1]
        @test Set(keys(state.surrogate_round_reports[1][0])) == Set([1])
        @test Set(keys(state.surrogate_round_reports[1][1])) == Set([1])
        @test state.surrogate_snapshots[1] === nothing
        publish(2)
        @test state.surrogate_snapshots[1].generation == 1
        @test collect(keys(state.surrogate_round_reports[1])) == [1]
        publish(2)
        @test state.surrogate_snapshots[1].generation == 2
        @test isempty(state.surrogate_round_reports[1])
    finally
        SR._tear_down!(state,datasets,ropt,options)
    end
end
