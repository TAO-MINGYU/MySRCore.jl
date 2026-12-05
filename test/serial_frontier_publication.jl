module SerialFrontierPublicationTests

using MySRCore, Test

const SR = MySRCore.SymbolicRegression
const PS = SR.PopulationSeedingModule

mutable struct PublicationProbe <: SR.AbstractPlugin
    initial_dispatches::Int
    cycle::Int
    stop_ready::Bool
    invalid::Bool
    loss_calls::Vector{Any}
    proposals::Vector{Any}
    cycle_starts::Vector{Int}
    executions::Vector{Any}
    head_snapshots::Vector{Any}
    final_state::Any
end

function SR.on_cycle_start!(::Nothing, probe::PublicationProbe, cycle::Int, ncycles::Int, options)
    probe.cycle += 1
    push!(probe.cycle_starts, length(probe.loss_calls))
    return nothing
end

function csv_snapshots(state, options, ropt)
    root = joinpath(options.output_directory, ropt.run_id)
    return [let name = length(state.halls_of_fame) == 1 ? "hall_of_fame.csv" : "hall_of_fame_output$(j).csv"
        path = joinpath(root, name)
        (; path, text=isfile(path) ? read(path, String) : nothing,
            backup=isfile(path*".bak") ? read(path*".bak", String) : nothing)
    end for j in eachindex(state.halls_of_fame)]
end

function SR.on_generation_end!(::Nothing, probe::PublicationProbe,
    state, dataset, options, ropt, population)
    push!(probe.head_snapshots, (; ready=probe.stop_ready,
        halls=copy.(state.halls_of_fame), evaluations=deepcopy(state.num_evals),
        native_calls=length(probe.loss_calls), variable_names=copy(dataset.variable_names),
        csv=csv_snapshots(state, options, ropt)))
    return nothing
end

function SR.on_search_end!(::Nothing, probe::PublicationProbe, state, dataset, options, ropt)
    probe.final_state = state
    return nothing
end

struct PublicationMutation <: SR.AbstractMutation
    probe::PublicationProbe
end

function SR.mutate!(new_tree, parent, mutation::PublicationMutation, options; dataset, kws...)
    probe = mutation.probe
    continuation = probe.cycle > probe.initial_dispatches
    node = if continuation && probe.invalid
        SR.Node(Float64; op=2, l=SR.Node(Float64; val=1.), r=SR.Node(Float64; val=0.))
    elseif continuation
        SR.Node(Float64; op=1, l=SR.Node(Float64; feature=1), r=SR.Node(Float64; val=2.))
    else
        SR.Node(Float64; val=0.)
    end
    tree = SR.create_expression(node, options, dataset)
    push!(probe.proposals, tree)
    if continuation && probe.invalid
        # Native scoring supplies Inf for 1/0; no synthetic fitness is assigned.
        member = SR.PopMember(dataset, tree, options; deterministic=true)
        return SR.MutationResult{typeof(new_tree),typeof(parent)}(
            ; member, return_immediately=true, num_evals=1.)
    end
    return SR.MutationResult{typeof(new_tree),typeof(parent)}(; tree)
end

function fixture(; outputs=1, save=true, batching=false, invalid=false,
    niterations=3, stop=true)
    probe = PublicationProbe(2*outputs, 0, false, invalid, Any[], Any[], Int[], Any[], Any[], nothing)
    root = mktempdir(; prefix="serial-publication-", cleanup=false)
    objective = function(tree, data, options)
        prediction, valid = SR.eval_tree_array(tree, data.X, options)
        push!(probe.loss_calls, (; samples=data.n, valid))
        valid || return Inf
        return sum(abs2, prediction .- data.y) / data.n
    end
    stop_options = stop ? (; early_stop_condition=(_, _) -> probe.stop_ready) : NamedTuple()
    options = SR.Options(; binary_operators=(+, /), unary_operators=(),
        populations=2, population_size=2, tournament_selection_n=1,
        ncycles_per_iteration=1, maxsize=7, seed=5197, deterministic=true,
        parent_selection=:tournament, survival_strategy=:regularized_evolution,
        should_optimize_constants=false, should_simplify=false, child_refinement=:none,
        migration=false, hof_migration=false, fraction_replaced_guesses=0.,
        default_mutations=(), mutations=[PublicationMutation(probe)=>1.],
        default_crossovers=(), crossover_probability=0.,
        default_plugins=(), plugins=(probe,), input_stream=devnull,
        save_to_file=save, output_directory=root, loss_function=objective,
        batching, batch_size=1, stop_options...)
    X = reshape([1.,2.,3.,4.], 1, :)
    y = vec(X) .+ 2.
    batching && (y[end] += 1.)
    datasets = [SR.Dataset(X, copy(y)) for _ in 1:outputs]
    populations = [[SR.Population([SR.PopMember(data,
        SR.create_expression(0., options, data), options; deterministic=true)
        for _ in 1:2]) for _ in 1:2] for data in datasets]
    halls = [SR.HallOfFame(options, data) for data in datasets]
    for j in 1:outputs, population in populations[j]
        SR.update_hall_of_fame!(halls[j], population.members, datasets[j], options)
    end
    empty!(probe.loss_calls)
    hook = PS.POPULATION_EXECUTION_HOOK
    previous = hook[]
    hook[] = event -> begin
        previous === nothing || Base.invokelatest(previous, event)
        push!(probe.executions, (; output=event.output, population=event.population,
            iteration=event.iteration, evaluations=event.evaluations,
            initial_evaluations=event.initial_evaluations,
            first_call=last(probe.cycle_starts)+1, last_call=length(probe.loss_calls)))
        event.iteration > 0 && (probe.stop_ready = true)
        nothing
    end
    target = outputs == 1 ? y : permutedims(hcat([copy(y) for _ in 1:outputs]...))
    result = try
        saved_halls = outputs == 1 ? only(halls) : halls
        SR.equation_search(X, target; options, niterations, saved_state=(populations, saved_halls),
            parallelism=:serial, runtests=false, verbosity=0, progress=false,
            return_state=true, return_statistics=true)
    finally
        hook[] = previous
    end
    return (; probe, options, result, expected_loss=sum(abs2, vec(X) .+ 2.0 .- y)/length(y),
        baseline_loss=sum(abs2,y)/length(y))
end

function assert_native_accounting(run)
    probe = run.probe
    for event in probe.executions
        calls = probe.loss_calls[event.first_call:event.last_call]
        observed_work = sum(call.samples/4 for call in calls)
        @test event.evaluations - event.initial_evaluations == observed_work
    end
    # Publication, the next receive, and stop must not evaluate an expression.
    @test length(probe.loss_calls) == last(probe.executions).last_call
    @test length(probe.proposals) == 2*length(probe.executions)
end

@testset "Completed serial continuation publishes before its next receive" begin
    for (outputs, save, batching) in ((1,true,false), (1,false,true), (2,true,false))
        run = fixture(; outputs, save, batching)
        probe, stats = run.probe, run.result.statistics
        @test length(probe.executions) == 2*outputs+1
        @test sum(sum, stats.dispatches.initial_submitted) == 2*outputs
        @test sum(sum, stats.dispatches.continuation_submitted) == 1
        @test sum(sum, stats.dispatches.received) == 2
        @test sum(sum, stats.dispatches.uncollected_at_stop) == 2*outputs-1
        @test stats.stop_reason === :loss_threshold
        @test !stats.iterations_exhausted
        @test count(event -> event.iteration == 1, probe.executions) == 1
        event = last(probe.executions)
        snapshot = last(probe.head_snapshots)
        @test snapshot.ready
        @test all(hof.members[1].loss == run.baseline_loss
            for hof in first(probe.head_snapshots).halls)
        @test snapshot.native_calls == event.last_call
        @test snapshot.halls[event.output].exists[3]
        @test snapshot.halls[event.output].members[3].loss == run.expected_loss
        published = snapshot.halls[event.output].members[3].tree
        node = SR.get_tree(published)
        @test node.degree == 2 && node.op == 1
        @test node.l.degree == 0 && !node.l.constant && node.l.feature == 1
        @test node.r.degree == 0 && node.r.constant && node.r.val == 2.
        worker = probe.final_state.worker_output[event.output][event.population]
        printed = SR.string_tree(published, run.options;
            variable_names=snapshot.variable_names, pretty=false)
        @test printed == SR.string_tree(worker[2].members[3].tree, run.options;
            variable_names=snapshot.variable_names, pretty=false)
        @test all(SR.get_tree(member.tree).degree == 0
            for row in first(run.result.result) for pop in row for member in pop.members)
        received_slots = probe.final_state.task_order[1:2]
        received = [only(filter(e -> e.iteration == 0 &&
            (e.output,e.population) == slot, probe.executions)) for slot in received_slots]
        @test sum(sum, snapshot.evaluations) == sum(e.evaluations for e in received)
        assert_native_accounting(run)
        if save
            csv = snapshot.csv[event.output]
            @test csv.text == csv.backup
            rows = [split(line, ','; limit=3) for line in split(chomp(csv.text), '\n')[2:end]]
            matching = filter(row -> parse(Int,row[1]) == 3 &&
                parse(Float64,row[2]) == run.expected_loss, rows)
            @test length(matching) == 1
            @test replace(only(matching)[3][2:end-1], "\"\""=>"\"") == printed
        else
            @test all(csv.text === nothing && csv.backup === nothing for csv in snapshot.csv)
        end
        # Inspect raw engine ownership, rather than copies supplied by observation hooks.
        state = probe.final_state
        worker = state.worker_output[event.output][event.population]
        before = SR.string_tree(state.halls_of_fame[event.output].members[3].tree, run.options)
        @test state.halls_of_fame[event.output].members[3].tree !== worker[2].members[3].tree
        SR.get_tree(worker[2].members[3].tree).r.val = 99.
        @test SR.string_tree(state.halls_of_fame[event.output].members[3].tree, run.options) == before
        returned = last(run.result.result)
        returned = outputs == 1 ? [returned] : returned
        @test returned[event.output].members[3].loss == run.expected_loss
        @test SR.string_tree(returned[event.output].members[3].tree, run.options) == before
    end
end

@testset "Nonfinite native continuation candidates are not newly published" begin
    run = fixture(; invalid=true)
    probe = run.probe
    event = last(probe.executions)
    worker = probe.final_state.worker_output[event.output][event.population]
    @test worker[2].exists[3]
    @test !isfinite(worker[2].members[3].loss)
    @test !last(probe.head_snapshots).halls[event.output].exists[3]
    @test !occursin("Inf", last(probe.head_snapshots).csv[event.output].text)
    @test any(!call.valid for call in probe.loss_calls)
    assert_native_accounting(run)
end

@testset "Finite and zero-iteration serial publication boundaries" begin
    finite = fixture(; niterations=2, stop=false)
    @test finite.result.statistics.iterations_exhausted
    @test sum(sum, finite.result.statistics.dispatches.received) == 4
    @test sum(sum, finite.result.statistics.dispatches.continuation_submitted) == 2
    @test sum(sum, finite.result.statistics.dispatches.uncollected_at_stop) == 0
    @test length(finite.probe.executions) == 4
    assert_native_accounting(finite)
    for (outputs, save) in ((1,true), (2,false))
        zero = fixture(; outputs, save, niterations=0)
        @test isempty(zero.probe.executions)
        @test isempty(zero.probe.proposals)
        @test sum(sum, zero.result.statistics.dispatches.initial_submitted) == 0
        @test sum(sum, zero.result.statistics.dispatches.received) == 0
        @test sum(sum, zero.result.statistics.dispatches.continuation_submitted) == 0
    end
end

end
