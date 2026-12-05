module ParentSurrogateContracts

using MySRCore, Test, Random
const SR = MySRCore.SymbolicRegression
const PS = SR.ParentSelectionModule
const PM = SR.ParentSurrogateModule
const RE = SR.RegularizedEvolutionModule

options(; kws...) = SR.Options(; binary_operators=(+, *), unary_operators=(),
    default_plugins=(), surrogate_enabled=true, surrogate_stages=(:parent,),
    surrogate_probe_size=4, surrogate_warmup_evals=2, surrogate_neighbors=2,
    surrogate_parent_max_samples=16, surrogate_parent_max_bytes=100000,
    surrogate_true_eval_fraction=0.25, surrogate_exploration_fraction=0.0,
    should_optimize_constants=false, child_refinement=:none, kws...)
data() = SR.Dataset(ones(1, 64), zeros(64))
member(d, o, c) = SR.PopMember(d, SR.create_expression(c, o, d), o; deterministic=true)

@testset "Parent surrogate public options and compatibility" begin
    baseline = SR.Options()
    original_gate = SR.Options(surrogate_enabled=true, surrogate_probe_size=4)
    @test SR.SurrogateModule._option(original_gate, :surrogate_stages, (:offspring,)) === (:offspring,)
    @test SR.SurrogateModule.surrogate_enabled(original_gate)
    @test SR.SurrogateModule.create_surrogate_state(data(), original_gate) !== nothing
    @test typeof(baseline) === typeof(SR.Options(surrogate_stages=(:offspring,)))
    for stages in ((), (:parent, :parent), (:unknown,), "parent")
        @test_throws ArgumentError SR.Options(surrogate_stages=stages)
    end
    for field in (:surrogate_parent_max_samples, :surrogate_parent_max_bytes), value in (true, 0, -1, 1.2)
        @test_throws ArgumentError SR.Options(; (field => value,)...)
    end
    @test_throws ArgumentError SR.Options(surrogate_parent_mode=:stored)
    a = options(surrogate_stages=(:parent, :offspring))
    b = options(surrogate_stages=(:offspring, :parent))
    @test SR.CoreModule.check_warm_start_compatibility(a, b) === nothing
    @test_throws SR.CoreModule.OptionsStructModule.WarmStartIncompatibleError SR.CoreModule.check_warm_start_compatibility(
        a, options(surrogate_stages=(:offspring,)))
    inactive = SR.Options(surrogate_parent_mode=:current_exact)
    @test SR.CoreModule.check_warm_start_compatibility(inactive, baseline) === nothing
    @test PM.create_parent_surrogate_state(data(), baseline) === nothing
    @test SR.SurrogateModule.create_surrogate_state(data(), options()) === nothing
    attached = options()
    @test SR.with_search_surrogate(attached; surrogate_stages=(:offspring,)) === attached.base
    replaced = SR.with_search_surrogate(attached; surrogate_stages=(:parent,),
        surrogate_parent_mode=:current_exact)
    @test replaced.base === attached.base
    @test replaced.surrogate_parent_mode === :current_exact
    @test replaced.surrogate_parent_max_samples == 128
    @test !(replaced.base isa SR.CoreModule.OptionsStructModule.SearchSurrogateOptions)
end

@testset "Parent payload pressure continues bounded learning" begin
    d = data()
    o = options(parent_selection=:epsilon_lexicase, surrogate_parent_max_bytes=2000)
    s = PM.create_parent_surrogate_state(d, o)
    rng = MersenneTwister(190)
    for i in 1:80
        PM.parent_values!(s, member(d, o, 1.0+i*1e-5), d, o, rng)
        actual = 8 * (sum(length, s.features; init=0) + sum(length, s.labels; init=0) +
            sum(r -> (r.features === nothing ? 0 : length(r.features)) +
                (r.prediction === nothing ? 0 : length(r.prediction)), s.requests; init=0))
        @test s.cache_bytes == actual
        @test actual <= 2000
    end
    @test s.training_evictions > 0
    @test s.request_evictions > 0
    @test s.used_predictions > 0
    @test length(s.labels) >= o.surrogate_warmup_evals
end

@testset "Actual scalar/case predictions, exact winners and bounded payload" begin
    for selection in (:tournament, :epsilon_lexicase)
        d, o = data(), options(parent_selection=selection)
        state = PM.create_parent_surrogate_state(d, o)
        members = [member(d, o, 1.0+i*1e-5) for i in 1:64]
        rng = MersenneTwister(188)
        for m in members
            PM.parent_values!(state, m, d, o, rng)
            stats = PM.parent_surrogate_stats(state)
            @test stats.cache_bytes <= stats.max_bytes
            @test stats.samples <= stats.max_samples
            @test stats.request_cache_size <= stats.max_samples
            @test stats.true_evaluations >= ceil(Int, o.surrogate_true_eval_fraction*stats.queries)
        end
        stats = PM.parent_surrogate_stats(state)
        @test stats.used_predictions > 0
        @test stats.true_evaluations < stats.queries
        @test stats.request_evictions > 0
        before = stats.queries
        PM.parent_values!(state, last(members), d, o, rng)
        @test state.queries == before
        original = last(members).cost
        selected = PM.verify_parent!(state, last(members), d, o, rng, collect(1:d.n))
        @test selected !== nothing
        @test (selected.cost, selected.loss) == SR.eval_cost(d, selected, o)
        @test last(members).cost == original
        if selection === :epsilon_lexicase
            @test state.case_evaluations > 0
            @test state.scalar_evaluations == 1
        else
            @test state.case_evaluations == 0
        end
        # A change in calibration invalidates even a retained prediction.
        pending = findfirst(r -> r.prediction !== nothing, state.requests)
        if pending !== nothing
            request = state.requests[pending]
            pending_member = first(m for m in members if isequal(m.tree, request.tree))
            state.error_bound = Inf
            before_true = state.true_evaluations
            PM.parent_values!(state, pending_member, d, o, rng)
            @test state.true_evaluations == before_true + 1
        end
        PM.prepare_parent_surrogate!(state, [last(members)])
        @test length(state.exact) <= 1
        @test all(r -> r.truth === nothing || any(e -> e[3] === r.truth, values(state.exact)), state.requests)
    end
end

@testset "Exact comparison shares content reuse and full quota has no probe" begin
    for selection in (:tournament, :epsilon_lexicase), mode in (:current_exact, :current_surrogate)
        d = data()
        o = options(parent_selection=selection, surrogate_parent_mode=mode,
            surrogate_true_eval_fraction=1.0)
        s = PM.create_parent_surrogate_state(d, o)
        a = member(d, o, 1.0)
        b = copy(a)
        PM.parent_values!(s, a, d, o, MersenneTwister(1))
        PM.parent_values!(s, b, d, o, MersenneTwister(1))
        @test s.true_evaluations == 1
        c = copy(b)
        PM.prepare_parent_surrogate!(s, [c])
        PM.parent_values!(s, c, d, o, MersenneTwister(1))
        @test s.true_evaluations == 1
        @test PM.parent_surrogate_stats(s).probe_evaluations == 0
        PM.remember_current_scalar!(s, b)
        before = s.scalar_evaluations
        @test PM.verify_parent!(s, b, d, o, MersenneTwister(1), collect(1:d.n)) !== nothing
        @test s.scalar_evaluations == before
    end
    o = options(surrogate_parent_max_bytes=1)
    s = PM.create_parent_surrogate_state(data(), o)
    @test s.fallback_reason === :warmup_capacity
    @test s.feature_state === nothing
    @test s.cache_bytes == 0
end

@testset "Nonfinite audits and mutable objectives remain honest" begin
    d, o = data(), options(parent_selection=:epsilon_lexicase)
    s = PM.create_parent_surrogate_state(d, o)
    r = PM.ParentRequest(0, nothing, [0.0], ones(64), 0.0, nothing, nothing)
    push!(s.requests, r)
    PM._observe!(s, r, fill(Inf, 64))
    @test s.invalid_audits == 1
    @test s.error_bound == Inf
    @test isempty(s.labels)
    calls = Ref(0)
    objective = (tree, dataset, options) -> (calls[] += 1; isodd(calls[]) ? 2.0 : Inf)
    custom = options(parent_selection=:tournament, loss_function=objective)
    m = member(d, custom, 1.0)
    state = PM.create_parent_surrogate_state(d, custom)
    calls[] = 0
    selected = PM.verify_parent!(state, m, d, custom, MersenneTwister(1), collect(1:d.n))
    @test selected !== nothing
    @test calls[] == 1
    @test isfinite(selected.cost)
    @test isempty(state.labels)
    @test isempty(state.exact)
end

@testset "Nonfinite parents retain actual mutation recovery" begin
    for selection in (:tournament, :epsilon_lexicase), mode in (:current_exact, :current_surrogate)
        d = data()
        o = options(parent_selection=selection, surrogate_parent_mode=mode,
            population_size=4, tournament_selection_n=2, crossover_probability=0.0,
            default_mutations=(), mutations=[SR.RandomizeMutation()=>1.0],
            deterministic=true, batching=false, should_simplify=false, maxsize=7)
        pop = SR.Population([member(d, o, Inf) for _ in 1:4])
        evolved, hof, _, state = SR.s_r_cycle(d, pop, 1, o.maxsize;
            options=o, trace=nothing, plugin_states=(), return_surrogate_state=true,
            rng=MersenneTwister(192))
        @test any(m -> isfinite(m.cost), evolved.members)
        @test any(hof.exists)
        @test state.parent.nonfinite_fallbacks > 0
        @test state.parent.last_fallback_reason === :no_finite_scalar_parent
        @test state.parent.used_predictions == 0
    end
    d = data()
    o = options(parent_selection=:tournament, surrogate_parent_mode=:current_exact,
        population_size=8, tournament_selection_n=1)
    pop = SR.Population(vcat([member(d, o, Inf) for _ in 1:7], [member(d, o, 0.0)]))
    sampled = SR.PopulationModule.sample_pop(pop, o; rng=MersenneTwister(193))
    @test !isfinite(only(sampled.members).cost)
    context = PS.make_parent_selection_context(d, o; rng=MersenneTwister(193))
    parent = SR.PopulationModule.best_of_sample(pop, o; plugin_states=(), dataset=d,
        selection_context=context, rng=MersenneTwister(193))
    @test parent.ref == only(sampled.members).ref
    @test !isfinite(parent.cost)
    @test context.parent_surrogate.nonfinite_fallbacks == 1
    @test context.num_evals == 1.0

    # Recovery uses the one saved fallback observation; a subsequent custom
    # call would change it again and must not replace the selected true label.
    calls = Ref(0)
    objective = (tree, dataset, options) -> (calls[] += 1; calls[] <= 2 ? Inf : Float64(calls[]))
    custom = options(parent_selection=:tournament, surrogate_parent_mode=:current_exact,
        population_size=2, tournament_selection_n=1, loss_function=objective)
    custom_pop = SR.Population([member(d, custom, 1.0) for _ in 1:2])
    calls[] = 0
    custom_context = PS.make_parent_selection_context(d, custom; rng=MersenneTwister(194))
    selected = SR.PopulationModule.best_of_sample(custom_pop, custom; plugin_states=(),
        dataset=d, selection_context=custom_context, rng=MersenneTwister(194))
    @test calls[] == 3
    @test selected.loss == 3.0
    @test custom_context.num_evals == 3.0
    @test custom_context.parent_surrogate.nonfinite_fallbacks == 1
end

function afp_reference(members, capacity)
    active = collect(eachindex(members))
    cost(i) = isfinite(members[i].cost) ? members[i].cost : Inf
    dominates(a, b) = cost(a) <= cost(b) && members[a].birth >= members[b].birth &&
        (cost(a) < cost(b) || members[a].birth > members[b].birth)
    while length(active) > capacity
        key(i) = (count(j -> j != i && dominates(j, i), active), cost(i), -members[i].birth, i)
        worst = last(sort(active; by=key))
        deleteat!(active, findfirst(==(worst), active))
    end
    return active
end

@testset "Survival exact independent oracles" begin
    rng = MersenneTwister(189)
    costs = [-Inf, -2.0, -0.0, 0.0, 1.0, Inf, NaN]
    for _ in 1:60
        n = rand(rng, 1:24)
        members = [(cost=rand(rng, costs), birth=rand(rng, -3:3), id=i) for i in 1:n]
        capacity = rand(rng, 0:n)
        @test SR.age_fitness_pareto_survivor_indices(members, capacity) == afp_reference(members, capacity)
        count = rand(rng, 0:n)
        babies = [(cost=1.0, birth=10, id=n+i) for i in 1:count]
        pop = (members=copy(members), n=n)
        expected_slots = sortperm(1:n; by=i -> (members[i].birth, i))[1:count]
        @test RE._replace_regularized!(pop, babies) == expected_slots
        @test length(unique(getproperty.(pop.members, :id))) == n
    end
    edge = (members=[(cost=1.0, birth=typemax(Int), id=i) for i in 1:3], n=3)
    @test RE._replace_regularized!(edge, [(cost=0.0, birth=0, id=10), (cost=0.0, birth=0, id=11)]) == [1,2]
end

end
