module SurvivalContractTests

using MySRCore, Test, Serialization, Distributed
using Random: MersenneTwister
const SR = MySRCore.SymbolicRegression
const RE = SR.RegularizedEvolutionModule

# A restored Options value can bypass keyword-constructor validation.
function restored_options(options, strategy)
    fields = fieldnames(typeof(options))
    values = ntuple(length(fields)) do i
        fields[i] === :survival_strategy ? strategy : getfield(options, i)
    end
    io = IOBuffer()
    serialize(io, typeof(options)(values...))
    seekstart(io)
    return deserialize(io)
end

@testset "Survival API and restored options" begin
    options = SR.Options(
        populations=1, population_size=3, tournament_selection_n=1,
        save_to_file=false, default_plugins=(),
    )
    @test options.survival_strategy === :age_fitness_pareto
    @test SR.Options(defaults=v"1.0.0").survival_strategy === :regularized_evolution
    @test_throws r"competitive_age_fitness.*has been removed" SR.Options(
        survival_strategy=:competitive_age_fitness
    )
    @test_throws ArgumentError SR.Options(survival_strategy=:unknown)
    for mod in (MySRCore, SR, SR.ParentSelectionModule)
        @test !isdefined(mod, :competitive_survivor_indices)
    end

    X, y = reshape([1.0, 2.0], 1, :), [1.0, 2.0]
    for strategy in (:competitive_age_fitness, :unknown)
        restored = restored_options(options, strategy)
        expected = strategy === :competitive_age_fitness ? r"has been removed" :
            r"survival_strategy.*must be"
        for parallelism in (:serial, :multiprocessing)
            before_workers = workers()
            @test_throws expected SR.equation_search(
                X, y; options=restored, niterations=0, parallelism,
                runtests=false, progress=false, verbosity=0,
            )
            @test workers() == before_workers
        end
        pop = (members=[(cost=1.0, birth=1, id=11)], n=1)
        before = copy(pop.members)
        @test_throws expected RE._replace_with_survival!(
            pop, [(cost=0.0, birth=2, id=21)], restored
        )
        @test pop.members == before
    end
end

@testset "Retained survival identities and capacity" begin
    old = [(cost=1.0, birth=1, id=11), (cost=3.0, birth=2, id=12),
           (cost=2.0, birth=3, id=13)]
    babies = [(cost=0.5, birth=4, id=21), (cost=4.0, birth=5, id=22)]
    for strategy in (:regularized_evolution, :age_fitness_pareto), count in 0:2
        pop = (members=copy(old), n=3)
        slots = RE._replace_with_survival!(
            pop, babies[1:count], SR.Options(survival_strategy=strategy)
        )
        expected_ids, expected_slots = if count == 0
            ([11, 12, 13], Int[])
        elseif strategy === :regularized_evolution
            count == 1 ? ([21, 12, 13], [1]) : ([21, 22, 13], [1, 2])
        else
            count == 1 ? ([11, 13, 21], [2]) : ([11, 21, 22], [2, 3])
        end
        @test getproperty.(pop.members, :id) == expected_ids
        @test slots == expected_slots
        @test length(pop.members) == pop.n == 3
    end
    for strategy in (:regularized_evolution, :age_fitness_pareto)
        pop = (members=copy(old), n=3)
        @test_throws ArgumentError RE._replace_with_survival!(
            pop, repeat(babies, 2), SR.Options(survival_strategy=strategy)
        )
        @test pop.members == old
    end

    afp = SR.age_fitness_pareto_survivor_indices
    tied = [(cost=1.0, birth=1, complexity=9), (cost=1.0, birth=1, complexity=1)]
    @test afp(tied, 1) == [1] # Exact ties retain input order, not simplicity.
    @test afp(tied, 0) == Int[]
    @test afp(tied, 2) == [1, 2]
    @test_throws ArgumentError afp(tied, -1)
    @test_throws ArgumentError afp(tied, 3)
    @test afp([(cost=NaN, birth=1), (cost=Inf, birth=2), (cost=1.0, birth=3)], 2) == [2, 3]
    @test afp([(cost=1.0, birth=1), (cost=1.0, birth=2)], 1) == [2]
end

# Force known proposals through the real acceptance/refinement/survival pipeline.
struct WorseMutation <: SR.AbstractMutation end
function SR.mutate!(new_tree, parent, ::WorseMutation, options; dataset, kws...)
    tree = SR.create_expression(1.0, options, dataset)
    return SR.MutationResult{typeof(new_tree),typeof(parent)}(; tree)
end
struct WorseCrossover <: SR.AbstractCrossover end
function SR.crossover(parent1, parent2, ::WorseCrossover, options; dataset, kws...)
    child1 = SR.create_expression(1.0, options, dataset)
    return SR.CrossoverResult{typeof(child1)}(; child1, child2=copy(child1))
end
struct RejectMutation <: SR.AbstractPlugin end
SR.mutation_acceptance_multiplier(
    ::Nothing, ::RejectMutation, ::SR.CoreModule.MutationAcceptanceContext, options
) = 0.0

function acceptance_options(; kws...)
    return SR.Options(;
        binary_operators=(+, -), unary_operators=(), population_size=2,
        tournament_selection_n=1, parent_selection=:tournament,
        deterministic=true, child_refinement=:none,
        should_simplify=false, should_optimize_constants=false,
        default_mutations=(), mutations=[WorseMutation() => 1.0],
        default_crossovers=(), crossovers=[WorseCrossover() => 1.0],
        default_plugins=(), kws...,
    )
end

@testset "Ordinary acceptance is preserved" begin
    dataset = SR.Dataset(reshape([1.0, 2.0], 1, :), zeros(2))
    for strategy in (:regularized_evolution, :age_fitness_pareto)
        options = acceptance_options(;
            survival_strategy=strategy, plugins=[SR.SimulatedAnnealingPlugin(alpha=1e6)]
        )
        parent = SR.PopMember(dataset, SR.create_expression(0.0, options, dataset), options;
                              deterministic=true)
        states = SR.CoreModule.init_plugin_states(options, dataset)
        child, accepted, _ = SR.MutateModule.next_generation(
            dataset, parent, options.maxsize, options;
            tmp_trace=nothing, plugin_states=states, rng=MersenneTwister(12),
        )
        @test accepted
        @test child.cost > parent.cost
        @test child.parent == parent.ref
        child1, child2, accepted, _ = SR.CrossoverModule.crossover_generation(
            parent, parent, dataset, options.maxsize, options;
            plugin_states=states, rng=MersenneTwister(12),
        )
        @test accepted
        @test child1.cost > parent.cost
        @test child2.cost > parent.cost
        @test child1.parent == child2.parent == parent.ref

        for skip in (true, false)
            rejecting = acceptance_options(;
                survival_strategy=strategy, plugins=[RejectMutation()],
                skip_mutation_failures=skip, crossover_probability=0.0,
            )
            states = SR.CoreModule.init_plugin_states(rejecting, dataset)
            _, accepted, _ = SR.MutateModule.next_generation(
                dataset, parent, rejecting.maxsize, rejecting;
                tmp_trace=nothing, plugin_states=states, rng=MersenneTwister(12),
            )
            @test !accepted
            pop = SR.Population([
                SR.PopMember(dataset, copy(parent.tree), rejecting; deterministic=true)
                for _ in 1:2
            ])
            before_refs = getproperty.(pop.members, :ref)
            before_births = getproperty.(pop.members, :birth)
            RE.reg_evol_cycle(
                dataset, pop, rejecting.maxsize, rejecting, nothing;
                plugin_states=states, best_seen=SR.HallOfFame(rejecting, dataset),
                rng=MersenneTwister(12),
            )
            @test length(pop.members) == pop.n == 2
            @test all(m -> m.cost == parent.cost, pop.members)
            if skip
                @test getproperty.(pop.members, :ref) == before_refs
                @test getproperty.(pop.members, :birth) == before_births
            else
                @test isempty(intersect(getproperty.(pop.members, :ref), before_refs))
                @test minimum(getproperty.(pop.members, :birth)) > maximum(before_births)
            end
        end
    end
end

@testset "Retained survival across worker redispatch" begin
    X = reshape(collect(range(-1.0, 1.0; length=12)), 1, :)
    y = 2 .* vec(X) .+ 0.5
    for strategy in (:regularized_evolution, :age_fitness_pareto)
        options = SR.Options(
            survival_strategy=strategy, populations=2, population_size=6,
            tournament_selection_n=2, ncycles_per_iteration=1, maxsize=7,
            child_refinement=:none, should_optimize_constants=false,
            save_to_file=false, seed=17,
        )
        pops, hof = SR.equation_search(
            X, y; options, niterations=2, parallelism=:multiprocessing,
            numprocs=2, return_state=true, progress=false, verbosity=0,
        )
        @test length(only(pops)) == 2
        @test all(p -> length(p.members) == 6, only(pops))
        @test any(hof.exists)
        @test all(m -> isfinite(m.loss), hof.members[hof.exists])
    end
end

end # module
