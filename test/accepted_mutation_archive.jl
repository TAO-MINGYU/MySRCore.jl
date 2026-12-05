using MySRCore, Test, Random

const ArchiveSR = MySRCore.SymbolicRegression

struct ArchiveProposal <: ArchiveSR.AbstractMutation
    produced::Vector{Any}
    alternating::Bool
end
function ArchiveSR.mutate!(new_tree,parent,mutation::ArchiveProposal,options;dataset,kws...)
    alternate = mutation.alternating && isodd(length(mutation.produced))
    product = ArchiveSR.Node(Float64;op=2,l=ArchiveSR.Node(Float64;val=0.),
        r=ArchiveSR.Node(Float64;feature=1))
    right = alternate ? ArchiveSR.Node(Float64;op=1,l=product,r=ArchiveSR.Node(Float64;val=0.)) : product
    node = ArchiveSR.Node(Float64;op=1,
        l=ArchiveSR.Node(Float64;val=alternate ? 3. : 2.),r=right)
    tree = ArchiveSR.create_expression(node,options,dataset)
    push!(mutation.produced,tree)
    return ArchiveSR.MutationResult{typeof(new_tree),typeof(parent)}(;tree)
end

struct ArchiveIdentity <: ArchiveSR.AbstractPlugin end
ArchiveSR.wrap_mutation_step(::Nothing,::ArchiveIdentity) =
    (parent,next_step)->next_step(parent)
struct ArchiveDouble <: ArchiveSR.AbstractPlugin end
ArchiveSR.wrap_mutation_step(::Nothing,::ArchiveDouble) = (parent,next_step)->begin
    first = next_step(parent)
    next_step(parent)
    return first
end
struct ArchiveReject <: ArchiveSR.AbstractPlugin end
ArchiveSR.mutation_acceptance_multiplier(::Nothing,::ArchiveReject,
    context::ArchiveSR.MutationAcceptanceContext,options) = 0.

function archive_fixture(;wrapped=false,rejected=false,maxsize=8,batching=false,
    survival_strategy=:age_fitness_pareto,multiattempt=false)
    produced = Any[]
    plugins = (wrapped ? (ArchiveIdentity(),) : ())
    multiattempt && (plugins = (plugins...,ArchiveDouble()))
    rejected && (plugins = (plugins...,ArchiveReject()))
    options = ArchiveSR.Options(;binary_operators=(+,*),unary_operators=(),
        populations=1,population_size=2,tournament_selection_n=1,maxsize,ncycles_per_iteration=1,
        parent_selection=:tournament,survival_strategy,
        deterministic=true,child_refinement=:none,should_simplify=false,
        should_optimize_constants=false,default_mutations=(),
        mutations=[ArchiveProposal(produced,multiattempt)=>1.],default_crossovers=(),
        crossover_probability=0.,plugins,default_plugins=(),save_to_file=false,
        batching,batch_size=1,seed=19871)
    target = batching ? [0.,0.,10.,10.] : zeros(4)
    dataset = ArchiveSR.Dataset(reshape([1.,2.,3.,4.],1,:),target)
    first = ArchiveSR.PopMember(dataset,ArchiveSR.create_expression(0.,options,dataset),options;
        deterministic=true)
    second = ArchiveSR.PopMember(dataset,ArchiveSR.create_expression(
        ArchiveSR.Node(Float64;op=1,l=ArchiveSR.Node(Float64;val=1.),
            r=ArchiveSR.Node(Float64;val=0.)),options,dataset),options;deterministic=true)
    population = ArchiveSR.Population([first,second])
    hof = ArchiveSR.HallOfFame(options,dataset)
    ArchiveSR.update_hall_of_fame!(hof,population.members,dataset,options)
    states = ArchiveSR.CoreModule.init_plugin_states(options,dataset)
    return (;options,dataset,population,hof,states,produced)
end

function run_archive_fixture(;kws...)
    fixture = archive_fixture(;kws...)
    rng = MersenneTwister(19871)
    population,evaluations = ArchiveSR.RegularizedEvolutionModule.reg_evol_cycle(
        fixture.dataset,fixture.population,fixture.options.maxsize,fixture.options,nothing;
        plugin_states=fixture.states,best_seen=fixture.hof,rng)
    ArchiveSR.update_hall_of_fame!(fixture.hof,population.members,fixture.dataset,fixture.options)
    member_key(member) = (ArchiveSR.string_tree(member.tree,fixture.options),member.cost,member.loss)
    return (;fixture,evaluations,rng_tail=rand(rng,UInt64),
        survivors=member_key.(population.members),
        frontier=[(i,member_key(fixture.hof.members[i])) for i in eachindex(fixture.hof.exists)
            if fixture.hof.exists[i]])
end

@testset "Accepted mutation archive is invariant to identity middleware" begin
    for survival_strategy in (:age_fitness_pareto,:regularized_evolution)
        plain = run_archive_fixture(;survival_strategy)
        wrapped = run_archive_fixture(;wrapped=true,survival_strategy)
        @test plain.survivors == wrapped.survivors
        @test plain.evaluations == wrapped.evaluations == 2.
        @test plain.rng_tail == wrapped.rng_tail
        @test plain.frontier == wrapped.frontier
        @test plain.fixture.hof.exists[5]
        @test plain.fixture.hof.members[5].loss == 4.
        if survival_strategy === :age_fitness_pareto
            @test all(ArchiveSR.compute_complexity(member,plain.fixture.options) != 5
                for member in plain.fixture.population.members)
        end
        before = ArchiveSR.string_tree(plain.fixture.hof.members[5].tree,plain.fixture.options)
        for tree in plain.fixture.produced
            ArchiveSR.get_tree(tree).l.val = 99.
        end
        @test ArchiveSR.string_tree(plain.fixture.hof.members[5].tree,plain.fixture.options) == before
    end
end

@testset "All accepted middleware attempts remain archived and counted" begin
    multiple = run_archive_fixture(multiattempt=true)
    @test length(multiple.fixture.produced) == 4
    @test multiple.evaluations == 4.
    @test multiple.fixture.hof.exists[5] && multiple.fixture.hof.exists[7]
    @test multiple.fixture.hof.members[5].loss == 4.
    @test multiple.fixture.hof.members[7].loss == 9.
    @test all(ArchiveSR.compute_complexity(member,multiple.fixture.options) in (1,3)
        for member in multiple.fixture.population.members)
end

@testset "Rejected and structurally invalid mutations stay outside the archive" begin
    for wrapped in (false,true)
        rejected = run_archive_fixture(;wrapped,rejected=true)
        @test !rejected.fixture.hof.exists[5]
        @test rejected.evaluations == 2.
        invalid = run_archive_fixture(;wrapped,maxsize=4)
        @test findall(invalid.fixture.hof.exists) == [1,3]
        @test invalid.evaluations == 0.
    end
end

@testset "Batched accepted archives receive existing counted full-data replay" begin
    plain,wrapped = archive_fixture(batching=true),archive_fixture(batching=true,wrapped=true)
    function dispatch(fixture)
        return ArchiveSR._dispatch_s_r_cycle(fixture.population,fixture.dataset,fixture.options;
            pop=1,out=1,iteration=0,verbosity=0,cur_maxsize=fixture.options.maxsize,
            plugin_states=fixture.states)
    end
    plain_result,wrapped_result = dispatch(plain),dispatch(wrapped)
    plain_hof,wrapped_hof = plain_result[2],wrapped_result[2]
    @test plain_hof.exists == wrapped_hof.exists
    @test plain_hof.exists[5]
    @test plain_hof.members[5].loss == 34.
    @test plain_result[4] == wrapped_result[4]
    # Two proposal evaluations on one of four rows, then existing full-data
    # population finalization and one replay per retained HOF complexity.
    @test length(plain.produced) == 2
    expected_evaluations = length(plain.produced)*plain.options.batch_size/length(plain.dataset.y) +
        plain.population.n + count(plain_hof.exists)
    @test plain_result[4] == expected_evaluations
    for i in eachindex(plain_hof.exists)
        plain_hof.exists[i] || continue
        cost,loss = ArchiveSR.LossFunctionsModule.eval_cost(plain.dataset,plain_hof.members[i],plain.options)
        @test plain_hof.members[i].cost == cost
        @test plain_hof.members[i].loss == loss
        @test wrapped_hof.members[i].cost == cost
        @test wrapped_hof.members[i].loss == loss
    end
end
