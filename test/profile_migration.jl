@testset "Ordinary migration stays within named profiles" begin
    SR = MySRCore.SymbolicRegression
    names = [:a, :b, :a, :single, :b, :a]
    options = SR.Options(populations=length(names),
        population_profiles=[SR.IslandProfile(;name) for name in names], default_plugins=())
    options=SR.with_profile_migration(options;migration_intra_profile_weight=1.0,migration_inter_profile_weight=0.0)
    for destination in eachindex(names)
        expected = Set(i for i in eachindex(names) if i != destination && names[i] == names[destination])
        sources = Set(SR.random_migration_source(options,destination;rng=MersenneTwister(seed)) for seed in 1:64)
        @test sources == (isempty(expected) ? Set([nothing]) : expected)
    end
    rng = MersenneTwister(904)
    untouched = copy(rng)
    @test SR.random_migration_source(options,4;rng) === nothing
    @test rand(rng) == rand(untouched)
    for destination in (-1,0,7)
        @test_throws BoundsError SR.random_migration_source(options,destination)
    end
    # Views used by AFE, local search controls and semantic configuration must
    # all inherit the same group identity rather than widening the source pool.
    scoped = SR.with_feature_scope(options,[1,2],Dict(name=>trues(2) for name in names))
    controlled = SR.with_profile_search_controls(scoped,Dict(:a=>Dict(:alpha=>0.7));annealing=true,alpha=3.17)
    semantic = SR.with_semantic_backprop(controlled,Dict(:top_k=>0);variable_names=["x1","x2"])
    for wrapped in (scoped,controlled,semantic,SR.CoreModule.specialized_options(semantic),
                    SR.profiled_options(semantic,1))
        @test Set(SR.random_migration_source(wrapped,1;rng=MersenneTwister(seed)) for seed in 1:64) == Set([3,6])
        @test SR.random_migration_source(wrapped,4) === nothing
    end
end

@testset "Unprofiled migration and RNG compatibility" begin
    SR = MySRCore.SymbolicRegression
    for count in (1,2,5), destination in 1:count
        options = SR.Options(populations=count,default_plugins=())
        rng = MersenneTwister(905)
        reference = copy(rng)
        peers = filter(!=(destination),collect(1:count))
        expected = isempty(peers) ? nothing : rand(reference,peers)
        @test SR.random_migration_source(options,destination;rng) === expected
        @test rand(rng) == rand(reference)
    end
    all_same = SR.Options(populations=4, population_profiles=fill(SR.IslandProfile(name=:same),4), default_plugins=())
    unprofiled = SR.Options(populations=4,default_plugins=())
    @test [SR.random_migration_source(all_same,i;rng=MersenneTwister(i)) for i in 1:4] ==
          [SR.random_migration_source(unprofiled,i;rng=MersenneTwister(i)) for i in 1:4]
end

@testset "Both migration policies copy from a same-profile source" begin
    SR = MySRCore.SymbolicRegression
    names = [:a,:b,:a,:b]
    options = SR.Options(binary_operators=(+,),unary_operators=(),populations=4,
        population_profiles=[SR.IslandProfile(;name) for name in names],
        deterministic=true,default_plugins=())
    options=SR.with_profile_migration(options;migration_intra_profile_weight=1.0,migration_inter_profile_weight=0.0)
    data = SR.Dataset(reshape(collect(1.0:16),1,:),zeros(16))
    member(value) = SR.PopMember(data,SR.create_expression(Float64(value),options,data),options;deterministic=true)
    sources = [SR.Population([member(i) for _ in 1:8]) for i in 1:4]
    # A source that has not published a real population has an empty typed pool.
    pending = SR.Population(eltype(sources[1].members)[])
    @test pending.n == 0
    for policy in (:best_only,:best_plus_novelty)
        candidates = SR.MigrationModule.migration_candidates([pending],1;policy,
            profile=SR.profiled_options(options,1))
        @test isempty(candidates)
        destination = copy(sources[1])
        SR.MigrationModule.migrate!(candidates=>destination,options;frac=1.0,rng=MersenneTwister(1800))
        @test all(m->SR.get_tree(m.tree).val==1.0,destination.members)
    end
    for policy in (:best_only,:best_plus_novelty), destination in 1:4
        rng = MersenneTwister(1800+destination)
        source = SR.random_migration_source(options,destination;rng)
        @test names[source] == names[destination] && source != destination
        pop = SR.Population([member(-destination) for _ in 1:8])
        candidates = SR.MigrationModule.migration_candidates(sources,source;policy,
            destination_pop=pop,profile=SR.profiled_options(options,destination))
        SR.MigrationModule.migrate!(candidates=>pop,options;frac=1.0,rng)
        values = [SR.get_tree(m.tree).val for m in pop.members]
        @test all(v->v in (-destination,source),values)
        @test any(==(source),values)
        received = findfirst(==(source),values)
        SR.get_tree(pop.members[received].tree).val = 999.0
        @test all(m->SR.get_tree(m.tree).val==source,sources[source].members)
    end
end
