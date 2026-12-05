using Serialization: serialize,deserialize

@testset "Weighted intra/inter source channels" begin
    SR=MySRCore.SymbolicRegression
    names=[:a,:a,:a,:b,:b,:b,:b,:b,:b,:b]
    base=SR.Options(populations=10,population_profiles=[SR.IslandProfile(;name) for name in names],default_plugins=())
    @test SR.with_profile_migration(base)===base
    rng=MersenneTwister(1901)
    sources=[SR.random_migration_source(base,1;rng) for _ in 1:6000]
    @test all(i->i in 2:10,sources)
    @test 0.56 < count(i->i in (2,3),sources)/length(sources) < 0.64
    # The channel ratio, not the number of populations in each group, sets the
    # default probability. Extreme finite weights must not overflow their sum.
    huge=SR.with_profile_migration(base;migration_intra_profile_weight=1e308,migration_inter_profile_weight=1e308)
    rng=MersenneTwister(1902)
    @test 0.46 < count(_->SR.random_migration_source(huge,1;rng) in (2,3),1:6000)/6000 < 0.54
    internal=SR.with_profile_migration(base;migration_inter_profile_weight=0)
    external=SR.with_profile_migration(base;migration_intra_profile_weight=0)
    @test Set(SR.random_migration_source(internal,1;rng) for _ in 1:128)==Set([2,3])
    @test Set(SR.random_migration_source(external,1;rng) for _ in 1:128)==Set(4:10)
    disabled=SR.with_profile_migration(base;migration_intra_profile_weight=0,migration_inter_profile_weight=0)
    untouched=copy(rng)
    @test SR.random_migration_source(disabled,1;rng)===nothing
    @test rand(rng)==rand(untouched)
    singletons=SR.Options(populations=2,population_profiles=[SR.IslandProfile(name=:a),SR.IslandProfile(name=:b)],default_plugins=())
    @test SR.random_migration_source(singletons,1;rng)==2
    @test SR.random_migration_source(SR.with_profile_migration(singletons;migration_inter_profile_weight=0),1;rng)===nothing
    unprofiled=SR.Options(populations=3,default_plugins=())
    @test SR.random_migration_source(SR.with_profile_migration(unprofiled;migration_intra_profile_weight=0),1;rng)===nothing
    @test SR.random_migration_source(SR.Options(populations=1,default_plugins=()),1;rng)===nothing
    for value in (-1,true,Inf,NaN,"0.5",big(10)^1000)
        @test_throws ArgumentError SR.with_profile_migration(base;migration_intra_profile_weight=value)
        @test_throws ArgumentError SR.with_profile_migration(base;migration_inter_profile_weight=value)
    end
end

@testset "Migration Profile inheritance and option views" begin
    SR=MySRCore.SymbolicRegression
    base=SR.Options(populations=4,population_profiles=[SR.IslandProfile(name=:a),SR.IslandProfile(name=:a),
        SR.IslandProfile(name=:b),SR.IslandProfile(name=:b)],default_plugins=())
    fields=Dict(:a=>Dict(:migration_intra_profile_weight=>nothing,:migration_inter_profile_weight=>0.0))
    original=deepcopy(fields)
    options=SR.with_profile_migration(base;migration_intra_profile_weight=0.8,migration_inter_profile_weight=0.2,
        profile_controls=fields)
    a,b=SR.profiled_options(options,1),SR.profiled_options(options,3)
    @test fields==original
    @test a.migration_intra_profile_weight==b.migration_intra_profile_weight==0.8
    @test a.migration_inter_profile_weight==0.0
    @test b.migration_inter_profile_weight==0.2
    @test_throws ArgumentError SR.with_profile_migration(base;profile_controls=Dict(:missing=>Dict()))
    @test_throws ArgumentError SR.with_profile_migration(base;profile_controls=Dict(:a=>Dict(:unknown=>1)))
    @test_throws ArgumentError SR.with_profile_migration(base;profile_controls=Dict(:a=>Dict(:migration_inter_profile_weight=>true)))
    scoped=SR.with_feature_scope(base,[1,2],Dict(:a=>trues(2),:b=>trues(2)))
    search=SR.with_profile_search_controls(scoped,Dict(:a=>Dict(:alpha=>0.7));annealing=true,alpha=3.17)
    semantic=SR.with_semantic_backprop(search,Dict(:top_k=>0);variable_names=["x1","x2"])
    combined=SR.with_profile_migration(semantic;profile_controls=fields)
    for view in (combined,SR.CoreModule.specialized_options(combined),SR.profiled_options(combined,1))
        @test all(SR.random_migration_source(view,1)==2 for _ in 1:32)
        @test SR.CoreModule.PopulationMigrationModule.migration_channel_weights(view,3)==(0.6,0.4)
    end
    @test SR.profiled_options(combined,1).alpha==0.7
    @test SR.profiled_options(combined,1).semantic_backprop.top_k==0
    buffer=IOBuffer();serialize(buffer,combined);seekstart(buffer);restored=deserialize(buffer)
    @test SR.CoreModule.check_warm_start_compatibility(combined,restored)===nothing
    changed=SR.with_profile_migration(semantic;migration_intra_profile_weight=0.7,profile_controls=fields)
    @test_throws SR.WarmStartIncompatibleError SR.CoreModule.check_warm_start_compatibility(combined,changed)
    for old in (base,scoped,search,semantic)
        @test_throws SR.WarmStartIncompatibleError SR.CoreModule.check_warm_start_compatibility(old,options)
        @test_throws SR.WarmStartIncompatibleError SR.CoreModule.check_warm_start_compatibility(options,old)
    end
end
