@testset "User-defined population profiles" begin
    SR = MySRCore.SymbolicRegression
    base = SR.Options(binary_operators=(+, -, *), unary_operators=(sin, cos, exp),
        populations=2, mutation_affinity=:none, mutation_affinity_exploration=0.0,
        feature_affinity=ones(3,3), default_plugins=())
    matrices = [ones(3,3), [1.0 9 1;1 1 1;1 1 1]]
    feature = [1.0 9 1;1 1 1;1 1 1]
    feature_only = SR.profiled_options(base, SR.IslandProfile(name=:arbitrary,
        feature_affinity=feature))
    operator_only = SR.profiled_options(base, SR.IslandProfile(name=:another,
        operator_affinity=matrices))
    both = SR.profiled_options(base, SR.IslandProfile(name="\u6211\u7684\u7ec4",
        operator_affinity=matrices, feature_affinity=feature))
    @test feature_only.mutation_affinity == :none
    @test feature_only.operator_affinity == base.operator_affinity
    @test operator_only.feature_affinity == base.feature_affinity
    @test both.feature_affinity == feature
    @test both.operator_affinity == matrices
    @test both.mutations === base.mutations
    @test both.crossovers === base.crossovers
    @test both.mutation_affinity_exploration == base.mutation_affinity_exploration
    for name in (:algebraic, :rational, :trigonometric, :transcendental, :AFE, :hello)
        view = SR.profiled_options(base, SR.IslandProfile(;name))
        @test view.operator_affinity == base.operator_affinity
        @test view.feature_affinity == base.feature_affinity
    end
    for kwargs in ((; id=:old), (;role=:algebraic), (;operator_preference_strength=4.0),
        (;mutation_weights=[1.0]), (;crossover_weights=[1.0]), (;exploration_floor=0.2))
        @test_throws MethodError SR.IslandProfile(;name=:new, kwargs...)
    end
    @test_throws ArgumentError SR.IslandProfile(name=" ")
    for matrix in (ones(2,3), zeros(0,0), [1.0 NaN;1 1], [1.0 -1;1 1])
        @test_throws ArgumentError SR.IslandProfile(name=:bad, feature_affinity=matrix)
    end
    @test_throws ArgumentError SR.profiled_options(base,
        SR.IslandProfile(name=:bad,operator_affinity=[ones(2,2)]))
    @test_throws ArgumentError SR.profiled_options(base,
        SR.IslandProfile(name=:bad,operator_affinity=[ones(3,3),zeros(3,3)]))
    equal_copy = SR.IslandProfile(name="\u6211\u7684\u7ec4",operator_affinity=deepcopy(matrices),feature_affinity=copy(feature))
    @test both.profile == equal_copy
    @test isequal(both.profile,equal_copy)
    @test SR.PopulationProfileGroup(both.profile,0.5) == SR.PopulationProfileGroup(equal_copy,0.5)
    o1 = SR.Options(populations=1, population_profile_groups=[SR.PopulationProfileGroup(both.profile,1.0)],default_plugins=())
    o2 = SR.Options(populations=1, population_profile_groups=[SR.PopulationProfileGroup(equal_copy,1.0)],default_plugins=())
    @test SR.CoreModule.check_warm_start_compatibility(o1,o2) === nothing
    # Separate RNGs prove a local feature prior does not enable global operator affinity.
    rng1,rng2 = MersenneTwister(99),MersenneTwister(99)
    for _ in 1:500
        @test SR.MutationFunctionsModule._sample_operator_target(rng1,1,2,[2,3],base) ==
            SR.MutationFunctionsModule._sample_operator_target(rng2,1,2,[2,3],feature_only)
    end
    rng = MersenneTwister(100)
    weighted_operator, weighted_feature = 0,0
    for _ in 1:4000
        weighted_operator += SR.MutationFunctionsModule._sample_operator_target(rng,1,2,[2,3],operator_only) == 2
        tree = SR.Node(Float64;feature=1)
        SR.MutationFunctionsModule.mutate_feature(tree,3,rng;options=feature_only)
        weighted_feature += tree.feature == 2
    end
    @test 3400 < weighted_operator < 3800
    @test 3400 < weighted_feature < 3800
    two = SR.Options(populations=2,
        population_profiles=[SR.IslandProfile(name=:a),SR.IslandProfile(name=:b)],default_plugins=())
    @test SR.random_migration_source(two,1;rng) == 2
    @test SR.random_migration_source(two,2;rng) == 1
    @test_throws BoundsError SR.random_migration_source(two,0;rng)
    # Candidate filtering independently protects destination feature visibility,
    # including global HOF/seed injection and manually supplied candidate pools.
    scoped = SR.with_feature_scope(two,[1,2,0],Dict(:a=>[true,true,false],:b=>trues(3));afe_profile=:b)
    data = SR.Dataset(randn(rng,3,16),randn(rng,16))
    generated = SR.PopMember(data,SR.Node(Float64;feature=3),two;deterministic=true)
    raw = SR.PopMember(data,SR.Node(Float64;feature=1),two;deterministic=true)
    source = [(members=[raw],),(members=[generated,raw],)]
    for policy in (:best_only,:best_plus_novelty)
        pool = SR.MigrationModule.migration_candidates(source,2;policy,
            profile=SR.profiled_options(scoped,1))
        @test pool == [raw]
        @test length(SR.MigrationModule.migration_candidates(source,1;policy,
            profile=SR.profiled_options(scoped,2))) == 1
    end
end

@testset "Local profile priors respect selected and generated feature identities" begin
    SR = MySRCore.SymbolicRegression
    options = SR.Options(populations=2,mutation_affinity=:none,mutation_affinity_exploration=0.0,
        feature_affinity=[1.0 7;3 1],default_plugins=(),
        population_profiles=[SR.IslandProfile(name=:raw,feature_affinity=[2.0 11;5 3]),
            SR.IslandProfile(name=:custom_receiver,feature_affinity=[1.0 1 99;1 1 1;1 1 1])])
    scope = SR.with_feature_scope(options,[1,2,0],
        Dict(:raw=>[true,true,false],:custom_receiver=>trues(3));afe_profile=:custom_receiver)
    raw = SR.profiled_options(scope,1)
    receiver = SR.profiled_options(scope,2)
    @test raw.feature_affinity == [2.0 11 0;5 3 0;0 0 0]
    @test receiver.feature_affinity == options.population_profiles[2].feature_affinity
    selected = SR.with_feature_scope(options,[2,0],
        Dict(:raw=>[true,false],:custom_receiver=>trues(2));afe_profile=:custom_receiver)
    @test SR.profiled_options(selected,1).feature_affinity == [3.0 0;0 0]
    rng=MersenneTwister(101)
    generated=0
    for _ in 1:1000
        node=SR.Node(Float64;feature=1)
        SR.MutationFunctionsModule.mutate_feature(node,3,rng;options=receiver)
        generated += node.feature==3
    end
    @test generated > 950
    @test hash(options.population_profiles[1]) == hash(deepcopy(options.population_profiles[1]))
end


@testset "Profile feature priors leave parameter leaves unchanged" begin
    SR=MySRCore.SymbolicRegression
    options=SR.profiled_options(SR.Options(default_plugins=()),SR.IslandProfile(name=:user,feature_affinity=ones(3,3)))
    ParametricNode=parentmodule(parentmodule(SR.Node)).ParametricNode
    parameter=ParametricNode(Float64;feature=1)
    parameter.is_parameter=true;parameter.parameter=1;parameter.feature=0
    rng=MersenneTwister(542)
    SR.MutationFunctionsModule.mutate_feature(parameter,3,rng;options)
    @test parameter.feature==0
    @test parameter.parameter==1
    variable=ParametricNode(Float64;feature=2)
    tree=ParametricNode(Float64;op=1,l=parameter,r=variable)
    for _ in 1:20
        variable.feature=2
        SR.MutationFunctionsModule.mutate_feature(tree,3,rng;options)
        @test parameter.feature==0
        @test variable.feature in (1,3)
    end
end


@testset "Profile equality and hashing agree for signed zero priors" begin
    SR=MySRCore.SymbolicRegression
    positive=SR.IslandProfile(name=:same,feature_affinity=reshape([0.0],1,1))
    negative=SR.IslandProfile(name=:same,feature_affinity=reshape([-0.0],1,1))
    @test positive==negative
    @test !isequal(positive,negative)
    @test length(Set([positive,deepcopy(positive)]))==1
    @test length(Set([positive,negative]))==2
end
