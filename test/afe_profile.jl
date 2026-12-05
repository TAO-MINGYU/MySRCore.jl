@testset "AFE profile feature visibility and equal sampling" begin
    SR = MySRCore.SymbolicRegression
    profiles = [SR.IslandProfile(name=:raw), SR.IslandProfile(name=:AFE)]
    base = SR.Options(;binary_operators=(+,*,), unary_operators=(), populations=2,
        population_profiles=profiles, population_size=8, tournament_selection_n=3,
        feature_affinity=[1.0 1000.0; 0.0 1.0], should_optimize_constants=false,
        ncycles_per_iteration=4, crossover_probability=0.5, deterministic=false, seed=410,
        save_to_file=false, default_plugins=())
    scoped = SR.with_feature_scope(base,[1,2,0],Dict(:raw=>[true,true,false],:AFE=>[true,true,true]);afe_profile=:AFE)
    raw, afe = SR.profiled_options(scoped,1), SR.profiled_options(scoped,2)
    @test raw.allowed_features == [1,2]
    @test afe.allowed_features == [1,2,3]
    @test afe.feature_affinity === nothing
    @test raw.feature_affinity[1:2,1:2] == base.feature_affinity
    @test afe.operator_affinity == base.operator_affinity
    @test_throws ArgumentError SR.with_feature_scope(base,[1,2,0],Dict(:raw=>[true,true,true],:AFE=>[true,true,true]);afe_profile=:AFE)
    @test_throws ArgumentError SR.with_feature_scope(base,[1,2,0],Dict(:raw=>[false,false,false],:AFE=>[true,true,true]);afe_profile=:AFE)
    @test SR.check_constraints(SR.Node(Float64;feature=3),raw,30) == false
    @test SR.check_constraints(SR.Node(Float64;feature=3),afe,30)
    ParametricNode = parentmodule(parentmodule(SR.Node)).ParametricNode
    parameter = ParametricNode(Float64;feature=1)
    parameter.is_parameter = true
    parameter.parameter = 1
    parameter.feature = 0
    @test SR.CoreModule.OptionsStructModule.feature_scope_valid(parameter,raw)
    rng = MersenneTwister(411)
    counts = zeros(Int,3)
    for _ in 1:4000
        tree = SR.Node(Float64;feature=1)
        SR.MutationFunctionsModule.mutate_feature(tree,3,rng;options=afe)
        counts[tree.feature]+=1
    end
    @test counts[1] == 0
    @test abs(counts[2]-counts[3]) < 250
    for _ in 1:400
        leaf = SR.MutationFunctionsModule.make_random_leaf(3,Float64,SR.Node{Float64},rng,raw)
        @test leaf.constant || leaf.feature <= 2
    end
    changed = SR.with_feature_scope(base,[2,0],Dict(:raw=>[true,false],:AFE=>[true,true]);afe_profile=:AFE)
    @test SR.profiled_options(changed,1).feature_affinity == [1.0 0.0;0.0 0.0]
    @test_throws SR.CoreModule.WarmStartIncompatibleError SR.CoreModule.check_warm_start_compatibility(scoped,changed)
    X=randn(rng,3,48); y=X[3,:] .+ X[1,:]
    data=SR.Dataset(X,y)
    forbidden=SR.PopMember(data,SR.Node(Float64;feature=3),base;deterministic=true)
    @test isempty(SR.MigrationModule.compatible_migration_candidates([forbidden],raw))
    @test length(SR.MigrationModule.compatible_migration_candidates([forbidden],afe))==1
    @test_throws ArgumentError SR.PopulationModule._best_of_sample([forbidden], raw; plugin_states=())
    context = SR.ParentSelectionModule.make_parent_selection_context(data, raw; rng)
    @test SR.ParentSelectionModule._case_losses!(context, forbidden, raw) === nothing
    @test_throws ArgumentError SR.RegularizedEvolutionModule._replace_with_survival!(SR.Population([forbidden]), [forbidden], raw)
    for parallelism in (:serial,:multithreading)
        pops,hof=SR.equation_search(X,y;options=scoped,niterations=2,
            guesses=[SR.Node(Float64;feature=3)],parallelism,return_state=true,verbosity=0,progress=false)
        @test all(m -> SR.check_constraints(m.tree,raw,30),pops[1][1].members)
        @test all(m -> SR.check_constraints(m.tree,afe,30),pops[1][2].members)
        @test any(hof.exists)
    end
end

@testset "AFE template bindings use dataset feature identities" begin
    SR = MySRCore.SymbolicRegression
    structure = SR.TemplateStructure{(:f,),(:p,)}(((; f), (;p), (x,y,g)) -> f(y,x,g)+p[1];num_features=(; f=3),num_parameters=(;p=1))
    base = SR.Options(;binary_operators=(+,*),unary_operators=(),
        expression_spec=SR.TemplateExpressionSpec(;structure),
        population_profiles=[SR.IslandProfile(name=:raw),SR.IslandProfile(name=:AFE)],
        populations=2,population_size=8,tournament_selection_n=3,save_to_file=false,
        feature_affinity=[1.0 100.0;2.0 1.0], deterministic=true, seed=423,
        default_plugins=(),should_optimize_constants=false,ncycles_per_iteration=4)
    scoped = SR.with_feature_scope(base,[1,2,0,0,0,0],Dict(:raw=>[false,true,false,false,false,false],:AFE=>trues(6));afe_profile=:AFE)
    raw, afe = SR.profiled_options(scoped,1), SR.profiled_options(scoped,2)
    inner = SR.ComposableExpression(SR.Node(Float64;feature=1);operators=base.operators)
    template = SR.TemplateExpression((;f=inner);structure,operators=base.operators,variable_names=["x","y","g"],parameters=(;p=[0.1]))
    @test SR.check_constraints(template,raw,30)
    local_options = SR.MutationFunctionsModule.get_options_for_mutation(template,:f,raw)
    @test local_options.allowed_features == [1]
    @test local_options.feature_affinity[1:2,1:2] == [1.0 2.0;100.0 1.0]
    invalid_inner = SR.ComposableExpression(SR.Node(Float64;feature=3);operators=base.operators)
    invalid = SR.TemplateExpression((;f=invalid_inner);structure,operators=base.operators,variable_names=["x","y","g"],parameters=(;p=[0.1]))
    @test !SR.check_constraints(invalid,raw,30)
    @test SR.check_constraints(invalid,afe,30)
    X=reshape(collect(1.0:288),6,48); y=X[2,:];data=SR.Dataset(X,y;variable_names=["x","y","g","u","v","w"])
    @test SR.max_features(data,raw) == 3
    rng=MersenneTwister(424)
    for _ in 1:20
        ex = SR.PopulationModule._init_tree(data, raw, 1, 3, Float64, (), rng)
        @test SR.check_constraints(ex,data,raw,30)
        candidate = SR.MutationFunctionsModule.append_random_op(copy(template), raw, 3, rng)
        @test SR.check_constraints(candidate,raw,30)
    end
    pops,hof=SR.equation_search(X,y;options=scoped,niterations=2,
        parallelism=:serial,return_state=true,verbosity=0,progress=false)
    @test all(m -> SR.check_constraints(m.tree,raw,30),pops[1][1].members)
    @test all(m -> SR.check_constraints(m.tree,afe,30),pops[1][2].members)
    @test any(hof.exists)
end
