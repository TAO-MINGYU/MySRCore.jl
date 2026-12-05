using MySRCore, Test, Random, Serialization

@testset "Explicit operator birth priors" begin
    SR = MySRCore.SymbolicRegression
    OG = SR.CoreModule.OperatorGenerationModule
    OS = SR.CoreModule.OptionsStructModule
    MF = SR.MutationFunctionsModule
    base = SR.Options(binary_operators=(+, *, /), unary_operators=(sin, cos),
        default_plugins=(), save_to_file=false)
    @test SR.with_operator_generation(base) === base
    @test SR.with_operator_generation(base; operator_generation_weights=Dict()) === base
    direct = SR.Options(binary_operators=(+,*,/),unary_operators=(sin,cos),
        default_plugins=(),operator_generation_weights=Dict(2=>[1.,3.,6.]),
        operator_generation_exploration=0.4)
    @test direct.operator_generation_weights[2] ≈ [0.1,0.3,0.6]
    @test direct.operator_generation_exploration == 0.4
    for bad in (Dict(0=>[1.]), Dict(3=>[1.]), Dict(true=>[1.,2.]), Dict(2=>[1.]),
        Dict(2=>[0.,0.,0.]), Dict(2=>[-1.,1.,1.]), Dict(2=>[Inf,1.,1.]),
        Dict(2=>[NaN,1.,1.]), Dict(2=>[true,false,true]), Dict(2=>ones(1,3)))
        @test_throws ArgumentError SR.with_operator_generation(base; operator_generation_weights=bad)
    end
    for bad in (-0.1, 1.1, Inf, NaN, true, "0.2")
        @test_throws ArgumentError SR.with_operator_generation(base; operator_generation_exploration=bad)
    end
    supplied = [1.,3.,6.]
    weighted = SR.with_operator_generation(base; operator_generation_weights=Dict(2=>supplied),
        operator_generation_exploration=0.2)
    supplied[1] = 100.
    @test weighted.operator_generation_weights[2] ≈ [0.1,0.3,0.6]
    @test weighted.operators === base.operators
    @test weighted.operator_affinity === base.operator_affinity
    rng = MersenneTwister(317)
    counts = zeros(Int,3)
    for _ in 1:12000
        counts[OG.sample_operator_birth(rng,2,weighted)] += 1
    end
    @test counts ./ sum(counts) ≈ 0.8 .* [0.1,0.3,0.6] .+ 0.2/3 atol=0.02
    sparse = SR.with_operator_generation(base; operator_generation_weights=Dict(2=>[0.,1.,0.]),
        operator_generation_exploration=0.)
    @test all(OG.sample_operator_birth(rng,2,sparse)==2 for _ in 1:100)
    exploring = SR.with_operator_generation(base; operator_generation_weights=Dict(2=>[0.,1.,0.]),
        operator_generation_exploration=0.3)
    counts .= 0
    for _ in 1:6000
        counts[OG.sample_operator_birth(rng,2,exploring)] += 1
    end
    @test counts ./ sum(counts) ≈ [0.1,0.8,0.1] atol=0.025
    # The oracle is the released uniform draw, including the subsequent RNG state.
    for options in (base, weighted), arity in (1,)
        actual, expected = MersenneTwister(23), MersenneTwister(23)
        for _ in 1:100
            @test OG.sample_operator_birth(actual,arity,options) == rand(expected,1:base.nops[arity])
        end
        @test rand(actual,UInt64,8) == rand(expected,UInt64,8)
    end
    actual, expected = MersenneTwister(24), MersenneTwister(24)
    for _ in 1:100
        @test OG.sample_operator_birth(actual,2,base) == rand(expected,1:base.nops[2])
    end
    @test rand(actual,UInt64,8) == rand(expected,UInt64,8)
    all_weighted = SR.with_operator_generation(base;
        operator_generation_weights=Dict(1=>[0.,1.],2=>[0.,1.,0.]), operator_generation_exploration=0.)
    for _ in 1:25
        leaf = SR.Node(Float64;feature=1)
        for tree in (MF.append_random_op(copy(leaf),all_weighted,2,rng),
            MF.insert_random_op(copy(leaf),all_weighted,2,rng),
            MF.prepend_random_op(copy(leaf),all_weighted,2,rng),
            MF.gen_random_tree(3,all_weighted,2,Float64,rng),
            MF.gen_random_tree_fixed_size(7,all_weighted,2,Float64,rng))
            @test all(node.degree==0 || node.op==2 for node in tree)
        end
    end
    # Very large finite weights are normalized without overflowing the sum.
    huge = SR.with_operator_generation(base; operator_generation_weights=Dict(2=>[1e308,1e308,0.]))
    @test huge.operator_generation_weights[2] == [0.5,0.5,0.]
    @test OS.specialized_options(weighted).operator_generation_weights == weighted.operator_generation_weights
    @test OS.specialized_options(weighted).resolved === weighted.resolved
    @test OS.check_warm_start_compatibility(weighted,deepcopy(weighted)) === nothing
    @test_throws OS.WarmStartIncompatibleError OS.check_warm_start_compatibility(weighted,base)
    @test_throws OS.WarmStartIncompatibleError OS.check_warm_start_compatibility(base,weighted)
    @test_throws OS.WarmStartIncompatibleError OS.check_warm_start_compatibility(weighted,exploring)
    buffer = IOBuffer()
    serialize(buffer,weighted)
    seekstart(buffer)
    @test OS.check_warm_start_compatibility(deserialize(buffer),weighted) === nothing
end

@testset "Direct global birth views replace and clear without nesting" begin
    SR = MySRCore.SymbolicRegression
    OG = SR.CoreModule.OperatorGenerationModule
    base = SR.Options(binary_operators=(+,*),unary_operators=(),default_plugins=(),
        populations=2,population_profiles=[SR.IslandProfile(name=:local),SR.IslandProfile(name=:inherited)])
    weights = Dict(2=>[1.,3.])
    controls = Dict(:local=>Dict(:operator_generation_weights=>Dict(2=>[0.,1.]),
        :operator_generation_exploration=>0.))
    weighted = SR.with_operator_generation(base;operator_generation_weights=weights,
        operator_generation_exploration=0.7,profile_controls=controls)
    repeated = SR.with_operator_generation(weighted;operator_generation_weights=weights,
        operator_generation_exploration=0.7,profile_controls=controls)
    @test repeated.base === base
    @test repeated.operator_generation_controls == weighted.operator_generation_controls
    replaced = SR.with_operator_generation(weighted;operator_generation_weights=Dict(2=>[3.,1.]))
    @test replaced.base === base
    @test replaced.operator_generation_exploration == 0.2
    @test replaced.resolved[:local].operator_generation_weights[2] == [0.75,0.25]
    @test replaced.resolved[:local].operator_generation_exploration == 0.2
    @test SR.with_operator_generation(weighted) === base
    @test SR.with_operator_generation(weighted;operator_generation_weights=Dict()) === base
    resolved = OG.apply_operator_generation_controls(weighted,first(base.population_profiles))
    @test SR.with_operator_generation(resolved) === resolved
    @test resolved.operator_generation_weights[2] == [0.,1.]
    unrelated = SR.with_feature_sampling(weighted,[0.4,0.6])
    @test SR.with_operator_generation(unrelated) === unrelated
end

# Independent transcription of the v0.1.1 ordinary initialization algorithm.
# This oracle intentionally uses direct uniform operator draws, not the new sampler.
function legacy_uniform_tree(options,nfeatures,T,rng;operations=3)
    SR = MySRCore.SymbolicRegression
    DE = SR.MutationFunctionsModule
    tree = SR.Node(T;val=SR.CoreModule.init_value(T))
    for _ in 1:operations
        node = rand(rng,DE.NodeSampler(;tree,filter=t->t.degree==0))
        cumulative = (0,cumsum(options.nops)...)
        draw = rand(rng)*last(cumulative)
        arity = findfirst(i->cumulative[i]<draw<=cumulative[i+1],eachindex(options.nops))
        operator = rand(rng,1:options.nops[arity])
        children = ntuple(arity) do _
            rand(rng,Bool) ? SR.Node(T;val=SR.CoreModule.sample_value(rng,T,options)) :
                SR.Node(T;feature=rand(rng,1:nfeatures))
        end
        DE.set_node!(node,SR.Node(;op=operator,children))
    end
    return tree
end

@testset "Inactive birth sampling preserves complete initialization RNG" begin
    SR = MySRCore.SymbolicRegression
    options = SR.Options(binary_operators=(+,*,/),unary_operators=(sin,cos),default_plugins=())
    actual,reference = MersenneTwister(109),MersenneTwister(109)
    for _ in 1:30
        tree = SR.MutationFunctionsModule.gen_random_tree(3,options,3,Float64,actual)
        legacy = legacy_uniform_tree(options,3,Float64,reference)
        @test SR.string_tree(tree,options) == SR.string_tree(legacy,options)
    end
    @test rand(actual,UInt64,8) == rand(reference,UInt64,8)
end

@testset "Dimensional births retain legality and deterministic closure" begin
    SR = MySRCore.SymbolicRegression
    DG = SR.DimensionGenerationModule
    length_dimension = [1,0,0,0,0,0,0]
    data = SR.Dataset(Float64[1 2 3;2 3 4],Float64[1,4,9];
        X_dimensions=[length_dimension,length_dimension],y_dimensions=[2,0,0,0,0,0,0])
    compatible = SR.Options(binary_operators=(+,*),unary_operators=(),
        formula_type=:semi_theoretical,default_plugins=(),maxsize=5,
        operator_generation_weights=Dict(2=>[0.,1.]),operator_generation_exploration=0.)
    saw_operator = false
    for seed in 1:20
        tree = DG.gen_random_tree_dimensional(data,compatible,2,2,Float64,MersenneTwister(seed))
        @test tree !== nothing
        @test SR.infer_dimension_static(tree,data,compatible).valid
        @test all(node.degree==0 || node.op==2 for node in tree)
        saw_operator |= tree.degree > 0
    end
    @test saw_operator
    # Closure enumerates legal structure independently of stochastic birth priors.
    strict = SR.Options(binary_operators=(+,*),unary_operators=(),
        formula_type=:theoretical,default_plugins=(),maxsize=5,
        operator_generation_weights=Dict(2=>[1.,0.]),operator_generation_exploration=0.)
    tree = DG.gen_random_tree_dimensional(data,strict,2,2,Float64,MersenneTwister(1))
    @test tree !== nothing
    @test tree.op == 2
    @test SR.check_constraints(tree,data,strict,strict.maxsize)
end

@testset "Strict dimension closure preserves unary and ordered binary candidates" begin
    SR = MySRCore.SymbolicRegression
    DG = SR.DimensionGenerationModule
    data = SR.Dataset(Float64[1 2; 3 4], Float64[1,2];
        X_dimensions=[[1,0,0,0,0,0,0],[0,0,1,0,0,0,0]],
        y_dimensions=[1,0,-1,0,0,0,0])
    opts = SR.Options(;binary_operators=(/,),unary_operators=(inv,),
        formula_type=:theoretical,default_plugins=(),maxsize=5)
    units = data.X_dimensions
    dimensionless = DG.dimension(units[1]/units[1])
    leaves = [DG.DimensionCandidate(SR.Node(Float64;feature=i),DG.dimension(units[i]),1)
        for i in 1:2]
    for (degree,children,budget) in ((1,leaves[1:1],2),(2,leaves,3))
        reference = DG._make_operator_candidate(opts.operators.ops[degree][1],1,
            children,typeof(first(units)),Float64,opts.node_type,dimensionless;options=opts)
        @test reference !== nothing
        found = DG._target_closure(leaves,opts,reference.output_dimension,
            typeof(first(units)),Float64,budget,dimensionless)
        @test found !== nothing
        @test isequal(found.tree,reference.tree)
        @test found.node_count == reference.node_count == budget
        @test found.output_dimension == reference.output_dimension
    end

    # The first 65 quotients are dimensionless. The first length/time tree
    # appears after the 64 retained states, with left feature 1 and right 66.
    quotients = SR.Options(;binary_operators=(/,),unary_operators=(),
        formula_type=:theoretical,default_plugins=(),maxsize=5)
    many_leaves = [DG.DimensionCandidate(SR.Node(Float64;feature=i),
        DG.dimension(units[i <= 65 ? 1 : 2]),1) for i in 1:66]
    reference = DG._make_operator_candidate(quotients.operators.ops[2][1],1,
        (first(many_leaves),last(many_leaves)),typeof(first(units)),Float64,
        quotients.node_type,dimensionless;options=quotients)
    found = DG._target_closure(many_leaves,quotients,reference.output_dimension,
        typeof(first(units)),Float64,3,dimensionless)
    @test isequal(found.tree,reference.tree)
    shallow = SR.Options(;binary_operators=(/,),unary_operators=(),
        formula_type=:theoretical,default_plugins=(),maxsize=5,maxdepth=1)
    @test DG._target_closure(leaves,shallow,reference.output_dimension,
        typeof(first(units)),Float64,3,dimensionless) === nothing
end

@testset "Profile birth controls compose without leaking into siblings" begin
    SR = MySRCore.SymbolicRegression
    OG = SR.CoreModule.OperatorGenerationModule
    OS = SR.CoreModule.OptionsStructModule
    base = SR.Options(binary_operators=(+,*),unary_operators=(),populations=3,
        population_profiles=[SR.IslandProfile(name=name) for name in (:local,:inherited,:uniform)],
        default_plugins=(),save_to_file=false)
    fields = Dict(:local=>Dict(:operator_generation_weights=>Dict(2=>[0.,1.]),
            :operator_generation_exploration=>0.),
        :uniform=>Dict(:operator_generation_weights=>Dict()))
    options = SR.with_operator_generation(base; operator_generation_weights=Dict(2=>[1.,0.]),
        operator_generation_exploration=0.,profile_controls=fields)
    scoped = SR.with_feature_scope(options,[1,2],Dict(name=>BitVector([true,true])
        for name in (:local,:inherited,:uniform)))
    searched = SR.with_profile_search_controls(scoped,Dict(:local=>Dict(:weight_add_node=>0.7));
        annealing=false,alpha=0.1)
    composed = SR.with_feature_sampling(searched,[1.,2.])
    local_options,inherited,uniform = (SR.profiled_options(composed,i) for i in 1:3)
    @test local_options.operator_generation_weights[2] == [0.,1.]
    @test inherited.operator_generation_weights[2] == [1.,0.]
    @test isempty(uniform.operator_generation_weights)
    rng = MersenneTwister(83)
    @test all(OG.sample_operator_birth(rng,2,local_options)==2 for _ in 1:100)
    @test all(OG.sample_operator_birth(rng,2,inherited)==1 for _ in 1:100)
    @test Set(OG.sample_operator_birth(rng,2,uniform) for _ in 1:100) == Set([1,2])
    @test OS.check_warm_start_compatibility(composed,deepcopy(composed)) === nothing
    @test_throws OS.WarmStartIncompatibleError OS.check_warm_start_compatibility(composed,
        SR.with_feature_sampling(searched,[2.,1.]))
    changed = SR.with_operator_generation(base; operator_generation_weights=Dict(2=>[1.,0.]),
        operator_generation_exploration=0.1,profile_controls=fields)
    @test_throws OS.WarmStartIncompatibleError OS.check_warm_start_compatibility(options,changed)
    @test_throws ArgumentError SR.with_operator_generation(base;profile_controls=Dict(:missing=>Dict()))
    @test_throws ArgumentError SR.with_operator_generation(base;profile_controls=Dict(:local=>Dict(:unknown=>1)))
end

@testset "Template local mutation contexts retain operator birth controls" begin
    SR = MySRCore.SymbolicRegression
    MF = SR.MutationFunctionsModule
    structure = SR.TemplateStructure{(:f,)}(((;f),(x,y))->f(y,x);num_features=(;f=2))
    base = SR.Options(binary_operators=(+,*),unary_operators=(),
        expression_spec=SR.TemplateExpressionSpec(;structure),populations=1,
        population_profiles=[SR.IslandProfile(name=:local,feature_affinity=ones(2,2))],default_plugins=())
    options = SR.profiled_options(SR.with_operator_generation(base;
        operator_generation_weights=Dict(2=>[0.,1.]),operator_generation_exploration=0.),1)
    inner = SR.ComposableExpression(SR.Node(Float64;feature=1);operators=base.operators)
    expression = SR.TemplateExpression((;f=inner);structure,operators=base.operators,variable_names=["x","y"])
    local_options = MF.get_options_for_mutation(expression,:f,options)
    @test local_options.operator_generation_weights[2] == [0.,1.]
    rng = MersenneTwister(57)
    for operation in (MF.append_random_op,MF.insert_random_op,MF.prepend_random_op)
        candidate = operation(copy(expression),options,2,rng)
        contents = SR.get_contents(candidate)
        @test all(node.degree==0 || node.op==2 for node in SR.get_tree(contents.f))
    end
end

@testset "Strict population births explore allowed features and legal structure" begin
    SR = MySRCore.SymbolicRegression
    length_unit = [1, 0, 0, 0, 0, 0, 0]
    data = SR.Dataset(reshape(collect(1.0:12.0), 3, 4), collect(1.0:4.0);
        X_dimensions=fill(length_unit, 3), y_dimensions=length_unit)
    base = SR.Options(binary_operators=(+,), unary_operators=(), formula_type=:theoretical,
        maxsize=7, maxdepth=2, constraints=[(+) => (1, 1)], default_plugins=(),
        populations=1, population_profiles=[SR.IslandProfile(name=:local)])
    scoped = SR.with_feature_scope(base, [1, 2, 3], Dict(:local=>BitVector([false, true, true])))
    options = SR.profiled_options(scoped, 1)
    generate(seed, budget) = SR.gen_random_tree_dimensional(
        data, options, 3, 3, Float64, MersenneTwister(seed); max_nodes=budget)
    leaves = [generate(seed, 1) for seed in 1:32]
    @test all(tree -> tree.degree == 0 && !tree.constant, leaves)
    @test Set(tree.feature for tree in leaves) == Set([2, 3])
    trees = [generate(seed, 3) for seed in 1:64]
    @test trees == [generate(seed, 3) for seed in 1:64]
    @test all(tree -> SR.check_constraints(tree, data, options, 3), trees)
    @test any(tree -> tree.degree == 2, trees)
    pop = SR.Population(data; options, population_size=32, nfeatures=3, plugin_states=(),
        rng=MersenneTwister(24))
    @test all(member -> SR.check_constraints(member.tree, data, options, 7), pop.members)
    @test any(member -> SR.get_tree(member.tree).degree == 2, pop.members)
end

@testset "Strict initialization recovers a carrier beyond the short proposal budget" begin
    SR = MySRCore.SymbolicRegression
    X = Float64[1 2 3; 2 3 4]
    data = SR.Dataset(X, X[1,:].^3 ./ X[2,:].^2;
        X_dimensions=[[1,0,0,0,0,0,0],[0,0,1,0,0,0,0]], y_dimensions=[3,0,-2,0,0,0,0])
    options(size) = SR.Options(;binary_operators=(*,/),unary_operators=(),
        formula_type=:theoretical,maxsize=size,default_plugins=())
    initialize(o) = SR.Population(data;options=o,population_size=2,nfeatures=2,
        plugin_states=(),rng=MersenneTwister(76))
    o = options(11)
    pop = initialize(o)
    @test all(m -> SR.check_constraints(m.tree,data,o,11), pop.members)
    @test [m.tree for m in pop.members] == [m.tree for m in initialize(o).members]
    @test_throws ErrorException initialize(options(7))
end
