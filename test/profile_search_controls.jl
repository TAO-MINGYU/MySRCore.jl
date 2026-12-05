using Serialization: serialize, deserialize

@testset "Independent profile search controls" begin
    SR = MySRCore.SymbolicRegression
    PC = SR.ProfileSearchControlsModule
    base = SR.Options(binary_operators=(+, -, *), unary_operators=(sin, cos, exp),
        populations=2, population_profiles=[SR.IslandProfile(name=:local), SR.IslandProfile(name=:inherited)],
        annealing=false, alpha=3.17, mutation_affinity_strength=4.0)
    attach(fields; kwargs...) = SR.with_profile_search_controls(base, Dict(:local => fields);
        annealing=false, alpha=3.17, kwargs...)
    @test attach(Dict()) === base
    @test attach(Dict(:annealing=>nothing)) === base
    @test attach(Dict(:crossover_probability=>base.crossover_probability)) === base
    empty_unary=SR.Options(binary_operators=(+,*),unary_operators=(),
        populations=2,population_profiles=base.population_profiles)
    with_strength=SR.with_profile_search_controls(empty_unary,Dict(:local=>Dict(:mutation_affinity_strength=>2.5));
        annealing=true,alpha=3.17)
    @test SR.profiled_options(with_strength,1).operator_affinity isa Vector{Matrix{Float64}}
    @test size(SR.profiled_options(with_strength,1).operator_affinity[1]) == (0,0)
    for (key, kind) in PC.WEIGHT_TYPES
        options = attach(Dict(key=>0.625))
        local_options, inherited = SR.profiled_options(options, 1), SR.profiled_options(options, 2)
        @test only(w for (m,w) in local_options.mutations if m isa kind) == 0.625
        @test length(local_options.mutations) == length(inherited.mutations) == length(options.mutations)
        @test all(m isa kind || w == only(w2 for (m2,w2) in inherited.mutations if typeof(m2) === typeof(m))
            for (m,w) in local_options.mutations)
        @test all(w == only(w2 for (m2,w2) in base.mutations if typeof(m2) === typeof(m))
            for (m,w) in inherited.mutations if any(p->typeof(first(p))===typeof(m), base.mutations))
    end
    for key in PC.SCALAR_FIELDS
        value = key in (:annealing, :skip_mutation_failures) ? !getproperty(attach(Dict(:alpha=>1.0)),key) :
            key === :mutation_affinity ? :none : key in (:alpha,:mutation_affinity_strength) ? 9.0 : 0.0
        options = attach(Dict(key=>value))
        @test getproperty(SR.profiled_options(options,1),key) == value
        @test getproperty(SR.profiled_options(options,2),key) == getproperty(options,key)
    end
    for (key, bad) in (:alpha=>0.0, :mutation_affinity_strength=>0.0,
        :weight_add_node=>-1.0, :weight_optimize=>true, :crossover_probability=>1.1,
        :annealing=>1, :probability_negate_constant=>Inf, :mutation_affinity=>:bad)
        @test_throws ArgumentError attach(Dict(key=>bad))
    end
    @test_throws ArgumentError attach(Dict(:bad=>1))
    @test_throws ArgumentError SR.with_profile_search_controls(base, Dict(:missing=>Dict(:alpha=>1.0));annealing=false,alpha=3.17)

    options = attach(Dict(:annealing=>true, :alpha=>0.7, :perturbation_factor=>0.0,
        :probability_negate_constant=>1.0, :mutation_affinity_strength=>100.0,
        :mutation_affinity_exploration=>0.0))
    local_options, inherited = SR.profiled_options(options,1), SR.profiled_options(options,2)
    @test typeof(local_options.plugins) == typeof(inherited.plugins) == typeof(options.plugins)
    @test only(p.alpha for p in local_options.plugins if p isa SR.SimulatedAnnealingPlugin) == 0.7
    @test only(p.alpha for p in inherited.plugins if p isa SR.SimulatedAnnealingPlugin) == 3.17
    constant = only(m for (m,_) in local_options.mutations if m isa SR.ConstantMutation)
    @test constant.perturbation_factor == 0.0
    @test constant.probability_negate == 1.0
    @test base.mutations == deepcopy(base.mutations)
    @test local_options.operator_affinity[2][1,2] == 100.0
    @test inherited.operator_affinity[2][1,2] == 4.0
    adaptive_slot=findfirst(p -> p isa SR.AdaptiveMutationWeightsPlugin, options.plugins)
    adaptive_states=SR.CoreModule.init_plugin_states(options,SR.Dataset(reshape([1.0,2.0],1,:),zeros(2)))
    inherited_weights=copy(inherited.mutations)
    SR.MutateModule.condition_mutation_weights!(inherited_weights,adaptive_states[adaptive_slot],
        inherited.plugins[adaptive_slot],nothing,inherited,30,1)
    @test all(!active || weight>0 for (active,(_,weight)) in zip(adaptive_states[adaptive_slot].active,inherited.mutations))
    rng = MersenneTwister(515)
    count_same = count(1:2000) do _
        SR.MutationFunctionsModule._sample_operator_target(rng,1,2,[2,3],local_options) == 2
    end
    @test count_same > 1930
    tree = SR.Node(Float64; val=2.0)
    SR.MutationFunctionsModule.mutate_constant(tree, 1.0, local_options, constant, rng)
    @test tree.val < 0
    @test 2/1.1 <= abs(tree.val) <= 2*1.1
    for probability in (0.0, 0.25, 1.0)
        mutation=SR.ConstantMutation(probability_negate=probability)
        flips=count(_->SR.MutationFunctionsModule.mutate_factor(Float64,1.0,mutation,rng)<0,1:4000)
        if probability == 0.0
            @test flips == 0
        elseif probability == 1.0
            @test flips == 4000
        else
            @test 880 < flips < 1120
        end
    end
    # Explicit global matrices continue to override family strength.
    explicit = Dict(2 => [1.0 2 3;4 5 6;7 8 9])
    global_matrix_base = SR.Options(binary_operators=(+,-,*),unary_operators=(sin,cos,exp),
        populations=2,population_profiles=base.population_profiles,operator_affinity=explicit)
    explicit_options=SR.with_profile_search_controls(global_matrix_base,Dict(:local=>Dict(:mutation_affinity_strength=>100.0));
        annealing=true,alpha=3.17,operator_affinity_overrides=explicit)
    @test SR.profiled_options(explicit_options,1).operator_affinity[2] == explicit[2]
    @test SR.profiled_options(explicit_options,1).operator_affinity[1][1,2] == 100.0

    dataset = SR.Dataset(reshape([1.0,2.0],1,:), zeros(2))
    states = SR.CoreModule.init_plugin_states(options,dataset)
    slot = findfirst(p -> p isa SR.SimulatedAnnealingPlugin, options.plugins)
    state, plugin = states[slot], local_options.plugins[slot]
    state.temperature = 0.25
    ctx = SR.CoreModule.ConstantMutationContext()
    SR.CoreModule.condition_mutation!(ctx,state,plugin,constant,local_options)
    @test ctx.scale == 0.25
    ctx = SR.CoreModule.ConstantMutationContext()
    SR.CoreModule.condition_mutation!(ctx,state,plugin,constant,inherited)
    @test ctx.scale == 1.0
    acceptance = SR.CoreModule.MutationAcceptanceContext(nothing,nothing,0.0,1.0)
    @test SR.CoreModule.mutation_acceptance_multiplier(state,plugin,acceptance,local_options) ≈ exp(-1/(0.25*0.7))
    @test SR.CoreModule.mutation_acceptance_multiplier(state,plugin,acceptance,inherited) == 1.0
    forked = SR.CoreModule.fork_plugin_state(state,plugin,dataset)
    forked.temperature=0.5
    @test state.temperature == 0.25
    for field in (:mutation_affinity_exploration=>1.0, :mutation_affinity=>:none)
        controls=Dict{Symbol,Any}(:mutation_affinity_strength=>100.0,:mutation_affinity_exploration=>0.0)
        controls[first(field)] = last(field)
        equal_options=SR.profiled_options(attach(controls),1)
        count_same=count(_->SR.MutationFunctionsModule._sample_operator_target(rng,1,2,[2,3],equal_options)==2,1:2000)
        @test 880 < count_same < 1120
    end
    # Serialization and specialization preserve actual population controls.
    io = IOBuffer(); serialize(io,options); seekstart(io); restored=deserialize(io)
    @test SR.CoreModule.check_warm_start_compatibility(options,restored) === nothing
    @test SR.CoreModule.check_warm_start_compatibility(options,deepcopy(options)) === nothing
    @test SR.profiled_options(SR.CoreModule.specialized_options(options),1).alpha == 0.7
    @test SR.CoreModule.specialized_options(local_options).alpha == 0.7
    @test_throws SR.WarmStartIncompatibleError SR.CoreModule.check_warm_start_compatibility(base,options)
    @test_throws SR.WarmStartIncompatibleError SR.CoreModule.check_warm_start_compatibility(options,base)
    @test_throws SR.WarmStartIncompatibleError SR.CoreModule.check_warm_start_compatibility(options,attach(Dict(:alpha=>0.8)))

    # Apply controls both inside and outside a feature-scope wrapper. Migration
    # still checks the destination's hard mask; it cannot bypass it via a prior.
    scope(o)=SR.with_feature_scope(o,[1,2,0],Dict(:local=>[true,true,false],:inherited=>trues(3));afe_profile=:inherited)
    for scoped in (scope(options), SR.with_profile_search_controls(scope(base),Dict(:local=>Dict(:annealing=>true,:alpha=>0.7));annealing=false,alpha=3.17))
        raw, afe = SR.profiled_options(scoped,1), SR.profiled_options(scoped,2)
        @test raw.alpha == 0.7
        @test raw.allowed_features == [1,2]
        @test afe.allowed_features == [1,2,3]
        @test !SR.check_constraints(SR.Node(Float64;feature=3),raw,30)
        @test SR.check_constraints(SR.Node(Float64;feature=3),afe,30)
    end
end

@testset "Profile-only zero weights are a failed mutation" begin
    SR=MySRCore.SymbolicRegression
    base=SR.Options(populations=2,population_size=2,tournament_selection_n=1,parent_selection=:tournament,
        population_profiles=[SR.IslandProfile(name=:a),SR.IslandProfile(name=:b)],
        deterministic=true,should_optimize_constants=false,should_simplify=false,
        default_mutations=(),mutations=[SR.AddNodeMutation()=>1.0],annealing=false)
    options=SR.with_profile_search_controls(base,Dict(:a=>Dict(:weight_add_node=>0.0));annealing=false,alpha=3.17)
    data=SR.Dataset(reshape([1.0,2.0],1,:),zeros(2))
    local_options=SR.profiled_options(options,1)
    parent=SR.PopMember(data,SR.create_expression(0.0,local_options,data),local_options;deterministic=true)
    states=SR.CoreModule.init_plugin_states(options,data)
    child,accepted,evals=SR.MutateModule.next_generation(data,parent,base.maxsize,local_options;
        tmp_trace=nothing,plugin_states=states,rng=MersenneTwister(516))
    @test !accepted
    @test evals == 0
    @test child.tree == parent.tree
    @test child.parent == parent.ref
    for skip in (true,false)
        scoped=SR.with_profile_search_controls(base,Dict(:a=>Dict(:weight_add_node=>0.0,
            :skip_mutation_failures=>skip,:crossover_probability=>0.0));annealing=false,alpha=3.17)
        local_options=SR.profiled_options(scoped,1)
        pop=SR.Population([SR.PopMember(data,copy(parent.tree),local_options;deterministic=true) for _ in 1:2])
        refs=getproperty.(pop.members,:ref)
        SR.RegularizedEvolutionModule.reg_evol_cycle(data,pop,base.maxsize,local_options,nothing;
            plugin_states=SR.CoreModule.init_plugin_states(scoped,data),best_seen=SR.HallOfFame(local_options,data),rng=MersenneTwister(517))
        if skip
            @test getproperty.(pop.members,:ref) == refs
        else
            @test isempty(intersect(getproperty.(pop.members,:ref),refs))
        end
    end
end

@testset "Template profiles condition unsupported backsolve" begin
    SR=MySRCore.SymbolicRegression
    structure=SR.TemplateStructure{(:f,)}(((;f),(x,))->f(x);num_features=(;f=1))
    base=SR.Options(binary_operators=(+,*),unary_operators=(),populations=2,
        population_profiles=[SR.IslandProfile(name=:local),SR.IslandProfile(name=:inherited)],
        expression_spec=SR.TemplateExpressionSpec(;structure),default_plugins=(),
        default_mutations=(),mutations=[SR.AddNodeMutation()=>1.0],deterministic=true)
    controls=SR.with_profile_search_controls(base,Dict(:local=>Dict(:weight_add_node=>0.0,:weight_backsolve=>1.0));
        annealing=false,alpha=3.17)
    options=SR.profiled_options(controls,1)
    data=SR.Dataset(reshape([1.0,2.0],1,:),[1.0,2.0])
    inner=SR.ComposableExpression(SR.Node(Float64;feature=1);operators=base.operators)
    expression=SR.TemplateExpression((;f=inner);structure,operators=base.operators,variable_names=["x"])
    parent=SR.PopMember(data,expression,options;deterministic=true)
    weights=copy(options.mutations)
    SR.MutateModule.condition_mutation_weights!(weights,parent,options,base.maxsize,1)
    @test all(pair->last(pair)==0.0,weights)
    _,accepted,evals=SR.MutateModule.next_generation(data,parent,base.maxsize,options;
        tmp_trace=nothing,plugin_states=(),rng=MersenneTwister(519))
    @test !accepted
    @test evals == 0.0
end

module ProfileRouteTests
using Test,Random,MySRCore
const SR=MySRCore.SymbolicRegression
const calls=zeros(Int,2)
struct RouteMutation <: SR.AbstractMutation end
struct RouteCrossover <: SR.AbstractCrossover end
function SR.mutate!(new_tree,parent,::RouteMutation,options;dataset,kws...)
    calls[1]+=1
    return SR.MutationResult{typeof(new_tree),typeof(parent)}(;tree=copy(parent.tree))
end
function SR.crossover(parent1,parent2,::RouteCrossover,options;dataset,kws...)
    calls[2]+=1
    tree=copy(parent1.tree)
    return SR.CrossoverResult{typeof(tree)}(;child1=tree,child2=copy(tree))
end
@testset "Profile crossover controls the real evolution route" begin
    base=SR.Options(populations=2,population_size=2,tournament_selection_n=1,
        parent_selection=:tournament,survival_strategy=:regularized_evolution,
        population_profiles=[SR.IslandProfile(name=:mutation),SR.IslandProfile(name=:crossover)],
        should_simplify=false,should_optimize_constants=false,child_refinement=:none,
        default_mutations=(),mutations=[RouteMutation()=>1.0],default_crossovers=(),
        crossovers=[RouteCrossover()=>1.0],default_plugins=(),deterministic=true)
    options=SR.with_profile_search_controls(base,Dict(:mutation=>Dict(:crossover_probability=>0.0),
        :crossover=>Dict(:crossover_probability=>1.0));annealing=false,alpha=3.17)
    data=SR.Dataset(reshape([1.0,2.0],1,:),zeros(2))
    for i in 1:2
        fill!(calls,0)
        local_options=SR.profiled_options(options,i)
        pop=SR.Population([SR.PopMember(data,SR.create_expression(0.0,local_options,data),local_options;deterministic=true) for _ in 1:2])
        SR.RegularizedEvolutionModule.reg_evol_cycle(data,pop,base.maxsize,local_options,nothing;
            plugin_states=(),best_seen=SR.HallOfFame(local_options,data),rng=MersenneTwister(518))
        @test calls[i] > 0
        @test calls[3-i] == 0
    end
end
end
