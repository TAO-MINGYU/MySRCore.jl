using Serialization: serialize,deserialize

@testset "Semantic API configuration and owned libraries" begin
    SR=MySRCore.SymbolicRegression;SP=SR.SemanticBackpropModule
    base=SR.Options(binary_operators=(+,*),unary_operators=(),populations=2,
        population_profiles=[SR.IslandProfile(name=:a),SR.IslandProfile(name=:b)],default_plugins=())
    attach(fields=Dict();kwargs...)=SR.with_semantic_backprop(base,fields;variable_names=["x1","x2"],kwargs...)
    @test attach()===base
    @test attach(Dict(:max_iter=>nothing))===base
    @test attach(Dict(:max_iter=>10))===base
    for bad in [Dict(:unknown=>1),Dict(:max_iter=>0),Dict(:max_library_size=>true),
        Dict(:mutation_strategy=>:bad),Dict(:library_mode=>:bad),Dict(:lambda_=>NaN),
        Dict(:fitter=>"42"),Dict(:library_builder=>"ctx ->")]
        @test_throws ArgumentError attach(bad)
    end
    global_fields=Dict{Symbol,Any}(:library=>["x1"],:max_iter=>7,:top_k=>2,:lambda_=>0.2)
    original=deepcopy(global_fields)
    options=attach(global_fields;weight_semantic_backprop=0.5,weight_semantic_crossover=0.7,
        profile_controls=Dict(:a=>Dict(:semantic_backprop=>Dict(:library=>["x2"],:top_k=>0),:weight_semantic_backprop=>0.0)))
    a,b=SR.profiled_options(options,1),SR.profiled_options(options,2)
    @test global_fields==original
    @test a.semantic_backprop.library==["x2"]
    @test b.semantic_backprop.library==["x1"]
    @test a.semantic_backprop.max_iter==b.semantic_backprop.max_iter==7
    @test a.semantic_backprop.top_k==0
    @test b.semantic_backprop.top_k==2
    @test a.weight_semantic_backprop==0.0
    @test b.weight_semantic_backprop==0.5
    @test a.weight_semantic_crossover==b.weight_semantic_crossover==0.7
    @test length(a.mutations)==length(b.mutations)==length(options.mutations)
    for (key,kind) in ((:weight_semantic_backprop,SR.SemanticBackpropMutation),)
        @test only(w for (m,w) in a.mutations if m isa kind)==0.0
        @test only(w for (m,w) in b.mutations if m isa kind)==0.5
    end
    local_search=SR.with_profile_search_controls(options,Dict(:a=>Dict(:weight_add_node=>0.0));annealing=true,alpha=3.17)
    @test only(w for (m,w) in SR.profiled_options(local_search,1).mutations if m isa SR.AddNodeMutation)==0.0
    @test SR.profiled_options(local_search,1).weight_semantic_backprop==0.0
    @test SR.profiled_options(local_search,2).weight_semantic_backprop==0.5
    @test SR.profiled_options(SR.CoreModule.specialized_options(local_search),1).semantic_backprop.max_iter==7
    buffer=IOBuffer();serialize(buffer,local_search);seekstart(buffer);restored=deserialize(buffer)
    @test SR.CoreModule.check_warm_start_compatibility(local_search,restored)===nothing
    @test_throws SR.WarmStartIncompatibleError SR.CoreModule.check_warm_start_compatibility(base,options)
    @test_throws SR.WarmStartIncompatibleError SR.CoreModule.check_warm_start_compatibility(options,base)
    @test_throws SR.WarmStartIncompatibleError SR.CoreModule.check_warm_start_compatibility(options,attach(Dict(:max_iter=>3)))
    data=SR.Dataset([1.0 2 3;4 5 6],[1.0,2,3])
    prototype=SR.Node(Float64;feature=1)
    context=(;variable_names=["x1","x2"])
    one=attach(Dict(:library_mode=>:replace,:library=>["x1"]))
    library=SP.prepare_library(prototype,data,one,context)
    @test size(library.evaluated_terms)==(3,1)
    @test library.evaluated_terms[:,1]==data.X[1,:]
    library.terms[1].feature=2
    again=SP.prepare_library(prototype,data,one,context)
    @test again.terms[1].feature==1
    bounded=attach(Dict(:library=>["x1","x2","x1*x1"],:max_library_size=>2,:library_mode=>:replace))
    @test length(SP.prepare_library(prototype,data,bounded,context).terms)==2
    scoped=SR.with_feature_scope(options,[1,2],Dict(:a=>[true,false],:b=>trues(2)))
    restricted=SR.profiled_options(scoped,1)
    owned=SP.prepare_library(prototype,data,restricted,context)
    @test all(node->SR.CoreModule.OptionsStructModule.feature_scope_valid(node,restricted),owned.terms)
    @test !("x2" in string.(owned.terms))
end

@testset "Semantic operations preserve the semi-theoretical outer scale" begin
    SR=MySRCore.SymbolicRegression;SP=SR.SemanticBackpropModule;DA=SR.DimensionalAnalysisModule
    base=SR.Options(binary_operators=(+,*),unary_operators=(),formula_type=:semi_theoretical,default_plugins=(),maxsize=30)
    options=SR.with_semantic_backprop(base,Dict(:fitter=>"(target, library, ctx) -> \"1\"");variable_names=["x1"])
    data=SR.Dataset(reshape([1.0,2,3],1,:),[10.0,20,30];
        X_dimensions=[[1,0,0,0,0,0,0]],y_dimensions=[2,0,0,0,0,0,0])
    expression=SR.parse_expression("5.0*(x1+x1)";operators=base.operators,variable_names=["x1"],node_type=SR.Node{Float64,2})
    for seed in 1:12
        child=SP.configured_semantic_rewrite(expression,data,options,MersenneTwister(seed);operation=:crossover)
        @test DA.dimensional_scale_coefficient(child,options)==5.0
        @test SR.check_constraints(child,data,options,30)
    end
    source="(target, library, ctx) -> begin x=vec(ctx.dataset.X[1,:]); @assert isapprox(target,x) || isapprox(target,2 .* x); nothing; end"
    fitted=SR.with_semantic_backprop(base,Dict(:fitter=>source);variable_names=["x1"])
    member=SR.PopMember(data,expression,fitted;deterministic=true)
    for kind in (SR.SemanticBackpropMutation(),SR.BacksolveMutation())
        result=SR.mutate!(copy(DA.unwrap_dimensional_scale(expression,fitted)),member,kind,fitted;
            dataset=data,trace=nothing,rng=MersenneTwister(707),curmaxsize=30)
        @test DA.dimensional_scale_coefficient(result.tree,fitted)==5.0
    end
end

@testset "Semantic defaults preserve sibling adaptation and legal candidates" begin
    SR=MySRCore.SymbolicRegression;SP=SR.SemanticBackpropModule
    base=SR.Options(binary_operators=(+,*),unary_operators=(),populations=2,
        population_profiles=[SR.IslandProfile(name=:a),SR.IslandProfile(name=:b)])
    options=SR.with_semantic_backprop(base,Dict();variable_names=["x1"],
        profile_controls=Dict(:a=>Dict(:weight_semantic_backprop=>1.0,:weight_semantic_crossover=>1.0)))
    data=SR.Dataset(reshape([1.0,2,3],1,:),[2.0,4,6])
    before=SR.CoreModule.init_plugin_states(base,data)
    after=SR.CoreModule.init_plugin_states(options,data)
    slot=findfirst(p->p isa SR.AdaptiveMutationWeightsPlugin,base.plugins)
    inherited=SR.profiled_options(options,2)
    SR.MutateModule.condition_mutation_weights!(copy(inherited.mutations),after[slot],
        inherited.plugins[slot],nothing,inherited,20,1)
    @test after[slot].active[1:length(base.mutations)]==before[slot].active
    @test !last(after[slot].active)
    @test only(w for (c,w) in inherited.crossovers if c isa SR.SemanticSubtreeCrossover)==0.0
    physical=SR.Options(binary_operators=(+,*),unary_operators=(),formula_type=:theoretical,default_plugins=())
    configured=SR.with_semantic_backprop(physical,Dict(:fitter=>"(target, library, ctx) -> \"1\"");variable_names=["x1"])
    dimensional=SR.Dataset(reshape([1.0,2,3],1,:),[2.0,4,6];
        X_dimensions=[[1,0,0,0,0,0,0]],y_dimensions=[1,0,0,0,0,0,0])
    parent=SR.parse_expression("x1+x1";operators=physical.operators,variable_names=["x1"],node_type=SR.Node{Float64,2})
    @test SP.configured_semantic_rewrite(parent,dimensional,configured,MersenneTwister(706))==parent
    bad=SR.with_semantic_backprop(base,Dict(:fitter=>"(target, library, ctx) -> begin n=copy(library.terms[1]); n.constant=false; n.feature=999; n; end");variable_names=["x1"])
    @test SP.configured_semantic_rewrite(parent,data,bad,MersenneTwister(706))==parent
    malformed=SR.with_semantic_backprop(base,Dict(:library_builder=>"ctx -> \"wrong type\"",:mutation_strategy=>:library);variable_names=["x1"])
    @test_throws ArgumentError SP.configured_semantic_rewrite(parent,data,malformed,MersenneTwister(706))
end

@testset "Semantic replacement and actual crossover" begin
    SR=MySRCore.SymbolicRegression;SP=SR.SemanticBackpropModule
    base=SR.Options(binary_operators=(+,*),unary_operators=(),default_plugins=(),
        default_mutations=(),mutations=[SR.DoNothingMutation()=>1.0],
        default_crossovers=(),crossovers=(),maxsize=20,deterministic=true)
    attach(fields=Dict();kwargs...)=SR.with_semantic_backprop(base,fields;variable_names=["x1"],kwargs...)
    data=SR.Dataset(reshape([1.0,2,3],1,:),[3.0,5,7])
    parse(s)=SR.parse_expression(s;operators=base.operators,variable_names=["x1"],node_type=SR.Node{Float64,2})
    parent=parse("x1+0.0");snapshot=copy(parent)
    options=attach(Dict(:mutation_strategy=>:library,:library_mode=>:replace,:library=>["x1","1"]);
        weight_semantic_backprop=1.0,weight_semantic_crossover=1.0)
    rewritten=SP.configured_semantic_rewrite(parent,data,options,MersenneTwister(501))
    values,ok=SR.eval_tree_array(rewritten,data.X,options.operators)
    @test ok
    @test values≈data.y
    @test parent==snapshot
    backsolve=SP.configured_semantic_rewrite(parent,data,options,MersenneTwister(501);operation=:backsolve)
    @test SR.eval_tree_array(backsolve,data.X,options.operators)[1]≈data.y
    custom=attach(Dict(:fitter=>"(target, library, ctx) -> \"x1\"",:library_mode=>:replace))
    @test SP.configured_semantic_rewrite(parent,data,custom,MersenneTwister(501))!=parent
    declined=attach(Dict(:fitter=>"(target, library, ctx) -> nothing"))
    @test SP.configured_semantic_rewrite(parent,data,declined,MersenneTwister(501))==parent
    @test SP.configured_semantic_rewrite(parent,data,declined,MersenneTwister(501);operation=:backsolve)==parent
    invalid=attach(Dict(:fitter=>"(target, library, ctx) -> \"x1*x1*x1*x1*x1*x1\""))
    @test SP.configured_semantic_rewrite(parent,data,invalid,MersenneTwister(501);curmaxsize=4)==parent
    donor=parse("x1*2.0+1.0");donor_snapshot=copy(donor)
    member1=SR.PopMember(data,parent,options;deterministic=true)
    member2=SR.PopMember(data,donor,options;deterministic=true)
    result=SR.crossover(member1,member2,SR.SemanticSubtreeCrossover(),options;
        dataset=data,curmaxsize=20,trace=nothing,rng=MersenneTwister(504))
    @test parent==snapshot && donor==donor_snapshot
    @test SR.check_constraints(result.child1,data,options,20)
    @test SR.check_constraints(result.child2,data,options,20)
    @test sum(abs2,SR.eval_tree_array(result.child1,data.X,options.operators)[1].-data.y) <
        sum(abs2,SR.eval_tree_array(parent,data.X,options.operators)[1].-data.y)
    builder=attach(Dict(:library_mode=>:replace,:library_builder=>"ctx -> [\"x1\", \"1\"]",:mutation_strategy=>:library))
    @test SR.eval_tree_array(SP.configured_semantic_rewrite(parent,data,builder,MersenneTwister(505)),data.X,base.operators)[1]≈data.y
    native=attach(Dict();weight_semantic_backprop=0.2)
    @test native.semantic_library_is_default
    reset=attach(Dict(:fitter=>"(target, library, ctx) -> nothing");
        profile_controls=Dict())
    @test SP.config(Dict(:fitter=>"builtin"),reset.semantic_backprop).fitter===nothing
    @test SP.config(Dict(:fitter=>nothing),reset.semantic_backprop).fitter!==nothing
    original=SR.Options(binary_operators=(+,*),unary_operators=(),default_plugins=(),
        default_mutations=(),mutations=[SR.BacksolveMutation()=>1.0])
    compatible=SR.with_semantic_backprop(original,Dict();weight_semantic_backprop=0.2,variable_names=["x1"])
    r1,r2=MersenneTwister(701),MersenneTwister(701)
    expected=SR.MutationFunctionsModule.backsolve_rewrite_random_node(copy(parent),data,original,r1)
    actual=SR.MutationFunctionsModule.backsolve_rewrite_random_node(copy(parent),data,compatible,r2)
    @test expected==actual
    @test rand(r1)==rand(r2)
end

@testset "Semantic crossover reaches the engine and callbacks" begin
    SR=MySRCore.SymbolicRegression;SP=SR.SemanticBackpropModule
    Core.eval(SP,:(const __test_semantic_operations=Symbol[]))
    source="(target, library, ctx) -> begin push!(__test_semantic_operations,ctx.operation); copy(library.terms[1]); end"
    base=SR.Options(binary_operators=(+,*),unary_operators=(),default_plugins=(),
        default_mutations=(),mutations=[SR.DoNothingMutation()=>1.0],
        default_crossovers=(),crossovers=(),maxsize=20,deterministic=true,
        child_refinement=:none,should_optimize_constants=false,should_simplify=false)
    options=SR.with_semantic_backprop(base,Dict(:fitter=>source,:library=>["x1"],:library_mode=>:replace);
        weight_semantic_crossover=1.0,variable_names=["x1"])
    data=SR.Dataset(reshape([1.0,2,3],1,:),[3.0,5,7])
    tree=SR.parse_expression("x1+0.0";operators=base.operators,variable_names=["x1"],node_type=SR.Node{Float64,2})
    member=SR.PopMember(data,tree,options;deterministic=true)
    child1,child2,accepted,_=SR.CrossoverModule.crossover_generation(member,member,data,20,options;
        plugin_states=(),rng=MersenneTwister(702))
    @test accepted
    @test SP.__test_semantic_operations==[:crossover,:crossover]
    @test child1.parent==child2.parent==member.ref
    @test SR.check_constraints(child1.tree,data,options,20)
    @test SR.check_constraints(child2.tree,data,options,20)
end
