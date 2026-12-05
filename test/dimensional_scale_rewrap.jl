using MySRCore, Test, Random

@testset "Explicit C_dim restoration preserves nested internal scalar roots" begin
    SR=MySRCore.SymbolicRegression;DA=SR.DimensionalAnalysisModule
    options=SR.Options(binary_operators=(+,-,*,/),unary_operators=(),
        formula_type=:semi_theoretical,default_plugins=())
    for T in (Float32,Float64)
        expression=SR.parse_expression("1.0*(0.2*x1)";operators=options.operators,
            variable_names=["x1"],node_type=SR.Node{T,2})
        original_text=SR.string_tree(expression,options)
        for input in (SR.get_tree(expression),expression)
            original_inner=SR.string_tree(SR.unwrap_dimensional_scale(input,options),options)
            random_state=copy(Random.default_rng())
            result=DA.rewrap_dimensional_scale(input,options;coefficient=T(2.5))
            @test result isa typeof(input)
            @test SR.dimensional_scale_coefficient(result,options)===T(2.5)
            @test SR.string_tree(SR.unwrap_dimensional_scale(result,options),options)==original_inner
            @test SR.string_tree(expression,options)==original_text
            @test rand(copy(Random.default_rng()),UInt64,8)==rand(random_state,UInt64,8)
            again=DA.rewrap_dimensional_scale(result,options;coefficient=T(2.5))
            @test SR.string_tree(again,options)==SR.string_tree(result,options)
            wrapped=SR.wrap_dimensional_scale(input,options;coefficient=T(9.5))
            @test SR.dimensional_scale_coefficient(wrapped,options)===one(T)
        end
    end
    @test DA.dimensional_scale_identity(String)==one(String)
    @test DA.dimensional_scale_identity(Symbol)===nothing
    boundary=SR.parse_expression("1.0*(0.2*x1)";operators=options.operators,
        variable_names=["x1"],node_type=SR.Node{Float64,2})
    for policy in (:empirical,:theoretical)
        other=SR.Options(binary_operators=(+,*),unary_operators=(),formula_type=policy,default_plugins=())
        @test DA.rewrap_dimensional_scale(SR.get_tree(boundary),other;coefficient=2.5)===SR.get_tree(boundary)
        @test DA.rewrap_dimensional_scale(boundary,other;coefficient=2.5)===boundary
    end
end

@testset "Seed173 randomize restores the protected dimensional scale" begin
    SR=MySRCore.SymbolicRegression
    X=Float64[1 2 3;1 2 3];y=Float64[2,4,6];L=[1,0,0,0,0,0,0]
    dataset=SR.Dataset(X,y;variable_names=["x1","x2"],X_dimensions=[L,L],
        y_dimensions=[2,0,0,0,0,0,0])
    options=SR.Options(binary_operators=(+,-,*,/),unary_operators=(),
        formula_type=:semi_theoretical,default_plugins=(),maxsize=7)
    expression=SR.parse_expression("x1";operators=options.operators,variable_names=["x1","x2"],node_type=SR.Node{Float64,2})
    member=SR.PopMember(dataset,SR.wrap_dimensional_scale(expression,options;coefficient=2.5),options;deterministic=true)
    parent=SR.string_tree(member.tree,options)
    for seed in (1,2,3,173)
        result=SR.MutateModule.mutate!(copy(member.tree),member,SR.RandomizeMutation(),options;
            trace=nothing,rng=MersenneTwister(seed),dataset,curmaxsize=options.maxsize,nfeatures=2)
        @test result.tree isa typeof(member.tree)
        @test SR.dimensional_scale_coefficient(result.tree,options)==2.5
        @test SR.infer_dimension_static(result.tree,dataset,options).valid
        @test SR.string_tree(member.tree,options)==parent
    end
end
