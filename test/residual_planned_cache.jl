using MySRCore, Test, LinearAlgebra, Random

function residual_planned_cache_fixture(::Type{T}; nonlinear=false,weighted=false,indexed=false) where {T}
    SR=MySRCore.SymbolicRegression;CO=SR.ConstantOptimizationModule
    rng=MersenneTwister(31201)
    X=T.(1.6rand(rng,2,64).-0.8)
    clean=nonlinear ? T(1.2).*exp.(T(-0.6).*X[1,:]).+T(0.3) :
        T(1.4).*X[1,:].-T(0.7).*X[2,:].+T(0.2).+T(0.03).*sin.(T(3).*X[1,:])
    y=copy(clean)
    weights=weighted ? T.([i%7==0 ? 0 : 1+i%3 for i in 1:64]) : nothing
    weighted && (y[7:7:end].+=T(2))
    dataset=SR.Dataset(X,y;weights)
    indexed && (dataset=SR.batch(dataset,collect(64:-2:1)))
    options=SR.Options(binary_operators=(+,*),unary_operators=(exp,),
        optimizer_algorithm="LeastSquaresBFGS",optimizer_iterations=16,
        optimizer_f_calls_limit=256,optimizer_nrestarts=0,
        deterministic=true,default_plugins=())
    text=nonlinear ? "0.4*exp(0.3*x1)+0.2" : "0.8*x1+0.2*x2+0.1"
    tree=SR.parse_expression(text;operators=options.operators,
        variable_names=["x1","x2"],node_type=SR.Node{T,2})
    member=SR.PopMember(dataset,tree,options;deterministic=true)
    parameters,refs=CO.get_search_parameters(member.tree,options)
    context=SR.LossFunctionsModule.create_eval_context(dataset,options,0)
    ledger=CO.OptimizerCallLedger()
    f=CO.Evaluator(member.tree,refs,CO.EvaluatorContext(dataset,options,context),
        ledger,CO._optimizer_preset_scratch(member.tree,dataset,options))
    expected=indexed ? clean[64:-2:1] : clean
    return (;dataset,member,parameters,refs,options,ledger,f,expected)
end

@testset "Planned residual cache retains weighted indexed linear least squares" begin
    SR=MySRCore.SymbolicRegression;CO=SR.ConstantOptimizationModule
    for T in (Float32,Float64),weighted in (false,true),indexed in (false,true)
        fixture=residual_planned_cache_fixture(T;weighted,indexed)
        data=fixture.dataset
        arrays=copy(data.X),copy(data.y),data.weights===nothing ? nothing : copy(data.weights)
        original_loss=fixture.member.loss;birth=fixture.member.birth
        rng=copy(Random.default_rng())
        design=hcat(Float64.(data.X[1,:]),Float64.(data.X[2,:]),ones(data.n))
        target=Float64.(data.y);ordinary_design=copy(design)
        if weighted
            weights=sqrt.(Float64.(data.weights))
            design.*=weights;target.*=weights
        end
        oracle=svd(design;full=false)\target
        # Exercise the residual path directly, rather than the full-affine
        # shortcut that would bypass its derivative cache.
        fitted=CO._try_residual_constants!(fixture.f,fixture.parameters,fixture.refs,
            data,fixture.member,fixture.options,fixture.options.optimizer_options;
            update_birth=false)
        @test fitted!==nothing
        @test fixture.member.loss<=original_loss
        @test fitted[2]==CO.optimizer_evaluations(fixture.ledger,data)
        @test fixture.ledger.scalar_loss_calls+fixture.ledger.linear_basis_tree_calls+
            fixture.ledger.residual_tree_calls<=256
        @test fixture.ledger.residual_tree_calls>0
        @test fixture.ledger.optimizer_reported_f_calls==0
        prediction,valid=SR.eval_tree_array(fixture.member.tree,data.X,fixture.options)
        @test valid
        @test prediction≈ordinary_design*oracle rtol=(T===Float32 ? 2e-4 : 2e-9) atol=(T===Float32 ? 2e-4 : 2e-9)
        @test fixture.member.birth==birth
        @test rand(copy(Random.default_rng()),UInt64,4)==rand(rng,UInt64,4)
        @test data.X==arrays[1] && data.y==arrays[2] && isequal(data.weights,arrays[3])
    end
end

@testset "Accepted nonlinear points invalidate planned residual cache" begin
    SR=MySRCore.SymbolicRegression;CO=SR.ConstantOptimizationModule
    for T in (Float32,Float64),weighted in (false,true),indexed in (false,true)
        fixture=residual_planned_cache_fixture(T;nonlinear=true,weighted,indexed)
        data=fixture.dataset
        arrays=copy(data.X),copy(data.y),data.weights===nothing ? nothing : copy(data.weights)
        original_loss=fixture.member.loss;birth=fixture.member.birth
        rng=copy(Random.default_rng())
        fitted=CO._try_residual_constants!(fixture.f,fixture.parameters,fixture.refs,
            data,fixture.member,fixture.options,fixture.options.optimizer_options;
            update_birth=false)
        @test fitted!==nothing
        @test fixture.member.loss<original_loss
        @test fitted[2]==CO.optimizer_evaluations(fixture.ledger,data)
        @test fixture.ledger.scalar_loss_calls+fixture.ledger.linear_basis_tree_calls+
            fixture.ledger.residual_tree_calls<=256
        @test fixture.ledger.linear_basis_tree_calls>0
        @test fixture.ledger.residual_tree_calls>0
        @test fixture.ledger.optimizer_reported_f_calls==0
        parameters,_=CO.get_search_parameters(fixture.member.tree,fixture.options)
        @test parameters!=fixture.parameters
        prediction,valid=SR.eval_tree_array(fixture.member.tree,data.X,fixture.options)
        @test valid
        @test prediction≈fixture.expected rtol=(T===Float32 ? 3e-4 : 2e-8) atol=(T===Float32 ? 3e-4 : 2e-8)
        @test fixture.member.birth==birth
        @test rand(copy(Random.default_rng()),UInt64,4)==rand(rng,UInt64,4)
        @test data.X==arrays[1] && data.y==arrays[2] && isequal(data.weights,arrays[3])
    end
end
