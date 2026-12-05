using MySRCore,Test,Random,Statistics,LinearAlgebra

@testset "Coefficient column norms preserve ordinary bits and recover finite range" begin
    CO=MySRCore.SymbolicRegression.ConstantOptimizationModule
    rng=copy(Random.default_rng())
    for scale in (1.0,1e173,1e-173,1e250,1e-250),n in (1,7,128),strided in (false,true)
        input=scale.*(n==1 ? [0.1] : collect(range(0.1,1.0;length=n)))
        storage=zeros(2n)
        storage[1:2:end].=input
        column=strided ? view(storage,1:2:2n) : input
        saved=copy(column)
        old=sqrt(sum(abs2,column))
        actual=CO._coefficient_column_norm(column)
        reference=setprecision(256) do
            Float64(sqrt(sum(x -> BigFloat(x)^2,column)))
        end
        @test isfinite(actual) && actual>0
        @test actual ≈ reference rtol=8eps(Float64)
        @test column==saved
        if isfinite(old) && !iszero(old)
            @test bitstring(actual)==bitstring(old)
        else
            @test iszero(old) || isinf(old)
        end
    end
    for column in (Float64[],zeros(32),[-0.0,0.0])
        @test iszero(CO._coefficient_column_norm(column))
        @test bitstring(CO._coefficient_column_norm(column))==bitstring(sqrt(sum(abs2,column)))
    end
    @test !isfinite(CO._coefficient_column_norm([Inf,1.0]))
    @test isnan(CO._coefficient_column_norm([NaN,1.0]))
    @test rand(UInt64,4)==rand(rng,UInt64,4)
end

function coefficient_scale_recovery_fixture(family,weighted)
    SR=MySRCore.SymbolicRegression
    options=SR.Options(binary_operators=(+,-,*,/),unary_operators=(exp,),
        optimizer_algorithm="LeastSquaresBFGS",optimizer_iterations=16,
        optimizer_f_calls_limit=256,optimizer_nrestarts=0,deterministic=true,
        default_plugins=())
    if startswith(family,"linear")
        scale=endswith(family,"large") ? 1e200 : endswith(family,"small") ? 1e-200 : 1.0
        X=reshape(scale.*collect(range(0.1,1.0;length=72)),1,:)
        V=reshape(scale.*collect(range(0.105,0.995;length=80)),1,:)
        amplitude=2.7/scale
        basis_text="x1"
    else
        rate=endswith(family,"large") ? 450.0 : endswith(family,"small") ? -450.0 : 1.2
        lower,upper=rate<0 ? (1.0,2.0) : (0.2,1.0)
        X=reshape(collect(range(lower,upper;length=72)),1,:)
        V=reshape(collect(range(lower+0.005,upper-0.005;length=80)),1,:)
        amplitude=2.7*exp(-rate*(rate<0 ? lower : upper))
        basis_text="exp($(rate)*x1)"
    end
    basis=SR.parse_expression(basis_text;operators=options.operators,
        variable_names=["x1"],node_type=SR.Node{Float64,2})
    phi,valid=SR.eval_tree_array(basis,X,options)
    vp,vvalid=SR.eval_tree_array(basis,V,options)
    @assert valid && vvalid
    observed=amplitude.*phi.+0.3
    target=amplitude.*vp.+0.3
    weights=weighted ? [i%7==0 ? 0.0 : 0.2+i%5 for i in 1:72] : nothing
    weighted && (observed[7:7:end].+=20)
    data=SR.Dataset(X,observed;weights)
    tree=SR.parse_expression("$(amplitude/100)*$(basis_text)+200.0";
        operators=options.operators,variable_names=["x1"],node_type=SR.Node{Float64,2})
    member=SR.PopMember(data,tree,options;deterministic=true)
    return (;data,member,options,V,target)
end

@testset "Finite-scale coefficient recovery keeps budgets and independent predictions" begin
    SR=MySRCore.SymbolicRegression
    CO=SR.ConstantOptimizationModule
    for family in ("linear_normal","linear_large","linear_small",
        "exp_normal","exp_large","exp_small"),weighted in (false,true)
        f=coefficient_scale_recovery_fixture(family,weighted)
        X,y=copy(f.data.X),copy(f.data.y)
        w=f.data.weights===nothing ? nothing : copy(f.data.weights)
        initial=f.member.loss
        result,work=CO.optimize_constants(f.data,f.member,f.options;rng=MersenneTwister(73))
        prediction,valid=SR.eval_tree_array(result.tree,f.V,f.options)
        @test valid && all(isfinite,prediction)
        @test sqrt(mean(abs2,prediction.-f.target))/std(f.target;corrected=false)<=1e-8
        @test isfinite(result.loss) && result.loss<=initial
        @test work<=256
        @test f.data.X==X && f.data.y==y
        @test isequal(f.data.weights,w)
    end
end
