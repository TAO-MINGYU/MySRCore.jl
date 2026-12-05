using MySRCore,Test,Random,LinearAlgebra

function projection_array_fixture(::Type{T},text;weighted=false,indexed=false,n=128) where {T}
    SR=MySRCore.SymbolicRegression
    CO=SR.ConstantOptimizationModule
    x=T.(collect(range(0.1,2.5;length=n)))
    X=vcat(reshape(x,1,:),reshape(reverse(x),1,:),
        reshape(T(0.4).+T(0.1).*sin.(x),1,:),reshape(T(0.6).+T(0.2).*cos.(x),1,:))
    options=SR.Options(binary_operators=(+,-,*,/),unary_operators=(sin,cos,exp,log,sqrt),
        optimizer_algorithm="LeastSquaresBFGS",default_plugins=(),deterministic=true)
    tree=SR.parse_expression(text;operators=options.operators,
        variable_names=["x1","x2","x3","x4"],node_type=SR.Node{T,2})
    parameters,refs=CO.get_search_parameters(tree,options)
    block=CO._affine_constant_block(CO.get_tree(tree),refs,options)
    truth=copy(parameters)
    truth[block].=T.([1.5+0.25i for i in eachindex(block)])
    CO._set_search_parameters!(tree,truth,refs)
    y,valid=SR.eval_tree_array(tree,X,options)
    @assert valid
    y=copy(y)
    CO._set_search_parameters!(tree,parameters,refs)
    weights=weighted ? T.([i%7==0 ? 0 : 1+i%3 for i in 1:n]) : nothing
    full=SR.Dataset(X,y;weights)
    dataset=indexed ? SR.batch(full,collect(n:-2:1)) : full
    member=SR.PopMember(dataset,tree,options;deterministic=true)
    tree=member.tree
    parameters,refs=CO.get_search_parameters(tree,options)
    function evaluator()
        context=CO.EvaluatorContext(dataset,options,
            SR.LossFunctionsModule.create_eval_context(dataset,options,0))
        return CO.Evaluator(tree,refs,context,CO.OptimizerCallLedger())
    end
    return (;dataset,full,member,tree,parameters,refs,block,options,
        old=evaluator(),new=evaluator())
end

function projection_array_call(f::F,state,workspace=nothing,svd_cache=nothing;
    evaluator=f.new,room=_ -> true) where {F}
    CO=MySRCore.SymbolicRegression.ConstantOptimizationModule
    return CO._project_linear_block(evaluator,state,f.block,f.refs,
        f.dataset,f.member,f.options,room;workspace,svd_cache)
end

function projection_array_oracle(f,state)
    SR=MySRCore.SymbolicRegression
    CO=SR.ConstantOptimizationModule
    proposal=copy(state)
    proposal[f.block].=zero(eltype(proposal))
    CO._set_search_parameters!(f.tree,proposal,f.refs)
    offset,valid=SR.eval_tree_array(f.tree,f.dataset.X,f.options)
    @assert valid
    offset=Float64.(offset)
    design=Matrix{Float64}(undef,f.dataset.n,length(f.block))
    for (j,index) in enumerate(f.block)
        proposal[index]=one(eltype(proposal))
        CO._set_search_parameters!(f.tree,proposal,f.refs)
        prediction,valid=SR.eval_tree_array(f.tree,f.dataset.X,f.options)
        @assert valid
        design[:,j].=Float64.(prediction).-offset
        proposal[index]=zero(eltype(proposal))
    end
    target=Float64.(f.dataset.y).-offset
    weights=f.dataset.weights === nothing ? nothing : sqrt.(Float64.(f.dataset.weights))
    if weights !== nothing
        design.*=weights
        target.*=weights
    end
    scales=[sqrt(sum(abs2,view(design,:,j))) for j in axes(design,2)]
    for j in axes(design,2)
        iszero(scales[j]) && (scales[j]=1)
        design[:,j]./=scales[j]
    end
    CO._set_search_parameters!(f.tree,state,f.refs)
    return (;offset,design,target,weights,scales)
end

function allocated_projection(f::F,state,workspace,svd_cache) where {F}
    return @allocated projection_array_call(f,state,workspace,svd_cache)
end

@testset "Projection arrays preserve native coefficients, basis and owned lifetimes" begin
    SR=MySRCore.SymbolicRegression
    CO=SR.ConstantOptimizationModule
    expressions=("0.7*exp(-0.4*x1)+0.2",
        "0.7*sin(0.4*x1+0.3)+0.2*cos(0.8*x2)+0.1",
        "0.7*x1/(0.4+x1)+0.2*x2+0.1",
        "0.7*log(0.4+x1)+0.2*sqrt(0.8+x2)+0.1",
        "0.7*(x1*x2+0.4*x3)+0.2*x4+0.1",
        "0.7*sin(0.4*x1)*exp(-0.3*x2)+0.2*log(0.8+x3)+0.1")
    for T in (Float32,Float64),weighted in (false,true),indexed in (false,true),text in expressions
        f=projection_array_fixture(T,text;weighted,indexed)
        owner,svd_cache=CO._ProjectionArrayCache(),CO._ProjectionSVDCache()
        X_before,y_before=copy(f.dataset.X),copy(f.dataset.y)
        w_before=f.dataset.weights === nothing ? nothing : copy(f.dataset.weights)
        rng_before=copy(Random.default_rng())
        saved=nothing
        stable_arrays=nothing
        for step in 0:4
            state=copy(f.parameters)
            for i in setdiff(eachindex(state),f.block)
                state[i]+=T(0.02)*sin(T(step*i))
            end
            before_old=f.old.ledger.linear_basis_tree_calls
            before_new=f.new.ledger.linear_basis_tree_calls
            expected=projection_array_call(f,state;evaluator=f.old)
            actual=projection_array_call(f,state,owner,svd_cache)
            @test expected !== nothing && actual !== nothing
            @test isequal(actual,expected)
            @test bitstring.(actual)==bitstring.(expected)
            @test f.old.ledger.linear_basis_tree_calls-before_old==length(f.block)+1
            @test f.new.ledger.linear_basis_tree_calls-before_new==length(f.block)+1
            @test first(CO.get_search_parameters(f.tree,f.options))==state
            if stable_arrays === nothing
                stable_arrays=owner.arrays
                saved=(actual,copy(actual))
            else
                @test owner.arrays === stable_arrays
                @test saved[1]==saved[2]
                @test actual !== saved[1]
            end
            @test actual !== state
            oracle=projection_array_oracle(f,state)
            for name in (:offset,:design,:target,:scales,:weights)
                @test isequal(getproperty(owner.arrays,name),getproperty(oracle,name))
            end
            if step==0
                CO._set_search_parameters!(f.tree,actual,f.refs)
                prediction,valid=SR.eval_tree_array(f.tree,f.dataset.X,f.options)
                @test valid
                @test prediction ≈ f.dataset.y rtol=(T==Float32 ? 2e-5 : 1e-11)
                CO._set_search_parameters!(f.tree,state,f.refs)
            end
        end
        @test f.dataset.X==X_before && f.dataset.y==y_before
        @test isequal(f.dataset.weights,w_before)
        @test rand(UInt64,4)==rand(rng_before,UInt64,4)
        @test f.old.ledger.scalar_loss_calls==f.new.ledger.scalar_loss_calls==0
        # A separate optimizer owns distinct arrays and SVD factors.
        other,other_svd=CO._ProjectionArrayCache(),CO._ProjectionSVDCache()
        previous=copy(owner.arrays.design)
        @test projection_array_call(f,f.parameters,other,other_svd)!==nothing
        @test other.arrays.design !== owner.arrays.design
        @test owner.arrays.design==previous
        CO._set_search_parameters!(f.tree,f.parameters,f.refs)
    end
end

@testset "Projection scratch refresh, invalidity, reservation and allocation" begin
    SR=MySRCore.SymbolicRegression
    CO=SR.ConstantOptimizationModule
    for T in (Float32,Float64),weighted in (false,true)
        f=projection_array_fixture(T,"0.7*log(0.4+x1)+0.2";weighted)
        owner,svd_cache=CO._ProjectionArrayCache(),CO._ProjectionSVDCache()
        @test projection_array_call(f,f.parameters,owner,svd_cache;room=_ -> false)===nothing
        @test owner.arrays===nothing && f.new.ledger.linear_basis_tree_calls==0
        bad=copy(f.parameters)
        nonlinear=setdiff(eachindex(bad),f.block)
        bad[nonlinear[1]]=T(-100)
        @test projection_array_call(f,bad;evaluator=f.old)===nothing
        @test projection_array_call(f,bad,owner,svd_cache)===nothing
        @test owner.arrays===nothing
        @test first(CO.get_search_parameters(f.tree,f.options))==bad
        @test projection_array_call(f,f.parameters,owner,svd_cache)!==nothing
        original_owner=owner.arrays
        # Mutable target and weight content is refreshed at the original point.
        f.dataset.y .+= T(0.3)
        weighted && (f.dataset.weights[3]=T(9))
        expected=projection_array_call(f,f.parameters;evaluator=f.old)
        actual=projection_array_call(f,f.parameters,owner,svd_cache)
        @test isequal(actual,expected)
        @test owner.arrays===original_owner
        if weighted
            f.dataset.weights[3]=T(-1)
            @test_throws DomainError projection_array_call(f,f.parameters;evaluator=f.old)
            @test_throws DomainError projection_array_call(f,f.parameters,owner,svd_cache)
            @test first(CO.get_search_parameters(f.tree,f.options))==f.parameters
            f.dataset.weights[3]=T(1)
            @test isequal(projection_array_call(f,f.parameters,owner,svd_cache),
                projection_array_call(f,f.parameters;evaluator=f.old))
        end
        for _ in 1:3
            projection_array_call(f,f.parameters)
            projection_array_call(f,f.parameters,owner,svd_cache)
        end
        native_bytes=allocated_projection(f,f.parameters,nothing,nothing)
        cached_bytes=allocated_projection(f,f.parameters,owner,svd_cache)
        @test cached_bytes<native_bytes
        # The owner can change shape/weight mode without stale buffers.
        other=projection_array_fixture(T,"0.7*x1/(0.4+x1)+0.2*x2+0.1";weighted=!weighted,n=32)
        expected=projection_array_call(other,other.parameters;evaluator=other.old)
        actual=projection_array_call(other,other.parameters,owner,svd_cache)
        @test isequal(actual,expected)
        @test size(owner.arrays.design)==(32,length(other.block))
        @test (owner.arrays.weights!==nothing)==(!weighted)
        @test owner.arrays !== original_owner
    end
end
