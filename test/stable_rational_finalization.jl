using MySRCore, Test, Random, Serialization

function rational_finalization_fixture(::Type{T};weighted=false,indexed=false,semi=false,denominator_sign=-1) where {T}
    SR=MySRCore.SymbolicRegression
    X=T.(vcat(reshape(collect(range(0.2,1.8;length=48)),1,:),
        reshape(collect(range(0.4,1.9;length=48)),1,:)))
    C=T(2.0^(T===Float32 ? 16 : 40));a=T(0.25);d=T(0.5*denominator_sign);e=one(T);g=T(2)
    b=-d*a*C/g;offset=-b*e/d+T(0.5)
    text="((x1+$(repr(C)))*$(repr(a)))+((x2+(((x1*$(repr(b)))+(x2*sqrt(x1))+$(repr(offset)))/((x1*$(repr(d)))-$(repr(e)))))*$(repr(g)))"
    options=SR.Options(binary_operators=(+,-,*,/),unary_operators=(sqrt,sin),
        formula_type=semi ? :semi_theoretical : :empirical,default_plugins=(),
        deterministic=true,maxsize=40,save_to_file=false,parsimony=0.003)
    tree=SR.parse_expression(text;operators=options.operators,
        variable_names=["x1","x2"],node_type=SR.Node{T,2})
    semi && (tree=SR.wrap_dimensional_scale(tree,options;coefficient=T(2.5)))
    truth=setprecision(BigFloat,256) do
        t,u=BigFloat.(X[1,:]),BigFloat.(X[2,:])
        values=BigFloat(a).*t.+BigFloat(g).*u.+BigFloat(g).*(u.*sqrt.(t).+BigFloat(0.5))./(BigFloat(d).*t.-BigFloat(e))
        T.(semi ? BigFloat(2.5).*values : values)
    end
    target=copy(truth)
    weights=weighted ? T[i%7==0 ? 0 : 1+i%3 for i in 1:48] : nothing
    weighted && (target[7:7:end].+=T(3))
    data=SR.Dataset(X,target;weights,variable_names=["x1","x2"],
        X_dimensions=semi ? [zeros(Int,7),zeros(Int,7)] : nothing,
        y_dimensions=semi ? zeros(Int,7) : nothing)
    SR.update_baseline_loss!(data,options)
    if indexed
        indices=collect(48:-2:1)
        data=SR.batch(data,indices);truth=truth[indices]
    end
    member=SR.strip_metadata(SR.PopMember(data,tree,options;deterministic=true),options,data)
    return (;data,member,options,truth,text)
end

@testset "Rational finalization preserves real formulas and protected scales" begin
    SR=MySRCore.SymbolicRegression;SA=SR.StableAffineFinalizationModule
    RR=SR.StableRationalFinalizationModule
    for T in (Float32,Float64),weighted in (false,true),indexed in (false,true),semi in (false,true)
        f=rational_finalization_fixture(T;weighted,indexed,semi)
        original=deepcopy(f.member);text=SR.string_tree(f.member.tree,f.options)
        complexity=SR.compute_complexity(f.member,f.options)
        hof=SR.HallOfFame(f.options,f.data)
        SR.update_hall_of_fame!(hof,f.member,f.data,f.options)
        rng=copy(Random.default_rng());birth=SR.UtilsModule.pseudo_time[]
        arrays=copy(f.data.X),copy(f.data.y),f.data.weights===nothing ? nothing : copy(f.data.weights)
        result=SA.stabilize_search_hofs!([hof],[f.data],f.options;
            expression_repair=RR.stable_numerical_expression)
        @test result.rewritten_members==result.loss_evaluations==1
        @test result.declined_members==0
        @test result.stop_reason_scope===:search_loop
        @test result.loss_threshold_rechecked===false
        @test count(hof.exists)==1
        repaired=only(hof.members[hof.exists])
        @test SR.compute_complexity(repaired,f.options)<complexity
        @test hof.exists[SR.compute_complexity(repaired,f.options)]
        @test SR.eval_cost(f.data,repaired,f.options)==(repaired.cost,repaired.loss)
        prediction,valid=SR.eval_tree_array(repaired.tree,f.data.X,f.options)
        @test valid
        tolerance=T===Float32 ? 8eps(T) : 32eps(T)
        @test prediction≈f.truth rtol=tolerance atol=tolerance
        @test repaired.loss<=original.loss
        @test (repaired.birth,repaired.ref,repaired.parent)==(original.birth,original.ref,original.parent)
        @test SR.UtilsModule.pseudo_time[]==birth
        @test rand(copy(Random.default_rng()),UInt64,8)==rand(rng,UInt64,8)
        @test f.data.X==arrays[1] && f.data.y==arrays[2] && isequal(f.data.weights,arrays[3])
        @test SR.string_tree(f.member.tree,f.options)==text
        @test f.member.loss==original.loss
        if semi
            @test SR.dimensional_scale_coefficient(repaired.tree,f.options)===T(2.5)
            @test SR.infer_dimension_static(repaired.tree,f.data,f.options).valid
        end
        @test RR.stable_numerical_expression(repaired.tree,f.options)===nothing
        buffer=IOBuffer();serialize(buffer,hof);seekstart(buffer);restored=deserialize(buffer)
        @test SR.eval_cost(f.data,only(restored.members[restored.exists]),f.options)==(repaired.cost,repaired.loss)
    end
end

@testset "Rational work caps and ordinary formula fallbacks" begin
    SR=MySRCore.SymbolicRegression;RR=SR.StableRationalFinalizationModule
    f=rational_finalization_fixture(Float64)
    for kwargs in ((;operation_limit=0),(;operation_limit=1),(;operation_limit=8),(;term_limit=1),(;bit_limit=8))
        @test RR.stable_rational_expression(f.member.tree,f.options;kwargs...)===nothing
    end
    for text in ("(x1+2)/(2*x1+1)+3","1/(1/x1+1)","1/(x1+1)+1/(x2+2)",
                 "1e300*x1+x2/(x1+1)","sin("*f.text*")")
        expression=SR.parse_expression(text;operators=f.options.operators,variable_names=["x1","x2"],node_type=SR.Node{Float64,2})
        @test RR.stable_rational_expression(expression,f.options)===nothing
    end
    complex=SR.parse_expression("x1+1";operators=f.options.operators,variable_names=["x1","x2"],node_type=SR.Node{ComplexF64,2})
    @test RR.stable_numerical_expression(complex,f.options)===nothing
    shared=SR.Node{Float64,2}(;feature=1)
    function share_first_feature(node)
        node.degree==0 && return !node.constant && node.feature==1 ? shared : node
        result=copy(node);result.l=share_first_feature(node.l)
        node.degree==2 && (result.r=share_first_feature(node.r))
        return result
    end
    graph=SR.with_contents(f.member.tree,share_first_feature(SR.get_tree(f.member.tree)))
    @test !SR.StableAffineFinalizationModule.bounded_unshared_tree(SR.get_tree(graph))
    @test RR.stable_numerical_expression(graph,f.options)===nothing
end

@testset "Rational repair keeps original denominator and nonlinear domains" begin
    SR=MySRCore.SymbolicRegression;RR=SR.StableRationalFinalizationModule
    for T in (Float32,Float64),denominator_sign in (-1,1)
        f=rational_finalization_fixture(T;denominator_sign)
        repaired=RR.stable_numerical_expression(f.member.tree,f.options)
        @test repaired!==nothing
        for t in T[-2,-1,0,2,NaN,Inf]
            X=reshape(T[t,1],2,1)
            _,old_valid=SR.eval_tree_array(f.member.tree,X,f.options)
            _,new_valid=SR.eval_tree_array(repaired,X,f.options)
            @test old_valid==new_valid
        end
    end
end

rational_domain_probe(x)=isnan(x) ? zero(x) : x
@testset "Zero raw-input domain anchors survive opaque NaN-filtering functions" begin
    SR=MySRCore.SymbolicRegression;RR=SR.StableRationalFinalizationModule
    f=rational_finalization_fixture(Float64)
    options=SR.Options(binary_operators=(+,-,*,/),unary_operators=(sqrt,rational_domain_probe),
        default_plugins=(),deterministic=true,maxsize=80)
    text="("*f.text*")+rational_domain_probe(x3)+(x3-x3)"
    expression=SR.parse_expression(text;operators=options.operators,
        variable_names=["x1","x2","x3"],node_type=SR.Node{Float64,2})
    repaired=RR.stable_numerical_expression(expression,options)
    @test repaired!==nothing
    function has_raw_anchor(node)
        if node.degree==2 && SR.StableAffineFinalizationModule.kind(node,options)===:subtract &&
            node.l.degree==node.r.degree==0 && !node.l.constant && !node.r.constant &&
            node.l.feature==node.r.feature==3
            return true
        end
        return (node.degree>=1 && has_raw_anchor(node.l)) || (node.degree==2 && has_raw_anchor(node.r))
    end
    @test has_raw_anchor(SR.get_tree(repaired))
    for x3 in (0.9,NaN,Inf)
        X=reshape([0.7,0.8,x3],3,1)
        _,old_valid=SR.eval_tree_array(expression,X,options)
        _,new_valid=SR.eval_tree_array(repaired,X,options)
        @test old_valid==new_valid
    end
end

@testset "Rational repair replaces a falsely zero native objective" begin
    SR=MySRCore.SymbolicRegression;SA=SR.StableAffineFinalizationModule
    RR=SR.StableRationalFinalizationModule
    f=rational_finalization_fixture(Float64)
    old_prediction,_=SR.eval_tree_array(f.member.tree,f.data.X,f.options)
    data=SR.Dataset(copy(f.data.X),copy(old_prediction))
    SR.update_baseline_loss!(data,f.options)
    member=SR.PopMember(data,copy(f.member.tree),f.options;deterministic=true)
    @test member.loss==0
    hof=SR.HallOfFame(f.options,data);SR.update_hall_of_fame!(hof,member,data,f.options)
    report=SA.stabilize_search_hofs!([hof],[data],f.options;expression_repair=RR.stable_numerical_expression)
    repaired=only(hof.members[hof.exists])
    @test report.rewritten_members==report.loss_evaluations==1
    @test repaired.loss>0
    @test report.final_minimum_losses==[Float64(repaired.loss)]
    @test SR.eval_cost(data,repaired,f.options)==(repaired.cost,repaired.loss)
end

struct RationalFinalizationOutputState{T,L,N,H,P}<:MySRCore.SymbolicRegression.AbstractSearchState{T,L,N}
    halls_of_fame::H
    last_pops::P
end
@testset "Combined rational HOF is used by CSV returned state and checkpoint" begin
    SR=MySRCore.SymbolicRegression;SA=SR.StableAffineFinalizationModule
    RR=SR.StableRationalFinalizationModule
    mktempdir() do directory
        f=rational_finalization_fixture(Float64)
        options=SR.Options(binary_operators=(+,-,*,/),unary_operators=(sqrt,sin),
            default_plugins=(),deterministic=true,maxsize=40,save_to_file=true,
            output_directory=directory,parsimony=0.003)
        hof=SR.HallOfFame(options,f.data);SR.update_hall_of_fame!(hof,f.member,f.data,options)
        population=SR.Population([copy(f.member)])
        halls=[hof];populations=[[population]]
        state=RationalFinalizationOutputState{Float64,typeof(f.member.loss),typeof(f.member.tree),typeof(halls),typeof(populations)}(halls,populations)
        ropt=SR.SearchUtilsModule.RuntimeOptions(parallelism=:serial,return_state=true,
            niterations=0,run_id="rational",verbosity=0,progress=false)
        original_text=SR.string_tree(population.members[1].tree,options)
        report=SA.stabilize_search_hofs!(halls,[f.data],options;expression_repair=RR.stable_numerical_expression)
        @test report.rewritten_members==1
        @test state.halls_of_fame[1]===hof
        SR._info_dump(state,[f.data],ropt,options)
        output=SR._format_output(state,[f.data],ropt,options)
        returned=only(SR.load_saved_hall_of_fame(output))
        repaired=only(returned.members[returned.exists])
        @test SR.eval_cost(f.data,repaired,options)==(repaired.cost,repaired.loss)
        csv=joinpath(directory,"rational","hall_of_fame.csv")
        @test isfile(csv)
        row=split(split(strip(read(csv,String)),'\n')[2],',';limit=3)
        @test parse(Int,row[1])==SR.compute_complexity(repaired,options)
        @test parse(Float64,row[2])==repaired.loss
        buffer=IOBuffer();serialize(buffer,output);seekstart(buffer);restored=deserialize(buffer)
        restored_hof=only(SR.load_saved_hall_of_fame(restored))
        @test restored_hof.exists==returned.exists
        @test SR.eval_cost(f.data,only(restored_hof.members[restored_hof.exists]),options)==(repaired.cost,repaired.loss)
        @test SR.string_tree(population.members[1].tree,options)==original_text
        @test population.members[1].loss==f.member.loss
    end
end
