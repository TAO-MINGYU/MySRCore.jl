using MySRCore, Test, Random, Serialization

@testset "Exact IEEE constant encoding is independent of BigFloat precision" begin
    SA=MySRCore.SymbolicRegression.StableAffineFinalizationModule
    for T in (Float32,Float64)
        for value in T[0,1,-1,0.1,-0.7,floatmin(T),nextfloat(zero(T)),floatmax(T)]
            q=SA.exact(value)
            @test SA.rounded(T,q)==value
            low_precision=setprecision(BigFloat,16) do
                SA.rounded(T,q)
            end
            @test low_precision==value
        end
        p=precision(T)
        even_tie=(BigInt(1)<<p)+1
        odd_tie=(BigInt(1)<<p)+3
        @test SA.rounded(T,even_tie//(BigInt(1)<<p))==one(T)
        @test SA.rounded(T,odd_tie//(BigInt(1)<<p))==nextfloat(nextfloat(one(T)))
    end
end

function stable_affine_fixture(::Type{T};weighted=false,indexed=false) where {T}
    SR=MySRCore.SymbolicRegression
    X=T.(reshape(collect(range(0.2,1.8;length=96)),2,48))
    a=T(2.0^(T===Float64 ? 40 : 14));b=T(1.7)*a;c=T(-0.6403056824660829)
    offset=T(-b*c)
    text="(x1+$(repr(offset)))+((x2+$(repr(b)))*$(repr(c)))"
    options=SR.Options(binary_operators=(+,*,-,/),unary_operators=(sin,sqrt,log),
        deterministic=true,default_plugins=(),save_to_file=false,parsimony=0.003)
    tree=SR.parse_expression(text;operators=options.operators,variable_names=["x1","x2"],
        node_type=SR.Node{T,2})
    exact_offset=setprecision(BigFloat,256) do
        BigFloat(offset)+BigFloat(b)*BigFloat(c)
    end
    truth=T.(BigFloat.(X[1,:]).+BigFloat(c).*BigFloat.(X[2,:]).+exact_offset)
    weights=weighted ? T.([i%5==0 ? 0 : 1+i%3 for i in 1:48]) : nothing
    target=copy(truth)
    weighted && (target[5:5:end].+=T(3))
    data=SR.Dataset(X,target;weights)
    indexed && (data=SR.batch(data,collect(48:-2:1)))
    member=SR.strip_metadata(SR.PopMember(data,tree,options;deterministic=true),options,data)
    return (;data,member,options,truth=indexed ? truth[48:-2:1] : truth)
end

@testset "Stable affine HOF rewrites recompute full objective and placement" begin
    SR=MySRCore.SymbolicRegression;SA=SR.StableAffineFinalizationModule
    for T in (Float32,Float64),weighted in (false,true),indexed in (false,true)
        f=stable_affine_fixture(T;weighted,indexed)
        hof=SR.HallOfFame(f.options,f.data)
        SR.update_hall_of_fame!(hof,f.member,f.data,f.options)
        original=deepcopy(f.member);old_complexity=SR.compute_complexity(f.member,f.options)
        old_rng=copy(Random.default_rng());old_birth=SR.UtilsModule.pseudo_time[]
        arrays=copy(f.data.X),copy(f.data.y),f.data.weights===nothing ? nothing : copy(f.data.weights)
        result=SA.stabilize_hall_of_fame!(hof,f.data,f.options)
        @test result.rewritten_members==result.loss_evaluations==1
        @test result.declined_members==0
        @test count(hof.exists)==1
        repaired=only(hof.members[hof.exists])
        @test SR.compute_complexity(repaired,f.options)<old_complexity
        @test !hof.exists[old_complexity]
        @test hof.exists[SR.compute_complexity(repaired,f.options)]
        @test SR.eval_cost(f.data,repaired,f.options)==(repaired.cost,repaired.loss)
        prediction,valid=SR.eval_tree_array(repaired.tree,f.data.X,f.options)
        @test valid
        @test prediction≈f.truth rtol=(T===Float32 ? 3e-6 : 3e-15) atol=(T===Float32 ? 3e-6 : 3e-15)
        @test (repaired.birth,repaired.ref,repaired.parent)==(original.birth,original.ref,original.parent)
        @test SR.UtilsModule.pseudo_time[]==old_birth
        @test rand(copy(Random.default_rng()),UInt64,8)==rand(old_rng,UInt64,8)
        @test f.data.X==arrays[1] && f.data.y==arrays[2] && isequal(f.data.weights,arrays[3])
        @test SR.string_tree(original.tree,f.options)==SR.string_tree(f.member.tree,f.options)
        @test original.loss==f.member.loss
        buffer=IOBuffer();serialize(buffer,hof);seekstart(buffer);restored=deserialize(buffer)
        @test restored.exists==hof.exists
        @test SR.eval_cost(f.data,only(restored.members[restored.exists]),f.options)==(repaired.cost,repaired.loss)
        again=SA.stabilize_hall_of_fame!(hof,f.data,f.options)
        @test again.rewritten_members==again.loss_evaluations==0
    end
end

@testset "Representation repair replaces an artificially low old loss" begin
    SR=MySRCore.SymbolicRegression;SA=SR.StableAffineFinalizationModule
    f=stable_affine_fixture(Float64)
    old_prediction,_=SR.eval_tree_array(f.member.tree,f.data.X,f.options)
    data=SR.Dataset(copy(f.data.X),copy(old_prediction))
    member=SR.strip_metadata(SR.PopMember(data,copy(f.member.tree),f.options;deterministic=true),f.options,data)
    hof=SR.HallOfFame(f.options,data);SR.update_hall_of_fame!(hof,member,data,f.options)
    @test iszero(member.loss)
    report=SA.stabilize_search_hofs!([hof],[data],f.options)
    repaired=only(hof.members[hof.exists])
    @test repaired.loss>member.loss
    @test repaired.loss==SR.eval_cost(data,repaired,f.options)[2]
    @test report.loss_evaluations==report.rewritten_members==1
    @test report.final_minimum_losses==[repaired.loss]
    @test report.stop_reason_scope===:search_loop
    @test report.loss_threshold_rechecked===false
end

@testset "Ordinary expressions and nonlinear domain anchors stay unchanged" begin
    SR=MySRCore.SymbolicRegression;SA=SR.StableAffineFinalizationModule
    options=SR.Options(binary_operators=(+,*,-,/),unary_operators=(sin,sqrt,log),default_plugins=())
    for text in ["0.7*x1-0.3*x2+0.1", "0.0*sqrt(x1-2.0)+(1e13-1e13)",
        "0.0*log(x1-2.0)+(1e13-1e13)", "1.0/((x1+1e13)-1e13)",
        "sqrt((x1+1e13)-1e13)"]
        tree=SR.parse_expression(text;operators=options.operators,variable_names=["x1","x2"],node_type=SR.Node{Float64,2})
        expression=tree
        @test SA.stable_affine_expression(expression,options)===nothing
    end
    f=stable_affine_fixture(Float64)
    custom=SR.Options(binary_operators=(+,*),loss_function=(t,d,o)->error("Must not evaluate"),default_plugins=())
    hof=SR.HallOfFame(f.options,f.data)
    result=SA.stabilize_hall_of_fame!(hof,f.data,custom)
    @test result.loss_evaluations==result.rewritten_members==0
    disabled=SR.Options(binary_operators=(+,*,-,/),unary_operators=(sin,sqrt,log),
        should_simplify=false,default_plugins=())
    result=SA.stabilize_hall_of_fame!(hof,f.data,disabled)
    @test result.loss_evaluations==result.rewritten_members==0
end

struct StableFinalizationOutputState{T,L,N,H,P} <:
    MySRCore.SymbolicRegression.SearchUtilsModule.AbstractSearchState{T,L,N}
    halls_of_fame::H
    last_pops::P
end

@testset "Repaired HOF is shared by returned state, CSV and checkpoint" begin
    SR=MySRCore.SymbolicRegression;SA=SR.StableAffineFinalizationModule
    mktempdir() do directory
        f=stable_affine_fixture(Float64)
        options=SR.Options(binary_operators=(+,*,-,/),unary_operators=(sin,sqrt,log),
            deterministic=true,default_plugins=(),save_to_file=true,
            output_directory=directory,parsimony=0.003)
        hof=SR.HallOfFame(options,f.data);SR.update_hall_of_fame!(hof,f.member,f.data,options)
        population=SR.Population([copy(f.member)])
        halls=[hof];populations=[[population]]
        N=typeof(f.member.tree);L=typeof(f.member.loss)
        state=StableFinalizationOutputState{Float64,L,N,typeof(halls),typeof(populations)}(halls,populations)
        old_population=deepcopy(population)
        ropt=SR.SearchUtilsModule.RuntimeOptions(parallelism=:serial,return_state=true,
            niterations=0,run_id="stable",verbosity=0,progress=false)
        report=SA.stabilize_search_hofs!(state.halls_of_fame,[f.data],options)
        @test report.rewritten_members==1
        SR._info_dump(state,[f.data],ropt,options)
        output=SR._format_output(state,[f.data],ropt,options)
        returned=only(SR.load_saved_hall_of_fame(output))
        repaired=only(returned.members[returned.exists])
        @test SR.eval_cost(f.data,repaired,options)==(repaired.cost,repaired.loss)
        csv=joinpath(directory,"stable","hall_of_fame.csv")
        @test isfile(csv)
        fields=split(split(strip(read(csv,String)),'\n')[2],',';limit=3)
        @test parse(Int,fields[1])==SR.compute_complexity(repaired,options)
        @test parse(Float64,fields[2])==repaired.loss
        buffer=IOBuffer();serialize(buffer,output);seekstart(buffer);restored=deserialize(buffer)
        restored_hof=only(SR.load_saved_hall_of_fame(restored))
        @test restored_hof.exists==returned.exists
        @test SR.eval_cost(f.data,only(restored_hof.members[restored_hof.exists]),options)==(repaired.cost,repaired.loss)
        @test population.members[1].loss==old_population.members[1].loss
        @test SR.string_tree(population.members[1].tree,options)==SR.string_tree(old_population.members[1].tree,options)
    end
end
