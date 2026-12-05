using Random: seed!
# Regression contracts for true-label surrogate gating. Full searches and
# operation-count probes supplement the small independent KNN reference below.
const SG = MySRCore.SymbolicRegression.SurrogateModule
const SGS = MySRCore.SymbolicRegression
sg_options(; kws...) = SGS.Options(; binary_operators=(+, *, -), unary_operators=(),
    default_plugins=(), surrogate_enabled=true, surrogate_probe_size=4,
    surrogate_warmup_evals=1, surrogate_neighbors=2, surrogate_max_samples=8,
    surrogate_true_eval_fraction=0.0, surrogate_exploration_fraction=0.0,
    should_optimize_constants=false, child_refinement=:none, kws...)
sg_tree(text, o; T=Float64) = SGS.parse_expression(text; operators=o.operators,
    variable_names=["x1"], node_type=SGS.Node{T,2})
sg_data(n=64) = SGS.Dataset(reshape(collect(range(0.1,2;length=n)),1,:),
    collect(range(0.1,2;length=n)); variable_names=["x1"])
sg_report(s, p=1, i=1) = SG.surrogate_report(s; output=1,population=p,iteration=i)
function sg_calibrate!(s, tree, data, o, cost, loss=cost)
    for _ in 1:8
        d = SG.SurrogateDecision(true,nothing,cost,0.0)
        SG.finish_surrogate_evaluation!(s,d,tree,data,o,1,cost,loss)
    end
end

@testset "Surrogate bounded observations and context" begin
    o, data = sg_options(surrogate_max_samples=4), sg_data()
    tree = sg_tree("x1",o)
    s = SG.create_surrogate_state(data,o)
    f = SG.surrogate_features(tree,data,o,s,1)
    for i in 1:4
        SG.observe_surrogate!(s,f .+ i,Float64(i),Float64(i))
    end
    snap = SG.merge_surrogate_reports(nothing,[sg_report(s)];generation=1)
    for round in 2:12
        s = SG.create_surrogate_state(data,o;snapshot=snap)
        @test length(s.features) == 4
        @test isempty(sg_report(s).features)
        SG.observe_surrogate!(s,f .+ round,100.0+round,100.0+round)
        r = sg_report(s,1,round)
        @test r.costs == [100.0+round]
        snap = SG.merge_surrogate_reports(snap,[r];generation=round)
        @test length(snap.features) == 4
        @test last(snap.costs) == 100.0+round
    end
    copied = SG.create_surrogate_state(deepcopy(data),deepcopy(o);snapshot=snap)
    @test copied.costs == snap.costs
    copied.features[1][1] += 17
    @test copied.features[1] != snap.features[1]
    # A one-element content change outside the probe still invalidates labels.
    for changed in (:X,:y,:weights,:extra,:baseline)
        d = if changed == :weights
            SGS.Dataset(copy(data.X),copy(data.y);weights=ones(data.n))
        elseif changed == :extra
            SGS.Dataset(copy(data.X),copy(data.y);extra=(sigma=fill(0.1,data.n),))
        else
            deepcopy(data)
        end
        changed == :X && (d.X[1,17] += 0.1)
        changed == :y && (d.y[17] += 0.1)
        changed == :baseline && (d.baseline_loss += 0.1)
        @test isempty(SG.create_surrogate_state(d,o;snapshot=snap).features)
    end
    @test isempty(SG.create_surrogate_state(data,sg_options(parsimony=0.5);snapshot=snap).features)
    a,b = SGS.batch(data,collect(1:32)), SGS.batch(data,collect(33:64))
    sa = SG.create_surrogate_state(a,o)
    SG.observe_surrogate!(sa,SG.surrogate_features(tree,a,o,sa,1),1.0,1.0)
    ra = sg_report(sa,1)
    sb = SG.create_surrogate_state(b,o;snapshot=SG.merge_surrogate_reports(nothing,[ra];generation=1))
    @test isempty(sb.features)
    SG.observe_surrogate!(sb,SG.surrogate_features(tree,b,o,sb,1),2.0,2.0)
    rb = sg_report(sb,2)
    one = SG.merge_surrogate_reports(nothing,[ra,rb,ra];generation=2)
    two = SG.merge_surrogate_reports(nothing,[rb,ra,ra];generation=2)
    @test one.features == two.features
    @test one.costs == two.costs
    @test length(one.features) == 2
    @test SG.create_surrogate_state(a,o;snapshot=one).costs == [1.0]
    @test SG.create_surrogate_state(b,o;snapshot=one).costs == [2.0]
end

@testset "Surrogate normalized KNN and conservative uncertainty" begin
    o, data = sg_options(surrogate_max_samples=256), sg_data()
    tree = sg_tree("x1 * 0.5",o)
    s = SG.create_surrogate_state(data,o)
    f = SG.surrogate_features(tree,data,o,s,3)
    for scale in (1e-9,1e-3,1.0,1e3,1e9)
        d = SGS.Dataset(data.X .* scale,data.y .* scale;variable_names=["x1"])
        ss = SG.create_surrogate_state(d,o)
        @test SG.surrogate_features(tree,d,o,ss,3) ≈ f
    end
    # Partial selection is checked against a full-sort reference on random data.
    rng = MersenneTwister(810)
    for i in 1:80
        SG.observe_surrogate!(s,randn(rng,length(f)),rand(rng),rand(rng))
    end
    for _ in 1:60
        q = randn(rng,length(f))
        dist = [sqrt(sum(abs2,q .- v)) for v in s.features]
        selected = sortperm(dist)[1:2]
        weights = 1 ./ dist[selected]
        expected = sum(weights .* s.costs[selected])/sum(weights)
        @test first(SG.surrogate_predict(s,q,o)) ≈ expected
    end
    exact = SG.create_surrogate_state(data,o)
    SG.observe_surrogate!(exact,f,0.0,0.0)
    SG.observe_surrogate!(exact,f,100.0,100.0)
    @test SG.surrogate_predict(exact,f,o) == (50.0,50.0)
    @test isinf(last(SG.surrogate_predict(exact,f .+ 1e9,o)))
    # Complex phenotypes retain both components, never collapse to a sentinel.
    cd = SGS.Dataset(complex.(data.X),complex.(data.y);variable_names=["x1"])
    cs = SG.create_surrogate_state(cd,o)
    cf = SG.surrogate_features(sg_tree("x1",o;T=ComplexF64),cd,o,cs,1)
    @test length(cf) == 2*length(cs.probe_indices)+1
    @test all(isfinite,cf)
    cd2 = SGS.Dataset(complex.(data.X,1.0),complex.(data.y);variable_names=["x1"])
    cs2 = SG.create_surrogate_state(cd2,o)
    @test SG.surrogate_features(sg_tree("x1",o;T=ComplexF64),cd2,o,cs2,1) != cf
    weights = zeros(data.n); weights[17] = 100.0; weights[42] = 1.0
    wd = SGS.Dataset(data.X,data.y;weights)
    ws = SG.create_surrogate_state(wd,o)
    @test 17 in ws.probe_indices
    @test all(i -> weights[i] > 0, ws.probe_indices)
    @test sum(abs2,ws.probe_weights) ≈ 1
end

@testset "Surrogate quota, signed margin and honest calibration" begin
    data = sg_data()
    for fraction in (0.0,0.25,0.7,1.0)
        o = sg_options(surrogate_true_eval_fraction=fraction)
        tree = sg_tree("x1",o)
        s = SG.create_surrogate_state(data,o)
        f = SG.surrogate_features(tree,data,o,s,1)
        for _ in 1:30
            SG.observe_surrogate!(s,f,10.0,10.0)
        end
        sg_calibrate!(s,tree,data,o,10.0)
        for step in 1:50
            d = SG.consider_surrogate!(s,tree,data,o,1,0.0;rng=MersenneTwister(step))
            if d.evaluate
                SG.record_surrogate_evaluation!(s,d,10.0,10.0)
                SG.finish_surrogate_evaluation!(s,d,tree,data,o,1,10.0,10.0)
            else
                SG.record_surrogate_skip!(s)
            end
            @test s.candidate_evaluations >= ceil(Int,fraction*s.proposals)
        end
        @test s.candidate_evaluations + s.skipped == s.proposals
        fraction == 1 && @test s.candidate_evaluations == 50
        fraction == 0 && @test s.skipped > 0
    end
    o = sg_options()
    tree = sg_tree("x1",o)
    s = SG.create_surrogate_state(data,o)
    f = SG.surrogate_features(tree,data,o,s,1)
    SG.observe_surrogate!(s,f,-1.0,-1.0)
    sg_calibrate!(s,tree,data,o,-1.0)
    @test SG.consider_surrogate!(s,tree,data,o,1,-1.0).evaluate
    # Warmup alone is insufficient: unseen prediction error must be audited.
    s = SG.create_surrogate_state(data,o)
    SG.observe_surrogate!(s,f,10.0,10.0)
    @test SG.consider_surrogate!(s,tree,data,o,1,0.0).evaluate
    for _ in 1:8
        d = SG.SurrogateDecision(true,f,10.0,0.0,true,1.0)
        SG.record_surrogate_evaluation!(s,d,10.0,10.0)
        # Refinement rescues this candidate: the error band must include it.
        SG.finish_surrogate_evaluation!(s,d,sg_tree("x1 * 0.0",o),data,o,3,0.0,0.0)
    end
    @test s.error_bound == 10.0
    @test s.audited_rejections == s.false_rejections == 8
    @test SG.consider_surrogate!(s,tree,data,o,1,0.0).evaluate
    d = SG.SurrogateDecision(true,nothing,nothing,nothing)
    previous = s.candidate_evaluations
    SG.record_surrogate_evaluation!(s,d,NaN,NaN)
    @test s.candidate_evaluations == previous + 1
    @test all(isfinite,s.costs)
end

@testset "Surrogate current-data parent costs and evaluation accounting" begin
    data = sg_data()
    o = sg_options(population_size=8,tournament_selection_n=2,ncycles_per_iteration=4,
        crossover_probability=0.5,deterministic=true)
    tree = sg_tree("x1 * 2.0",o)
    parent = SGS.PopMember(data,tree,o;deterministic=true)
    subset = SGS.batch(data,collect(33:64))
    s = SG.create_surrogate_state(subset,o)
    expected = first(SGS.eval_cost(subset,parent,o))
    @test SG.surrogate_parent_cost(s,parent,subset,o) == expected
    @test s.reference_evaluations == 1
    @test s.extra_evals == 0.5
    @test SG.surrogate_parent_cost(s,parent,subset,o) == expected
    @test s.reference_evaluations == 1
    SG.observe_surrogate_member!(s,parent,subset,o)
    @test only(s.costs) == expected
    @test only(s.costs) != parent.cost
    @test s.extra_evals == (32+4)/64
    @test SG.surrogate_features(tree,data,o,nothing,3) === nothing
    @test SG.surrogate_extra_evals(nothing) == 0.0
    for batching in (false, true), trusted in (false, true)
        opts = sg_options(; batching, batch_size=32, deterministic=true)
        population = SGS.Population([deepcopy(parent), deepcopy(parent)])
        _,_,_,state = SGS.SingleIterationModule.s_r_cycle(data,population,0,opts.maxsize;
            options=opts,trace=nothing,plugin_states=(),return_surrogate_state=true,
            trusted_parent_scores=trusted,rng=MersenneTwister(810))
        @test state.reference_evaluations == (trusted && !batching ? 0 : 1)
        @test state.probe_evaluations == 2
        @test length(state.costs) == 2
        if !batching
            @test state.costs == fill(parent.cost,2)
            @test state.losses == fill(parent.loss,2)
        end
    end
    rng = MersenneTwister(811); untouched = copy(rng)
    @test SG.consider_surrogate!(nothing,tree,data,o,3,parent.cost;rng).evaluate
    @test rand(rng) == rand(untouched)
    for batch_enabled in (false,true), cross in (0.0,1.0), fraction in (0.25,1.0)
        opts = sg_options(population_size=8,tournament_selection_n=2,
            batching=batch_enabled,batch_size=32,crossover_probability=cross,
            surrogate_true_eval_fraction=fraction,deterministic=true)
        members = [SGS.PopMember(data,SGS.get_tree(sg_tree("x1 * $i",opts)),opts;deterministic=true) for i in 1:8]
        _,_,evals,state = SGS.SingleIterationModule.s_r_cycle(data,SGS.Population(members),12,opts.maxsize;
            options=opts,trace=nothing,plugin_states=(),return_surrogate_state=true,rng=MersenneTwister(812))
        @test state.candidate_evaluations >= ceil(Int,fraction*state.proposals)
        @test state.candidate_evaluations + state.skipped == state.proposals
        @test evals >= state.extra_evals
        @test state.model_failures == 0
    end
end

@testset "Surrogate probe aliases retain changed true labels" begin
    o = sg_options()
    X = ones(1,64)
    X[1,[1,22,43,64]] .= 2.0
    data = SGS.Dataset(X,zeros(64);variable_names=["x1"])
    a,b = sg_tree("x1+x1",o),sg_tree("x1*x1",o)
    state = SG.create_surrogate_state(data,o)
    fa = SG.surrogate_features(a,data,o,state,3)
    fb = SG.surrogate_features(b,data,o,state,3)
    @test fa == fb
    ca,la = SGS.eval_cost(data,a,o)
    cb,lb = SGS.eval_cost(data,b,o)
    @test ca != cb
    decision = SG.SurrogateDecision(true,fa,ca,0.0)
    SG.record_surrogate_evaluation!(state,decision,ca,la)
    SG.finish_surrogate_evaluation!(state,decision,b,data,o,3,cb,lb,ca)
    @test state.costs == [ca,cb]
    @test last(SG.surrogate_predict(state,fa,o)) > 0
end

struct SGFixedCrossover{N} <: SGS.AbstractCrossover
    bad::N
    good::N
end
function SGS.CrossoverModule.crossover(member1,member2,c::SGFixedCrossover,options; kws...)
    return SGS.CrossoverModule.CrossoverResult{typeof(member1.tree)}(;
        child1=copy(c.bad),child2=copy(c.good))
end

@testset "Surrogate pair admission and isolated custom/profile learning" begin
    data = sg_data()
    initial = sg_options()
    good = SGS.PopMember(data,SGS.Node(Float64;feature=1),initial;deterministic=true)
    bad = SGS.PopMember(data,SGS.Node(;val=100.0),initial;deterministic=true)
    o = sg_options(default_crossovers=(),crossovers=[SGFixedCrossover(bad.tree,good.tree)=>1.0])
    state = SG.create_surrogate_state(data,o)
    sg_calibrate!(state,good.tree,data,o,good.cost,good.loss)
    for member in (bad,good)
        f = SG.surrogate_features(member.tree,data,o,state,1)
        SG.observe_surrogate!(state,f,member.cost,member.loss)
    end
    _,_,accepted,evals = SGS.CrossoverModule.crossover_generation(good,good,data,o.maxsize,o;
        plugin_states=(),surrogate_state=state,rng=MersenneTwister(900))
    @test accepted
    @test state.proposals == state.candidate_evaluations == 2
    @test state.pair_overrides == 1
    @test state.skipped == 0
    # Calibration cached the exact good child. Its sibling needs a fresh score.
    @test state.candidate_cache_hits == 1
    @test evals == 1.0
    # Custom objectives keep current-dispatch learning but export no unsafe labels.
    custom_loss(tree,dataset,options) = sum(abs2,dataset.y)/dataset.n
    custom = sg_options(loss_function=custom_loss)
    local_state = SG.create_surrogate_state(data,custom)
    SG.observe_surrogate_member!(local_state,good,data,custom)
    @test length(local_state.features) == 1
    @test isempty(sg_report(local_state).features)
    profiles = sg_options(populations=2,population_profiles=[
        SGS.IslandProfile(name=:a),
        SGS.IslandProfile(name=:b)])
    a,b = SGS.profiled_options(profiles,1),SGS.profiled_options(profiles,2)
    sa = SG.create_surrogate_state(data,a)
    SG.observe_surrogate_member!(sa,good,data,a)
    snap = SG.merge_surrogate_reports(nothing,[sg_report(sa)];generation=1)
    @test length(SG.create_surrogate_state(data,a;snapshot=snap).features) == 1
    @test isempty(SG.create_surrogate_state(data,b;snapshot=snap).features)
end

@testset "Surrogate reuses current-context true child costs" begin
    o, data = sg_options(), sg_data()
    state = SG.create_surrogate_state(data,o)
    child = SGS.PopMember(data,SGS.Node(;val=2.0),o;deterministic=true)
    decision = SG.SurrogateDecision(true,nothing,nothing,nothing)
    SG.record_surrogate_evaluation!(state,decision,child.cost,child.loss,child.tree)
    # A distinct member with equal tree content need not evaluate again.
    other = deepcopy(child)
    @test SG.surrogate_parent_cost(state,other,data,o) == child.cost
    @test state.reference_evaluations == 0
    SGS.get_tree(other.tree).val = 3.0
    @test SG.surrogate_parent_cost(state,other,data,o) == first(SGS.eval_cost(data,other,o))
    @test state.reference_evaluations == 1
end

@testset "Admitted offspring reuse exact losses within a dispatch" begin
    o = sg_options(; parsimony=0.1)
    data = sg_data()
    state = SG.create_surrogate_state(data,o)
    tree = sg_tree("x1 * 2.0",o)
    decision = SG.SurrogateDecision(true,nothing,nothing,nothing)
    cost,loss,work = SG.score_surrogate_candidate!(state,data,tree,o,3,nothing)
    @test work == 1.0
    SG.record_surrogate_evaluation!(state,decision,cost,loss,tree)
    copy_tree = deepcopy(tree)
    reused = SG.score_surrogate_candidate!(state,data,copy_tree,o,5,nothing)
    @test reused == (SGS.eval_cost(data,copy_tree,o;complexity=5)...,0.0)
    SG.record_surrogate_evaluation!(state,decision,reused[1],reused[2],copy_tree)
    @test state.candidate_evaluations == 2
    @test state.candidate_cache_hits == 1
    other = sg_tree("x1 + 1.0",o)
    @test last(SG.score_surrogate_candidate!(state,data,other,o,3,nothing)) == 1.0
    state.shareable = false
    @test last(SG.score_surrogate_candidate!(state,data,tree,o,3,nothing)) == 1.0
    @test state.candidate_cache_hits == 1
end

@testset "Merge preserves distinct labels and owns incoming features" begin
    o, data = sg_options(), sg_data()
    s = SG.create_surrogate_state(data,o)
    f = [1.0,2.0]
    for (cost,loss) in ((1.0,2.0),(1.0,2.0),(1.0,3.0),(2.0,2.0))
        SG.observe_surrogate!(s,copy(f),cost,loss)
    end
    report = sg_report(s)
    snap = SG.merge_surrogate_reports(nothing,[report,deepcopy(report)];generation=1)
    @test snap.costs == [1.0,1.0,2.0]
    @test snap.losses == [2.0,3.0,2.0]
    report.features[1][1] = 9.0
    @test all(==(f),snap.features)
end

@testset "Calibration quantile preserves residual ring order across wraparound" begin
    o, data = sg_options(), sg_data()
    tree = sg_tree("x1",o)
    s = SG.create_surrogate_state(data,o)
    expected = Float64[]
    for i in 1:260
        value = Float64(mod(43*i,61))
        decision = SG.SurrogateDecision(true,nothing,value,0.0)
        SG.finish_surrogate_evaluation!(s,decision,tree,data,o,1,0.0,0.0)
        if i <= 128
            push!(expected,value)
        else
            expected[mod1(i,128)] = value
        end
        if i in (1,127,128,129,255,256,260)
            @test s.residuals == expected
            @test s.error_bound == sort(expected)[ceil(Int,0.9*length(expected))]
        end
    end
end

@testset "Only full-data safe offspring fits borrow the dispatch arena" begin
    child = SGS.ChildOptimizationModule
    for batch_enabled in (false,true)
        full = sg_data()
        data = batch_enabled ? SGS.batch(full,collect(2:2:64)) : full
        opts = sg_options(;should_optimize_constants=true,should_simplify=false,
            child_refinement=:safe,deterministic=true)
        tree = sg_tree("0.2 * x1 + 0.3",opts)
        parent = SGS.PopMember(data,tree,opts;deterministic=true)
        state = SG.create_surrogate_state(data,opts)
        arena = SGS.LossFunctionsModule.create_eval_context(data,opts,opts.maxsize)
        function fit(s)
            child.refine_child(data,parent,parent.tree,parent.cost,parent.loss,opts;
                eval_context=arena,surrogate_state=s,rng=MersenneTwister(48))
        end
        original,original_work = fit(nothing)
        @test arena.buffer.index[] == 0
        borrowed,borrowed_work = fit(state)
        @test (arena.buffer.index[] > 0) == !batch_enabled
        @test isequal(borrowed.tree,original.tree)
        @test isequal((borrowed.cost,borrowed.loss,borrowed_work),
                      (original.cost,original.loss,original_work))
    end
end

@testset "Exact child refinement replays current lineage and only charges new work" begin
    child = SGS.ChildOptimizationModule
    opts = sg_options(;child_refinement=:safe,should_simplify=true,deterministic=true)
    data = sg_data()
    state = SG.create_surrogate_state(data,opts)
    @test state.refined_children !== nothing
    parent = SGS.PopMember(data,sg_tree("x1 + 0.0",opts),opts;deterministic=true)
    function trial(s,parent_ref,trial_opts=opts)
        task = Task() do
            seed!(12345)
            rng = MersenneTwister(78)
            clock = SGS.UtilsModule.pseudo_time[]
            result,work = child.refine_child(data,parent,parent.tree,parent.cost,parent.loss,trial_opts;
                surrogate_state=s,parent_ref,rng)
            signature = (result.tree,result.cost,result.loss,getfield(result,:complexity),
                result.birth-clock,SGS.UtilsModule.pseudo_time[]-clock,result.ref,result.parent,
                rand(UInt64),rand(rng,UInt64))
            return signature,work
        end
        schedule(task)
        return fetch(task)
    end
    _,first_work = trial(state,11)
    expected,reference_work = trial(nothing,22)
    actual,repeat_work = trial(state,22)
    @test first_work == reference_work > 0
    @test repeat_work == 0
    @test isequal(actual,expected)
    @test state.refinement_cache_hits == 1
    @test only(values(state.refined_children)).created_second
    @test only(values(state.refined_children)).selected_second

    exact_opts = sg_options(;child_refinement=:safe,should_simplify=true,deterministic=true,
        surrogate_stages=(:refinement,))
    exact = SG.create_surrogate_state(data,exact_opts)
    @test SG.offspring_gate(exact) === nothing
    @test !SG.approximate_search_enabled(exact_opts)
    _, exact_first = trial(exact,11,exact_opts)
    replay, exact_second = trial(exact,22,exact_opts)
    @test isequal(replay,expected)
    @test exact_first == exact_second == reference_work
    stats = sg_report(exact).diagnostics
    @test stats.refinement_cache_hits == 1 && stats.refinement_saved_evals == reference_work
    @test stats.proposals == stats.probe_evaluations == stats.rejected == 0
    @test_throws ArgumentError sg_options(;surrogate_stages=(:offspring,:refinement))
end

@testset "Nondeterministic dispatches reuse locally and create fresh lineage" begin
    data = sg_data()
    opts = sg_options(;child_refinement=:safe,should_simplify=true,deterministic=false)
    child = SGS.ChildOptimizationModule
    function exercise(parent_id)
        state = SG.create_surrogate_state(data,opts)
        parent = SGS.PopMember(data,sg_tree("x1 + 0.0",opts),opts;deterministic=false)
        clock = SGS.UtilsModule.pseudo_time[]
        function fit(s)
            seed!(parent_id)
            rng = MersenneTwister(81)
            earliest = SGS.UtilsModule.get_birth_order()
            member,work = child.refine_child(data,parent,parent.tree,parent.cost,parent.loss,opts;
                surrogate_state=s,parent_ref=parent_id,rng)
            latest = SGS.UtilsModule.get_birth_order()
            signature = (member.tree,member.cost,member.loss,getfield(member,:complexity),member.ref,
                member.parent,rand(UInt64),rand(rng,UInt64))
            return (;signature,work,fresh=earliest<=member.birth<=latest)
        end
        first = fit(state)
        baseline = fit(nothing)
        hit = fit(state)
        return (;state,first,baseline,hit,clock_unchanged=clock==SGS.UtilsModule.pseudo_time[])
    end
    jobs = [Threads.@spawn(exercise(id)) for id in (31,47)]
    a,b = fetch.(jobs)
    @test a.state.refined_children !== b.state.refined_children
    for (result,id) in ((a,31),(b,47))
        @test result.first.work == result.baseline.work > 0
        @test result.hit.work == 0 && result.state.refinement_cache_hits == 1
        @test isequal(result.hit.signature,result.baseline.signature)
        @test result.hit.signature[6] == id
        @test result.hit.fresh && result.clock_unchanged
    end
end

@testset "Profiled refinement controls preserve property visibility" begin
    opts = sg_options(; surrogate_stages=(:refinement,), rnn_gpsr_seed_strategy=:profile_diverse,
        populations=1, population_profiles=[SGS.IslandProfile(;name=:raw)])
    scoped = SGS.with_feature_scope(opts, [1], Dict(:raw => trues(1)))
    profiled = SGS.profiled_options(scoped, 1)
    keys_to_check = (propertynames(profiled)..., :absent_control)
    for view in (opts.base, opts, scoped, profiled)
        advertised = propertynames(view)
        @test all(k -> hasproperty(view, k) == (k in advertised), keys_to_check)
    end
    @test profiled.allowed_features == [1]
    @test profiled.surrogate_stages == (:refinement,)
end
