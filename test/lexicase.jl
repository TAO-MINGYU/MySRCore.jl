# Selection regressions use actual members, loss evaluation and evolution,
# alongside an independent small-matrix reference.
using Statistics: median
using DynamicExpressions: set_child!
import Random

function lexicase_reference(errors, rng; mode=:mad, epsilon=nothing)
    candidates = collect(axes(errors, 1))
    cases = collect(axes(errors, 2))
    any_finite = false
    for j in eachindex(cases)
        other = rand(rng, j:length(cases))
        cases[j], cases[other] = cases[other], cases[j]
        values = Float64.(errors[candidates, cases[j]])
        good = filter(isfinite, values)
        isempty(good) && continue
        any_finite = true
        best = minimum(good)
        spread_values = mode === :mad_population ? filter(isfinite, errors[:, cases[j]]) : good
        spread = median(abs.(spread_values .- median(spread_values)))
        tolerance = mode in (:mad, :mad_population) ? max(spread, something(epsilon, 0.0)) :
            mode === :absolute ? epsilon : epsilon * max(abs(best), spread)
        candidates = [i for (i, value) in zip(candidates, values) if isfinite(value) && value <= best + tolerance]
        length(candidates) == 1 && break
    end
    return any_finite ? rand(rng, candidates) : nothing
end

@testset "Lexicase thresholds, weights and reference" begin
    PS = MySRCore.SymbolicRegression.ParentSelectionModule
    errors = [0.0 2 5 0; 1 0 3 0; 5 1 0 0; 1 1 1 0; Inf 4 NaN 0]
    for T in (Float32, Float64), mode in (:mad, :mad_population, :absolute, :relative)
        epsilon = mode in (:mad, :mad_population) ? nothing : 0.2
        for seed in 1:100
            @test PS.epsilon_lexicase_index(T.(errors); rng=MersenneTwister(seed), epsilon, epsilon_mode=mode) ==
                lexicase_reference(T.(errors), MersenneTwister(seed); epsilon, mode)
        end
    end
    for scale in (1e-12, 1e-6, 1.0, 1e6, 1e12), seed in 1:40
        @test PS.epsilon_lexicase_index(scale .* errors; rng=MersenneTwister(seed), epsilon=0.2, epsilon_mode=:relative) ==
            PS.epsilon_lexicase_index(errors; rng=MersenneTwister(seed), epsilon=0.2, epsilon_mode=:relative)
    end
    specialists = [0.0 1.0; 1.0 0.0]
    rng = MersenneTwister(112)
    successes = count(_ -> PS.epsilon_lexicase_index(specialists; rng, weights=[9.0,1.0]) == 1, 1:10000)
    @info "Weighted case-order calibration" successes draws=10000
    @test 8850 <= successes <= 9150
    for seed in 1:100
        @test PS.epsilon_lexicase_index(specialists; rng=MersenneTwister(seed), weights=[1.0,0.0]) == 1
        @test PS.epsilon_lexicase_index(specialists; rng=MersenneTwister(seed), weights=[3.0,3.0]) ==
            PS.epsilon_lexicase_index(specialists; rng=MersenneTwister(seed))
    end
    @test PS.epsilon_lexicase_index(fill(Inf,3,2)) === nothing
    @test PS.epsilon_lexicase_index(specialists; weights=[0.0,0.0]) === nothing
    @test PS.epsilon_lexicase_index([NaN 1.0; Inf 0.0]) == 2
    @test_throws ArgumentError PS.epsilon_lexicase_index(specialists; weights=[-1.0,1.0])
    @test_throws DimensionMismatch PS.epsilon_lexicase_index(specialists; weights=[1.0])
end

@testset "Selection penalty signed-log arithmetic" begin
    PS = MySRCore.SymbolicRegression.ParentSelectionModule
    rng = MersenneTwister(113)
    costs = vcat([-1.0e100, -10.0, -1e-100, 0.0, 1e-100, 2.0, 1e100], randn(rng,100))
    penalties = vcat([1040.0, 0.0, 10.0, 1040.0, 1000.0, 1.0, -3.0], 20 .* rand(rng,100))
    exact = [BigFloat(c) * exp(sign(c)*BigFloat(p)) for (c,p) in zip(costs,penalties)]
    keys = [PS._penalized_cost_key(c,p) for (c,p) in zip(costs,penalties)]
    @test sortperm(keys) == sortperm(exact)
    for cost in costs
        @test issorted([PS._penalized_cost_key(cost,p) for p in (-10.0,0.0,0.5,log(2.0),1.0,10.0,1040.0,Inf)])
    end
    for penalty in (-10.0,0.0,1.0,10.0,1040.0)
        @test issorted([PS._penalized_cost_key(c,penalty) for c in sort(costs)])
    end
    @test PS._penalized_cost_key(0.0,Inf) < PS._penalized_cost_key(0.001,0.0)
    @test PS._penalized_cost_key(1.0,1040.0) < PS._penalized_cost_key(NaN,0.0)
    @test PS._penalized_cost_key(1.0,1040.0) < PS._penalized_cost_key(Inf,0.0)
end

@testset "Actual zero-error and negative-NLL parents" begin
    SR = MySRCore.SymbolicRegression
    PS = SR.ParentSelectionModule
    for T in (Float32, Float64), nll in (false,true)
        data = Dataset(zeros(T,1,4),zeros(T,4); extra=nll ? (sigma=fill(T(0.1),4),) : NamedTuple())
        opts = Options(binary_operators=[+], batching=false, default_plugins=(SR.AdaptiveParsimonyPlugin(),),
            loss_preset=nll ? :gaussian_nll : :default, loss_scale=:linear,
            uncertainty_mode=nll ? :symmetry : :none, adaptive_parsimony_scaling=nll ? 10.0 : 1040.0,
            tournament_selection_p=1.0)
        states = SR.init_plugin_states(opts,data)
        frequencies = only(states).rss.normalized_frequencies
        a, b = nll ? (0.1,0.5) : (0.1,0.01)
        frequencies .= (1-a-b)/(length(frequencies)-2)
        frequencies[1],frequencies[3] = a,b
        trees = [Node(T;feature=1), Node(;op=1,children=(Node(T;feature=1),Node(;val=T(0.05))))]
        members = [PopMember(data,t,opts;deterministic=true) for t in trees]
        for seed in 1:10
            context = PS.make_parent_selection_context(data,opts;rng=MersenneTwister(seed))
            @test PS.epsilon_lexicase_parent(members,data,opts;plugin_states=states,context) === members[1]
        end
        # Isolate zero cost / negative cost arithmetic from the additive model-complexity term.
        members[1].cost, members[2].cost = nll ? (T(-1.38),T(-1.25)) : (zero(T),T(0.0025))
        @test SR.PopulationModule._best_of_sample(members,opts;plugin_states=states) === members[1]
    end
end

const lexicase_operator_calls = Ref(0)
lexicase_counted_identity(x) = (lexicase_operator_calls[] += 1; x)

@testset "Parent cache lifetime, invalidation and evaluation accounting" begin
    SR = MySRCore.SymbolicRegression
    PS = SR.ParentSelectionModule
    opts = Options(binary_operators=[+],unary_operators=[lexicase_counted_identity],
        default_plugins=(),batching=false,population_size=27,tournament_selection_n=15,
        default_mutations=(),mutations=[SR.DoNothingMutation()=>1.0],crossover_probability=0.0,
        child_refinement=:none,should_optimize_constants=false,deterministic=true,save_to_file=false)
    data = Dataset(vcat(reshape(collect(range(1.0,2.0;length=64)),1,:),fill(3.0,1,64)),ones(64))
    tree() = Node(;op=1,children=(Node(Float64;feature=1),))
    members = [PopMember(data,tree(),opts;deterministic=true) for _ in 1:27]
    context = PS.make_parent_selection_context(data,opts;rng=MersenneTwister(114))
    select() = PS.epsilon_lexicase_parent(members,data,opts;plugin_states=(),context)
    lexicase_operator_calls[] = 0
    select()
    @test lexicase_operator_calls[] == 27*64
    @test context.num_evals == 27
    select()
    @test lexicase_operator_calls[] == 27*64
    @test context.num_evals == 27
    # Identity remains the same while node content changes.
    node = SR.get_tree(members[1].tree)
    set_child!(node,Node(Float64;feature=2),1)
    select()
    @test lexicase_operator_calls[] == 28*64
    @test context.num_evals == 28
    old = members[end]
    members[end] = PopMember(data,tree(),opts;deterministic=true)
    before = lexicase_operator_calls[]
    select()
    @test lexicase_operator_calls[] - before == 64
    @test !haskey(context.case_losses,old)
    @test length(context.case_losses) == 27
    @test_throws ArgumentError PS.prepare_parent_selection!(context,members,Options(default_plugins=()))
    # Two actual cycles share this cache; their reported selection work is
    # checked against an independent per-observation operator callback.
    pop = Population(members)
    for seed in (115,116)
        before = lexicase_operator_calls[]
        pop, reported = SR.RegularizedEvolutionModule.reg_evol_cycle(data,pop,opts.maxsize,opts,nothing;
            plugin_states=(),best_seen=SR.HallOfFame(opts,data),selection_context=context,rng=MersenneTwister(seed))
        @test reported == (lexicase_operator_calls[] - before)/64
    end
    @test context.num_evals >= 29
    fresh = Population([PopMember(data,tree(),opts;deterministic=true) for _ in 1:27])
    lexicase_operator_calls[] = 0
    _, _, reported = SR.SingleIterationModule.s_r_cycle(data,fresh,5,opts.maxsize;
        options=opts,trace=nothing,plugin_states=(),rng=MersenneTwister(118))
    @test reported == lexicase_operator_calls[]/64
    @test 27 <= reported <= 27 + 2*5
    # A SubDataset must use only its actual cases, including uncertainty slices.
    sub = SR.CoreModule.batch(data,[2,7,9,20])
    subcontext = PS.make_parent_selection_context(sub,opts;rng=MersenneTwister(117))
    before = lexicase_operator_calls[]
    PS.epsilon_lexicase_parent(pop.members,sub,opts;plugin_states=(),context=subcontext)
    @test lexicase_operator_calls[] - before == 27*4
    @test subcontext.num_evals == 27*4/64
    @test all(v -> length(v) == 4, values(subcontext.case_losses))
    @test_throws ArgumentError PS.epsilon_lexicase_parent(pop.members,data,opts;plugin_states=(),context=subcontext)
end

@testset "Lexicase batching and uncertainty configuration" begin
    SR = MySRCore.SymbolicRegression
    PS = SR.ParentSelectionModule
    for n in (1000,1001,5000)
        data = Dataset(zeros(Float32,1,n),zeros(Float32,n))
        options = Options(default_plugins=())
        diagnostic = PS.parent_selection_diagnostic(options,data)
        @test diagnostic.effective === :epsilon_lexicase
        @test diagnostic.case_count == (n == 1000 ? 1000 : n == 1001 ? 128 : 256)
        @test diagnostic == PS.parent_selection_diagnostic(options,n)
    end
    data = Dataset(reshape([1.0,2.0,3.0,4.0],1,:),zeros(4);
        extra=(sigma=[0.1,0.2,0.3,0.4],))
    options = Options(default_plugins=(),uncertainty_mode=:symmetry,loss_preset=:gaussian_nll,loss_scale=:linear)
    tree = Node(Float64;feature=1)
    full = SR.LossFunctionsModule.eval_case_losses(tree,data,options;weighted=false)
    sub = SR.CoreModule.batch(data,[4,2])
    @test SR.LossFunctionsModule.eval_case_losses(tree,sub,options;weighted=false) ≈ full[[4,2]]
    weighted_data = Dataset(data.X,data.y;weights=[1.0,4.0,0.0,8.0])
    weighted_sub = SR.CoreModule.batch(weighted_data,[4,2])
    plain = Options(default_plugins=())
    raw = SR.LossFunctionsModule.eval_case_losses(tree,weighted_sub,plain;weighted=false)
    @test SR.LossFunctionsModule.eval_case_losses(tree,weighted_sub,plain) ≈ raw .* [8,4]
    @test_throws ArgumentError SR.LossFunctionsModule.eval_case_losses(tree,weighted_data,options)
    custom = Options(default_plugins=(),loss_function=(tree,dataset,options)->0.0)
    @test PS.parent_selection_diagnostic(custom,data).reason === :custom_aggregate_loss
    @test PS.make_parent_selection_context(data,custom).fallback_reason === :custom_aggregate_loss
end

@testset "Concrete supervised case loss values and indexed weights" begin
    SR = MySRCore.SymbolicRegression
    LF = SR.LossFunctionsModule.LossFunctions
    # Hand-computed losses for residuals [-1, 0, 1, 3], with weights
    # [1/4, 1, 0, 2]. Include a nonquadratic and a piecewise loss.
    cases = (
        (LF.L2DistLoss(), [1.0, 0.0, 1.0, 9.0], [0.25, 0.0, 0.0, 18.0]),
        (LF.L1DistLoss(), [1.0, 0.0, 1.0, 3.0], [0.25, 0.0, 0.0, 6.0]),
        (LF.HuberLoss(1.0), [0.5, 0.0, 0.5, 2.5], [0.125, 0.0, 0.0, 5.0]),
    )
    for T in (Float32, Float64), L in (Float32, Float64)
        X, y = reshape(T[0, 1, 2, 4], 1, :), ones(T, 4)
        plain = SR.Dataset(X, y, L)
        weighted = SR.Dataset(X, y, L; weights=T[0.25, 1, 0, 2])
        subset = SR.CoreModule.batch(weighted, [4, 2])
        tree = SR.Node(T; feature=1)
        for (loss, raw, scaled) in cases
            options = SR.Options(; elementwise_loss=loss, default_plugins=())
            actual = SR.LossFunctionsModule.eval_case_losses(tree, plain, options)
            @test actual isa Vector{L}
            @test isequal(actual, L.(raw))
            @test isequal(SR.LossFunctionsModule.eval_case_losses(tree, weighted, options), L.(scaled))
            @test isequal(SR.LossFunctionsModule.eval_case_losses(tree, weighted, options; weighted=false), L.(raw))
            @test isequal(SR.LossFunctionsModule.eval_case_losses(tree, subset, options), L.(scaled[[4, 2]]))
            @test isequal(SR.LossFunctionsModule.eval_case_losses(tree, subset, options; weighted=false), L.(raw[[4, 2]]))
        end
    end
    # Rounding before multiplication is observable for Float32 loss values
    # with Float64 data/weights. Converting only the product is one ULP lower.
    edge = 1.00000006
    data = SR.Dataset(reshape([edge, -edge, 0.0], 1, :), zeros(3), Float32;
        weights=[edge, edge, 0.0])
    original = copy(data.X), copy(data.y), copy(data.weights)
    options = SR.Options(; elementwise_loss=LF.L1DistLoss(), default_plugins=())
    tree = SR.Node(Float64; feature=1)
    expected = Float32[nextfloat(nextfloat(1.0f0)), nextfloat(nextfloat(1.0f0)), 0]
    first = SR.LossFunctionsModule.eval_case_losses(tree, data, options)
    second = SR.LossFunctionsModule.eval_case_losses(tree, data, options)
    @test isequal(first, expected)
    @test first !== second
    first[1] = 999.0f0
    @test isequal(second, expected)
    @test isequal((data.X, data.y, data.weights), original)
    prediction = vec(copy(data.X))
    prediction_before = copy(prediction)
    SR.LossFunctionsModule._eval_case_losses!(zeros(Float32, 3), prediction, data,
        options.elementwise_loss, true)
    @test isequal(prediction, prediction_before)
    @test isequal((data.X, data.y, data.weights), original)
end

struct LexicaseBatchCapture <: MySRCore.SymbolicRegression.AbstractPlugin end
MySRCore.SymbolicRegression.init_plugin_state(::LexicaseBatchCapture, options, dataset) = Vector{Int}[]
function MySRCore.SymbolicRegression.on_cycle_end!(state, ::LexicaseBatchCapture, pop, dataset, hof, options)
    push!(state, copy(MySRCore.SymbolicRegression.CoreModule.get_indices(dataset)))
    return nothing
end

@testset "Actual iteration subsets are unique, seeded, refreshed and weight-safe" begin
    SR = MySRCore.SymbolicRegression
    n = 41
    weights = zeros(n)
    weights[17] = 1.0
    data = Dataset(reshape(collect(1.0:n),1,:),ones(n);weights)
    options = Options(binary_operators=[+],default_plugins=(LexicaseBatchCapture(),),
        population_size=8,tournament_selection_n=3,batching=true,batch_size=7,
        default_mutations=(),mutations=[SR.DoNothingMutation()=>1.0],crossover_probability=0.0,
        child_refinement=:none,should_optimize_constants=false,save_to_file=false,deterministic=true)
    records = []
    for repeat in 1:2
        states = SR.init_plugin_states(options,data)
        pop = Population([PopMember(data,Node(;val=Float64(i)),options;deterministic=true) for i in 1:8])
        rng = MersenneTwister(139)
        for iteration in 1:2
            pop, _, _ = SR.SingleIterationModule.s_r_cycle(data,pop,3,options.maxsize;
                options,trace=nothing,plugin_states=states,rng)
        end
        samples = only(states)
        @test length(samples) == 6
        @test all(indices -> length(indices) == 7 && allunique(indices) && 17 in indices,samples)
        @test samples[1] == samples[2] == samples[3]
        @test samples[4] == samples[5] == samples[6]
        @test samples[1] != samples[4]
        push!(records,samples)
    end
    @test records[1] == records[2]
end

@testset "Population MAD cache invalidates with tree contents" begin
    SR = MySRCore.SymbolicRegression
    PS = SR.ParentSelectionModule
    data = Dataset(zeros(1,4),zeros(4))
    options = Options(default_plugins=(),epsilon_mode=:mad_population,batching=false)
    members = [PopMember(data,Node(;val=v),options;deterministic=true) for v in (0.0,1.0,4.0)]
    context = PS.make_parent_selection_context(data,options;rng=MersenneTwister(140))
    select() = PS.epsilon_lexicase_parent(members,data,options;plugin_states=(),context)
    select()
    @test length(context.epsilon_cache) == 4
    @test all(==(1.0),values(context.epsilon_cache))
    @test context.cache_misses == 3
    select()
    @test context.cache_misses == 3
    SR.get_tree(members[1].tree).val = 2.0
    select()
    @test all(==(3.0),values(context.epsilon_cache))
    @test context.cache_misses == 4
end

struct LexicaseTiePenalty{ID} <: MySRCore.SymbolicRegression.AbstractPlugin
    multiplier::Float64
end
function MySRCore.SymbolicRegression.tournament_cost_multiplier(_, plugin::LexicaseTiePenalty, member, options)
    return MySRCore.SymbolicRegression.get_tree(member.tree).val == 0 ? plugin.multiplier : 1.0
end

@testset "Final tie sampling and composed custom penalties" begin
    SR = MySRCore.SymbolicRegression
    PS = SR.ParentSelectionModule
    data = Dataset(zeros(1,3),fill(0.5,3))
    for weighted in (false,true)
        plugins = weighted ? (LexicaseTiePenalty{1}(3.0),LexicaseTiePenalty{2}(3.0)) : ()
        options = Options(default_plugins=plugins,batching=false)
        states = SR.init_plugin_states(options,data)
        members = [PopMember(data,Node(;val=v),options;deterministic=true) for v in (0.0,1.0)]
        context = PS.make_parent_selection_context(data,options;rng=MersenneTwister(141))
        hits = count(_ -> PS.epsilon_lexicase_parent(members,data,options;plugin_states=states,context) === members[2],1:10000)
        @test (weighted ? 8850 <= hits <= 9150 : 4800 <= hits <= 5200)
        @test context.cache_misses == 2
        if weighted
            @test PS._selection_log_penalty(members[1],options,states) ≈ log(9.0)
            @test PS._selection_log_penalty(members[2],options,states) == 0.0
        end
    end
end

@testset "Batched coefficient fitting uses the explicit RNG including restarts" begin
    SR = MySRCore.SymbolicRegression
    data = Dataset(reshape(collect(range(0.1,2.0;length=41)),1,:),collect(range(0.1,2.0;length=41)).^2)
    for restarts in (0,2)
        options = Options(binary_operators=[+,*],default_plugins=(),batching=true,batch_size=7,
            optimizer_probability=1.0,optimizer_nrestarts=restarts,optimizer_iterations=4,
            should_simplify=false,autodiff_backend=nothing,save_to_file=false,deterministic=true)
        signatures = []
        for global_seed in (1,9999)
            Random.seed!(global_seed)
            tree() = Node(;op=2,children=(Node(;val=0.5),Node(Float64;feature=1)))
            pop = Population([PopMember(data,tree(),options;deterministic=true) for _ in 1:4])
            pop,_ = SR.SingleIterationModule.optimize_and_simplify_population(data,pop,options,options.maxsize,nothing;
                rng=MersenneTwister(143))
            push!(signatures,[(SR.string_tree(m.tree,options),m.loss,m.cost) for m in pop.members])
        end
        @test isequal(signatures[1],signatures[2])
    end
    sparse_weights = zeros(41)
    sparse_weights[17] = 1.0
    sparse = Dataset(data.X,data.y;weights=sparse_weights)
    options = Options(default_plugins=(),batching=true,batch_size=7)
    for seed in 1:30
        subset = SR.SingleIterationModule._iteration_dataset(sparse,options,MersenneTwister(seed))
        @test sum(subset.weights) > 0
        @test allunique(SR.CoreModule.get_indices(subset))
    end
end
