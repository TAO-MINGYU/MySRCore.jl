using MySRCore, Test, Random

const RCO_SR = MySRCore.SymbolicRegression
const RCO = RCO_SR.RationalCoordinateOptimizationModule
const RCO_CO = RCO_SR.ConstantOptimizationModule

function rco_options(; kwargs...)
    return RCO_SR.Options(; binary_operators=(+,-,*,/), unary_operators=(exp,sin),
        optimizer_algorithm="FrontierLeastSquaresBFGS", optimizer_iterations=16,
        optimizer_f_calls_limit=256, optimizer_nrestarts=0,
        default_plugins=(), deterministic=true, maxsize=30, save_to_file=false, kwargs...)
end

function rco_expression(text, options, T=Float64)
    return RCO_SR.parse_expression(text; operators=options.operators,
        variable_names=["x1"], node_type=RCO_SR.Node{T,2})
end

@testset "Rare coordinate grammar and explicit fixed-pivot refs" begin
    options = rco_options()
    expression = rco_expression("(x1-199998900000.0)/(x1+1000000.0)+199999.0", options)
    before = RCO_SR.string_tree(expression, options; pretty=false)
    location = RCO.weak_location(RCO_SR.get_tree(expression), options, Ref(512))
    @test location !== nothing && isempty(location.path)
    normalized = RCO.normalize(expression, location, options)
    @test normalized !== nothing
    @test length(normalized.parameters) == 3
    @test length(normalized.refs.fixed) == 1
    @test normalized.refs.fixed[1].val == 1.0
    @test length(RCO_CO._affine_constant_block(RCO_SR.get_tree(normalized.expression),
        normalized.refs, options)) == 2
    @test isempty(RCO_CO._affine_constant_block(RCO_SR.get_tree(normalized.expression),
        normalized.refs.active, options))
    RCO_CO._set_search_parameters!(normalized.expression, normalized.parameters, normalized.refs)
    @test normalized.refs.fixed[1].val == 1.0
    @test RCO_SR.string_tree(expression, options; pretty=false) == before
    @test RCO_SR.compute_complexity(normalized.expression, options) == 11
    @test RCO.weak_location(RCO_SR.get_tree(rco_expression("(x1-3.0)/(x1+2.0)+0.5", options)),
        options, Ref(512)) === nothing
    @test RCO.weak_location(RCO_SR.get_tree(rco_expression("exp((x1-199998900000.0)/(x1+1000000.0)+199999.0)", options)),
        options, Ref(512)) === nothing
    @test RCO.weak_location(RCO_SR.get_tree(expression), options, Ref(0)) === nothing
    ordinary = rco_expression("0.2*x1+0.1", options)
    @test RCO.weak_location(RCO_SR.get_tree(ordinary), options, Ref(512)) === nothing
end

@testset "Ordinary public calls retain raw optimizer semantics" begin
    for T in (Float32, Float64), weighted in (false, true), indexed in (false, true)
        options = rco_options()
        X = reshape(T.(range(0.25,1.25; length=20)),1,:)
        y = T(1.3) .* exp.(T(-0.4) .* vec(X)) .+ T(0.2)
        weights = weighted ? T.(range(0.3,1.0; length=20)) : nothing
        data = RCO_SR.Dataset(X, y; weights)
        RCO_SR.update_baseline_loss!(data, options)
        dataset = indexed ? RCO_SR.batch(data, collect(1:2:20)) : data
        expression = rco_expression("0.4*exp(0.2*x1)+0.1", options, T)
        original = RCO_SR.PopMember(dataset, expression, options; deterministic=true, ref=707,parent=17)
        native, public = copy(original), copy(original)
        a, b = RCO_CO.OptimizerCallLedger(), RCO_CO.OptimizerCallLedger()
        arng, brng = MersenneTwister(381), MersenneTwister(381)
        native, awork = RCO_CO._optimize_constants_unstabilized(dataset, native, options;
            rng=arng, call_ledger=a)
        public, bwork = RCO_CO.optimize_constants(dataset, public, options; rng=brng,call_ledger=b)
        @test RCO_SR.string_tree(native.tree, options; pretty=false) ==
            RCO_SR.string_tree(public.tree, options; pretty=false)
        @test isequal(native.loss, public.loss)
        @test isequal(native.cost, public.cost)
        @test awork == bwork
        @test RCO_CO.optimizer_call_statistics(a) == RCO_CO.optimizer_call_statistics(b)
        @test rand(arng, UInt64, 8) == rand(brng, UInt64, 8)
        @test public.ref == native.ref == 707
        @test public.parent == native.parent == 17
        @test RCO_CO._optimizer_physical_work(b) * RCO_SR.CoreModule.dataset_fraction(dataset) == bwork
        @test a.physical_call_limit == b.physical_call_limit == -1
    end
end

@testset "Unsupported coordinate contexts decline before rescue" begin
    x = reshape(collect(range(0.25,2.25; length=33)),1,:)
    dataset = RCO_SR.Dataset(x, 0.2 .* vec(x) .+ 0.1)
    options = rco_options()
    expression = rco_expression("(x1-199998900000.0)/(x1+1000000.0)+199999.0", options)
    member = RCO_SR.PopMember(dataset, expression, options; deterministic=true)
    @test RCO.supported(dataset, member, options, options.optimizer_options, 0)
    @test !RCO.supported(dataset, member, options, options.optimizer_options, 1)
    @test !RCO.supported(dataset, member, options,
        RCO_CO.bounded_optimizer_options(options; iterations=2,f_calls_limit=16), 0)
    for settings in ((should_simplify=false,), (loss_preset=:huber,),
                     (optimizer_algorithm="BFGS",))
        base = (; binary_operators=(+,-,*,/), unary_operators=(exp,sin),
            optimizer_algorithm="FrontierLeastSquaresBFGS", optimizer_nrestarts=0,
            default_plugins=(), deterministic=true)
        changed = RCO_SR.Options(; merge(base, settings)...)
        @test !RCO.supported(dataset, member, changed, changed.optimizer_options, 0)
    end
    callback_options = RCO_CO.Optim.Options(iterations=16, f_calls_limit=256,
        callback=state -> false)
    @test !RCO.supported(dataset, member, options, callback_options, 0)
    @test !RCO.supported(dataset,
        RCO_SR.PopMember(RCO_SR.Dataset(Float32.(x),Float32.(dataset.y)),
            rco_expression("(x1-199998900000.0)/(x1+1000000.0)+199999.0",options,Float32),
            options;deterministic=true), options, options.optimizer_options, 0)
end

@testset "Native strict intermediate guard protects genuine weak coordinates" begin
    options = rco_options()
    X = reshape(collect(range(0.25,2.25; length=33)),1,:)
    for (beta, n) in ((0.1,-199998900000.0),(1e-6,-199998999999.0))
        y = (0.2 .* vec(X) .+ beta) ./ (1 .+ 1e-6 .* vec(X))
        dataset = RCO_SR.Dataset(X,y)
        RCO_SR.update_baseline_loss!(dataset, options)
        expression = rco_expression("(x1+($n))/(x1+1000000.0)+199999.05",options)
        original = RCO_SR.PopMember(dataset,expression,options;deterministic=true,ref=707,parent=17)
        before_complexity = RCO_SR.compute_complexity(original,options)
        ledger = RCO_CO.OptimizerCallLedger()
        original_birth = original.birth
        original_age = RCO_SR.UtilsModule.pseudo_time[]
        result, reported = RCO_CO.optimize_constants(dataset,original,options;
            rng=MersenneTwister(18131),call_ledger=ledger)
        @test result === original
        @test RCO_CO._optimizer_physical_work(ledger) <= 256
        @test reported == RCO_CO._optimizer_physical_work(ledger)
        @test ledger.physical_call_limit == -1
        @test RCO_SR.compute_complexity(result,options) <= before_complexity
        @test result.ref == 707 && result.parent == 17
        # The true weak denominator has to remain represented. The rejected
        # delta-zero hypothesis is an affine polynomial with no division.
        @test occursin("/",RCO_SR.string_tree(result.tree,options;pretty=false))
        @test result.birth == original_birth || RCO_SR.UtilsModule.pseudo_time[] == original_age+1
        @test RCO_SR.UtilsModule.pseudo_time[] - original_age in (0,1)
        cost, loss = RCO_SR.LossFunctionsModule.eval_cost(dataset,result,options)
        @test isequal(result.loss, loss)
        @test isequal(result.cost, cost)
    end
end

@testset "Rescue hard ceilings include probes, polish and final scoring" begin
    X = reshape(collect(range(0.25,2.25; length=33)),1,:)
    y = (0.2 .* vec(X) .+ 0.1) ./ (1 .+ 1e-6 .* vec(X))
    for limit in (32,64,256), indexed in (false,true)
        options = RCO_SR.Options(binary_operators=(+,-,*,/),unary_operators=(exp,sin),
            optimizer_algorithm="FrontierLeastSquaresBFGS",optimizer_iterations=16,
            optimizer_f_calls_limit=limit,optimizer_nrestarts=0,default_plugins=(),
            deterministic=true,maxsize=30,save_to_file=false)
        data = RCO_SR.Dataset(X,y)
        RCO_SR.update_baseline_loss!(data,options)
        dataset = indexed ? RCO_SR.batch(data,collect(1:2:33)) : data
        expression = rco_expression("(x1-199998900000.0)/(x1+1000000.0)+199999.05",options)
        member = RCO_SR.PopMember(data,expression,options;deterministic=true,ref=707,parent=17)
        ledger = RCO_CO.OptimizerCallLedger()
        ledger.scalar_loss_calls = 3
        ledger.physical_call_limit = limit+3
        result, work = RCO_CO.optimize_constants(dataset,member,options;
            rng=MersenneTwister(18131),call_ledger=ledger)
        calls = RCO_CO._optimizer_physical_work(ledger)-3
        @test calls <= limit
        @test work == calls * RCO_SR.CoreModule.dataset_fraction(dataset)
        @test ledger.physical_call_limit == limit+3
        @test result.ref == 707 && result.parent == 17
        @test RCO_SR.compute_complexity(result,options) <= 9
    end
end
