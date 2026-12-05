using MySRCore, Test, Random

@testset "Native frontier coefficients use the complete training objective" begin
    SR = MySRCore.SymbolicRegression
    CO = SR.ConstantOptimizationModule
    SI = SR.SingleIterationModule
    for T in (Float32, Float64), weighted in (false, true)
        X = reshape(T.(range(-1.0, 1.0; length=40)), 1, :)
        target = T(2) .* vec(X) .+ T(1) .+ T(0.2) .* vec(X).^2
        weights = weighted ? T.([i % 5 == 0 ? 0 : 1 + i % 3 for i in 1:40]) : nothing
        full = SR.Dataset(X, target; weights)
        subset = SR.batch(full, collect(1:8))
        options = SR.Options(binary_operators=(+, *, /), unary_operators=(sin,),
            optimizer_algorithm="FrontierLeastSquaresBFGS", optimizer_iterations=4,
            optimizer_f_calls_limit=32, optimizer_nrestarts=2,
            default_plugins=(), deterministic=true)
        tree = SR.parse_expression("0.8*x1+0.2"; operators=options.operators,
            variable_names=["x1"], node_type=SR.Node{T,2})
        member = SR.strip_metadata(SR.PopMember(full, tree, options;
            deterministic=true), options, full)
        old = copy(member)
        hof = SR.HallOfFame(options, full)
        SR.HallOfFameModule.update_hall_of_fame!(hof, member, full, options)
        complexity = SR.compute_complexity(member, options)
        ledger = CO.OptimizerCallLedger()
        expected, expected_work = CO.optimize_constants(full, copy(member), options;
            optimizer_options_override=CO.bounded_optimizer_options(options;
                iterations=4, f_calls_limit=32), optimizer_nrestarts_override=0,
            call_ledger=ledger, rng=MersenneTwister(31))
        rng = MersenneTwister(31)
        untouched = copy(rng)
        birth_counter = SR.UtilsModule.pseudo_time[]
        work = SI.refine_hof_constants!(hof, subset, options; rng)
        fitted = hof.members[complexity]
        @test fitted.loss < old.loss
        @test fitted.loss == expected.loss
        @test fitted.cost == expected.cost
        @test work == expected_work == CO.optimizer_evaluations(ledger, full)
        @test work > 0
        @test (fitted.birth, fitted.ref, fitted.parent) == (old.birth, old.ref, old.parent)
        @test SR.UtilsModule.pseudo_time[] == birth_counter
        @test SR.string_tree(member.tree, options) == SR.string_tree(old.tree, options)
        @test member.loss == old.loss
        @test rand(rng, UInt64, 8) == rand(untouched, UInt64, 8)
        full_cost, full_loss = SR.eval_cost(full, fitted, options)
        @test full_loss == fitted.loss
        @test full_cost == fitted.cost
        batch_fitted, _ = CO.optimize_constants(subset, copy(member), options;
            optimizer_nrestarts_override=0, rng=MersenneTwister(31))
        @test SR.eval_cost(full, batch_fitted, options)[2] > fitted.loss
    end
end

@testset "Elite numerical probe limits never fall through to a second optimizer" begin
    SR = MySRCore.SymbolicRegression
    SI = SR.SingleIterationModule
    X = reshape(collect(range(0.1, 1.0; length=20)), 1, :)
    data = SR.Dataset(X, 2 .* vec(X) .+ 1)
    options = SR.Options(binary_operators=(+, *), unary_operators=(sin,),
        optimizer_algorithm="FrontierLeastSquaresBFGS", optimizer_f_calls_limit=2,
        optimizer_nrestarts=3, default_plugins=(), deterministic=true)
    tree = SR.parse_expression("0.7*sin(0.8*x1)+0.2"; operators=options.operators,
        variable_names=["x1"], node_type=SR.Node{Float64,2})
    member = SR.strip_metadata(SR.PopMember(data, tree, options;
        deterministic=true), options, data)
    complexity = SR.compute_complexity(member, options)
    hof = SR.HallOfFame(options, data)
    SR.HallOfFameModule.update_hall_of_fame!(hof, member, data, options)
    counter = SR.UtilsModule.pseudo_time[]
    @test SI.refine_hof_constants!(hof, data, options) == 0
    @test hof.members[complexity].loss == member.loss
    @test SR.UtilsModule.pseudo_time[] == counter
end

@testset "Frontier coefficient stage skips unsupported or disabled modes" begin
    SR = MySRCore.SymbolicRegression
    SI = SR.SingleIterationModule
    X = reshape(collect(range(0.2, 1.0; length=20)), 1, :)
    data = SR.Dataset(X, 2 .* vec(X) .+ 1)
    custom = (tree, d, options) -> error("Unsupported objective must not run")
    for kwargs in [
        (; optimizer_algorithm="BFGS"),
        (; optimizer_algorithm="LinearBFGS"),
        (; optimizer_algorithm="LeastSquaresBFGS"),
        (; should_optimize_constants=false),
        (; optimizer_iterations=0),
        (; loss_function=custom),
        (; optimizer_options=(callback=identity,)),
    ]
        options = SR.Options(; binary_operators=(+, *), unary_operators=(),
            default_plugins=(), optimizer_algorithm="FrontierLeastSquaresBFGS", kwargs...)
        hof = SR.HallOfFame(options, data)
        before = copy(hof)
        rng = MersenneTwister(24)
        untouched = copy(rng)
        @test SI.refine_hof_constants!(hof, data, options; rng) == 0
        @test hof.exists == before.exists
        @test rand(rng, UInt64, 8) == rand(untouched, UInt64, 8)
    end
end
