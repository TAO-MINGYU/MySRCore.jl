using MySRCore, Test, Random

@testset "Native residual least squares preserves precise training predictions" begin
    SR = MySRCore.SymbolicRegression
    CO = SR.ConstantOptimizationModule
    for T in (Float32, Float64), weighted in (false, true), batched in (false, true)
        X = vcat(reshape(T.(range(-1.0, 1.0; length=40)), 1, :),
                 reshape(T.(range(0.3, 1.3; length=40)), 1, :))
        options = SR.Options(binary_operators=(+, -, *, /), unary_operators=(sin, exp, log),
            optimizer_algorithm="LeastSquaresBFGS", optimizer_iterations=16,
            optimizer_f_calls_limit=256, optimizer_nrestarts=1,
            default_plugins=(), deterministic=true)
        for (text, target) in [
            ("0.9*sin(1.0*x1)+0.1", T(1.7) .* sin.(T(1.3) .* X[1,:]) .+ T(0.2)),
            ("(0.9*x1+0.4)/(x2+0.7)", (T(1.2) .* X[1,:] .+ T(0.7)) ./ (X[2,:] .+ T(0.9))),
            ("1.8*exp(0.35*x1)+0.1", T(2.0) .* exp.(T(0.4) .* X[1,:]) .+ T(0.15)),
            ("(0.7*0.8)*sin(x1)+0.1", T(2.1) .* sin.(X[1,:]) .+ T(0.4)),
        ]
            weights = weighted ? T.([i % 5 == 0 ? 0 : 1 + i % 3 for i in 1:40]) : nothing
            data = SR.Dataset(X, target; weights)
            batched && (data = SR.batch(data, collect(1:2:40)))
            tree = SR.parse_expression(text; operators=options.operators,
                variable_names=["x1","x2"], node_type=SR.Node{T,2})
            member = SR.PopMember(data, tree, options; deterministic=true)
            baseline = member.loss
            ledger = CO.OptimizerCallLedger()
            result, work = CO.optimize_constants(data, member, options;
                rng=MersenneTwister(21), call_ledger=ledger)
            prediction, valid = SR.eval_tree_array(result.tree, data.X, options)
            tolerance = T === Float32 ? 2e-4 : 5e-11
            @test valid
            @test prediction ≈ data.y atol=tolerance rtol=tolerance
            @test result.loss <= baseline
            @test ledger.residual_tree_calls > 0
            @test ledger.optimizer_reported_f_calls == 0
            @test work == (ledger.scalar_loss_calls + ledger.linear_basis_tree_calls +
                ledger.residual_tree_calls) * SR.CoreModule.dataset_fraction(data)
            @test CO.optimizer_call_statistics(ledger).schema_version == 3
        end
    end
end

@testset "Residual bounds, domains, fallback and schema compatibility" begin
    SR = MySRCore.SymbolicRegression
    CO = SR.ConstantOptimizationModule
    X = reshape(collect(range(0.001, 1.0; length=32)), 1, :)
    target = log.(vec(X) .+ 0.0001)
    make_options(algorithm; kwargs...) = SR.Options(;
        binary_operators=(+, *, /), unary_operators=(sin, log),
        optimizer_algorithm=algorithm, default_plugins=(), deterministic=true,
        optimizer_iterations=8, optimizer_f_calls_limit=64, optimizer_nrestarts=1,
        kwargs...)
    function member(data, options, text)
        tree = SR.parse_expression(text; operators=options.operators,
            variable_names=["x1"], node_type=SR.Node{Float64,2})
        return SR.PopMember(data, tree, options; deterministic=true)
    end
    options = make_options("LeastSquaresBFGS")
    data = SR.Dataset(X, target)
    start = member(data, options, "log(x1+1.0)")
    before = start.loss
    ledger = CO.OptimizerCallLedger()
    result, _ = CO.optimize_constants(data, start, options; call_ledger=ledger)
    @test isfinite(result.loss) && result.loss <= before
    @test all(isfinite, first(SR.get_scalar_constants(result.tree)))
    @test ledger.residual_tree_calls > 0
    @test ledger.scalar_loss_calls + ledger.residual_tree_calls <= 64
    bounded = CO.bounded_optimizer_options(options; iterations=1, f_calls_limit=16)
    ledger = CO.OptimizerCallLedger()
    start = member(data, options, "log(x1+1.0)")
    result, _ = CO.optimize_constants(data, start, options;
        optimizer_options_override=bounded, optimizer_nrestarts_override=0, call_ledger=ledger)
    @test result.loss <= before
    @test ledger.scalar_loss_calls + ledger.residual_tree_calls <= 16

    custom = (tree, data, options) -> begin
        prediction, valid = SR.eval_tree_array(tree, data.X, options)
        valid ? sum(abs2, prediction .- data.y) / data.n : Inf
    end
    fallback_data = SR.Dataset(X, 1.2 .* sin.(0.8 .* vec(X)) .+ 0.3)
    outcomes = []
    for algorithm in ("BFGS", "LeastSquaresBFGS")
        options = make_options(algorithm; loss_function=custom)
        rng = MersenneTwister(992)
        ledger = CO.OptimizerCallLedger()
        result, work = CO.optimize_constants(fallback_data,
            member(fallback_data, options, "0.7*sin(0.6*x1)+0.1"), options;
            rng, call_ledger=ledger)
        push!(outcomes, (SR.string_tree(result.tree, options), result.loss, work, rand(rng, UInt64, 8)))
        @test ledger.residual_tree_calls == 0
        @test ledger.linear_basis_tree_calls == 0
        @test CO.optimizer_call_statistics(ledger).schema_version == 1
    end
    @test isequal(outcomes[1], outcomes[2])
    @test CO.OptimizerCallLedger(0, 0, 0, 0, 0, true).residual_tree_calls == 0
    @test CO.OptimizerCallLedger(0, 0, 0, 0, 0, true, 3).residual_tree_calls == 0
end
