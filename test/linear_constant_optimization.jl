using MySRCore, Test, Random

@testset "LinearBFGS fits coefficients using native training loss" begin
    SR = MySRCore.SymbolicRegression
    CO = SR.ConstantOptimizationModule
    rng = MersenneTwister(321)
    for T in (Float32, Float64), weighted in (false, true), batched in (false, true)
        X = T.(rand(rng, 2, 40) .+ 0.2)
        for (text, target) in [
            ("0.1 * x1 + 0.2 * x2 + 0.3", 3 .* X[1,:] .- 2 .* X[2,:] .+ T(0.75)),
            ("0.1 * sin(x1) + 0.3", 3 .* sin.(X[1,:]) .+ T(0.75)),
            ("0.1 / x2 + 0.3", 3 ./ X[2,:] .+ T(0.75)),
            ("0.1 * (x1 * x2) + 0.3", 3 .* X[1,:] .* X[2,:] .+ T(0.75)),
            ("0.3", fill(T(0.75), size(X,2))),
        ]
            options = SR.Options(binary_operators=(+, -, *, /), unary_operators=(sin,),
                optimizer_algorithm="LinearBFGS", optimizer_nrestarts=2,
                default_plugins=(), deterministic=true)
            weights = weighted ? T.([i % 5 == 0 ? 0 : 1 + i % 3 for i in 1:40]) : nothing
            data = SR.Dataset(X, target; weights)
            batched && (data = SR.batch(data, collect(1:2:40)))
            expression = SR.parse_expression(text; operators=options.operators,
                variable_names=["x1","x2"], node_type=SR.Node{T,2})
            member = SR.PopMember(data, expression, options; deterministic=true)
            ledger = CO.OptimizerCallLedger()
            result, work = CO.optimize_constants(data, member, options; rng, call_ledger=ledger)
            prediction, valid = SR.eval_tree_array(result.tree, data.X, options)
            @test valid
            @test prediction ≈ data.y rtol=(T===Float32 ? 2e-5 : 2e-12) atol=(T===Float32 ? 2e-5 : 2e-12)
            @test ledger.linear_basis_tree_calls > 0
            @test ledger.optimizer_reported_f_calls == 0
            @test work == (ledger.linear_basis_tree_calls + ledger.scalar_loss_calls) * SR.CoreModule.dataset_fraction(data)
            @test CO.optimizer_call_statistics(ledger).schema_version == 2
            @test isfinite(result.loss) && isfinite(result.cost)
        end
    end
end

@testset "LinearBFGS rank deficiency, exact fits and fallback" begin
    SR = MySRCore.SymbolicRegression
    CO = SR.ConstantOptimizationModule
    make_options(algorithm; kwargs...) = SR.Options(; binary_operators=(+, -, *, /),
        unary_operators=(sin,), optimizer_algorithm=algorithm, default_plugins=(),
        deterministic=true, optimizer_nrestarts=1, kwargs...)
    function make_member(text, data, options)
        tree = SR.parse_expression(text; operators=options.operators,
            variable_names=["x1","x2"], node_type=SR.Node{Float64,2})
        return SR.PopMember(data, tree, options; deterministic=true)
    end
    X = [collect(1.0:8.0)'; collect(2.0:2.0:16.0)']
    data = SR.Dataset(X, 3 .* X[1,:] .+ 2)
    options = make_options("LinearBFGS")
    member = make_member("0.1 * x1 + 0.2 * x2 + 0.3", data, options)
    ledger = CO.OptimizerCallLedger()
    result, _ = CO.optimize_constants(data, member, options; call_ledger=ledger)
    prediction, _ = SR.eval_tree_array(result.tree, X, options)
    @test prediction ≈ data.y atol=1e-10
    @test ledger.linear_basis_tree_calls == 4
    @test ledger.optimizer_reported_f_calls == 0

    exact = make_member("3.0 * x1 + 2.0", data, options)
    birth = exact.birth
    result, work = CO.optimize_constants(data, exact, options)
    @test result.birth == birth
    @test result.loss == 0
    @test work == 1

    for text in ["0.2 * 0.3 * x1", "sin(0.2 * x1)", "x1 / (0.2 + x2)"]
        outputs = []
        for algorithm in ["BFGS", "LinearBFGS"]
            opt = make_options(algorithm)
            m = make_member(text, data, opt)
            local_rng = MersenneTwister(177)
            l = CO.OptimizerCallLedger()
            result, work = CO.optimize_constants(data, m, opt; rng=local_rng, call_ledger=l)
            @test l.linear_basis_tree_calls == 0
            push!(outputs, (string(result.tree), result.loss, result.cost, work, rand(local_rng, UInt64, 4)))
        end
        @test outputs[1] == outputs[2]
    end
    for kwargs in [(optimizer_options=(iterations=0,),), (optimizer_options=(iterations=1,f_calls_limit=2),)]
        opt = make_options("LinearBFGS"; kwargs...)
        l = CO.OptimizerCallLedger()
        CO.optimize_constants(data, make_member("0.1 * x1 + 0.3", data, opt), opt; call_ledger=l)
        @test l.linear_basis_tree_calls == 0
    end
    calls = Ref(0)
    custom = function(tree, d, opts)
        calls[] += 1
        pred, valid = SR.eval_tree_array(tree, d.X, opts)
        return valid ? sum(abs2, pred .- d.y)/d.n : Inf
    end
    opt = make_options("LinearBFGS"; loss_function=custom)
    member = make_member("0.1 * x1 + 0.3", data, opt)
    calls[] = 0
    ledger = CO.OptimizerCallLedger()
    _, work = CO.optimize_constants(data, member, opt; call_ledger=ledger)
    @test ledger.linear_basis_tree_calls == 0
    @test ledger.scalar_loss_calls == calls[] == work
end
