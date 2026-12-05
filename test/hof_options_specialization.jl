using MySRCore, Test, Random, LinearAlgebra

@testset "Frontier specialization preserves independent weighted affine fits" begin
    SR = MySRCore.SymbolicRegression
    CO = SR.ConstantOptimizationModule
    for T in (Float32, Float64), weighted in (false, true), preset in (:default, :l2)
        x = T.(range(-0.8, 1.4; length=63))
        X = vcat(reshape(x, 1, :), reshape(sin.(T(1.7) .* x), 1, :))
        y = T(2.5) .* x .- T(0.7) .* vec(X[2, :]) .+ T(0.3) .+
            T(0.01) .* sin.(T(5) .* x)
        weights = weighted ? T.([i % 11 == 0 ? 0 : 1 + i % 3 for i in eachindex(x)]) : nothing
        dataset = SR.Dataset(X, y; weights)
        options = SR.Options(binary_operators=(+, -, *), unary_operators=(sin,),
            optimizer_algorithm="FrontierLeastSquaresBFGS", loss_preset=preset,
            optimizer_iterations=8, optimizer_f_calls_limit=64,
            default_plugins=(), deterministic=true)
        tree = SR.parse_expression("0.2*x1+0.4*x2-0.8";
            operators=options.operators, variable_names=["x1", "x2"],
            node_type=SR.Node{T,2})
        member = SR.strip_metadata(SR.PopMember(dataset, tree, options;
            deterministic=true), options, dataset)
        original = copy(member)
        X_before, y_before = copy(X), copy(y)
        weights_before = weights === nothing ? nothing : copy(weights)
        birth_counter = SR.UtilsModule.pseudo_time[]
        rng_before = copy(Random.default_rng())
        ledger = CO.OptimizerCallLedger()
        fitted = CO.optimize_hof_constants(dataset, member, options,
            CO.bounded_optimizer_options(options; iterations=8, f_calls_limit=64), ledger)
        prediction, valid = SR.eval_tree_array(fitted.tree, X, options)

        # Independent Float64 QR reference, including nonuniform and zero weights.
        design = hcat(Float64.(transpose(X)), ones(length(y)))
        scale = weights === nothing ? ones(length(y)) : sqrt.(Float64.(weights))
        coefficients = (design .* scale) \ (Float64.(y) .* scale)
        expected = design * coefficients
        @test valid
        @test prediction ≈ expected rtol=128eps(T) atol=128eps(T)
        @test fitted.loss < original.loss
        @test (fitted.birth, fitted.ref, fitted.parent) ==
            (original.birth, original.ref, original.parent)
        @test SR.UtilsModule.pseudo_time[] == birth_counter
        @test rand(UInt64, 4) == rand(rng_before, UInt64, 4)
        @test X == X_before && y == y_before && weights == weights_before
        @test CO.optimizer_evaluations(ledger, dataset) <= 64
        @test ledger.linear_basis_tree_calls > 0
        @test SR.compute_complexity(fitted, options) == SR.compute_complexity(original, options)
        cost, loss = SR.eval_cost(dataset, fitted, options)
        @test cost == fitted.cost && loss == fitted.loss
    end
end
