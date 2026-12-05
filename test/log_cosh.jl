@testset "Log-cosh preset stability and aggregation" begin
    SR = MySRCore.SymbolicRegression
    for T in (Float32, Float64)
        residuals = T[0, 1e-6, -1e-6, 0.5, -0.5, 1, -1, 1000, -1000]
        reference = T[log(cosh(BigFloat(u))) for u in residuals]
        for mode in (:none, :symmetry)
            options = SR.Options(
                binary_operators=(+,), unary_operators=(), loss_preset=:log_cosh,
                uncertainty_mode=mode, default_plugins=(),
            )
            extra = mode === :symmetry ? (; sigma=fill(T(2), length(residuals))) : (;)
            X = reshape(mode === :symmetry ? 2 .* residuals : residuals, 1, :)
            dataset = SR.Dataset(X, zeros(T, length(residuals)); extra)
            expr = SR.parse_expression(
                "x1"; operators=options.operators, variable_names=["x1"],
                node_type=SR.Node{T,2},
            )
            values = SR.LossFunctionsModule.eval_case_losses(expr, dataset, options)
            @test eltype(values) === T
            @test all(isfinite, values)
            @test all(>=(zero(T)), values)
            @test values ≈ reference rtol=8eps(T)
            @test values[2] ≈ reference[2] rtol=8eps(T)
            @test values[1] == zero(T)
            @test SR.LossFunctionsModule.eval_loss(expr, dataset, options) ≈ sum(reference) / length(reference)
        end
        options = SR.Options(binary_operators=(+,), unary_operators=(), loss_preset=:log_cosh, default_plugins=())
        weights = T.(1:length(residuals))
        dataset = SR.Dataset(reshape(residuals, 1, :), zeros(T, length(residuals)); weights)
        expr = SR.parse_expression("x1"; operators=options.operators, variable_names=["x1"], node_type=SR.Node{T,2})
        @test SR.LossFunctionsModule.eval_loss(expr, dataset, options) ≈ sum(reference .* weights) / sum(weights)
        @test SR.LossFunctionsModule.eval_case_losses(expr, dataset, options) ≈ reference .* weights
    end
end
