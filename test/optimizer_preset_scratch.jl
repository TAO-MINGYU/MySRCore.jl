function _preset_scratch_allocations(prediction, dataset, options, scratch)
    LF = MySRCore.SymbolicRegression.LossFunctionsModule
    LF._preset_loss(prediction, dataset.y, dataset, options)
    LF._preset_loss(prediction, dataset.y, dataset, options, scratch)
    original = @allocated LF._preset_loss(prediction, dataset.y, dataset, options)
    reused = @allocated LF._preset_loss(prediction, dataset.y, dataset, options, scratch)
    return original, reused
end

@testset "Private scalar optimizer preset storage" begin
    SR = MySRCore.SymbolicRegression
    LF = SR.LossFunctionsModule
    CO = SR.ConstantOptimizationModule
    for T in (Float32, Float64), n in (1, 7, 129, 257), weighted in (false, true),
        batched in (false, true), preset in (:l2, :l1, :huber, :pseudo_huber, :log_cosh)
        X = reshape(T.(1:n) ./ T(n), 1, :)
        y = T.(0.7 .* vec(X) .+ 0.1)
        weights = weighted ? T[isodd(i) ? 1 : 0 for i in 1:n] : nothing
        full = SR.Dataset(X, y; weights)
        dataset = batched ? SR.batch(full, collect(1:2:n)) : full
        options = SR.Options(; binary_operators=(+, *), unary_operators=(),
            default_plugins=(), loss_preset=preset, robust_delta=0.7)
        tree = SR.parse_expression("0.3*x1+0.2"; operators=options.operators,
            variable_names=["x1"], node_type=SR.Node{T,2})
        scratch = CO._optimizer_preset_scratch(tree, dataset, options)
        @test scratch isa LF.OptimizerPresetScratch{T}
        prediction = T.(0.3 .* vec(dataset.X) .+ 0.2)
        original = copy(prediction)
        reference = LF._preset_loss(prediction, dataset.y, dataset, options)
        @test isequal(LF._preset_loss(prediction, dataset.y, dataset, options, scratch), reference)
        @test isequal(prediction, original)
        public_cases = LF.eval_case_losses(tree, dataset, options)
        saved_cases = copy(public_cases)
        LF._preset_loss(prediction .+ T(0.5), dataset.y, dataset, options, scratch)
        @test isequal(public_cases, saved_cases)
        @test LF.eval_case_losses(tree, dataset, options) !== public_cases
        @test isequal(full.X, X) && isequal(full.y, y) && isequal(full.weights, weights)
    end

    # Uncertainty validation is repeated on every call, even after reuse starts.
    for mode in (:symmetry, :asymmetry)
        sigma = fill(0.2, 7)
        extra = mode === :symmetry ? (; sigma) : (; sigma_minus=sigma, sigma_plus=fill(0.3, 7))
        dataset = SR.Dataset(reshape(collect(1.0:7.0), 1, :), zeros(7); extra)
        options = SR.Options(; binary_operators=(+, *), uncertainty_mode=mode,
            loss_preset=mode === :symmetry ? :gaussian_nll : :asymmetric_gaussian_nll,
            loss_scale=:linear)
        tree = SR.parse_expression("0.3*x1"; operators=options.operators, variable_names=["x1"])
        scratch = CO._optimizer_preset_scratch(tree, dataset, options)
        @test isfinite(LF._preset_loss(zeros(7), dataset.y, dataset, options, scratch))
        sigma[3] = 0.0
        @test_throws ArgumentError LF._preset_loss(zeros(7), dataset.y, dataset, options, scratch)
        sigma[3] = NaN
        @test_throws ArgumentError LF._preset_loss(zeros(7), dataset.y, dataset, options, scratch)
    end

    dataset = SR.Dataset(reshape(collect(1.0:257.0), 1, :), zeros(257))
    options = SR.Options(; binary_operators=(+, *), loss_preset=:l2)
    tree = SR.parse_expression("0.3*x1"; operators=options.operators, variable_names=["x1"])
    scratch = CO._optimizer_preset_scratch(tree, dataset, options)
    prediction = ones(257)
    original, reused = _preset_scratch_allocations(prediction, dataset, options, scratch)
    @test reused < original
    weighted = SR.Dataset(dataset.X, dataset.y; weights=ones(257))
    wscratch = CO._optimizer_preset_scratch(tree, weighted, options)
    original, reused = _preset_scratch_allocations(prediction, weighted, options, wscratch)
    @test reused < original

    # These paths retain the original objective and pure differentiation context.
    @test fieldnames(CO.EvaluatorContext) === (:dataset, :options, :eval_context)
    @test CO._optimizer_preset_scratch(tree, dataset, SR.Options()) === nothing
    @test CO._optimizer_preset_scratch(tree, dataset,
        SR.Options(; loss_preset=:l2, autodiff_backend=:Zygote)) === nothing
    @test CO._optimizer_preset_scratch(tree, dataset,
        SR.Options(; loss_function=(tree, data, options) -> 0.0)) === nothing
    mixed_weights = SR.Dataset(Float32.(dataset.X), Float32.(dataset.y); weights=ones(257))
    tree32 = SR.parse_expression("0.3*x1"; operators=options.operators,
        variable_names=["x1"], node_type=SR.Node{Float32,2})
    @test CO._optimizer_preset_scratch(tree32, mixed_weights, options) === nothing
end
