function _pseudo_huber_big_reference(u, delta)
    return setprecision(BigFloat, 8192) do
        x, d = BigFloat(u), BigFloat(delta)
        d * (sqrt(d * d + x * x) - d)
    end
end

function _test_pseudo_huber_number(u, delta)
    LF = MySRCore.SymbolicRegression.LossFunctionsModule
    value = LF._pseudo_huber_value(u, delta)
    legacy = delta^2 * (sqrt(one(u) + (u / delta)^2) - one(u))
    @test typeof(value) === typeof(legacy)
    if isnan(u)
        @test isnan(value)
    elseif isinf(u)
        @test isinf(value) && value > 0
    else
        T = typeof(value)
        reference = T(_pseudo_huber_big_reference(u, delta))
        if isinf(reference)
            @test isinf(value) && value > 0
        elseif iszero(reference)
            @test iszero(value) && !signbit(value)
        else
            tolerance = max(8eps(T) * abs(reference), 8nextfloat(zero(T)))
            @test isfinite(value) && value > 0
            @test abs(value - reference) <= tolerance
        end
    end
end

@testset "Pseudo-Huber native scalar numerical range" begin
    u64 = [0., 1e-300, 1e-160, 1e-150, 1e-12, 1e-8, .25, 1., 3., 1e150, 1e160, 1e300, 1e308]
    d64 = [1e-300, 1e-150, 1e-12, .1, 1., 1e150, 1e300, 1e308]
    u32 = [0., 1e-38, 1e-23, 1e-12, 1e-5, .25, 1., 3., 1e18, 1e20, 1e37]
    d32 = [1e-37, 1e-18, 1e-5, 1., 1e18, 1e37]
    for (UT, DT, values, deltas) in (
        (Float64, Float64, u64, d64), (Float32, Float32, u32, d32),
        (Float32, Float64, u32, d64))
        for u in values, delta in deltas, sign in (-1, 1)
            _test_pseudo_huber_number(UT(sign * u), DT(delta))
        end
        for u in (Inf, -Inf, NaN)
            _test_pseudo_huber_number(UT(u), DT(1))
        end
    end
    # The extreme finite controls add representable endpoints absent from the
    # logarithmic grid; genuine result underflow/overflow is retained.
    for T in (Float32, Float64)
        values = T[0, nextfloat(T(0)), floatmin(T), sqrt(floatmin(T)),
            eps(T), sqrt(floatmax(T)), prevfloat(floatmax(T)), floatmax(T)]
        deltas = T[nextfloat(T(0)), floatmin(T), sqrt(floatmin(T)),
            eps(T), T(1), sqrt(floatmax(T)), floatmax(T)]
        for u in values, delta in deltas, sign in (-1, 1)
            _test_pseudo_huber_number(sign * u, delta)
        end
    end
end

@testset "Pseudo-Huber public losses, uncertainty, weights and indexed batches" begin
    SR = MySRCore.SymbolicRegression
    LF, CO = SR.LossFunctionsModule, SR.ConstantOptimizationModule
    for T in (Float32, Float64), delta in (1e-150, .7, 1e150, 1e300),
        mode in (:none, :symmetry, :asymmetry), weighted in (false, true)
        weighted && mode !== :none && continue
        standardized = T[0, -1e-12, 1e-12, -1e-8, 1e-8, -.5, .5, -1, 1, -1000, 1000]
        raw = mode === :none ? standardized :
            standardized .* T[mode === :symmetry || x < 0 ? 2 : 4 for x in standardized]
        extra = mode === :none ? (;) : mode === :symmetry ?
            (; sigma=fill(T(2), length(raw))) :
            (; sigma_minus=fill(T(2), length(raw)), sigma_plus=fill(T(4), length(raw)))
        weights = weighted ? T[isodd(i) ? i : 0 for i in eachindex(raw)] : nothing
        full = SR.Dataset(reshape(copy(raw), 1, :), zeros(T, length(raw)); weights, extra)
        preset = mode === :asymmetry ? :asymmetric_pseudo_huber : :pseudo_huber
        options = SR.Options(; binary_operators=(+,), unary_operators=(), default_plugins=(),
            loss_preset=preset, uncertainty_mode=mode, robust_delta=delta, loss_scale=:linear)
        expr = SR.parse_expression("x1"; operators=options.operators, variable_names=["x1"],
            node_type=SR.Node{T,2})
        reference = T[_pseudo_huber_big_reference(x, delta) for x in standardized]
        original = copy(full.X), copy(full.y), weights === nothing ? nothing : copy(weights)
        for ids in (collect(eachindex(raw)), [11, 2, 2, 1, 5])
            dataset = ids == collect(eachindex(raw)) ? full : SR.batch(full, ids)
            expected = reference[ids]
            current_weights = weights === nothing ? nothing : weights[ids]
            weighted_cases = current_weights === nothing ? expected : expected .* current_weights
            expected_loss = current_weights === nothing ? sum(expected) / length(expected) :
                sum(weighted_cases) / sum(current_weights)
            cases = LF.eval_case_losses(expr, dataset, options)
            @test eltype(cases) === T
            @test all(isfinite, cases) && all(>=(zero(T)), cases)
            @test cases ≈ weighted_cases rtol=16eps(T) atol=8nextfloat(T(0))
            @test LF.eval_loss(expr, dataset, options) ≈ expected_loss rtol=16eps(T) atol=8nextfloat(T(0))
            scratch = CO._optimizer_preset_scratch(expr, dataset, options)
            @test scratch isa LF.OptimizerPresetScratch{T}
            predictions = collect(vec(dataset.X))
            saved = copy(cases)
            @test isequal(LF._preset_loss(predictions, dataset.y, dataset, options),
                LF._preset_loss(predictions, dataset.y, dataset, options, scratch))
            @test isequal(cases, saved)
        end
        @test isequal(full.X, original[1]) && isequal(full.y, original[2]) && isequal(full.weights, original[3])
    end
end

@testset "Pseudo-Huber generic arithmetic and finite-difference derivatives" begin
    LF = MySRCore.SymbolicRegression.LossFunctionsModule
    for (u, delta) in ((big"0.01", big"0.7"), (0.1 + .2im, .7), (2, 1), (Float32(1e-6), 1))
        reference = delta^2 * (sqrt(one(u) + (u / delta)^2) - one(u))
        @test isequal(LF._pseudo_huber_value(u, delta), reference)
    end
    for T in (Float32, Float64), u in T[-3, -.1, 0, .1, 3]
        delta = T(.7)
        step = cbrt(eps(T)) * max(one(T), abs(u))
        numerical = (LF._pseudo_huber_value(u + step, delta) -
            LF._pseudo_huber_value(u - step, delta)) / (2step)
        reference = u / sqrt(one(T) + (u / delta)^2)
        @test numerical ≈ reference rtol=(T === Float32 ? 1e-3 : 1e-7) atol=8eps(T)
    end
end
