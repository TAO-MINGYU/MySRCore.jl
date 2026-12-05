using MySRCore, Test, Random

function probe_buffer_fixture(::Type{T}, weighted, batched;
    text="0.7*exp(-0.4*x1)+0.2") where {T}
    SR = MySRCore.SymbolicRegression
    CO = SR.ConstantOptimizationModule
    x = T.(collect(range(0.1, 2.5; length=128)))
    X = vcat(reshape(x, 1, :), reshape(reverse(x), 1, :))
    y = T(3.1) .* exp.(-T(1.2) .* x) .+ T(0.4)
    weights = weighted ? T.([i % 7 == 0 ? 0 : 1 + i % 3 for i in 1:128]) : nothing
    dataset = SR.Dataset(X, y; weights)
    batched && (dataset = SR.batch(dataset, collect(1:2:128)))
    options = SR.Options(binary_operators=(+, -, *, /), unary_operators=(exp, log),
        optimizer_algorithm="LeastSquaresBFGS", default_plugins=(), deterministic=true)
    tree = SR.parse_expression(text; operators=options.operators,
        variable_names=["x1", "x2"], node_type=SR.Node{T,2})
    SR.PopMember(dataset, tree, options; deterministic=true)
    values, refs = CO.get_search_parameters(tree, options)
    context = CO.EvaluatorContext(dataset, options,
        SR.LossFunctionsModule.create_eval_context(dataset, options, 0))
    evaluator = CO.Evaluator(tree, refs, context, CO.OptimizerCallLedger())
    return (; dataset, options, tree, values, refs, evaluator, X, y, weights)
end

unbuffered_coefficient_probe(tree, dataset, options) =
    MySRCore.SymbolicRegression.eval_tree_array(tree, dataset.X, options)
owned_coefficient_probe(evaluator, tree, dataset, options) =
    MySRCore.SymbolicRegression.ConstantOptimizationModule._eval_optimizer_probe(
        evaluator, tree, dataset, options)

# Measure inside a caller specialized on the callable evaluator. Measuring at
# the heterogeneous test loop boxes the large Evaluator before its invocation,
# adding test-harness allocations absent from the native optimizer caller.
function probe_allocation_counts(evaluator::E, tree, dataset, options) where {E}
    for _ in 1:3
        unbuffered_coefficient_probe(tree, dataset, options)
        owned_coefficient_probe(evaluator, tree, dataset, options)
    end
    old_bytes = @allocated unbuffered_coefficient_probe(tree, dataset, options)
    new_bytes = @allocated owned_coefficient_probe(evaluator, tree, dataset, options)
    return old_bytes, new_bytes
end

@testset "Coefficient probe arenas preserve values, ownership and scalar objectives" begin
    SR = MySRCore.SymbolicRegression
    CO = SR.ConstantOptimizationModule
    for T in (Float32, Float64), weighted in (false, true), batched in (false, true)
        fixture = probe_buffer_fixture(T, weighted, batched)
        (; dataset, options, tree, values, refs, evaluator, X, y, weights) = fixture
        X_before, y_before = copy(X), copy(y)
        w_before = weights === nothing ? nothing : copy(weights)
        data_X_before, data_y_before = copy(dataset.X), copy(dataset.y)
        expected, expected_ok = unbuffered_coefficient_probe(tree, dataset, options)
        @test expected_ok
        @test expected ≈ T(0.7) .* exp.(-T(0.4) .* dataset.X[1, :]) .+ T(0.2)
        initial_loss = evaluator(values)
        actual, actual_ok = owned_coefficient_probe(evaluator, tree, dataset, options)
        @test actual_ok && actual == expected
        saved = copy(actual)
        slots = copy(evaluator.ctx.eval_context.buffer.array)

        # A different optimizer's arena must not invalidate this result.
        other_context = CO.EvaluatorContext(dataset, options,
            SR.LossFunctionsModule.create_eval_context(dataset, options, 0))
        other = CO.Evaluator(tree, refs, other_context, CO.OptimizerCallLedger())
        changed = copy(values)
        changed[1] += T(0.5)
        CO._set_search_parameters!(tree, changed, refs)
        other_result, other_ok = owned_coefficient_probe(other, tree, dataset, options)
        @test other_ok && other_result != saved
        @test actual == saved
        @test other_result !== actual

        before_count = evaluator.ledger.scalar_loss_calls
        expected_rng = copy(Random.default_rng())
        for iteration in 1:25
            CO._set_search_parameters!(tree, isodd(iteration) ? values : changed, refs)
            borrowed, valid = owned_coefficient_probe(evaluator, tree, dataset, options)
            @test valid
        end
        @test rand(UInt64, 4) == rand(expected_rng, UInt64, 4)
        @test evaluator.ledger.scalar_loss_calls == before_count
        @test length(evaluator.ctx.eval_context.buffer.array) == length(slots)
        @test all(a === b for (a, b) in zip(slots, evaluator.ctx.eval_context.buffer.array))
        @test saved == expected
        @test evaluator(values) == initial_loss
        @test X == X_before && y == y_before && weights == w_before
        @test dataset.X == data_X_before && dataset.y == data_y_before

        old_bytes, new_bytes = probe_allocation_counts(evaluator, tree, dataset, options)
        @test new_bytes < old_bytes
    end
end

@testset "Invalid coefficient probes recover and absent contexts retain native policy" begin
    SR = MySRCore.SymbolicRegression
    CO = SR.ConstantOptimizationModule
    for T in (Float32, Float64), weighted in (false, true), batched in (false, true)
        fixture = probe_buffer_fixture(T, weighted, batched; text="log(0.1*x1+0.3)")
        (; dataset, options, tree, values, refs, evaluator) = fixture
        expected, expected_ok = unbuffered_coefficient_probe(tree, dataset, options)
        @test expected_ok
        # Force an early domain exit, then reuse the same partially written arena.
        CO._set_search_parameters!(tree, T[0, -1], refs)
        _, invalid_ok = owned_coefficient_probe(evaluator, tree, dataset, options)
        @test !invalid_ok
        CO._set_search_parameters!(tree, values, refs)
        recovered, recovered_ok = owned_coefficient_probe(evaluator, tree, dataset, options)
        @test recovered_ok && recovered == expected

        context = CO.EvaluatorContext(dataset, options, nothing)
        no_context = CO.Evaluator(tree, refs, context, CO.OptimizerCallLedger())
        fallback, fallback_ok = owned_coefficient_probe(no_context, tree, dataset, options)
        @test fallback_ok && fallback == expected
        generic, generic_ok = owned_coefficient_probe(x -> 0.0, tree, dataset, options)
        @test generic_ok && generic == expected
        @test evaluator.ctx.eval_context.turbo == options.turbo
        @test evaluator.ctx.eval_context.bumper == options.bumper
    end
end
