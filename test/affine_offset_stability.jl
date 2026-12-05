using MySRCore, Test, Random, LinearAlgebra

@testset "Affine offset structure preserves variable-dependent and shared directions" begin
    SR = MySRCore.SymbolicRegression
    CO = SR.ConstantOptimizationModule
    options = SR.Options(binary_operators=(+, -, *, /), unary_operators=(sin,),
        default_plugins=(), deterministic=true)
    for (text, redundant) in (
        ("0.2*x1+0.3*x2+0.4", 0),
        ("0.2*x1+0.3*x1+0.4", 0),
        ("(x1+0.2)*0.3+0.4", 1),
        ("(x1+0.2)/0.3+0.4", 1),
        ("sin(0.2*x1)+0.3", 0),
    )
        tree = SR.parse_expression(text; operators=options.operators,
            variable_names=["x1", "x2"], node_type=SR.Node{Float64,2})
        parameters, refs = CO.get_search_parameters(tree, options)
        block = CO._affine_constant_block(CO.get_tree(tree), refs, options)
        design = reshape(collect(1.0:(16 * length(block))), 16, length(block))
        scales = [norm(view(design, :, j)) for j in axes(design, 2)]
        before, before_scales = copy(design), copy(scales)
        removed = CO._prune_redundant_affine_offsets!(design, scales, CO.get_tree(tree), refs, block, options)
        @test removed == redundant
        if redundant == 0
            @test isequal(design, before)
            @test isequal(scales, before_scales)
        else
            @test count(j -> all(iszero, view(design, :, j)), axes(design, 2)) == redundant
        end
    end
    # A single shared coefficient influencing a variable and an offset is not
    # a constant-only direction, even if one occurrence is additive.
    tree = SR.parse_expression("0.2*x1+0.3"; operators=options.operators,
        variable_names=["x1", "x2"], node_type=SR.Node{Float64,2})
    root = CO.get_tree(tree)
    root.r = root.l.l
    found, independent = CO._affine_offset_influence(root, root.r, options)
    @test found && !independent
end

@testset "Full affine fitting retains native loss and work for redundant intercepts" begin
    SR = MySRCore.SymbolicRegression
    CO = SR.ConstantOptimizationModule
    X = reshape(collect(range(-2., 2.; length=48)), 1, :)
    y = 3 .* vec(X) .+ .17
    options = SR.Options(binary_operators=(+,*), unary_operators=(),
        optimizer_algorithm="LinearBFGS", optimizer_nrestarts=0,
        default_plugins=(), deterministic=true)
    data = SR.Dataset(X, y)
    tree = SR.parse_expression("0.1*x1+0.2+0.3"; operators=options.operators,
        variable_names=["x1"], node_type=SR.Node{Float64,2})
    member = SR.PopMember(data, tree, options; deterministic=true)
    ledger = CO.OptimizerCallLedger()
    result, work = CO.optimize_constants(data, member, options; call_ledger=ledger)
    prediction, valid = SR.eval_tree_array(result.tree, X, options)
    @test valid
    @test prediction ≈ y rtol=3e-12 atol=3e-12
    @test ledger.linear_basis_tree_calls == 4
    @test ledger.optimizer_reported_f_calls == 0
    @test work == ledger.linear_basis_tree_calls + ledger.scalar_loss_calls
end

@testset "Weighted and indexed affine projections reject roundoff-only offset rank" begin
    SR = MySRCore.SymbolicRegression
    CO = SR.ConstantOptimizationModule
    for T in (Float32, Float64), weighted in (false, true), indexed in (false, true),
            extra_variable in (false, true)
        rng = MersenneTwister(20101)
        X = T.(4 .* rand(rng, 2, 64) .- 2)
        slope = extra_variable ? T(0.9475772303154667) : T(0.17471265786337178)
        clean = slope .* X[1, :] .+ T(0.17)
        extra_variable && (clean .+= T(0.2) .* X[2, :])
        target = copy(clean)
        weights = weighted ? T.([i % 7 == 0 ? 0 : 1 + i % 3 for i in 1:64]) : nothing
        weighted && (target[7:7:end] .+= 10)
        dataset = SR.Dataset(X, target; weights)
        indexed && (dataset = SR.batch(dataset, collect(64:-2:1)))
        text = extra_variable ? "((x1+0.1)*0.9475772303154667)+(x2*0.2)+0.3" :
            "(x1+0.1)*0.17471265786337178+0.3"
        options = SR.Options(binary_operators=(+,*), unary_operators=(sin,),
            optimizer_algorithm="FrontierLeastSquaresBFGS", optimizer_iterations=16,
            optimizer_f_calls_limit=256, optimizer_nrestarts=0, default_plugins=(), deterministic=true)
        tree = SR.parse_expression(text; operators=options.operators,
            variable_names=["x1", "x2"], node_type=SR.Node{T,2})
        member = SR.PopMember(dataset, tree, options; deterministic=true)
        parameters, refs = CO.get_search_parameters(member.tree, options)
        block = CO._affine_constant_block(CO.get_tree(member.tree), refs, options)
        context = SR.LossFunctionsModule.create_eval_context(dataset, options, 0)
        proposals = []
        expected_rng = copy(Random.default_rng())
        for cached in (false, true)
            ledger = CO.OptimizerCallLedger()
            f = CO.Evaluator(member.tree, refs, CO.EvaluatorContext(dataset, options, context),
                ledger, CO._optimizer_preset_scratch(member.tree, dataset, options))
            proposal = CO._project_linear_block(f, parameters, block, refs,
                dataset, member, options, calls -> true;
                svd_cache=cached ? CO._ProjectionSVDCache() : nothing,
                workspace=cached ? CO._ProjectionArrayCache() : nothing)
            @test proposal !== nothing
            @test maximum(abs, proposal) < 2
            @test ledger.linear_basis_tree_calls == length(block) + 1
            @test ledger.scalar_loss_calls == ledger.residual_tree_calls == 0
            @test first(CO.get_search_parameters(member.tree, options)) == parameters
            CO._set_search_parameters!(member.tree, proposal, refs)
            prediction, valid = SR.eval_tree_array(member.tree, dataset.X, options)
            truth = slope .* dataset.X[1, :] .+ T(0.17)
            extra_variable && (truth .+= T(0.2) .* dataset.X[2, :])
            @test valid
            @test prediction ≈ truth rtol=(T === Float32 ? 3e-5 : 3e-12) atol=(T === Float32 ? 3e-5 : 3e-12)
            CO._set_search_parameters!(member.tree, parameters, refs)
            push!(proposals, proposal)
        end
        @test isequal(proposals[1], proposals[2])
        @test rand(UInt64, 4) == rand(expected_rng, UInt64, 4)
    end
end

@testset "Redundant offset handling keeps legitimate extreme coefficient ranges" begin
    SR = MySRCore.SymbolicRegression
    CO = SR.ConstantOptimizationModule
    for magnitude in (1e-120, 1e120)
        X = reshape(collect(range(-1., 1.; length=48)) ./ magnitude, 1, :)
        y = magnitude .* vec(X) .+ .17
        options = SR.Options(binary_operators=(+,*), unary_operators=(),
            optimizer_algorithm="LeastSquaresBFGS", optimizer_nrestarts=0,
            default_plugins=(), deterministic=true)
        data = SR.Dataset(X, y)
        tree = SR.parse_expression("(x1+0.0)*$(magnitude)+0.0"; operators=options.operators,
            variable_names=["x1"], node_type=SR.Node{Float64,2})
        member = SR.PopMember(data, tree, options; deterministic=true)
        parameters, refs = CO.get_search_parameters(member.tree, options)
        block = CO._affine_constant_block(CO.get_tree(member.tree), refs, options)
        ledger = CO.OptimizerCallLedger()
        context = SR.LossFunctionsModule.create_eval_context(data, options, 0)
        f = CO.Evaluator(member.tree, refs, CO.EvaluatorContext(data, options, context),
            ledger, CO._optimizer_preset_scratch(member.tree, data, options))
        proposal = CO._project_linear_block(f, parameters, block, refs, data, member, options, calls -> true)
        @test proposal !== nothing
        @test proposal[2] == magnitude
        CO._set_search_parameters!(member.tree, proposal, refs)
        prediction, valid = SR.eval_tree_array(member.tree, X, options)
        @test valid
        @test prediction ≈ y rtol=3e-12 atol=3e-12
    end
end
