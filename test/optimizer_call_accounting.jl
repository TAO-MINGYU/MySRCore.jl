@testset "Optimizer accounting counts actual scalar objectives" begin
    SR = MySRCore.SymbolicRegression
    CO = SR.ConstantOptimizationModule
    for T in (Float32, Float64), algorithm in ("NelderMead", "BFGS"),
        constants in (0, 1, 2), restarts in (0, 1, 2), exact in (false, true),
        batched in (false, true)
        calls = Ref(0)
        objective = function (tree, data, opts)
            calls[] += 1
            prediction, complete = SR.eval_tree_array(tree, data.X, opts)
            complete || return oftype(data.baseline_loss, Inf)
            return sum(abs2, prediction .- data.y) / data.n
        end
        options = SR.Options(; binary_operators=(+, *), unary_operators=(),
            default_plugins=(), deterministic=true, loss_function=objective,
            optimizer_algorithm=algorithm, optimizer_nrestarts=restarts,
            optimizer_options=(iterations=2,), autodiff_backend=nothing)
        data = SR.Dataset(reshape(T[1,2,3,4],1,:), T[2,4,6,8])
        batched && (data = SR.batch(data,[1,3]))
        expression = constants == 0 ? "x1" : constants == 1 ?
            (exact ? "2.0 * x1" : "0.5 * x1") :
            (exact ? "2.0 * x1 + 0.0" : "0.5 * x1 + 0.25")
        tree = SR.parse_expression(expression; operators=options.operators,
            variable_names=["x1"], node_type=SR.Node{T,2})
        member = SR.PopMember(data,tree,options;deterministic=true)
        calls[] = 0
        ledger = CO.OptimizerCallLedger()
        result, reported = CO.optimize_constants(data,member,options;
            rng=MersenneTwister(17),call_ledger=ledger)
        @test reported == calls[] * SR.CoreModule.dataset_fraction(data)
        @test ledger.scalar_loss_calls == calls[]
        @test ledger.objective_attempts == calls[]
        @test ledger.invalid_parameter_rejections == 0
        @test ledger.value_gradient_requests == 0
        @test ledger.physical_work_complete
        @test constants == 0 ? calls[] == 0 : calls[] > 0
    end
end

@testset "Optimizer scalar ledger covers structured and nonfinite paths" begin
    SR = MySRCore.SymbolicRegression
    CO = SR.ConstantOptimizationModule
    for kind in (:complex, :template, :dimensional_scale, :nonfinite)
        calls = Ref(0)
        objective = function(tree,data,opts)
            calls[] += 1
            kind === :nonfinite && return Inf
            prediction,complete = SR.eval_tree_array(tree,data.X,opts)
            complete || return Inf
            return sum(abs2,prediction .- data.y)/data.n
        end
        T = kind === :complex ? ComplexF64 : Float64
        structure = kind === :template ? SR.TemplateStructure{(:f,),(:p,)}(
            ((;f),(;p),(x,))->f(x)+p[1];num_features=(;f=1),num_parameters=(;p=1)) : nothing
        kwargs = kind === :template ? (;loss_function_expression=objective,
            expression_spec=SR.TemplateExpressionSpec(;structure)) :
            (;loss_function=objective)
        options = SR.Options(; binary_operators=(+, *), unary_operators=(),
            default_plugins=(),deterministic=true,
            optimizer_algorithm=kind === :complex ? "BFGS" : "NelderMead",
            optimizer_nrestarts=1,optimizer_options=(iterations=2,),
            formula_type=kind === :dimensional_scale ? :semi_theoretical : :empirical,
            kwargs...)
        dimensions = kind === :dimensional_scale ?
            (;X_dimensions=[[1,0,0,0,0,0,0]],y_dimensions=[1,0,0,0,0,0,0]) : (;)
        data = SR.Dataset(reshape(T[1,2,3],1,:),T[2,4,6];dimensions...)
        tree = SR.parse_expression("0.5 * x1 + 0.25"; operators=options.operators,
            variable_names=["x1"],node_type=SR.Node{T,2})
        if kind === :template
            inner = SR.ComposableExpression(SR.get_tree(tree);operators=options.operators)
            tree = SR.TemplateExpression((;f=inner);structure,
                operators=options.operators,parameters=(;p=[0.25]))
        end
        member = SR.PopMember(data,tree,options;deterministic=true)
        calls[] = 0
        ledger = CO.OptimizerCallLedger()
        result,reported = CO.optimize_constants(data,member,options;
            rng=MersenneTwister(27),call_ledger=ledger)
        @test reported == calls[]
        @test ledger.scalar_loss_calls == calls[]
        @test ledger.physical_work_complete
        @test ledger.value_gradient_requests == 0
    end
end

@testset "Invalid optimizer parameters and failures retain truthful work" begin
    SR = MySRCore.SymbolicRegression
    CO = SR.ConstantOptimizationModule
    calls = Ref(0)
    should_throw = Ref(false)
    objective = function(tree,data,opts)
        calls[] += 1
        should_throw[] && error("deliberate optimizer objective failure")
        prediction,complete = SR.eval_tree_array(tree,data.X,opts)
        complete || return Inf
        return sum(abs2,prediction .- data.y)/data.n
    end
    options = SR.Options(; binary_operators=(+, *, ^), unary_operators=(),
        default_plugins=(), deterministic=true, loss_function=objective,
        optimizer_nrestarts=0, exponent_mode=:integer, exponent_range=(-3,3))
    data = SR.Dataset(reshape([1.0,2.0,3.0],1,:),[2.0,8.0,18.0])
    tree = SR.parse_expression("0.5 * x1 ^ 2.0"; operators=options.operators,
        variable_names=["x1"],node_type=SR.Node{Float64,2})
    member = SR.PopMember(data,tree,options;deterministic=true)
    calls[] = 0
    ledger = CO.OptimizerCallLedger()
    signature = SR.CoreModule.ExponentPolicyModule.exponent_signature(member.tree,options)
    result,reported = CO.optimize_constants(data,copy(member),options;
        rng=MersenneTwister(16),call_ledger=ledger)
    @test reported == calls[]
    @test ledger.scalar_loss_calls == calls[]
    @test SR.CoreModule.ExponentPolicyModule.exponent_signature(result.tree,options) == signature
    values,refs = CO.get_search_parameters(member.tree,options)
    # A rejected frozen-signature proposal does not enter the scalar loss.
    rejected_refs = CO.RestrictedParameterRefs(refs.original,refs.values,refs.active,
        (:deliberately_mismatched_signature,),refs.options)
    f = CO.Evaluator(member.tree,rejected_refs,CO.EvaluatorContext(data,options,nothing))
    calls[] = 0
    @test isinf(f(values))
    @test calls[] == 0
    @test f.ledger.objective_attempts == 1
    @test f.ledger.invalid_parameter_rejections == 1
    @test f.ledger.scalar_loss_calls == 0
    @test CO.optimizer_evaluations(f.ledger,data) == 0.0

    # Existing child fallback catches optimizer failures; consumed truth remains.
    options = SR.Options(; binary_operators=(+, *), unary_operators=(),
        default_plugins=(), deterministic=true, loss_function=objective,
        optimizer_nrestarts=0, child_refinement=:safe)
    tree = SR.parse_expression("0.5 * x1"; operators=options.operators,
        variable_names=["x1"],node_type=SR.Node{Float64,2})
    member = SR.PopMember(data,tree,options;deterministic=true)
    original = copy(member)
    calls[] = 0
    should_throw[] = true
    restored,reported = SR.ChildOptimizationModule._optimize_child_member(
        data,member,options,MersenneTwister(18),nothing)
    @test reported == calls[] == 1
    @test restored.tree == original.tree
    @test (restored.cost,restored.loss,restored.birth) ==
        (original.cost,original.loss,original.birth)
    ledger = CO.OptimizerCallLedger()
    @test_throws ErrorException CO.optimize_constants(data,member,options;
        rng=MersenneTwister(19),call_ledger=ledger)
    @test ledger.scalar_loss_calls == 1
end

@testset "AD accounting stays outside pure objective context" begin
    SR = MySRCore.SymbolicRegression
    CO = SR.ConstantOptimizationModule
    @test fieldnames(CO.EvaluatorContext) == (:dataset,:options,:eval_context)
    if Base.find_package("Zygote") !== nothing
        @eval using Zygote
        options = SR.Options(; binary_operators=(+, *),unary_operators=(),
            default_plugins=(),deterministic=true,autodiff_backend=:Zygote,
            optimizer_nrestarts=0,optimizer_options=(iterations=2,))
        data = SR.Dataset(reshape([1.0,2.0,3.0],1,:),[2.0,4.0,6.0])
        tree = SR.parse_expression("0.5 * x1 + 0.25"; operators=options.operators,
            variable_names=["x1"],node_type=SR.Node{Float64,2})
        member = SR.PopMember(data,tree,options;deterministic=true)
        ledger = CO.OptimizerCallLedger()
        result,reported = CO.optimize_constants(data,member,options;
            rng=MersenneTwister(20),call_ledger=ledger)
        @test ledger.value_gradient_requests > 0
        @test !ledger.physical_work_complete
        @test reported == (ledger.scalar_loss_calls + ledger.value_gradient_requests) *
            SR.CoreModule.dataset_fraction(data)
        @test ledger.objective_attempts == ledger.scalar_loss_calls + ledger.value_gradient_requests
        @test CO.optimizer_call_statistics(ledger).normalized_budget_basis == :scalar_calls_plus_ad_request_proxy
    else
        @test_skip false # Optional Zygote is absent from the official test environment.
    end
end
