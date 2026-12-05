using MySRCore, Test, Random

@testset "Physical optimizer work is shared across evaluation kinds" begin
    CO=MySRCore.SymbolicRegression.ConstantOptimizationModule
    ledger=CO.OptimizerCallLedger()
    @test ledger.physical_call_limit == -1
    ledger.physical_call_limit=3
    for kind in (:scalar,:linear,:residual)
        CO._record_optimizer_call!(ledger,Val(kind))
    end
    @test CO._optimizer_physical_work(ledger)==3
    @test_throws CO.OptimizerWorkLimitReached CO._record_optimizer_call!(ledger,Val(:gradient))
    @test (ledger.scalar_loss_calls,ledger.linear_basis_tree_calls,ledger.residual_tree_calls,
        ledger.value_gradient_requests)==(1,1,1,0)
    @test ledger.physical_work_complete
    for previous in (CO.OptimizerCallLedger(1,2,3,4,5,true),
                     CO.OptimizerCallLedger(1,2,3,4,5,true,6),
                     CO.OptimizerCallLedger(1,2,3,4,5,true,6,7))
        @test previous.physical_call_limit==-1
        @test previous.scalar_loss_calls==2 && previous.value_gradient_requests==4
    end
end

const optimizer_budget_operator_calls=Ref(0)
function optimizer_budget_probe(x)
    optimizer_budget_operator_calls[]+=1
    return x
end

@testset "Denied optimizer loss reservation never evaluates the tree" begin
    SR=MySRCore.SymbolicRegression;CO=SR.ConstantOptimizationModule
    X=reshape(collect(range(0.2,1.2;length=16)),1,:)
    dataset=SR.Dataset(X,1.5.*vec(X).+0.2)
    options=SR.Options(binary_operators=(+,*),unary_operators=(optimizer_budget_probe,),
        default_plugins=(),deterministic=true)
    expression=SR.parse_expression("0.5*optimizer_budget_probe(x1)+0.1";
        operators=options.operators,variable_names=["x1"],node_type=SR.Node{Float64,2})
    member=SR.PopMember(dataset,expression,options;deterministic=true)
    parameters,refs=CO.get_search_parameters(member.tree,options)
    ledger=CO.OptimizerCallLedger();ledger.physical_call_limit=1
    context=SR.LossFunctionsModule.create_eval_context(dataset,options,0)
    evaluator=CO.Evaluator(member.tree,refs,CO.EvaluatorContext(dataset,options,context),
        ledger,CO._optimizer_preset_scratch(member.tree,dataset,options))
    optimizer_budget_operator_calls[]=0
    @test isfinite(evaluator(parameters))
    actual=optimizer_budget_operator_calls[]
    @test actual>0
    @test_throws CO.OptimizerWorkLimitReached evaluator(parameters)
    @test optimizer_budget_operator_calls[]==actual
    @test ledger.scalar_loss_calls==1 && ledger.objective_attempts==2
    @test CO.optimizer_evaluations(ledger,dataset)==1
end

@testset "Full optimizer branches honor a shared installed physical ceiling" begin
    SR=MySRCore.SymbolicRegression;CO=SR.ConstantOptimizationModule
    X=reshape(collect(range(0.2,1.2;length=24)),1,:)
    dataset=SR.Dataset(X,1.4.*exp.(-0.7.*vec(X)).+0.1)
    options=SR.Options(binary_operators=(+,*),unary_operators=(exp,),
        optimizer_algorithm="FrontierLeastSquaresBFGS",optimizer_iterations=16,
        optimizer_f_calls_limit=256,optimizer_nrestarts=2,
        default_plugins=(),deterministic=true)
    expression=SR.parse_expression("0.4*exp(0.3*x1)+0.2";
        operators=options.operators,variable_names=["x1"],node_type=SR.Node{Float64,2})
    for limit in (0,1,3,10)
        member=SR.PopMember(dataset,copy(expression),options;deterministic=true)
        ledger=CO.OptimizerCallLedger();ledger.physical_call_limit=limit
        denied=false
        try
            CO._optimize_constants_unstabilized(dataset,member,options;rng=MersenneTwister(31),call_ledger=ledger)
        catch error
            @test error isa CO.OptimizerWorkLimitReached
            denied=true
        end
        @test denied
        @test CO._optimizer_physical_work(ledger)==limit
        @test ledger.physical_work_complete
    end
end
