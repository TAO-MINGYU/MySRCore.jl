using MySRCore, Test, Random

@testset "Conditional affine blocks preserve mixed expression algebra" begin
    SR = MySRCore.SymbolicRegression
    CO = SR.ConstantOptimizationModule
    options = SR.Options(binary_operators=(+, -, *, /), unary_operators=(sin, exp, log),
        optimizer_algorithm="LeastSquaresBFGS", default_plugins=())
    for (text, expected) in [
        ("0.1*sin(0.2*x1)+0.3", [1,3]),
        ("(0.1*x1+0.2)/(x2+0.3)", [1,2]),
        ("0.1*exp(0.2*x1)+0.3*x2+0.4", [1,3,4]),
        ("0.1*sin(0.2*x1+0.3*x2)+0.4", [1,4]),
        ("0.1*sin(0.2*x1)+0.3*sin(0.4*x2)+0.5", [1,3,5]),
        ("sin(0.1*x1)+0.2", [2]),
        ("sin(0.1*x1+0.2)", Int[]),
        ("0.1*x1+0.2", [1,2]),
    ]
        tree = SR.parse_expression(text; operators=options.operators,
            variable_names=["x1","x2"], node_type=SR.Node{Float64,2})
        values, refs = SR.get_scalar_constants(tree)
        block = CO._affine_constant_block(SR.get_tree(tree), refs, options)
        @test block == expected
        # Independent superposition check of the structurally admitted block.
        X = [0.3 0.7 1.1; 0.4 1.2 2.0]
        evaluate(v) = begin
            SR.set_scalar_constants!(tree,v,refs)
            first(SR.eval_tree_array(tree,X,options))
        end
        a, b = copy(values), copy(values)
        a[block] .= 0.7
        b[block] .= -0.4
        midpoint = copy(values)
        midpoint[block] .= (a[block] .+ b[block]) ./ 2
        @test evaluate(midpoint) ≈ (evaluate(a) .+ evaluate(b)) ./ 2
    end
end

@testset "Multiple nonlinear coordinates preserve training recovery and native limits" begin
    SR = MySRCore.SymbolicRegression
    CO = SR.ConstantOptimizationModule
    rng = MersenneTwister(9052)
    X = 0.1 .+ 2.8 .* rand(rng,2,80)
    clean = 1.8 .* sin.(1.6 .* X[1,:]) .+ 1.2 .* sin.(0.95 .* X[2,:]) .+ 0.24
    for weighted in (false,true), limit in (20,80,256,512)
        y = copy(clean)
        weights = weighted ? [i % 9 == 0 ? 0.0 : 0.3 + i % 4 for i in 1:80] : nothing
        weighted && (y[9:9:end] .+= 30)
        data = SR.Dataset(X,y;weights)
        options = SR.Options(binary_operators=(+, -, *, /),unary_operators=(sin,),
            optimizer_algorithm="LeastSquaresBFGS",default_plugins=(),deterministic=true,
            optimizer_iterations=24,optimizer_f_calls_limit=limit,optimizer_nrestarts=0)
        tree = SR.parse_expression("0.02*sin(0.06*x1)+0.01*sin(0.09*x2)+150.0";
            operators=options.operators,variable_names=["x1","x2"],node_type=SR.Node{Float64,2})
        member = SR.PopMember(data,tree,options;deterministic=true)
        baseline = member.loss
        ledger = CO.OptimizerCallLedger()
        supplied = MersenneTwister(91)
        before_rng = copy(supplied)
        result, work = CO.optimize_constants(data,member,options;rng=supplied,call_ledger=ledger)
        actual = ledger.scalar_loss_calls + ledger.linear_basis_tree_calls + ledger.residual_tree_calls
        @test isfinite(result.loss) && result.loss <= baseline
        @test actual <= limit
        @test work == actual
        @test rand(supplied,UInt64,8) == rand(before_rng,UInt64,8)
        if limit == 512
            prediction, valid = SR.eval_tree_array(result.tree,X,options)
            @test valid
            @test prediction ≈ clean atol=1e-7 rtol=1e-7
        end
    end
end

@testset "Rectangular profile geometry supplies bounded independent directions" begin
    CO = MySRCore.SymbolicRegression.ConstantOptimizationModule
    decomposition = CO.svd([1.0 2.0 0.0; 2.0 3.0 1.0]; full=false)
    parameters = Float32[0.2,1.5,-2.0]
    before = copy(parameters)
    vectors = copy(decomposition.V)
    directions = CO._profile_exploration_directions(decomposition,[1.0,2.0,3.0],parameters,[1,2,3])
    @test length(directions) == 2
    @test all(d -> all(isfinite,d) && maximum(abs(d[j])/max(1.0,abs(before[j])) for j in 1:3) ≈ 1.0, directions)
    @test parameters == before
    @test decomposition.V == vectors
end

@testset "A coupled profile can escape stagnation after initial progress" begin
    SR = MySRCore.SymbolicRegression
    CO = SR.ConstantOptimizationModule
    X = 0.1 .+ 2.9 .* rand(MersenneTwister(43197),2,80)
    clean = 2.5 .* sin.(1.4 .* X[1,:] .+ 0.65 .* X[2,:]) .+ 0.18
    for weighted in (false,true)
        y = copy(clean)
        weights = weighted ? [i % 9 == 0 ? 0.0 : 0.3 + i % 4 for i in 1:80] : nothing
        weighted && (y[9:9:end] .+= 30)
        data = SR.Dataset(X,y;weights)
        options = SR.Options(binary_operators=(+, -, *, /),unary_operators=(sin,),
            optimizer_algorithm="LeastSquaresBFGS",default_plugins=(),deterministic=true,
            optimizer_iterations=16,optimizer_f_calls_limit=256,optimizer_nrestarts=0)
        tree = SR.parse_expression("0.02*sin(0.06*x1+0.04*x2)+100.0";
            operators=options.operators,variable_names=["x1","x2"],node_type=SR.Node{Float64,2})
        member = SR.PopMember(data,tree,options;deterministic=true)
        ledger = CO.OptimizerCallLedger()
        supplied = MersenneTwister(91)
        before_rng = copy(supplied)
        result, work = CO.optimize_constants(data,member,options;rng=supplied,call_ledger=ledger)
        prediction, valid = SR.eval_tree_array(result.tree,X,options)
        actual = ledger.scalar_loss_calls + ledger.linear_basis_tree_calls + ledger.residual_tree_calls
        @test valid
        @test prediction ≈ clean atol=1e-7 rtol=1e-7
        @test actual <= 256
        @test work == actual
        @test ledger.linear_basis_tree_calls > 0
        @test rand(supplied,UInt64,8) == rand(before_rng,UInt64,8)
    end
end

@testset "A stalled nonlinear profile retains oscillatory recovery" begin
    SR = MySRCore.SymbolicRegression
    CO = SR.ConstantOptimizationModule
    rng = MersenneTwister(2026101801)
    X = vcat(reshape(0.15 .+ 2.7 .* rand(rng,64),1,:),
             reshape(0.3 .+ 1.8 .* rand(rng,64),1,:))
    for weighted in (false,true)
        y = 4.3 .* sin.(1.75 .* X[1,:]) .+ 0.02
        weights = weighted ? [i % 7 == 0 ? 0.0 : 0.2 + i % 5 for i in 1:64] : nothing
        weighted && (y[7:7:end] .+= 20)
        data = SR.Dataset(X,y;weights)
        options = SR.Options(binary_operators=(+, -, *, /),unary_operators=(sin,exp,log),
            optimizer_algorithm="LeastSquaresBFGS",default_plugins=(),deterministic=true,
            optimizer_iterations=16,optimizer_f_calls_limit=256,optimizer_nrestarts=0)
        tree = SR.parse_expression("0.01*sin(0.07*x1)+200.0";
            operators=options.operators,variable_names=["x1","x2"],node_type=SR.Node{Float64,2})
        member = SR.PopMember(data,tree,options;deterministic=true)
        ledger = CO.OptimizerCallLedger()
        supplied = MersenneTwister(73)
        before_rng = copy(supplied)
        result, work = CO.optimize_constants(data,member,options;rng=supplied,call_ledger=ledger)
        prediction, valid = SR.eval_tree_array(result.tree,X,options)
        @test valid
        @test prediction ≈ 4.3 .* sin.(1.75 .* X[1,:]) .+ 0.02 atol=1e-7 rtol=1e-7
        @test ledger.scalar_loss_calls + ledger.linear_basis_tree_calls + ledger.residual_tree_calls <= 256
        @test rand(supplied,UInt64,8) == rand(before_rng,UInt64,8)
    end
end

@testset "Conditional initialization respects weights, batches and work limits" begin
    SR = MySRCore.SymbolicRegression
    CO = SR.ConstantOptimizationModule
    for T in (Float32,Float64), weighted in (false,true), batched in (false,true)
        X = reshape(T.(range(0.15,2.85;length=48)),1,:)
        y = T(2.7) .* exp.(-T(1.4) .* vec(X)) .+ T(0.35)
        weights = weighted ? T.([i % 7 == 0 ? 0 : 1 + i % 3 for i in 1:48]) : nothing
        weighted && (y[7:7:end] .+= T(20))
        data = SR.Dataset(X,y;weights)
        batched && (data = SR.batch(data,collect(1:2:48)))
        for limit in (12,32,256)
            options = SR.Options(binary_operators=(+, -, *, /),unary_operators=(exp,),
                optimizer_algorithm="LeastSquaresBFGS",default_plugins=(),deterministic=true,
                optimizer_iterations=16,optimizer_f_calls_limit=limit,optimizer_nrestarts=0)
            tree = SR.parse_expression("0.01*exp(-0.03*x1)+200.0";
                operators=options.operators,variable_names=["x1"],node_type=SR.Node{T,2})
            member = SR.PopMember(data,tree,options;deterministic=true)
            before = member.loss
            ledger = CO.OptimizerCallLedger()
            result, work = CO.optimize_constants(data,member,options;
                rng=MersenneTwister(73),call_ledger=ledger)
            @test isfinite(result.loss) && result.loss <= before
            @test ledger.linear_basis_tree_calls > 0
            actual = ledger.scalar_loss_calls + ledger.linear_basis_tree_calls + ledger.residual_tree_calls
            @test actual <= limit
            @test work == actual * SR.CoreModule.dataset_fraction(data)
            @test ledger.optimizer_reported_f_calls == 0
            if limit == 256
                clean = T(2.7) .* exp.(-T(1.4) .* vec(data.X)) .+ T(0.35)
                prediction, valid = SR.eval_tree_array(result.tree,data.X,options)
                @test valid
                @test prediction ≈ clean atol=(T===Float32 ? 2e-3 : 1e-7) rtol=(T===Float32 ? 2e-3 : 1e-7)
            end
        end
    end
end
