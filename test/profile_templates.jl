@testset "Local feature affinity in templates without AFE or feature bans" begin
    SR = MySRCore.SymbolicRegression
    structure=SR.TemplateStructure{(:f,)}(((;f),(x,y,z))->f(z,x);num_features=(;f=2))
    affinity=[1.0 2 3;4 5 6;7 8 9]
    base=SR.Options(;binary_operators=(+,*),unary_operators=(),populations=1,
        expression_spec=SR.TemplateExpressionSpec(;structure),
        population_profiles=[SR.IslandProfile(name=:user,feature_affinity=affinity)],
        population_size=8,tournament_selection_n=3,ncycles_per_iteration=3,
        should_optimize_constants=false,save_to_file=false,default_plugins=(),seed=530)
    options=SR.profiled_options(base,1)
    inner=SR.ComposableExpression(SR.Node(Float64;feature=1);operators=base.operators)
    ex=SR.TemplateExpression((;f=inner);structure,operators=base.operators,variable_names=["x","y","z"])
    local_options=SR.MutationFunctionsModule.get_options_for_mutation(ex,:f,options)
    @test local_options.feature_affinity==affinity[[3,1],[3,1]]
    rng=MersenneTwister(530);X=randn(rng,3,32);y=X[3,:].+X[1,:]
    data=SR.Dataset(X,y;variable_names=["x","y","z"])
    for _ in 1:20
        candidate=SR.MutationFunctionsModule.mutate_feature(copy(ex),3,rng;options,dataset=data)
        @test SR.check_constraints(candidate,data,options,30)
    end
    pop,hof=SR.equation_search(X,y;options=base,niterations=1,parallelism=:serial,
        return_state=true,progress=false,verbosity=0)
    @test any(hof.exists)
end

@testset "Empirical parameter indexing retains valid template candidates" begin
    SR = MySRCore.SymbolicRegression
    structure = SR.TemplateStructure{(:f,), (:p,)}(
        ((; f), (; p), (x1, x2, class)) -> p[class] * x1^2 + f(x2);
        num_features=(; f=1), num_parameters=(; p=3),
    )
    options = SR.Options(; binary_operators=(+, -, *, /), unary_operators=(),
        expression_spec=SR.TemplateExpressionSpec(; structure), maxsize=10,
        default_plugins=(), save_to_file=false)
    inner = SR.ComposableExpression(SR.Node(Float32; feature=1);
        operators=options.operators)
    expression = SR.TemplateExpression((; f=inner); structure,
        operators=options.operators, parameters=(; p=Float32[0.5, 1, 2]))
    X = Float32[0.3 0.4 -0.8; 0.2 -0.4 0.6; 1 2 3]
    y = Float32[0.5, 1, 2] .* X[1, :].^2 + X[2, :]
    dataset = SR.Dataset(X, y; variable_names=["x1", "x2", "class"])
    prediction, valid = SR.eval_tree_array(expression, X, options.operators)
    @test valid
    @test prediction ≈ y
    @test SR.check_constraints(expression, dataset, options, 10)
    @test !SR.check_constraints(expression, dataset, options, 0)
    invalid_inner = SR.ComposableExpression(SR.Node(Float32; feature=2);
        operators=options.operators)
    invalid_expression = SR.TemplateExpression((; f=invalid_inner); structure,
        operators=options.operators, parameters=(; p=Float32[0.5, 1, 2]))
    @test !SR.check_constraints(invalid_expression, dataset, options, 10)
end

@testset "Template subexpressions share declared input columns" begin
    SR = MySRCore.SymbolicRegression
    structure = SR.TemplateStructure{(:f, :g)}(
        ((; f, g), (x1, x2, x3, y)) -> f(x1, x2, x3) + g(x1, x2, x3) + y;
        num_features=(; f=3, g=3),
    )
    options = SR.Options(; binary_operators=(+,), unary_operators=())
    f = SR.ComposableExpression(SR.Node(Float64; feature=1); operators=options.operators)
    g = SR.ComposableExpression(SR.Node(Float64; feature=2); operators=options.operators)
    expression = SR.TemplateExpression(
        (; f, g); structure, operators=options.operators,
        variable_names=["x1", "x2", "x3", "y"],
    )
    X = reshape(collect(1.0:32.0), 4, 8)
    prediction, valid = SR.eval_tree_array(expression, X, options.operators)
    @test valid
    @test prediction == X[1, :] + X[2, :] + X[4, :]
    @test_throws DimensionMismatch SR.eval_tree_array(expression, X[1:3, :], options.operators)
    unnamed = SR.TemplateExpression((; f, g); structure, operators=options.operators)
    unnamed_prediction, unnamed_valid = SR.eval_tree_array(unnamed, X, options.operators)
    @test unnamed_valid
    @test unnamed_prediction == prediction
end
