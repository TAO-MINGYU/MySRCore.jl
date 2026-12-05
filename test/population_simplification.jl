@testset "Population simplification keeps full-data truth" begin
    SR = MySRCore.SymbolicRegression
    SI = SR.SingleIterationModule
    LF = SR.LossFunctionsModule
    parse_tree(text, options) = SR.parse_expression(text;
        operators=options.operators, variable_names=["x1"],
        node_type=SR.Node{Float64,2})
    make_options(; kws...) = SR.Options(; binary_operators=(+, -, *),
        unary_operators=(), default_plugins=(), deterministic=true,
        should_simplify=true, should_optimize_constants=false, kws...)
    dataset = SR.Dataset(reshape([1.0, 2.0, 3.0], 1, :), [1.0, 2.0, 3.0])
    for optimize in (false, true), text in ("x1 + 0.0", "(x1 + 2.0) + 3.0")
        options = make_options(; parsimony=0.25, optimizer_probability=0.0)
        options = optimize ? make_options(; parsimony=0.25,
            should_optimize_constants=true, optimizer_probability=0.0) : options
        member = SR.PopMember(dataset, parse_tree(text, options), options;
            deterministic=true)
        before_complexity = SR.compute_complexity(member, options)
        pop, reported = SI.optimize_and_simplify_population(dataset,
            SR.Population([member]), options, options.maxsize, nothing;
            rng=MersenneTwister(3))
        after = only(pop.members)
        @test SR.compute_complexity(after, options) < before_complexity
        @test (after.cost, after.loss) == LF.eval_cost(dataset, after, options)
        @test reported == 1.0
    end

    # Reassociation can worsen predictions even when it reduces complexity.
    options = make_options(; parsimony=0.0)
    rounded = SR.Dataset(dataset.X, [0.0, 2.0, 4.0])
    member = SR.PopMember(rounded,
        parse_tree("(x1 + 1.0e16) + (-1.0e16)", options), options;
        deterministic=true)
    original = copy(member.tree)
    @test member.loss == 0.0
    pop, reported = SI.optimize_and_simplify_population(rounded,
        SR.Population([member]), options, options.maxsize, nothing;
        rng=MersenneTwister(4))
    @test only(pop.members).tree == original
    @test (member.cost, member.loss) == LF.eval_cost(rounded, member, options)
    @test reported == 1.0

    # The same rewrite is accepted when its actual rounded predictions improve.
    member = SR.PopMember(dataset,
        parse_tree("(x1 + 1.0e16) + (-1.0e16)", options), options;
        deterministic=true)
    @test member.loss > 0.0
    pop, reported = SI.optimize_and_simplify_population(dataset,
        SR.Population([member]), options, options.maxsize, nothing;
        rng=MersenneTwister(4))
    @test member.loss == 0.0
    @test (member.cost, member.loss) == LF.eval_cost(dataset, member, options)
    @test reported == 1.0

    # Unchanged expressions incur no extra truth calls or random draws.
    calls = Ref(0)
    objective = function (tree, data, opts)
        calls[] += 1
        prediction, complete = SR.eval_tree_array(tree, data.X, opts)
        complete || return Inf
        sum(abs2, prediction .- data.y) / data.n
    end
    options = make_options(; loss_function=objective, parsimony=0.25)
    for (text, expected_calls) in (("x1", 0), ("x1 + 0.0", 2))
        member = SR.PopMember(dataset, parse_tree(text, options), options;
            deterministic=true)
        calls[] = 0
        rng = MersenneTwister(5)
        reference_rng = copy(rng)
        rand(reference_rng, 1) # Existing per-member optimization draw.
        pop, reported = SI.optimize_and_simplify_population(dataset,
            SR.Population([member]), options, options.maxsize, nothing; rng)
        @test calls[] == expected_calls
        @test reported == expected_calls
        @test rand(rng) == rand(reference_rng)
        @test (member.cost, member.loss) == LF.eval_cost(dataset, member, options)
    end

    # Constant optimization adds its own work to the simplification work.
    options = make_options(; loss_function=objective, parsimony=0.25,
        should_optimize_constants=true, optimizer_probability=1.0,
        optimizer_nrestarts=0)
    member = SR.PopMember(dataset, parse_tree("(x1 + 2.0) + 3.0", options), options;
        deterministic=true)
    reference_member = SR.PopMember(dataset, parse_tree("x1 + 5.0", options), options;
        deterministic=true)
    reference_rng = MersenneTwister(7)
    rand(reference_rng, 1)
    optimized, optimizer_evals = SR.optimize_constants(dataset, reference_member, options;
        rng=reference_rng)
    pop, reported = SI.optimize_and_simplify_population(dataset,
        SR.Population([member]), options, options.maxsize, nothing;
        rng=MersenneTwister(7))
    @test reported == 2.0 + optimizer_evals
    @test member.loss == optimized.loss
    @test (member.cost, member.loss) == LF.eval_cost(dataset, member, options)

    # Existing batch replay already binds all final scores to full-data truth.
    options = make_options(; batching=true, batch_size=2, parsimony=0.25)
    member = SR.PopMember(dataset, parse_tree("x1 + 0.0", options), options;
        deterministic=true)
    pop, reported = SI.optimize_and_simplify_population(dataset,
        SR.Population([member]), options, options.maxsize, nothing;
        rng=MersenneTwister(6))
    @test (member.cost, member.loss) == LF.eval_cost(dataset, member, options)
    @test reported == 1.0
end

@testset "Iteration batches retain a positive-weight objective" begin
    SR = MySRCore.SymbolicRegression
    SI = SR.SingleIterationModule
    X = reshape(collect(1.0:32.0), 1, :)
    sparse = SR.Dataset(X, collect(1.0:32.0); weights=vcat([1.0], zeros(31)))
    for policy in (:tournament, :epsilon_lexicase)
        options = SR.Options(; binary_operators=(+,), unary_operators=(),
            default_plugins=(), parent_selection=policy, batching=true, batch_size=2)
        tree = SR.parse_expression("x1"; operators=options.operators,
            variable_names=["x1"], node_type=SR.Node{Float64,2})
        for seed in 1:64
            subset = SI._iteration_dataset(sparse, options, MersenneTwister(seed))
            @test sum(subset.weights) > 0
            @test SR.LossFunctionsModule.eval_loss(tree, subset, options) == 0.0
        end
        # No extra RNG draws or changed sample for ordinary nonempty objectives.
        for weights in (nothing, ones(32)), seed in 1:8
            dataset = SR.Dataset(X, collect(1.0:32.0); weights)
            rng, reference = MersenneTwister(seed), MersenneTwister(seed)
            expected = if policy === :epsilon_lexicase
                SI.sample(reference, 1:32, 2; replace=false)
            else
                rand(reference, 1:32, 2)
            end
            subset = SI._iteration_dataset(dataset, options, rng)
            @test SR.CoreModule.get_indices(subset) == expected
            @test rand(rng) == rand(reference)
        end
    end
end
