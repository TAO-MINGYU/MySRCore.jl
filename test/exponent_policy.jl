module ExponentPolicyTests

using Test, MySRCore, Random
const DE = MySRCore.SymbolicRegression.InterfaceDynamicExpressionsModule.DE
const get_tree = DE.get_tree
const get_child = DE.get_child

const SR = MySRCore.SymbolicRegression
const EP = SR.CoreModule.ExponentPolicyModule
const MF = SR.MutationFunctionsModule
const CO = SR.ConstantOptimizationModule

function options_for(mode; kws...)
    return Options(;
        binary_operators=[+, *, ^], exponent_mode=mode,
        default_plugins=(), populations=1, population_size=8,
        tournament_selection_n=2, ncycles_per_iteration=2,
        maxsize=20, deterministic=true, seed=72, save_to_file=false,
        kws...,
    )
end

@testset "Exponent restrictions in templates, shared constants, and profiles" begin
    options = options_for(:rational; optimizer_nrestarts=0)
    x = collect(range(0.25, 2.0; length=24))
    data = Dataset(reshape(x, 1, :), 1.7 .* x .^ (1/3) .+ 0.4; variable_names=["x"])
    inner = ComposableExpression(
        Node(; op=2, children=(Node(; val=0.8),
            Node(; op=3, children=(Node(Float64; feature=1), Node(; val=1/3)))));
        operators=options.operators, variable_names=["x"],
    )
    structure = TemplateStructure{(:f,), (:p,)}(
        ((; f), (; p), (x,)) -> f(x) + p[1];
        num_features=(; f=1), num_parameters=(; p=1),
    )
    options = options_for(:rational; optimizer_nrestarts=0,
        expression_spec=TemplateExpressionSpec(; structure))
    ex = TemplateExpression((; f=inner); structure, operators=options.operators,
                            variable_names=["x"], parameters=(; p=[0.1]))
    member = PopMember(data, ex, options; deterministic=true)
    signature = EP.exponent_signature(member.tree, options)
    parameters, refs = CO.get_search_parameters(member.tree, options)
    @test length(parameters) == 2
    member, _ = CO.optimize_constants(data, member, options; rng=MersenneTwister(11))
    @test member.loss < 1e-8
    @test EP.exponent_signature(member.tree, options) == signature

    # A power in the fixed combiner uses the enriched template operator table.
    leaf = ComposableExpression(Node(Float64; feature=1); operators=options.operators, variable_names=["x"])
    combined_structure = TemplateStructure{(:f,), (:p,)}(
        ((; f), (; p), (x,)) -> p[2] * f(x)^p[1] + p[3];
        num_features=(; f=1), num_parameters=(; p=3),
    )
    options = options_for(:rational; optimizer_nrestarts=0,
        expression_spec=TemplateExpressionSpec(; structure=combined_structure))
    combined = TemplateExpression((; f=leaf); structure=combined_structure,
        operators=options.operators, variable_names=["x"], parameters=(; p=[1/3, 0.8, 0.1]))
    @test EP.check_exponents(combined, options)
    member = PopMember(data, combined, options; deterministic=true)
    signature = EP.exponent_signature(member.tree, options)
    parameters, refs = CO.get_search_parameters(member.tree, options)
    @test length(parameters) == 2
    member, _ = CO.optimize_constants(data, member, options; rng=MersenneTwister(12))
    @test member.loss < 1e-8
    @test EP.exponent_signature(member.tree, options) == signature
    @test !EP.check_exponents(combined, options_for(:integer))

    profiled = SR.profiled_options(options, SR.IslandProfile(; name=:test))
    @test EP.exponent_policy(profiled) == options.exponent_policy
    @test EP.check_exponents(ex, profiled)
    @test CO.get_search_parameters(ex, profiled)[1] == CO.get_search_parameters(ex, options)[1]

    graph_options = options_for(:integer; node_type=GraphNode)
    shared = GraphNode(; val=2.0)
    graph = GraphNode(; op=2, children=(shared,
        GraphNode(; op=3, children=(GraphNode(Float64; feature=1), shared))))
    graph_ex = Expression(graph; operators=graph_options.operators)
    parameters, _ = CO.get_search_parameters(graph_ex, graph_options)
    @test isempty(parameters)
    @test EP.check_exponents(graph_ex, graph_options)
end

function independently_legal(tree, mode, ::Type{T}) where {T}
    domain = Set(T(p // q) for q in 1:(mode === :integer ? 1 : 8)
                 for p in (-4q):(4q)
                 if gcd(abs(p), q) == 1 && (mode !== :fractional || q > 1))
    return all(get_tree(tree)) do node
        node.degree == 2 && node.op == 3 || return true
        rhs = get_child(node, 2)
        rhs.degree == 0 && rhs.constant && rhs.val in domain
    end
end

@testset "Exponent policy domains and validation" begin
    @test EP.exponent_policy(Options()) === nothing
    for (mode, count) in ((:integer, 9), (:fractional, 168), (:rational, 177))
        options = options_for(mode)
        @test length(options.exponent_policy.candidates) == count
        for T in (Float32, Float64)
            @test EP.validate_exponent_precision(options, T) === nothing
        end
    end
    @test_throws ArgumentError Options(exponent_mode=:integer)
    @test_throws ArgumentError options_for(:other)
    @test_throws ArgumentError options_for(:fractional; exponent_max_denominator=1)
    @test_throws ArgumentError options_for(:integer; exponent_max_denominator=2)
    @test_throws ArgumentError options_for(:rational; exponent_range=(2, 1))
    @test_throws ArgumentError options_for(:rational; exponent_range=(0, Inf))
    @test_throws ArgumentError options_for(:rational; exponent_max_denominator=true)
    @test_throws ArgumentError options_for(nothing; exponent_range=(-1, 1))
    @test_throws ArgumentError EP.validate_exponent_precision(options_for(:integer), ComplexF64)
end

@testset "Exponent generation and mutation invariants (30000 cases)" begin
    for mode in (:integer, :fractional, :rational), T in (Float32, Float64)
        options = options_for(mode)
        rng = MersenneTwister(240)
        for _ in 1:5000
            tree = MF.gen_random_tree(5, options, 2, T, rng)
            MF.mutate_constant(tree, 1.0, options, SR.ConstantMutation(), rng)
            MF.mutate_operator(tree, options, rng)
            @test independently_legal(tree, mode, T)
        end
    end
end

@testset "Exponent isolation during coefficient fitting" begin
    for (mode, exponent, negative_base) in ((:integer, 2.0, true), (:fractional, 1.5, false), (:rational, 1/3, false))
        options = options_for(mode; optimizer_nrestarts=0)
        x = collect(range(negative_base ? -2.0 : 0.25, negative_base ? -0.25 : 2.0; length=32))
        y = @. 1.7 * x^exponent + 0.4
        data = Dataset(reshape(x, 1, :), y)
        tree = Node(; op=1, children=(
            Node(; op=2, children=(Node(; val=0.8),
                Node(; op=3, children=(Node(Float64; feature=1), Node(; val=exponent))))),
            Node(; val=0.1),
        ))
        member = PopMember(data, tree, options; deterministic=true)
        values, refs = CO.get_search_parameters(member.tree, options)
        @test length(values) == 2
        signature = EP.exponent_signature(member.tree, options)
        member, evaluations = CO.optimize_constants(data, member, options; rng=MersenneTwister(8))
        @test member.loss < 1e-8
        @test evaluations > 0
        @test EP.exponent_signature(member.tree, options) == signature
        @test independently_legal(member.tree, mode, Float64)
    end
end

@testset "Exponent seed normalization and retained survival" begin
    X = reshape(collect(range(0.25, 2.0; length=16)), 1, :)
    y = 1.7 .* vec(X) .^ 1.5 .+ 0.4
    for mode in (:integer, :fractional, :rational),
        strategy in (:regularized_evolution, :age_fitness_pareto), cross in (0.0, 1.0)
        options = options_for(mode; survival_strategy=strategy, crossover_probability=cross)
        guess = mode === :integer ? "1.7*x1^2 + 0.4" : "1.7*x1^(3/2) + 0.4"
        pops, hof = equation_search(
            X, y; options, guesses=[guess], niterations=2,
            return_state=true, parallelism=:serial, verbosity=0, progress=false,
        )
        @test any(hof.exists)
        @test all(m -> independently_legal(m.tree, mode, Float64), hof.members[hof.exists])
        @test all(m -> independently_legal(m.tree, mode, Float64), only(only(pops)).members)
    end
    options = options_for(:integer)
    @test_throws r"exponent policy" equation_search(
        X, y; options, guesses=["x1^1.5"], niterations=0,
        parallelism=:serial, verbosity=0, progress=false,
    )
    @test_throws r"exponent policy" equation_search(
        X, y; options, guesses=["x1^x1"], niterations=0,
        parallelism=:serial, verbosity=0, progress=false,
    )
end

@testset "Fixed exponents with zero/one parameters and configured AD" begin
    x = collect(range(-2.0, -0.25; length=24))
    options = options_for(:integer; optimizer_nrestarts=0, autodiff_backend=:Enzyme)
    for coefficient in (false, true)
        tree = Node(; op=3, children=(Node(Float64; feature=1), Node(; val=2.0)))
        coefficient && (tree = Node(; op=2, children=(Node(; val=0.6), tree)))
        data = Dataset(reshape(x, 1, :), (coefficient ? 1.7 : 1.0) .* x .^ 2)
        member = PopMember(data, tree, options; deterministic=true)
        @test length(first(CO.get_search_parameters(member.tree, options))) == Int(coefficient)
        signature = EP.exponent_signature(member.tree, options)
        result, count = CO.optimize_constants(data, member, options; rng=MersenneTwister(34))
        @test result.loss < 1e-8
        @test EP.exponent_signature(result.tree, options) == signature
        @test coefficient ? count > 0 : count == 0
    end
end

@testset "Template initialization, exact display, and RNN seeds" begin
    x = collect(range(0.5, 2.0; length=12))
    data = Dataset(reshape(x, 1, :), x .^ (1/3); variable_names=["x"])
    structure = TemplateStructure{(:f,), (:p,)}(
        ((; f), (; p), (x,)) -> f(x)^p[1];
        num_features=(; f=1), num_parameters=(; p=1),
    )
    spec = TemplateExpressionSpec(; structure)
    options = options_for(:rational; expression_spec=spec, should_optimize_constants=false,
        rnn_gpsr_seeding=true, rnn_gpsr_candidate_count=8, rnn_gpsr_proposal_count=4,
        rnn_gpsr_populations=1, rnn_gpsr_population_size=4, rnn_gpsr_niterations=1,
        rnn_gpsr_ncycles_per_iteration=1, rnn_gpsr_rounds=1,
        rnn_gpsr_quality_gate=false, rnn_gpsr_maxsize=6)
    for seed in 1:20
        ex = SR.PopulationModule._init_tree(data, options, 3, 1, Float64, (), MersenneTwister(seed))
        @test EP.check_exponents(ex, options)
    end
    inner = SR.ComposableExpression(Node(; op=3, children=(Node(Float64; feature=1), Node(; val=1/3)));
        operators=options.operators)
    ex = TemplateExpression((; f=inner); structure, parameters=(; p=[2.0]), operators=options.operators)
    @test occursin("(1/3)", string(SR.string_tree(ex, options)))
    @test occursin("(1/3)", string(SR.string_tree(ex, options; pretty=true)))
    observed = Ref(0)
    generator(sequences, costs, arities, count, max_length, seed) = begin
        observed[] += 1
        @test length(sequences) == length(costs)
        @test all(seq -> all(token -> 1 <= token <= length(arities), seq), sequences)
        [Int[5, 2, 1], Int[2]]
    end
    PS = SR.PopulationSeedingModule
    pool, evaluations = PS.build_rnn_gpsr_seed_pool(data, options, (); rnn_generator=generator)
    @test observed[] == 1
    @test evaluations > 0
    @test !isempty(pool)
    @test all(m -> EP.check_exponents(m.tree, options), pool)
end

@testset "Dimensional generation and refinement preserve the power domain" begin
    x = collect(range(0.5, 2.0; length=12))
    X = reshape(x, 1, :)
    data = Dataset(X, x .^ 2; variable_names=["x"],
        X_dimensions=[[1, 0, 0, 0, 0, 0, 0]], y_dimensions=[2, 0, 0, 0, 0, 0, 0])
    options = options_for(:integer; formula_type=:theoretical, child_refinement=:safe)
    for seed in 1:12
        tree = SR.gen_random_tree_dimensional(data, options, 3, 1, Float64, MersenneTwister(seed))
        @test tree !== nothing
        @test EP.check_exponents(tree, options)
        @test SR.infer_dimension_static(tree, data, options).valid
    end
    tree = Node(; op=3, children=(Node(Float64; feature=1), Node(; val=2.0)))
    ex = SR.create_expression(tree, options, data)
    display = SR.string_tree(ex, options; pretty=true, X_sym_dimensions=data.X_sym_dimensions,
                             y_sym_dimensions=data.y_sym_dimensions)
    @test occursin("2", display)
    member = PopMember(data, ex, options; deterministic=true)
    child, _ = SR.refine_child(data, member, ex, member.cost, member.loss, options;
                              complexity=SR.compute_complexity(ex, options), rng=MersenneTwister(9))
    @test EP.check_exponents(child.tree, options)
    hof = SR.HallOfFame(options, data)
    SR.HallOfFameModule.update_hall_of_fame!(hof, member, data, options)
    result = SR.finalize_search(hof, data; options,
        library=SR.FinalRefinementLibrary(["x^1.5", "x^2", "x"]),
        refinement=SR.FinalRefinementOptions(max_evals=10, max_rounds=1, beam_width=2),
        rng=MersenneTwister(9))
    @test all(m -> EP.check_exponents(m.tree, options), result.hall_of_fame.members[result.hall_of_fame.exists])
end

# An integration can expose reordered/opaque parameter handles. The optimizer
# must use its setter and preserve the exponent through that public hook.
struct HookOptions{O} <: SR.AbstractOptions
    base::O
end
Base.getproperty(options::HookOptions, key::Symbol) =
    key === :base ? getfield(options, :base) : getproperty(getfield(options, :base), key)
EP.exponent_policy(options::HookOptions) = EP.exponent_policy(options.base)
function CO.get_optimizable_parameters(ex::Expression, options::HookOptions)
    parameters, refs = DE.get_scalar_constants(ex)
    return reverse(parameters), (; exponent_test_raw=refs)
end
function CO.set_optimizable_parameters!(ex::Expression, parameters,
        refs::NamedTuple{(:exponent_test_raw,)})
    return DE.set_scalar_constants!(ex, reverse(parameters), refs.exponent_test_raw)
end
@testset "Opaque reordered coefficient hooks retain exponent identity" begin
    options = HookOptions(options_for(:integer; optimizer_nrestarts=0))
    x = collect(range(-2.0, -0.2; length=20))
    data = Dataset(reshape(x, 1, :), 1.7 .* x.^2)
    tree = Node(; op=2, children=(Node(; val=0.5),
        Node(; op=3, children=(Node(Float64; feature=1), Node(; val=2.0)))))
    member = PopMember(data, tree, options; deterministic=true)
    signature = EP.exponent_signature(member.tree, options)
    parameters, _ = CO.get_search_parameters(member.tree, options)
    @test parameters == [0.5]
    result, count = CO.optimize_constants(data, member, options; rng=MersenneTwister(11))
    @test count > 0
    @test result.loss < 1e-8
    @test EP.exponent_signature(result.tree, options) == signature
end

@testset "Exact exponent dimensions and precision collisions" begin
    for T in (Float32, Float64), restricted in (false, true)
        options = options_for(restricted ? :rational : nothing; formula_type=:theoretical)
        X = reshape(T[1, 2], 1, :)
        for exponent in (2, 1//3)
            data = Dataset(X, vec(X).^T(exponent);
                X_dimensions=[[1,0,0,0,0,0,0]], y_dimensions=[Float64(exponent),0,0,0,0,0,0])
            tree = Node(; op=3, children=(Node(T; feature=1), Node(; val=T(exponent))))
            # Unrestricted Float32 thirds retain their actual floating value;
            # the finite rational policy can recover exact dimensional identity.
            if restricted || T === Float64 || exponent == 2
                @test SR.infer_dimension_static(tree, data, options).valid
            end
        end
    end
    options = options_for(:rational; exponent_range=(999999, 999999.02), exponent_max_denominator=256)
    @test_throws r"precision" EP.validate_exponent_precision(options, Float32)
    @test EP.validate_exponent_precision(options, Float64) === nothing
    @test EP.exponent_policy(Options(binary_operators=[SR.pow], exponent_mode=:integer)) !== nothing
end

end
