using MySRCore, Test, Random
using LossFunctions: L1DistLoss
using MySRCore.SymbolicRegression: GraphNode
using MySRCore.SymbolicRegression.ChildOptimizationModule: ParametricNode

@testset "Child identity depends on active expression contents" begin
    SR = MySRCore.SymbolicRegression
    CH = SR.ChildOptimizationModule
    options = SR.Options(binary_operators=(+, *), unary_operators=(sin,),
        default_plugins=())
    dataset = SR.Dataset(reshape(collect(-2.0:2.0), 1, :), collect(-2.0:2.0))
    expression(node) = SR.create_expression(node, options, dataset)

    # The predictions are an independent witness that these inactive-field
    # differences do not describe changes to the represented expression.
    function check_same(a, b)
        ea, eb = expression(a), expression(b)
        pa, ca = SR.eval_tree_array(ea, dataset.X, options)
        pb, cb = SR.eval_tree_array(eb, dataset.X, options)
        @test ca && cb
        @test isequal(pa, pb)
        @test CH._same_expression(ea, eb)
        @test CH._same_expression(eb, ea)
    end
    for (a, b) in ((1.0, 9.0), (-0.0, 0.0), (NaN, Inf))
        left = SR.Node(Float64; feature=1)
        right = SR.Node(Float64; feature=1)
        setfield!(left, :val, a)
        setfield!(right, :val, b)
        check_same(left, right)
    end
    left = SR.Node(Float64; val=2.0)
    right = SR.Node(Float64; val=2.0)
    setfield!(left, :feature, UInt16(1))
    setfield!(right, :feature, UInt16(17))
    check_same(left, right)
    for degree in (1, 2)
        left = degree == 1 ? SR.Node(Float64; op=1, l=SR.Node(Float64; feature=1)) :
            SR.Node(Float64; op=1, l=SR.Node(Float64; feature=1), r=SR.Node(Float64; val=2.0))
        right = copy(left)
        setfield!(left, :val, NaN)
        setfield!(right, :val, Inf)
        setfield!(left, :feature, UInt16(3))
        setfield!(right, :feature, UInt16(7))
        setfield!(left, :constant, false)
        setfield!(right, :constant, true)
        check_same(left, right)
    end
    for make_node in (() -> GraphNode(Float64; feature=1),
                      () -> GraphNode(Float64; op=1, l=GraphNode(Float64; feature=1),
                                      r=GraphNode(Float64; val=2.0)))
        left, right = make_node(), make_node()
        setfield!(left, :val, NaN)
        setfield!(right, :val, Inf)
        check_same(left, right)
    end
    # The pinned DynamicExpressions version constructs parameter leaves by
    # setting their initialized kind/index fields, as its own tests do.
    function parameter_node(index)
        node = ParametricNode(Float64; val=0.0)
        node.constant = false
        node.is_parameter = true
        node.parameter = UInt16(index)
        return node
    end
    parameter1 = parameter_node(1)
    parameter1_copy = parameter_node(1)
    parameter2 = parameter_node(2)
    feature1 = ParametricNode(Float64; feature=1)
    feature1_copy = ParametricNode(Float64; feature=1)
    setfield!(parameter1, :feature, UInt16(1))
    setfield!(parameter1_copy, :feature, UInt16(9))
    setfield!(parameter2, :feature, UInt16(1))
    setfield!(feature1_copy, :parameter, UInt16(7))
    @test CH._same_node(parameter1, parameter1_copy)
    @test CH._same_node(feature1, feature1_copy)
    @test !CH._same_node(parameter1, parameter2)
    @test !CH._same_node(parameter1, feature1)
    @test !CH._same_node(feature1, parameter1)
    @test !CH._same_node(parameter1, SR.Node(Float64; feature=1))
    @test !CH._same_node(SR.Node(Float64; feature=1), parameter1)
    for (a, b) in (("x1", "x2"), ("1.0", "2.0"), ("-0.0", "0.0"),
                   ("x1 + 2.0", "x1 * 2.0"), ("x1 + 2.0", "x1 + 3.0"),
                   ("sin(x1)", "x1"))
        ea = SR.parse_expression(a; operators=options.operators,
            variable_names=["x1", "x2"], node_type=SR.Node{Float64,2})
        eb = SR.parse_expression(b; operators=options.operators,
            variable_names=["x1", "x2"], node_type=SR.Node{Float64,2})
        @test !CH._same_expression(ea, eb)
        @test !CH._same_expression(eb, ea)
    end

    calls = Ref(0)
    objective = function(tree, data, opt)
        calls[] += 1
        prediction, complete = SR.eval_tree_array(tree, data.X, opt)
        complete || return Inf
        return sum(abs2, prediction .- data.y) / data.n
    end
    opt = SR.Options(binary_operators=(+, *), unary_operators=(), default_plugins=(),
        loss_function=objective, loss_scale=:linear, parsimony=0.0,
        child_refinement=:safe, should_simplify=true, should_optimize_constants=false,
        deterministic=true)
    parse_tree(s) = SR.parse_expression(s; operators=opt.operators,
        variable_names=["x1"], node_type=SR.Node{Float64,2})
    counter = SR.UtilsModule.pseudo_time[]
    global_rng = copy(Random.default_rng())
    try
        parent = SR.PopMember(dataset, parse_tree("x1"), opt; deterministic=true)
        for seed in 1:20
            tree = parse_tree("x1 + 2.0")
            setfield!(SR.get_tree(tree), :val, Float64(seed))
            cost, loss = SR.LossFunctionsModule.eval_cost(dataset, tree, opt)
            calls[] = 0
            rng = MersenneTwister(seed)
            expected_rng = copy(rng)
            member, work = SR.refine_child(dataset, parent, tree, cost, loss, opt; rng)
            @test calls[] == 0
            @test work == 0.0
            @test CH._same_expression(member.tree, tree)
            @test rand(rng, UInt64, 4) == rand(expected_rng, UInt64, 4)
        end
        tree = parse_tree("x1 + 0.0")
        cost, loss = SR.LossFunctionsModule.eval_cost(dataset, tree, opt)
        calls[] = 0
        member, work = SR.refine_child(dataset, parent, tree, cost, loss, opt;
            rng=MersenneTwister(1))
        @test calls[] == 1
        @test work == 1.0
        @test SR.compute_complexity(member, opt) == 1
        @test member.loss == 0.0
    finally
        SR.UtilsModule.pseudo_time[] = counter
        copy!(Random.default_rng(), global_rng)
    end
end

@testset "Bounded native-accepted child trig phase deletion" begin
    SR = MySRCore.SymbolicRegression
    CH = SR.ChildOptimizationModule
    SA = SR.StableAffineFinalizationModule
    LF = SR.LossFunctionsModule
    make_options(; kws...) = SR.Options(; binary_operators=(+, -, *, /),
        unary_operators=(sin, cos), default_plugins=(), deterministic=true,
        child_refinement=:safe, should_optimize_constants=false, should_simplify=true,
        loss_scale=:linear, parsimony=0.0, maxsize=128, save_to_file=false, kws...)
    parse_tree(text, options, T=Float64) = SR.parse_expression(text;
        operators=options.operators, variable_names=["x1", "x2"], node_type=SR.Node{T,2})
    # Dataset starts with a placeholder baseline. Mirror the real search's
    # update_baseline_loss! initialization before exercising the phase entry.
    initialized(data, options) = (LF.update_baseline_loss!(data, options); data)
    phase_delta(T) = sqrt(eps(T)) / T(100)
    counter = SR.UtilsModule.pseudo_time[]
    global_rng = copy(Random.default_rng())
    try
        @testset "Phase cleanup requires near-precision native L2 fit" begin
            for (T, L) in ((Float32, Float32), (Float64, Float64), (Float64, Float32)), near in (false, true)
                outcomes = Float64[]
                for amplitude in T[1 / 256, 1, 16]
                    options = make_options()
                    residual = T(sqrt(eps(L))) * (near ? T(1 / 4) : T(4))
                    phase = asin(one(T) - residual)
                    X = zeros(T, 1, 4)
                    data = initialized(SR.Dataset(X, fill(amplitude, 4), L), options)
                    tree = CH._simplified_tree(parse_tree("$(repr(amplitude)) * sin(x1 + $(repr(phase)))", options, T), options)
                    member = SR.PopMember(data, tree, options; deterministic=true)
                    @test typeof(member.loss) === L && typeof(data.baseline_loss) === L
                    ratio = member.loss / data.baseline_loss
                    @test near ? zero(L) <= ratio <= eps(L) : ratio > eps(L)
                    original = copy(member)
                    refined, work = CH._refine_trig_phase(data, member, options, options.maxsize, nothing)
                    push!(outcomes, work)
                    if near
                        @test work == 1.0 && refined.loss < original.loss
                        @test (refined.cost, refined.loss) == LF.eval_cost(data, refined, options)
                        @test SR.compute_complexity(refined, options) < SR.compute_complexity(original, options)
                    else
                        @test work == 0.0 && CH._same_expression(refined.tree, original.tree)
                        @test (refined.cost, refined.loss, refined.birth, refined.ref, refined.parent) ==
                            (original.cost, original.loss, original.birth, original.ref, original.parent)
                    end
                end
                # Common power-of-two scaling keeps the gate, including below
                # the separate cost normalization's 0.01 baseline floor.
                @test outcomes == fill(near ? 1.0 : 0.0, 3)
            end

            options = make_options()
            X = reshape(collect(range(-0.9, 0.9; length=32)), 1, :)
            tree = parse_tree("sin(x1 + 0.37)", options)
            prediction, valid = SR.eval_tree_array(tree, X, options)
            @test valid
            data = initialized(SR.Dataset(X, prediction), options)
            member = SR.PopMember(data, tree, options; deterministic=true)
            @test member.loss == 0.0 && data.baseline_loss > 0
            baseline = data.baseline_loss
            for (use_baseline, value) in ((false, baseline), (true, 0.0), (true, -1.0), (true, Inf), (true, NaN))
                data.use_baseline, data.baseline_loss = use_baseline, value
                original = copy(member)
                refined, work = CH._refine_trig_phase(data, member, options, options.maxsize, nothing)
                @test work == 0.0 && CH._same_expression(refined.tree, original.tree)
                @test isequal((refined.cost, refined.loss, getfield(refined, :complexity)),
                    (original.cost, original.loss, getfield(original, :complexity)))
            end
            data.use_baseline, data.baseline_loss = true, baseline
            for value in (-eps(Float64), Inf, NaN)
                member.loss = value
                original = copy(member)
                refined, work = CH._refine_trig_phase(data, member, options, options.maxsize, nothing)
                @test work == 0.0 && CH._same_expression(refined.tree, original.tree)
                @test isequal((refined.cost, refined.loss), (original.cost, original.loss))
            end
            big_data = initialized(SR.Dataset(X, prediction, BigFloat), options)
            big_member = SR.PopMember(big_data, tree, options; deterministic=true)
            @test typeof(big_member.loss) === BigFloat
            @test CH._refine_trig_phase(big_data, big_member, options, options.maxsize, nothing)[2] == 0.0

            objective = (tree, data, opt) -> begin
                p, complete = SR.eval_tree_array(tree, data.X, opt)
                complete ? sum(abs2, p .- data.y) / data.n : Inf
            end
            for unsupported in (make_options(; elementwise_loss=L1DistLoss()),
                    make_options(; loss_preset=:huber), make_options(; uncertainty_mode=:symmetry),
                    make_options(; loss_function_expression=objective))
                data = initialized(SR.Dataset(X, prediction; extra=(sigma=ones(32),)), unsupported)
                member = SR.PopMember(data, tree, unsupported; deterministic=true)
                @test member.loss == 0.0 && data.baseline_loss > 0
                original = copy(member)
                refined, work = CH._refine_trig_phase(data, member, unsupported, unsupported.maxsize, nothing)
                @test work == 0.0 && CH._same_expression(refined.tree, original.tree)
            end
            # The public constructor rejects preset/custom-loss combinations;
            # exercise the positive gate with the legal native :l2 preset.
            @test_throws ArgumentError make_options(; loss_preset=:l2, elementwise_loss=L1DistLoss())
            options = make_options(; loss_preset=:l2)
            X = zeros(1, 4)
            data = initialized(SR.Dataset(X, ones(4)), options)
            phase = asin(1 - sqrt(eps(Float64)) / 4)
            tree = parse_tree("sin(x1 + $phase)", options)
            member = SR.PopMember(data, tree, options; deterministic=true)
            @test member.loss / data.baseline_loss <= eps(Float64)
            refined, work = CH._refine_trig_phase(data, member, options, options.maxsize, nothing)
            @test work == 1.0 && refined.loss == 0.0
        end

        @testset "Signed mappings retain typed affine frequency" begin
            options = make_options()
            # Independent trig oracles cover all quarter turns and a negative phase.
            for T in (Float32, Float64), frequency in (3, -3),
                (name, targets, signs) in (("sin", (sin, cos, sin, cos, cos), (1, 1, -1, -1, -1)),
                    ("cos", (cos, sin, cos, sin, sin), (1, -1, -1, 1, 1)))
                X = reshape(T.([-0.8, -0.3, 0.0, 0.2, 0.9]), 1, :)
                coefficient = frequency == 3 ? "(2.0 + 1.0)" : "(0.0 - (2.0 + 1.0))"
                for (i, quarter) in enumerate((0, 1, 2, 3, -1))
                    phase = T(quarter) * T(pi) / T(2) + T(0.01)
                    tree = parse_tree("$name($coefficient * x1 + $(repr(phase)))", options, T)
                    original = copy(tree)
                    replacement = CH._phase_replacement(SR.get_tree(tree), options, SA)
                    @test replacement !== nothing
                    proposed = CH._simplified_tree(CH.with_contents(tree, replacement), options)
                    prediction, valid = SR.eval_tree_array(proposed, X, options)
                    expected = T(signs[i]) .* targets[i].(T(frequency) .* vec(X))
                    @test valid
                    @test prediction ≈ expected rtol=8eps(T) atol=8eps(T)
                    @test SR.compute_complexity(proposed, options) < SR.compute_complexity(tree, options)
                    @test CH._same_expression(tree, original)
                    @test all(node -> node.degree != 0 || !node.constant ||
                        node.val in T[-1, frequency], SR.get_tree(proposed))
                end
            end
        end

        @testset "Native loss, weights, subsets, ownership and lineage" begin
            for T in (Float32, Float64), weighted in (false, true), indexed in (false, true)
                options = make_options()
                X = reshape(T.(range(-1.0, 1.0; length=32)), 1, :)
                y = sin.(T(2) .* vec(X))
                weights = weighted ? T.([i % 4 == 0 ? 0 : 1 + i % 3 for i in 1:32]) : nothing
                data = initialized(SR.Dataset(X, y; weights), options)
                indexed && (data = SR.batch(data, collect(31:-2:1)))
                arrays = copy(data.X), copy(data.y), data.weights === nothing ? nothing : copy(data.weights)
                tree = parse_tree("sin(2.0 * x1 + $(repr(phase_delta(T))))", options, T)
                source = copy(tree)
                member = SR.PopMember(data, tree, options; deterministic=true)
                lineage = member.birth, member.ref, member.parent
                old_loss = member.loss
                @test data.use_baseline && data.baseline_loss > 0
                @test member.loss / data.baseline_loss <= eps(typeof(member.loss))
                rng_before, birth_before = copy(Random.default_rng()), SR.UtilsModule.pseudo_time[]
                refined, work = CH._refine_trig_phase(data, member, options, options.maxsize, nothing)
                @test refined === member
                @test work == SR.CoreModule.dataset_fraction(data)
                @test refined.loss < old_loss
                @test (refined.cost, refined.loss) == LF.eval_cost(data, refined, options)
                @test SR.compute_complexity(refined, options) == SR.compute_complexity(refined.tree, options)
                @test SR.compute_complexity(refined, options) < SR.compute_complexity(source, options)
                prediction, valid = SR.eval_tree_array(refined.tree, data.X, options)
                @test valid
                @test prediction ≈ data.y rtol=8eps(T) atol=8eps(T)
                @test (refined.birth, refined.ref, refined.parent) == lineage
                @test SR.UtilsModule.pseudo_time[] == birth_before
                @test rand(copy(Random.default_rng()), UInt64, 8) == rand(rng_before, UInt64, 8)
                @test CH._same_expression(tree, source)
                @test isempty(intersect(Set(objectid(node) for node in SR.get_tree(source)),
                    Set(objectid(node) for node in SR.get_tree(refined.tree))))
                @test data.X == arrays[1] && data.y == arrays[2] && isequal(data.weights, arrays[3])
            end

            # Ordinary package load and the actual refine_child entrypoint are used.
            # x/3 retains the correctly rounded affine coefficient, not bitwise
            # original division arithmetic; the native objective decides acceptance.
            for T in (Float32, Float64)
                options = make_options()
                X = reshape(T.(range(-1.0, 1.0; length=32)), 1, :)
                data = initialized(SR.Dataset(X, sin.(vec(X) ./ T(3))), options)
                tree = parse_tree("sin(x1 / 3.0 + $(repr(phase_delta(T))))", options, T)
                parent = SR.PopMember(data, tree, options; deterministic=true)
                @test parent.loss / data.baseline_loss <= eps(typeof(parent.loss))
                source = copy(tree)
                rng, expected_rng = MersenneTwister(62), MersenneTwister(62)
                birth_before = SR.UtilsModule.pseudo_time[]
                refined, work = SR.refine_child(data, parent, tree, parent.cost, parent.loss, options;
                    parent_ref=834, rng)
                @test work == 1.0
                @test refined.parent == 834
                @test refined.birth == birth_before + 1
                @test SR.UtilsModule.pseudo_time[] == birth_before + 1
                @test rand(rng, UInt64, 8) == rand(expected_rng, UInt64, 8)
                @test refined.loss < parent.loss && refined.cost <= parent.cost
                @test (refined.cost, refined.loss) == LF.eval_cost(data, refined, options)
                prediction, valid = SR.eval_tree_array(refined.tree, X, options)
                @test valid
                @test prediction ≈ sin.(T(1 / 3) .* vec(X)) rtol=8eps(T) atol=8eps(T)
                @test CH._same_expression(tree, source) && CH._same_expression(parent.tree, source)
            end

            options = make_options()
            X = reshape(collect(range(-0.9, 0.9; length=32)), 1, :)
            data = initialized(SR.Dataset(X, -2 .* sin.(2 .* vec(X))), options)
            tree = CH._simplified_tree(parse_tree("2.0 * sin(2.0 * x1 + $(pi + phase_delta(Float64)))", options), options)
            member = SR.PopMember(data, tree, options; deterministic=true)
            @test member.loss / data.baseline_loss <= eps(typeof(member.loss))
            refined, work = SR.refine_child(data, member, tree, member.cost, member.loss, options;
                rng=MersenneTwister(63))
            expected = parse_tree("-2.0 * sin(2.0 * x1)", options)
            @test work == 1.0
            @test CH._same_expression(CH._simplified_tree(refined.tree, options), CH._simplified_tree(expected, options))
            @test SR.compute_complexity(refined, options) < SR.compute_complexity(tree, options)
            @test refined.loss < member.loss
        end

        @testset "Original preorder, one actual evaluation, no composed deletion" begin
            options = make_options()
            X = reshape(collect(range(-0.9, 0.9; length=32)), 1, :)
            x = vec(X)
            delta = phase_delta(Float64)
            data = initialized(SR.Dataset(X, sin.(x .+ pi) .+ cos.(x)), options)
            tree = parse_tree("sin(x1 + $(Float64(pi))) + cos(x1 + $delta)", options)
            parent = SR.PopMember(data, tree, options; deterministic=true)
            original = copy(tree)
            @test parent.loss / data.baseline_loss <= eps(Float64)
            refined, work = SR.refine_child(data, parent, tree, parent.cost, parent.loss, options;
                rng=MersenneTwister(64))
            # The first phase needs a sign and is not smaller; try the second.
            @test work == 1.0
            @test refined.loss < parent.loss
            @test CH._same_expression(refined.tree, parse_tree("sin(x1 + $(Float64(pi))) + cos(x1)", options))
            @test CH._same_expression(tree, original)

            data = initialized(SR.Dataset(X, sin.(x .+ 0.4) .+ cos.(x)), options)
            tree = parse_tree("sin(x1 + 0.4) + cos(x1 + $delta)", options)
            member = SR.PopMember(data, tree, options; deterministic=true)
            original = copy(member)
            @test member.loss / data.baseline_loss <= eps(Float64)
            first = parse_tree("sin(x1) + cos(x1 + $delta)", options)
            second = parse_tree("sin(x1 + 0.4) + cos(x1)", options)
            @test LF.eval_cost(data, first, options)[2] > member.loss
            @test LF.eval_cost(data, second, options)[2] < member.loss
            refined, work = CH._refine_trig_phase(data, member, options, options.maxsize, nothing)
            @test work == 1.0
            @test refined === member && CH._same_expression(refined.tree, original.tree)
            @test (refined.cost, refined.loss, getfield(refined, :complexity)) ==
                (original.cost, original.loss, getfield(original, :complexity))
            # Removing only the second phase would match the target. It was not tried.
            @test sum(abs2, sin.(x .+ 0.4) .+ cos.(x) .- data.y) == 0.0

            # A real arbitrary phase is rejected even if the size penalty drops.
            options = make_options(; parsimony=1.0e6)
            data = initialized(SR.Dataset(X, sin.(2 .* x .+ 0.37)), options)
            tree = parse_tree("sin(2.0 * x1 + 0.37)", options)
            member = SR.PopMember(data, tree, options; deterministic=true)
            proposed = parse_tree("sin(2.0 * x1)", options)
            proposed_cost, proposed_loss = LF.eval_cost(data, proposed, options)
            @test proposed_loss > member.loss && proposed_cost < member.cost
            original = copy(member)
            refined, work = CH._refine_trig_phase(data, member, options, options.maxsize, nothing)
            @test work == 1.0 && CH._same_expression(refined.tree, original.tree)
            @test (refined.cost, refined.loss) == (original.cost, original.loss)

            # Even an exactly fitted custom objective is outside phase cleanup.
            throws, calls = Ref(false), Ref(0)
            throwing_objective = function(tree, data, options)
                calls[] += 1
                throws[] && error("phase evaluation sentinel")
                prediction, valid = SR.eval_tree_array(tree, data.X, options)
                return valid ? sum(abs2, prediction .- data.y) / data.n : Inf
            end
            options = make_options(; loss_function=throwing_objective)
            tree = parse_tree("sin(x1 + 0.01)", options)
            prediction, valid = SR.eval_tree_array(tree, X, options)
            @test valid
            data = initialized(SR.Dataset(X, prediction), options)
            member = SR.PopMember(data, tree, options; deterministic=true)
            @test member.loss == 0.0 && data.baseline_loss > 0
            original = copy(member)
            throws[] = true; calls[] = 0
            refined, work = CH._refine_trig_phase(data, member, options, options.maxsize, nothing)
            @test calls[] == 0 && work == 0.0
            @test CH._same_expression(refined.tree, original.tree)
            @test (refined.cost, refined.loss, refined.birth, refined.ref, refined.parent) ==
                (original.cost, original.loss, original.birth, original.ref, original.parent)
        end

        @testset "Structural guards, exact-only path and disabled refinement" begin
            X = [collect(range(-0.9, 0.9; length=32))'; collect(range(0.2, 1.1; length=32))']
            function fitted_data(tree, options)
                prediction, valid = SR.eval_tree_array(tree, X, options)
                @test valid
                return initialized(SR.Dataset(X, prediction), options)
            end
            # No phase: affine rebuilding alone must not become a new feature.
            # Zero frequency and nonlinear/multivariate arguments are also skipped.
            for text in ("sin(x1 + x1 + x1)", "sin(0.0 * x1 + 0.1)",
                    "sin(x1 * x1 + 0.1)", "sin(x1 + x2 + 0.1)")
                options = make_options()
                tree = parse_tree(text, options)
                data = fitted_data(tree, options)
                member = SR.PopMember(data, tree, options; deterministic=true)
                original = copy(member)
                refined, work = CH._refine_trig_phase(data, member, options, options.maxsize, nothing)
                @test work == 0.0 && CH._same_expression(refined.tree, original.tree)
                @test (refined.cost, refined.loss, getfield(refined, :complexity)) ==
                    (original.cost, original.loss, getfield(original, :complexity))
            end
            for (text, options) in (("sin(x1 + $(pi / 2))", make_options(; unary_operators=(sin,))),
                    ("cos(x1 + $(pi / 2))", make_options(; unary_operators=(cos,))),
                    ("sin(x1 + $(Float64(pi)))", make_options(; binary_operators=(+,))),
                    ("sin(sin(x1 + $(pi / 2)))", make_options(; nested_constraints=[sin => [cos => 0]])))
                tree = parse_tree(text, options)
                data = fitted_data(tree, options)
                member = SR.PopMember(data, tree, options; deterministic=true)
                original = copy(member.tree)
                refined, work = CH._refine_trig_phase(data, member, options, options.maxsize, nothing)
                @test work == 0.0 && CH._same_expression(refined.tree, original)
            end

            options = make_options()
            tree = parse_tree("sin(x1 + 0.01)", options)
            data = fitted_data(tree, options)
            # Guards use the original tree, before copying can break shared nodes.
            shared = SR.Node(Float64; op=1, l=SR.get_tree(tree), r=SR.get_tree(tree))
            nonfinite = SR.Node(Float64; val=Inf)
            huge = copy(SR.get_tree(tree))
            for _ in 1:256
                huge = SR.Node(Float64; op=1, l=huge, r=SR.Node(Float64; val=1.0))
            end
            for root in (shared, nonfinite, huge)
                guarded = CH.with_contents(tree, root)
                @test !SA.bounded_unshared_tree(SR.get_tree(guarded))
                # No score is invented: use the already evaluated child's stored
                # scores solely to verify this data-free structural early return.
                member = SR.PopMember(data, tree, options; deterministic=true)
                setfield!(member, :tree, guarded)
                refined, work = CH._refine_trig_phase(data, member, options, options.maxsize, nothing)
                @test work == 0.0 && refined.tree === guarded
            end
            for mode in (:safe, :none)
                options = make_options(; child_refinement=mode)
                tree = parse_tree(mode === :none ? "sin(x1 + 0.01)" : "sin(x1 + x1 + x1)", options)
                data = fitted_data(tree, options)
                parent = SR.PopMember(data, tree, options; deterministic=true)
                original = copy(tree)
                refined, work = SR.refine_child(data, parent, tree, parent.cost, parent.loss, options;
                    rng=MersenneTwister(65))
                @test work == 0.0 && CH._same_expression(refined.tree, original)
            end
            # The exact helper and the population path must not delete phases or
            # reuse an old loss for this approximate change.
            tree = parse_tree("sin(x1 + 0.01)", options)
            data = fitted_data(tree, options)
            @test CH._same_expression(CH.simplify_child_tree(tree, options), tree)
            parent = SR.PopMember(data, tree, options; deterministic=true)
            pop, work = SR.SingleIterationModule.optimize_and_simplify_population(data,
                SR.Population([parent]), options, options.maxsize, nothing; rng=MersenneTwister(66))
            @test work == 0.0 && CH._same_expression(only(pop.members).tree, tree)
        end
    finally
        SR.UtilsModule.pseudo_time[] = counter
        copy!(Random.default_rng(), global_rng)
    end
end
