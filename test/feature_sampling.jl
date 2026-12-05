using MySRCore, Test, Random, Serialization

@testset "Positive feature priors preserve base options and legal support" begin
    SR = MySRCore.SymbolicRegression
    OS = SR.CoreModule.OptionsStructModule
    MF = SR.MutationFunctionsModule
    options = SR.Options(binary_operators=(+, *), unary_operators=(),
        default_plugins=(), mutation_affinity_exploration=0.0)
    @test SR.with_feature_sampling(options, nothing) === options
    for invalid in [Float64[], [1.0, 0], [1.0, -1], [Inf, 1], [NaN, 1]]
        @test_throws ArgumentError SR.with_feature_sampling(options, invalid)
    end
    supplied = [0.05, 0.15, 0.8]
    sampled = SR.with_feature_sampling(options, supplied)
    supplied[1] = 10
    @test sampled.feature_sampling_weights ≈ [0.05, 0.15, 0.8]
    @test sampled.operators === options.operators
    @test_throws DimensionMismatch OS.feature_sampling_weights(sampled, 2)
    @test SR.with_feature_sampling(sampled, nothing) === options
    rng = MersenneTwister(223)
    counts = zeros(Int, 3)
    for _ in 1:10000
        counts[OS.sample_feature_target(rng, 1:3, sampled, 3)] += 1
    end
    @test all(counts .> 0)
    @test counts ./ sum(counts) ≈ [0.05, 0.15, 0.8] atol=0.02
    for _ in 1:100
        @test OS.sample_feature_target(rng, [1, 2], sampled, 3) in (1, 2)
    end
    # Point mutation composes the same positive prior with existing legal/affinity choices.
    counts .= 0
    for _ in 1:3000
        leaf = SR.Node{Float64}(; feature=2)
        MF.mutate_feature(leaf, 3, rng; options=sampled)
        counts[leaf.feature] += 1
    end
    @test counts[2] == 0
    @test counts[3] > 0.9 * sum(counts)
    @test counts[1] > 0
    affinity = ones(3, 3)
    affinity[2, 1] = 100
    custom = SR.Options(binary_operators=(+, *), unary_operators=(), default_plugins=(),
        feature_affinity=affinity, mutation_affinity_exploration=0.0)
    combined = SR.with_feature_sampling(custom, [0.05, 0.15, 0.8])
    counts .= 0
    for _ in 1:3000
        leaf = SR.Node{Float64}(; feature=2)
        MF.mutate_feature(leaf, 3, rng; options=combined)
        counts[leaf.feature] += 1
    end
    @test counts[1] > 0.8 * sum(counts)
    scoped_base = SR.Options(binary_operators=(+, *), unary_operators=(),
        default_plugins=(), populations=2, population_profiles=[
            SR.IslandProfile(; name=:left), SR.IslandProfile(; name=:right)])
    scoped = SR.with_feature_scope(scoped_base, [1,2,3],
        Dict(:left => BitVector([true,true,false]), :right => BitVector([false,true,true])))
    profiled = SR.CoreModule.profiled_options(
        SR.with_feature_sampling(scoped, [0.05,0.15,0.8]), 1)
    seen = Set{Int}()
    for _ in 1:200
        leaf = MF.make_random_leaf(3, Float64, SR.Node{Float64,2}, rng, profiled)
        leaf.constant || push!(seen, leaf.feature)
    end
    @test seen == Set([1,2])
    # Independent historical leaf-generation reference proves unchanged default draws.
    actual_rng, reference_rng = MersenneTwister(61), MersenneTwister(61)
    for _ in 1:100
        actual = MF.make_random_leaf(3, Float64, SR.Node{Float64,2}, actual_rng, options)
        is_constant = rand(reference_rng, Bool)
        @test actual.constant == is_constant
        if is_constant
            @test actual.val == SR.CoreModule.sample_value(reference_rng, Float64, options)
        else
            @test actual.feature == rand(reference_rng, 1:3)
        end
    end
    @test rand(actual_rng, UInt64, 8) == rand(reference_rng, UInt64, 8)
end

@testset "No-prior sampling views preserve uniform RNG paths" begin
    SR = MySRCore.SymbolicRegression
    OS = SR.CoreModule.OptionsStructModule
    MF = SR.MutationFunctionsModule
    for T in (Float32, Float64), nfeatures in (1, 3)
        plain = SR.Options(binary_operators=(+, *), unary_operators=(), default_plugins=())
        bases = (plain,)
        if nfeatures == 3
            affinity = SR.Options(binary_operators=(+, *), unary_operators=(), default_plugins=(),
                feature_affinity=[1.0 9.0 2.0; 4.0 1.0 7.0; 3.0 5.0 1.0],
                mutation_affinity_exploration=0.2)
            profiles = [SR.IslandProfile(name=:left), SR.IslandProfile(name=:right)]
            scoped_base = SR.Options(binary_operators=(+, *), unary_operators=(), default_plugins=(),
                populations=2, population_profiles=profiles)
            scoped = SR.with_feature_scope(scoped_base, [1, 2, 3],
                Dict(:left => BitVector([true, false, true]), :right => BitVector([false, true, true])))
            # Keep the scoped base's distinct concrete type in this fixture.
            bases = (plain, affinity, SR.CoreModule.profiled_options(scoped, 1))
        end
        for base in bases
            empty = OS._with_uniform_feature_sampling_view(base)
            prior = SR.with_feature_sampling(base, collect(1.0:nfeatures))
            @test fieldnames(typeof(empty)) == (:base, :feature_sampling_weights)
            @test empty.base === base
            @test isempty(empty.feature_sampling_weights)
            @test OS.feature_sampling_weights(empty, nfeatures) === nothing
            @test typeof(empty) === typeof(prior)
            @test typeof(OS.specialized_options(empty)) === typeof(OS.specialized_options(prior))
            specialized = OS.specialized_options(empty)
            @test isempty(specialized.feature_sampling_weights)
            @test specialized.feature_sampling_weights !== empty.feature_sampling_weights
            @test OS._with_uniform_feature_sampling_view(prior).base === base
            @test OS._with_uniform_feature_sampling_view(empty).base === base
            @test SR.with_feature_sampling(empty, nothing) === base
            @test_throws ArgumentError SR.with_feature_sampling(empty, Float64[])

            left_rng, right_rng = MersenneTwister(610), MersenneTwister(610)
            targets = OS.allowed_feature_indices(base, nfeatures)
            for _ in 1:100
                left = MF.make_random_leaf(nfeatures, T, SR.Node{T,2}, left_rng, base)
                right = MF.make_random_leaf(nfeatures, T, SR.Node{T,2}, right_rng, empty)
                @test left.constant == right.constant
                @test left.constant ? isequal(left.val, right.val) : left.feature == right.feature
                @test left.constant || left.feature in targets
            end
            @test rand(left_rng, UInt64, 8) == rand(right_rng, UInt64, 8)

            left = SR.Node(T; op=1, children=(SR.Node(T; feature=first(targets)), SR.Node(T; feature=last(targets))))
            right = copy(left)
            left_rng, right_rng = MersenneTwister(611), MersenneTwister(611)
            for _ in 1:50
                MF.mutate_feature(left, nfeatures, left_rng; options=base)
                MF.mutate_feature(right, nfeatures, right_rng; options=empty)
                @test [node.feature for node in left if node.degree == 0] ==
                    [node.feature for node in right if node.degree == 0]
                @test all(node -> node.degree != 0 || node.feature in targets, left)
            end
            @test rand(left_rng, UInt64, 8) == rand(right_rng, UInt64, 8)
        end
    end
end

@testset "Outer no-prior compatibility keeps real policy checks" begin
    SR = MySRCore.SymbolicRegression
    OS = SR.CoreModule.OptionsStructModule
    view = OS._feature_sampling_compatibility_view
    fallback = OS._with_uniform_feature_sampling_view
    base = SR.Options(binary_operators=(+, *), unary_operators=(), default_plugins=())
    exponent(bounds) = SR.Options(binary_operators=(+, ^), unary_operators=(), default_plugins=(),
        exponent_mode=:integer, exponent_range=bounds)
    power = exponent((-2.0, 2.0))
    scope_base = SR.Options(binary_operators=(+, *), unary_operators=(), default_plugins=(),
        populations=1, population_profiles=[SR.IslandProfile(name=:left)])
    scope(mask) = SR.with_feature_scope(scope_base, [1, 2], Dict(:left => BitVector(mask)))
    scoped = scope([true, false])
    weighted = SR.with_feature_sampling(base, [1.0, 3.0])
    @test view(weighted) === weighted
    for policy in (base, power, scoped)
        empty = fallback(policy)
        @test view(empty) === policy
        @test isempty(empty.feature_sampling_weights)  # Comparison never mutates the search view.
        @test OS.check_warm_start_compatibility(view(policy), view(empty)) === nothing
        @test OS.check_warm_start_compatibility(view(empty), view(policy)) === nothing
        @test OS.check_warm_start_compatibility(view(empty), view(deepcopy(empty))) === nothing
    end
    nested = OS.ExponentOptions(fallback(power.base), power.exponent_policy)
    @test view(nested) === nested  # Do not recursively peel inner wrappers.
    for (before, after) in ((base, weighted), (weighted, fallback(base)),
            (weighted, SR.with_feature_sampling(base, [3.0, 1.0])),
            (power, fallback(exponent((-3.0, 3.0)))),
            (scoped, fallback(scope([false, true]))),
            (base, fallback(SR.Options(binary_operators=(+, *), unary_operators=(), default_plugins=(), maxsize=31))),
            (SR.with_operator_generation(base; operator_generation_weights=Dict(2 => [1.0, 3.0])),
             fallback(SR.with_operator_generation(base; operator_generation_weights=Dict(2 => [3.0, 1.0])))))
        @test_throws OS.WarmStartIncompatibleError OS.check_warm_start_compatibility(view(before), view(after))
        @test_throws OS.WarmStartIncompatibleError OS.check_warm_start_compatibility(view(after), view(before))
    end
    # The pre-existing plain/nonempty layouts and the new empty view all serialize normally.
    for original in (base, weighted, fallback(base))
        buffer = IOBuffer()
        serialize(buffer, original)
        seekstart(buffer)
        restored = deserialize(buffer)
        @test typeof(restored) === typeof(original)
        @test isequal(OS.feature_sampling_weights(restored, 2), OS.feature_sampling_weights(original, 2))
        @test OS.check_warm_start_compatibility(view(original), view(restored)) === nothing
    end
end

@testset "Sampling wrapper specialization and warm continuation" begin
    SR = MySRCore.SymbolicRegression
    OS = SR.CoreModule.OptionsStructModule
    base = SR.Options(binary_operators=(+, *), unary_operators=(), default_plugins=())
    weighted = SR.with_feature_sampling(base, [1., 3.])
    specialized = OS.specialized_options(weighted)
    @test specialized.feature_sampling_weights == weighted.feature_sampling_weights
    @test OS.check_warm_start_compatibility(weighted, SR.with_feature_sampling(base, [1., 3.])) === nothing
    @test_throws OS.WarmStartIncompatibleError OS.check_warm_start_compatibility(weighted, base)
    @test_throws OS.WarmStartIncompatibleError OS.check_warm_start_compatibility(base, weighted)
    @test_throws OS.WarmStartIncompatibleError OS.check_warm_start_compatibility(weighted,
        SR.with_feature_sampling(base, [3., 1.]))
end

module ScreenedFeatureTests
using MySRCore, Random, Test

const SR = MySRCore.SymbolicRegression
const MM = SR.MutateModule
const MF = SR.MutationFunctionsModule

function options(; kws...)
    base = SR.Options(;binary_operators=(+, *), unary_operators=(log,), default_plugins=(),
        default_mutations=(), mutations=[SR.FeatureMutation()=>1.0], child_refinement=:safe,
        annealing=false, should_optimize_constants=false, should_simplify=false, deterministic=true,
        batching=false, parsimony=0.0, kws...)
    return SR.with_feature_sampling(base, [1.0, 2.0, 1.5])
end

function parent_member(dataset, opts, text="x1")
    expr = SR.parse_expression(text; operators=opts.operators,
        variable_names=["x1", "x2", "x3"], node_type=SR.Node{eltype(dataset.X),2})
    return SR.PopMember(dataset, expr, opts; deterministic=true)
end

function proposal(parent, dataset, opts, rng)
    return MF.mutate_feature(copy(parent.tree), 3, rng; dataset, options=opts)
end

feature(tree) = Int(only(node.feature for node in SR.get_tree(tree) if node.degree == 0 && !node.constant))

function forward_seed(parent, dataset, opts)
    return first(filter(1:100) do seed
        rng = MersenneTwister(seed)
        feature(proposal(parent, dataset, opts, rng)) == 2 &&
            feature(proposal(parent, dataset, opts, rng)) == 3
    end)
end

function mutate(parent, dataset, opts, rng; curmaxsize=opts.maxsize)
    return MM.mutate!(copy(parent.tree), parent, SR.FeatureMutation(), opts;
        dataset, nfeatures=3, trace=nothing, curmaxsize, rng)
end

@testset "Feature screening keeps the original draw and accounts for probe and full evaluations" begin
    for T in (Float32, Float64), n in (8, 64)
        opts = options(loss_preset=:l2)
        target = collect(range(T(-1), T(1); length=n))
        dataset = SR.Dataset(permutedims(hcat(zeros(T, n), T(0.25).*target, target)), target)
        SR.update_baseline_loss!(dataset, opts)
        parent = parent_member(dataset, opts)
        seed = forward_seed(parent, dataset, opts)
        actual_rng, expected_rng = MersenneTwister(seed), MersenneTwister(seed)
        first = proposal(parent, dataset, opts, expected_rng)
        second = proposal(parent, dataset, opts, expected_rng)
        if n > 16
            MM.sample(expected_rng, 1:n, 16; replace=false)
        end
        result = mutate(parent, dataset, opts, actual_rng)
        @test feature(first) == 2
        @test result.tree == second && feature(result.tree) == 3
        @test feature(parent.tree) == 1
        @test result.num_evals == 2*min(16, n)/n
        @test rand(actual_rng, UInt64, 4) == rand(expected_rng, UInt64, 4)

        next_reference_rng = MersenneTwister(seed)
        MM._sample_mutation(opts.mutations; rng=next_reference_rng)
        expected_generation = mutate(parent, dataset, opts, next_reference_rng)
        child, accepted, work = MM.next_generation(dataset, parent, opts.maxsize, opts;
            tmp_trace=nothing, plugin_states=(), rng=MersenneTwister(seed))
        @test accepted && child.tree == expected_generation.tree
        @test child.loss == SR.eval_loss(child.tree, dataset, opts)
        @test work == 1 + expected_generation.num_evals
    end
end

@testset "Feature screening retains the first edit on illegal, duplicate or nonfinite alternatives" begin
    opts = options()
    x = collect(range(1.25, 2.75; length=32))
    tied = SR.Dataset(permutedims(hcat(ones(32), x, x)), log.(x))
    parent = parent_member(tied, opts, "log(x1)")
    seed = forward_seed(parent, tied, opts)
    result = mutate(parent, tied, opts, MersenneTwister(seed))
    @test feature(result.tree) == 2 && result.num_evals == 1.0

    invalid = SR.Dataset(permutedims(hcat(ones(32), x, -x)), log.(x))
    result = mutate(parent, invalid, opts, MersenneTwister(seed))
    @test feature(result.tree) == 2 && result.num_evals == 1.0

    invalid_first = SR.Dataset(permutedims(hcat(ones(32), -x, x)), log.(x))
    first_edit = proposal(parent, invalid_first, opts, MersenneTwister(seed))
    @test isinf(SR.eval_loss(first_edit, invalid_first, opts))
    result = mutate(parent, invalid_first, opts, MersenneTwister(seed))
    @test feature(result.tree) == 3 && result.num_evals == 1.0

    constrained = options(complexity_of_variables=[1, 2, 4])
    leaf = parent_member(tied, constrained)
    seed = forward_seed(leaf, tied, constrained)
    result = mutate(leaf, tied, constrained, MersenneTwister(seed); curmaxsize=2)
    @test feature(result.tree) == 2 && result.num_evals == 0.0

    rng = MersenneTwister(first(filter(1:100) do candidate_seed
        trial = MersenneTwister(candidate_seed)
        proposal(parent, tied, opts, trial) == proposal(parent, tied, opts, trial)
    end))
    expected_rng = copy(rng)
    expected = proposal(parent, tied, opts, expected_rng)
    proposal(parent, tied, opts, expected_rng)
    duplicate = mutate(parent, tied, opts, rng)
    @test duplicate.tree == expected && duplicate.num_evals == 0.0
    @test rand(rng, UInt64, 4) == rand(expected_rng, UInt64, 4)
end

@testset "Unsupported feature mutation retains the original proposal and RNG" begin
    X = reshape(collect(1.0:96.0), 3, :)
    y = collect(1.0:32.0)
    data = SR.Dataset(X, y)
    weighted = SR.Dataset(X, y; weights=ones(32))
    custom_loss(tree, dataset, opts) = 0.0
    for (opts, dataset) in ((options(), weighted), (options(batching=true), data),
                            (options(loss_preset=:l1), data), (options(loss_function=custom_loss), data),
                            (options(), SR.batch(data, collect(1:20))))
        parent = parent_member(dataset, opts)
        actual_rng, expected_rng = MersenneTwister(431), MersenneTwister(431)
        expected = proposal(parent, dataset, opts, expected_rng)
        result = mutate(parent, dataset, opts, actual_rng)
        @test result.tree == expected && result.num_evals == 0.0
        @test rand(actual_rng, UInt64, 4) == rand(expected_rng, UInt64, 4)
    end
end
end
