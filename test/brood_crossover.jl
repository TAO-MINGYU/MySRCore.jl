module BroodCrossoverTests

using MySRCore, Random, Test

const SR = MySRCore.SymbolicRegression
const Cross = SR.CrossoverModule
const Brood = Cross.BroodSubtreeCrossover

struct ExplicitSubtreePlugin <: SR.AbstractPlugin end
SR.plugin_crossovers(::ExplicitSubtreePlugin) = (SR.SubtreeCrossover() => 1.0,)

function options(; kws...)
    return SR.Options(;
        binary_operators=(+, -, *), unary_operators=(sin,), default_plugins=(),
        should_optimize_constants=false, should_simplify=false, deterministic=true,
        maxsize=30, kws...,
    )
end

function data(; kws...)
    x = collect(range(-0.95, 1.25; length=72))
    X = permutedims(hcat(x, cos.(3 .* x .+ 0.5)))
    return SR.Dataset(X, 1.25 .* x .* X[2, :] .+ sin.(x); kws...)
end

function parents(dataset, opts)
    return map(("1.6 * x1 + sin(x2)", "(x2 + 0.7) * (x1 - 0.2)")) do text
        tree = SR.parse_expression(text; operators=opts.operators,
            variable_names=["x1", "x2"], node_type=SR.Node{Float64,2})
        SR.PopMember(dataset, tree, opts; deterministic=true)
    end
end

@testset "Four exchanges share a train sample and retain each lineage's best child" begin
    opts = options()
    @test first(only(opts.crossovers)) isa Brood
    dataset = data()
    SR.update_baseline_loss!(dataset, opts)
    first_parent, second_parent = parents(dataset, opts)

    seed = 1
    expected_rng = MersenneTwister(seed)
    rows = Cross.sample(expected_rng, 1:dataset.n, 16; replace=false)
    probe = SR.batch(dataset, rows)
    # These parents have different root operators, so slot four falls back.
    proposals = [SR.crossover_trees(first_parent.tree, second_parent.tree, expected_rng) for _ in 1:4]
    best = ntuple(2) do lineage
        losses = [SR.eval_loss(pair[lineage], probe, opts) for pair in proposals]
        proposals[argmin(losses)][lineage]
    end
    @test !(best in proposals)
    match_rng = MersenneTwister(seed)
    child1, child2, accepted, work = Cross.crossover_generation(first_parent, second_parent,
        dataset, opts.maxsize, opts; rng=match_rng)
    @test accepted
    @test work ≈ 2 + 10 * 16 / dataset.n
    @test SR.get_tree(child1.tree) == SR.get_tree(best[1])
    @test SR.get_tree(child2.tree) == SR.get_tree(best[2])
    @test child1.loss == SR.eval_loss(child1.tree, dataset, opts)
    @test child2.loss == SR.eval_loss(child2.tree, dataset, opts)
    @test (child1.parent, child2.parent) == (first_parent.ref, second_parent.ref)
    @test rand(match_rng, UInt64, 4) == rand(expected_rng, UInt64, 4)

    first_root, second_root = SR.get_tree(first_parent.tree), SR.get_tree(second_parent.tree)
    @test Cross._brood_loss_ratio(1.0, 1.0, first_parent.tree, first_root, second_root) == 1.0
    @test Cross._brood_loss_ratio(0.01, 1.0, second_parent.tree, first_root, second_root) == 0.01
    @test Cross._brood_loss_ratio(0.0, 0.0, child1.tree, first_root, second_root) == 1.0
    novel = SR.parse_expression("sin(x1)", operators=opts.operators,
        variable_names=["x1", "x2"], node_type=SR.Node{Float64,2})
    @test isinf(Cross._brood_loss_ratio(0.01, 0.0, novel, first_root, second_root))
end

@testset "Aligned crossover transfers two disjoint sites from the same donor" begin
    opts = options()
    parse_tree(text) = SR.parse_expression(text; operators=opts.operators,
        variable_names=["x1", "x2"], node_type=SR.Node{Float64,2})
    first = parse_tree("(x1 * 2.0) + x1")
    second = parse_tree("(sin(x2) * 3.0) + x2")
    pair = Cross._coupled_exchange(first, second, MersenneTwister(73))
    @test pair !== nothing
    sites(tree) = (tree.l.l, tree.l.r, tree.r)
    a, b = sites.(SR.get_tree.((first, second)))
    c, d = sites.(SR.get_tree.(pair))
    moved = map(!=, a, c)
    @test count(moved) == 2
    @test all(i -> (c[i], d[i]) == (moved[i] ? (b[i], a[i]) : (a[i], b[i])), 1:3)
    @test first == parse_tree("(x1 * 2.0) + x1")
    @test second == parse_tree("(sin(x2) * 3.0) + x2")
    dataset = data()
    @test all(child -> Cross.check_constraints(child, dataset, opts, opts.maxsize), pair)
    SR.update_baseline_loss!(dataset, opts)
    members = map(tree -> SR.PopMember(dataset, tree, opts; deterministic=true), (first, second))
    # Both original parents together have eleven nodes; any exchange preserves that total.
    # A maximum of five nodes per child makes every proposed pair illegal.
    rejected, work = Cross._brood_crossover(members..., dataset, 5, opts, nothing, MersenneTwister(73))
    @test rejected === nothing
    @test iszero(work)
    @test Cross._coupled_exchange(first, parse_tree("(x2 * 2.0) + x2"), MersenneTwister(1)) === nothing
    @test Cross._coupled_exchange(parse_tree("(1.0 * 2.0) + 3.0"),
        parse_tree("(4.0 * 5.0) + 6.0"), MersenneTwister(1)) === nothing

    # The only variable mismatch must be selected even with two constant alternatives.
    mixed = parse_tree("(1.0 * 2.0) + x1")
    donor = parse_tree("(3.0 * 4.0) + x2")
    for seed in 1:8
        child, _ = Cross._coupled_exchange(mixed, donor, MersenneTwister(seed))
        @test SR.get_tree(child).r == SR.get_tree(donor).r
    end
end

@testset "Explicit crossover and unsupported objectives retain one exchange" begin
    override = [SR.SubtreeCrossover() => 1.0]
    @test first(only(options(crossovers=override).crossovers)) isa SR.SubtreeCrossover
    @test first(only(options(default_crossovers=override).crossovers)) isa SR.SubtreeCrossover
    @test first(only(options(plugins=(ExplicitSubtreePlugin(),)).crossovers)) isa SR.SubtreeCrossover
    @test isempty(options(default_crossovers=()).crossovers)

    custom = function (tree, sample_data, opts)
        prediction, complete = SR.eval_tree_array(tree, sample_data.X, opts)
        return complete ? sum(abs2, prediction - sample_data.y) / sample_data.n : Inf
    end
    for (dataset, kws) in ((data(weights=ones(72)), (;)),
                           (SR.batch(data(), collect(1:24)), (; batching=true)),
                           (data(), (; loss_function=custom)),
                           (data(), (; child_refinement=:none)))
        active = options(; kws...)
        reference = options(; crossovers=override, kws...)
        SR.update_baseline_loss!(SR.CoreModule.get_full_dataset(dataset), active)
        first_parent, second_parent = parents(dataset, active)
        actual_rng = MersenneTwister(7451)
        reference_rng = copy(actual_rng)
        a, b, accepted, work = Cross.crossover_generation(first_parent, second_parent,
            dataset, active.maxsize, active; rng=actual_rng)
        c, d, expected, expected_work = Cross.crossover_generation(first_parent, second_parent,
            dataset, reference.maxsize, reference; rng=reference_rng)
        @test accepted && expected
        @test work == expected_work == 2 * SR.CoreModule.dataset_fraction(dataset)
        @test (a.tree, b.tree, a.loss, b.loss) == (c.tree, d.tree, c.loss, d.loss)
        @test rand(actual_rng, UInt64, 4) == rand(reference_rng, UInt64, 4)
    end
end

end
