module MultiplicativeSeedingTests

using MySRCore, Test

const SR = MySRCore.SymbolicRegression

function options(; binary_operators=(+, *, /), unary_operators=(sqrt, exp), maxsize=30, kws...)
    return SR.Options(;
        binary_operators, unary_operators, maxsize, seed=377, deterministic=true,
        populations=2, population_size=5, tournament_selection_n=2, default_plugins=(),
        should_optimize_constants=false, save_to_file=false, input_stream=devnull, kws...,
    )
end

function data(::Type{T}) where {T}
    rows = [(0.02a, b, 20c) for a in (0.2, 0.4, 0.9, 1.3, 1.7)
            for b in (-1.3, -0.75, 0.2, 0.8) for c in (-1.4, -0.3, 0.5, 0.9)]
    X = T.(reduce(hcat, collect.(rows)))
    a, b, c = eachrow(X)
    y = @. T(2e-9) * sqrt(T(0.7) + T(0.011) * b * c + T(0.35) * b^2) / a^2
    return X, y
end

function proposal(X, y, opts; kws...)
    dataset = SR.Dataset(X, y; kws...)
    SR.update_baseline_loss!(dataset, opts)
    seed, evaluations = SR.PopulationSeedingModule.multiplicative_seed(dataset, opts)
    return seed, evaluations, dataset
end

@testset "Multiplicative seeds fit a generic quadratic residual" begin
    opts = options()
    for T in (Float32, Float64)
        X, y = data(T)
        seed, evaluations, dataset = proposal(X, y, opts)
        @test seed !== nothing
        @test 2.0 <= evaluations <= 4.0
        @test seed.loss / dataset.baseline_loss <= eps(T)
        @test SR.check_constraints(seed.tree, dataset, opts, opts.maxsize)
        fresh = T[0.015 0.033; -0.5 0.65; 12 -8]
        a, b, c = eachrow(fresh)
        expected = @. T(2e-9) * sqrt(T(0.7) + T(0.011) * b * c + T(0.35) * b^2) / a^2
        prediction, complete = SR.eval_tree_array(seed.tree, fresh, opts)
        @test complete
        @test prediction ≈ expected rtol=32 * eps(T)
    end

    X, y = data(Float64)
    for unsupported in (options(binary_operators=(+, *)), options(maxsize=8),
                        options(unary_operators=()), options(loss_preset=:huber))
        @test first(proposal(X, y, unsupported)) === nothing
    end
    @test first(proposal(X, y, opts; weights=ones(length(y)))) === nothing
    @test first(proposal(X[[1, 1, 3], :], y, opts)) === nothing
    @test first(proposal(X, y .+ 0.1, opts)) === nothing
end

@testset "Fresh search publishes and accounts for its one seed" begin
    X, y = data(Float64)
    # Compare the published seed before algebraic finalization may rewrite it.
    opts = options(early_stop_condition=1e-24, should_simplify=false)
    seed, evaluations, _ = proposal(X, y, opts)
    search = SR.equation_search(
        X, y; options=opts, parallelism=:serial, niterations=1, verbosity=0,
        progress=false, runtests=false, return_state=true, return_statistics=true,
        guesses=["x1"],
    )
    populations, hall = search.result
    @test search.statistics.dispatches.initial_submitted == [[0, 0]]
    @test search.statistics.reported_evaluations_by_output_population == [[evaluations, 0.0]]
    @test any(member -> member.loss == seed.loss, hall.members[hall.exists])
    @test populations[1][1].members[end].loss == seed.loss
    @test populations[1][2].members[end].loss > seed.loss
    for pop in only(populations)
        @test SR.string_tree(first(pop.members).tree, opts) == "x1"
    end
end

end
