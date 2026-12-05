module TemporalPolynomialSeedingTests

using MySRCore, Random, Test

const SR = MySRCore.SymbolicRegression
const Seeding = SR.PopulationSeedingModule

function trajectory()
    derivative(a, b) = [0.7 * b - 0.24 * a * b - 0.12 * a^3,
        -0.5 * a + 0.13 * a^2 - 0.07 * b^2]
    step = 0.08
    states = zeros(2, 241)
    states[:, 1] = [0.9, 0.6]
    for index in 1:(size(states, 2) - 1)
        state = @view states[:, index]
        k1 = derivative(state...)
        k2 = derivative((state + 0.5 * step * k1)...)
        k3 = derivative((state + 0.5 * step * k2)...)
        k4 = derivative((state + step * k3)...)
        states[:, index + 1] = state + (step / 6) * (k1 + 2 * k2 + 2 * k3 + k4)
    end
    X = states[:, 2:(end - 1)]
    y = (states[1, 3:end] - states[1, 1:(end - 2)]) / (2 * step)
    return X, y, derivative
end

function options(; kws...)
    return SR.Options(;
        binary_operators=(+, -, *, /), unary_operators=(sin,), maxsize=23,
        populations=2, population_size=5, tournament_selection_n=2, default_plugins=(),
        seed=8317, deterministic=true, should_optimize_constants=false,
        save_to_file=false, input_stream=devnull, kws...,
    )
end

function dataset(X, y, opts)
    result = SR.Dataset(X, y)
    SR.update_baseline_loss!(result, opts)
    return result
end

@testset "Integral seeds identify finite differences on an independent trajectory" begin
    X, y, derivative = trajectory()
    opts = options()
    ordered = dataset(X, y, opts)
    seed, evaluations = Seeding.temporal_polynomial_seed(ordered, opts)
    @test seed !== nothing
    @test evaluations > 1
    @test SR.check_constraints(seed.tree, ordered, opts, opts.maxsize)
    @test first(Seeding.sparse_polynomial_seed(ordered, opts)) === nothing

    fresh = [0.45 -0.7 0.1 0.85; 0.72 -0.6 -0.6 -0.1]
    prediction, complete = SR.eval_tree_array(seed.tree, fresh, opts)
    @test complete
    @test prediction ≈ [first(derivative(column...)) for column in eachcol(fresh)] atol=5e-4
    observed, complete = SR.eval_tree_array(seed.tree, X, opts)
    @test complete
    @test seed.loss ≈ sum(abs2, observed - y) / length(y)
    @test seed.loss / ordered.baseline_loss <= Seeding.TEMPORAL_RAW_ERROR_LIMIT^2

    permutation = randperm(MersenneTwister(47817), length(y))
    shuffled = dataset(X[:, permutation], y[permutation], opts)
    @test Seeding.temporal_polynomial_seed(shuffled, opts) == (nothing, 0.0)
end

@testset "An integral seed reaches the HOF with ordinary observed loss" begin
    X, y, _ = trajectory()
    base = dataset(X, y, options())
    opts = options(early_stop_condition=base.baseline_loss * Seeding.TEMPORAL_RAW_ERROR_LIMIT^2)
    seed, evaluations = Seeding.temporal_polynomial_seed(base, opts)
    _, polynomial_evaluations = Seeding.sparse_polynomial_seed(base, opts)
    _, multiplicative_evaluations = Seeding.multiplicative_seed(base, opts)
    search = SR.equation_search(
        X, y; options=opts, parallelism=:serial, niterations=1, verbosity=0,
        progress=false, runtests=false, return_state=true, return_statistics=true,
    )
    populations, hall = search.result
    @test search.statistics.dispatches.initial_submitted == [[0, 0]]
    @test only(search.statistics.reported_evaluations_by_output_population) ≈
        [multiplicative_evaluations + polynomial_evaluations + evaluations, 0.0]
    @test any(member -> member.loss ≈ seed.loss, hall.members[hall.exists])
    @test populations[1][1].members[end].loss ≈ seed.loss
    @test populations[1][2].members[end].loss > seed.loss
end

end
