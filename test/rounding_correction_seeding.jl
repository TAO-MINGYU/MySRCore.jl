module RoundingCorrectionSeedingTests

using MySRCore, Random, Test

const SR = MySRCore.SymbolicRegression
const Seeding = SR.PopulationSeedingModule

function options(; unary_operators=(sin, cos), kws...)
    return SR.Options(;
        binary_operators=(+, -, *, /), unary_operators, maxsize=20,
        populations=2, population_size=5, tournament_selection_n=2, default_plugins=(),
        seed=6091, deterministic=true, should_optimize_constants=false,
        save_to_file=false, input_stream=devnull, kws...,
    )
end

function data(; upward=false)
    rng = MersenneTwister(upward ? 3827 : 9319)
    n = 1600
    base = 0.6 .+ 0.39 .* rand(rng, n)
    left = rand(rng, n)
    phase = rand(rng, n)
    if upward
        y = @. (1.0 + (1.55e-16 * left) * cos(1.34 * phase)) * base
        return permutedims(hcat(phase, base, left)), y, 2
    end
    y = @. (1.0 + (8.1e-17 * left) * sin(13.18 * phase)) * base
    return permutedims(hcat(base, left, phase)), y, 1
end

function dataset(X, y, opts)
    result = SR.Dataset(X, y)
    SR.update_baseline_loss!(result, opts)
    return result
end

@testset "Rounded multiplicative changes can be identified on both sides of one" begin
    for upward in (false, true)
        X, y, base = data(; upward)
        opts = options(unary_operators=upward ? (cos,) : (sin,))
        training = dataset(X, y, opts)
        seed, evaluations = Seeding.rounding_correction_seed(training, opts)
        @test seed !== nothing
        @test evaluations > 2
        @test SR.check_constraints(seed.tree, training, opts, opts.maxsize)
        prediction, complete = SR.eval_tree_array(seed.tree, X, opts)
        @test complete
        held = 2:5:length(y)
        @test sum(abs2, prediction[held] - y[held]) <= 0.8^2 * sum(abs2, X[base, held] - y[held])
        @test sum(abs2, prediction - y) <= 0.8^2 * sum(abs2, vec(X[base, :]) - y)
        tree = SR.get_tree(seed.tree)
        @test opts.operators.binops[tree.op] === (*)
        @test opts.operators.binops[tree.l.op] === (+)
        @test tree.r.feature == base
    end
end

@testset "Exact features and unstructured rounding noise do not create seeds" begin
    opts = options()
    X, y, base = data()
    equal_labels = copy(X[base, :])
    exact = dataset(X, equal_labels, opts)
    @test Seeding.rounding_correction_seed(exact, opts) == (nothing, 0.0)

    noisy_labels = copy(equal_labels)
    random_rows = randperm(MersenneTwister(71208), length(y))[1:78]
    noisy_labels[random_rows] .= prevfloat.(noisy_labels[random_rows])
    noise = dataset(X, noisy_labels, opts)
    @test first(Seeding.rounding_correction_seed(noise, opts)) === nothing

    disabled = options(unary_operators=(exp,))
    @test Seeding.rounding_correction_seed(dataset(X, y, disabled), disabled) == (nothing, 0.0)
end

@testset "A rounding correction is proposed before other initializers" begin
    X, y, base = data()
    limit = 0.8^2 * sum(abs2, vec(X[base, :]) - y) / length(y)
    opts = options(unary_operators=(sin,), early_stop_condition=limit)
    train = dataset(X, y, opts)
    seed, evaluations = Seeding.rounding_correction_seed(train, opts)
    search = SR.equation_search(X, y; options=opts, parallelism=:serial, niterations=1,
        verbosity=0, progress=false, runtests=false, return_state=true, return_statistics=true)
    populations, hall = search.result
    @test search.statistics.dispatches.initial_submitted == [[0, 0]]
    @test only(search.statistics.reported_evaluations_by_output_population) ≈ [evaluations, 0.0]
    @test any(member -> member.loss == seed.loss, hall.members[hall.exists])
    @test populations[1][1].members[end].loss == seed.loss
    @test populations[1][2].members[end].loss > seed.loss
end

end
