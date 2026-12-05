module OscillationSeedingTests

using MySRCore, Random, Test

const SR = MySRCore.SymbolicRegression
const Seeding = SR.PopulationSeedingModule

function options(; unary_operators=(sin, cos), kws...)
    return SR.Options(;
        binary_operators=(+, *, /), unary_operators, maxsize=20, default_plugins=(),
        populations=2, population_size=5, tournament_selection_n=2,
        seed=93071, deterministic=true, should_optimize_constants=false,
        save_to_file=false, input_stream=devnull, kws...,
    )
end

function training_dataset(x, y, opts)
    dataset = SR.Dataset(reshape(x, 1, :), y)
    SR.update_baseline_loss!(dataset, opts)
    return dataset
end

function cubic_case()
    rng = MersenneTwister(19629)
    x = (1.15 .+ 4.1 .* rand(rng, 768)) .* rand(rng, (-1, 1), 768)
    target(t) = -0.81 + 1.29 * cos(33.18 * t^3)
    return x, target
end

@testset "Sinusoidal initialization with different degrees and frequencies" begin
    opts = options()
    cubic_x, cubic_target = cubic_case()
    sine_x = collect(range(-3.0, 4.0; length=768))
    sine_target(t) = 1.2 - 0.71 * sin(13.42 * t)
    for (x, target) in ((sine_x, sine_target), (cubic_x, cubic_target))
        dataset = training_dataset(x, target.(x), opts)
        seed, evaluations = Seeding.oscillation_seed(dataset, opts)
        @test seed !== nothing
        @test evaluations > 1.0
        @test seed.loss / dataset.baseline_loss <= eps(Float64)
        @test SR.check_constraints(seed.tree, dataset, opts, opts.maxsize)
        fresh = [-4.23, -1.53, -0.45, 0.91, 2.13, 4.16]
        prediction, complete = SR.eval_tree_array(seed.tree, reshape(fresh, 1, :), opts)
        @test complete
        @test prediction ≈ target.(fresh) atol=1e-8
    end

    ordinary = training_dataset(sine_x, exp.(0.3 .* sine_x) .+ sine_x ./ 7, opts)
    @test first(Seeding.oscillation_seed(ordinary, opts)) === nothing
    disabled = options(unary_operators=(exp,))
    dataset = training_dataset(cubic_x, cubic_target.(cubic_x), disabled)
    @test Seeding.oscillation_seed(dataset, disabled) == (nothing, 0.0)
end

@testset "An oscillation seed enters the HOF with its native loss and accounting" begin
    x, target = cubic_case()
    y = target.(x)
    opts = options(early_stop_condition=1e-18)
    dataset = training_dataset(x, y, opts)
    seed, evaluations = Seeding.oscillation_seed(dataset, opts)
    _, product_evaluations = Seeding.multiplicative_seed(dataset, opts)
    _, polynomial_evaluations = Seeding.sparse_polynomial_seed(dataset, opts)
    _, temporal_evaluations = Seeding.temporal_polynomial_seed(dataset, opts)
    search = SR.equation_search(
        reshape(x, 1, :), y; options=opts, parallelism=:serial, niterations=1,
        verbosity=0, progress=false, runtests=false, return_state=true, return_statistics=true,
    )
    populations, hall = search.result
    @test search.statistics.dispatches.initial_submitted == [[0, 0]]
    @test only(search.statistics.reported_evaluations_by_output_population) ≈
        [product_evaluations + polynomial_evaluations + temporal_evaluations + evaluations, 0.0]
    @test any(member -> member.loss == seed.loss, hall.members[hall.exists])
    @test populations[1][1].members[end].loss == seed.loss
    @test populations[1][2].members[end].loss > seed.loss
end

end
