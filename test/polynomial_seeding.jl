module PolynomialSeedingTests

using MySRCore, Random, Test

const SR = MySRCore.SymbolicRegression
const Seeding = SR.PopulationSeedingModule

function options(; binary_operators=(+, *, /), maxsize=15, kws...)
    return SR.Options(;
        binary_operators, unary_operators=(sin,), maxsize, seed=413, deterministic=true,
        populations=2, population_size=5, tournament_selection_n=2, default_plugins=(),
        should_optimize_constants=false, save_to_file=false, input_stream=devnull, kws...,
    )
end

function target(X::AbstractMatrix{T}) where {T}
    a, b = eachrow(X)
    return @. T(0.8) + a * (T(1.3) + b * b * (T(0.04) + T(0.007) * b))
end

function data(::Type{T}) where {T}
    rows = [(a, b) for a in (-0.9, -0.4, -0.1, 0.0, 0.4, 0.7, 1.2)
            for b in (-11.0, -6.0, -2.0, 0.0, 2.0, 5.0, 14.0)]
    return T.(reduce(hcat, collect.(rows)))
end

function proposal(X, y, opts; kws...)
    dataset = SR.Dataset(X, y; kws...)
    SR.update_baseline_loss!(dataset, opts)
    return Seeding.sparse_polynomial_seed(dataset, opts)
end

@testset "Sparse polynomial seeds compactly express cubic and quartic terms" begin
    opts = options()
    for T in (Float32, Float64)
        X = data(T)
        seed, evaluations = proposal(X, target(X), opts)
        @test seed !== nothing
        @test SR.compute_complexity(seed.tree, opts) == 15
        @test evaluations == 2.0
        fresh = T[-0.65 0.25 0.0; -7.0 9.0 2.0]
        prediction, complete = SR.eval_tree_array(seed.tree, fresh, opts)
        @test complete
        @test prediction ≈ target(fresh) rtol=32 * eps(T)
    end

    X = data(Float64)
    y = target(X)
    @test first(proposal(X, y, options(maxsize=14))) === nothing
    @test first(proposal(X, y, options(binary_operators=(+, /)))) === nothing
    @test first(proposal(X, y, opts; weights=ones(length(y)))) === nothing
    @test first(proposal(X[[1, 1], :], y, opts)) === nothing
    @test first(proposal(X, sin.(vec(X[2, :])), opts)) === nothing
end

@testset "The monomial width limit leaves room for more inputs at lower degree" begin
    X = 2 .* rand(MersenneTwister(8193), 7, 300) .- 1
    a, b, c, d, _, _, g = eachrow(X)
    y = @. 0.2 + 0.3 * a * b * g - 0.6 * c * d
    opts = options(maxsize=17)
    seed, evaluations = proposal(X, y, opts)
    @test seed !== nothing
    @test evaluations == 2.0
    prediction, complete = SR.eval_tree_array(seed.tree, X, opts)
    @test complete
    @test prediction ≈ y rtol=64 * eps(Float64)
end

@testset "Fresh searches publish and account for at most one polynomial seed" begin
    X = data(Float64)
    y = target(X)
    opts = options(early_stop_condition=1e-24)
    seed, evaluations = proposal(X, y, opts)
    search = SR.equation_search(
        X, y; options=opts, parallelism=:serial, niterations=1, verbosity=0,
        progress=false, runtests=false, return_state=true, return_statistics=true,
        guesses=["x1"],
    )
    populations, hall = search.result
    @test search.statistics.dispatches.initial_submitted == [[0, 0]]
    @test search.statistics.reported_evaluations_by_output_population == [[evaluations, 0.0]]
    @test minimum(member.loss for member in hall.members[hall.exists]) < 1e-24
    @test populations[1][1].members[end].loss == seed.loss
    @test populations[1][2].members[end].loss > seed.loss
    for pop in only(populations)
        @test SR.string_tree(first(pop.members).tree, opts) == "x1"
    end
end

end
