module RationalSeedTests
using MySRCore, Random, Test
const SR = MySRCore.SymbolicRegression
const S = SR.PopulationSeedingModule

function opts(; kws...)
    return SR.Options(; binary_operators=(+, *, /), unary_operators=(),
        maxsize=36, populations=2, population_size=8, tournament_selection_n=2,
        deterministic=true, save_to_file=false, input_stream=devnull, kws...)
end

function proposal(X, y, options)
    dataset = SR.Dataset(X, y)
    SR.update_baseline_loss!(dataset, options)
    return S.sparse_rational_seed(dataset, options)
end

@testset "A sparse quotient is learned from training rows and replayed as a native tree" begin
    for T in (Float32, Float64)
        X = 2 .* rand(Xoshiro(8917), T, 3, 192) .- 1
        probe = 2 .* rand(Xoshiro(2319), T, 3, 64) .- 1
        opt = opts()
        linear(x) = (T(0.37) .+ T(1.7) .* x[2,:]) ./ (1 .+ T(0.18) .* x[3,:])
        quadratic(x) = (T(1.3) .* x[1,:] .* x[3,:] .- T(0.6) .* x[2,:]) ./
            (1 .+ T(0.6) .* x[1,:].^2 .+ T(0.21) .* x[2,:] .* x[3,:])
        for target in (linear, quadratic)
            seed, work = proposal(X, target(X), opt)
            @test seed !== nothing
            @test 2 <= work <= 3
            prediction, complete = SR.eval_tree_array(seed.tree, probe, opt)
            @test complete
            @test prediction ≈ target(probe) rtol=max(1e-10, 64 * eps(T))
            @test SR.compute_complexity(seed.tree, opt) <= opt.maxsize
        end
    end
end

@testset "Rational seeding respects withheld training rows, available operators and constraints" begin
    X = 2 .* rand(Xoshiro(221), 2, 128) .- 1
    y = (0.3 .+ X[1,:]) ./ (1 .+ 0.25 .* X[2,:])
    unseen = copy(y)
    unseen[97:end] .+= 0.02
    @test first(proposal(X, unseen, opts())) === nothing
    @test first(proposal(X, sin.(vec(X[1,:])), opts())) === nothing
    @test proposal(X, y, opts(binary_operators=(+, *))) == (nothing, 0.0)
    @test first(proposal(X, y, opts(maxsize=5))) === nothing

    # Fresh searches use the existing single head seed, first island and HOF.
    opt = opts(early_stop_condition=1e-20)
    seed, work = proposal(X, y, opt)
    run = SR.equation_search(X, y; options=opt, niterations=1, parallelism=:serial,
        progress=false, verbosity=0, runtests=false, return_state=true, return_statistics=true)
    populations, hall = run.result
    @test run.statistics.dispatches.initial_submitted == [[0, 0]]
    @test hall.members[SR.compute_complexity(seed.tree, opt)].loss < 1e-20
    @test populations[1][1].members[end].loss == seed.loss
    @test run.statistics.reported_evaluations_by_output_population[1][1] >= work
end
end
