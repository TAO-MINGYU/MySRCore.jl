module ExponentialLinkSeedTests
using MySRCore, Random, Test
const SR = MySRCore.SymbolicRegression
const S = SR.PopulationSeedingModule

opts(; kws...) = SR.Options(; binary_operators=(+, *, /), unary_operators=(exp,),
    maxsize=36, deterministic=true, populations=2, population_size=8,
    tournament_selection_n=2, save_to_file=false, input_stream=devnull, kws...)
function propose(X, y, options)
    dataset = SR.Dataset(X, y)
    SR.update_baseline_loss!(dataset, options)
    return S.exponential_link_seed(dataset, options)
end

@testset "Training projection selects exponential links and replays their physical scales" begin
    X = 2 .* rand(Xoshiro(913), 3, 160) .- 1
    fresh = 2 .* rand(Xoshiro(629), 3, 53) .- 1
    X[2,:] .= 13 .+ 6 .* X[2,:]
    fresh[2,:] .= 13 .+ 6 .* fresh[2,:]
    ordinary(x) = 4.7 .- 0.9 .* exp.(0.18 .* x[2,:])
    quadratic(x) = 2.7 .- 2.2 .* exp.(-0.05 .* (x[2,:] .- 13.8).^2)
    reciprocal(x) = -0.41 .+ 2.5 ./ (1 .+ exp.(0.7 .- 1.8 .* x[3,:]))
    folded(x) = 1.2 .- 3.4 ./ (1 .+ exp.(0.33 .- 0.26 .* x[1,:] .+ 2.2 .* x[1,:].^2))
    for target in (ordinary, quadratic, reciprocal, folded)
        options = opts()
        seed, evaluations = propose(X, target(X), options)
        @test seed !== nothing
        @test evaluations > 1
        prediction, complete = SR.eval_tree_array(seed.tree, fresh, options)
        @test complete
        @test prediction ≈ target(fresh) rtol=1e-8
    end

    options = opts(binary_operators=(+, *))
    seed, _ = propose(X, ordinary(X), options)
    @test seed !== nothing
    @test first(propose(X, reciprocal(X), options)) === nothing
    @test propose(X, ordinary(X), opts(unary_operators=(sin,))) == (nothing, 0.0)
    @test first(propose(X, ordinary(X), opts(maxsize=5))) === nothing
    @test propose(X, ordinary(X), opts(max_evals=1)) == (nothing, 0.0)
    limited, spent = propose(X, ordinary(X), opts(max_evals=8))
    @test spent <= 8
    changed = ordinary(X)
    changed[121:end] .+= 0.2
    @test first(propose(X, changed, options)) === nothing
    @test first(propose(X, vec(X[1,:] .* X[3,:]), opts())) === nothing
    @test S._link_turns(1:5, [0., 2., 1., 3., 5.], 1e-9) == 2
end
end
