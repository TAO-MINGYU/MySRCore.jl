module ApproximateProjectionSeedTests
using MySRCore, Random, Statistics, Test
const SR = MySRCore.SymbolicRegression
const S = SR.PopulationSeedingModule

@testset "A near fit must pass both native replay folds and full-training admission" begin
    rng = Xoshiro(5129)
    X = 2 .* rand(rng, 2, 128) .- 1
    base = 0.41 .+ 1.2 .* X[1,:] .- 0.8 .* X[2,:]
    y = base .+ 0.01 .* randn(rng, 128)
    opts = SR.Options(; binary_operators=(+, *), unary_operators=(sin,), maxsize=15,
        deterministic=true, populations=2, population_size=8, tournament_selection_n=2,
        early_stop_condition=0.001, save_to_file=false, input_stream=devnull)
    function propose(values)
        data = SR.Dataset(X, values)
        SR.update_baseline_loss!(data, opts)
        return S.short_term_projection_seed(data, opts)
    end
    seed, work = propose(y)
    @test seed !== nothing
    @test work >= 2
    if seed !== nothing
        prediction, complete = SR.eval_tree_array(seed.tree, X, opts)
        @test complete
        for rows in (1:96, 97:128, 1:128)
            relative = sqrt(mean(abs2, prediction[rows] .- y[rows])) / std(y[rows]; corrected=false)
            @test 1e-5 < relative <= 0.05
        end
        result = SR.equation_search(X, y; options=opts, niterations=1, parallelism=:serial,
            progress=false, verbosity=0, runtests=false, return_state=true, return_statistics=true)
        populations, _ = result.result
        @test populations[1][1].members[end].loss ≈ seed.loss
        @test result.statistics.dispatches.initial_submitted == [[0,0]]
    end
    shifted = copy(y)
    shifted[97:end] .+= 0.25
    @test first(propose(shifted)) === nothing
end

@testset "Distinct verified projections initialize different islands" begin
    rng = Xoshiro(5812)
    X = 2 .* rand(rng,2,160) .- 1
    y = 0.37 .+ 1.2 .* X[1,:] .- 0.67 .* X[2,:] .+ 0.008 .* randn(rng,160)
    opts = SR.Options(;binary_operators=(+,*),unary_operators=(sin,cos,exp),
        maxsize=16,deterministic=true,populations=4,population_size=9,tournament_selection_n=2,
        early_stop_condition=0.01,save_to_file=false,input_stream=devnull)
    data = SR.Dataset(X,y)
    SR.update_baseline_loss!(data,opts)
    alternatives = SR.PopMember[]
    seed,_ = S.short_term_projection_seed(data,opts;alternates=alternatives)
    @test seed !== nothing
    @test 1 <= length(alternatives) <= 3
    if seed !== nothing
        expected = [seed; alternatives]
        @test length(Set(S._expression_tokens(m.tree,opts,2) for m in expected)) == length(expected)
        result = SR.equation_search(X,y;options=opts,niterations=1,parallelism=:serial,
            progress=false,verbosity=0,runtests=false,return_state=true,return_statistics=true)
        populations,_ = result.result
        @test result.statistics.dispatches.initial_submitted == [zeros(Int,4)]
        @test [populations[1][i].members[end].loss for i in eachindex(expected)] ≈
            [member.loss for member in expected]
    end
end
end
