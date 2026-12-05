module ShortQuotientSeedTests
using MySRCore, Random, Statistics, Test
const SR = MySRCore.SymbolicRegression
const S = SR.PopulationSeedingModule

@testset "A quotient of short atoms replays two fitted branches on native inputs" begin
    X = 2 .* rand(Xoshiro(7311),3,160) .- 1
    X[:,1] .= 1
    independent = 2.2 .* rand(Xoshiro(919),3,64) .- 1.1
    target(x) = (0.12 .+ 1.17 .* cos.(1.56 .* x[1,:] .+ 0.12)) ./
        (1 .+ 0.41 .* x[2,:].^2)
    opts = SR.Options(; binary_operators=(+,*,/), unary_operators=(cos,), maxsize=36,
        deterministic=true, save_to_file=false, input_stream=devnull)
    function propose(values)
        data = SR.Dataset(X, values)
        SR.update_baseline_loss!(data,opts)
        return S.short_term_projection_seed(data,opts)
    end
    seed, work = propose(target(X))
    @test seed !== nothing
    @test work > 1
    if seed !== nothing
        prediction, complete = SR.eval_tree_array(seed.tree,independent,opts)
        @test complete
        @test prediction ≈ target(independent) rtol=1e-7
        @test any(n -> n.degree==2 && opts.operators.binops[n.op] === (/), SR.get_tree(seed.tree))
    end
    y = target(X)
    y[121:end] .+= 0.3
    @test first(propose(y)) === nothing
end
end
