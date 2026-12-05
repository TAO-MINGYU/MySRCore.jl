module PolynomialLinkSeedTests
using MySRCore, Random, Test
const SR = MySRCore.SymbolicRegression
const S = SR.PopulationSeedingModule

@testset "A native square root or logarithm encloses one fitted polynomial" begin
    X = 2 .* rand(Xoshiro(335),3,160) .- 1
    probe = 2.2 .* rand(Xoshiro(63),3,90) .- 1.1
    polynomial(x) = 3.0 .+ 0.4 .* x[2,:] .+ 0.9 .* x[1,:].^2 .- 0.5 .* x[1,:] .* x[3,:]
    for (op, target) in ((sqrt, x -> 1.4 .- 0.85 .* sqrt.(polynomial(x))),
                        (log, x -> -0.75 .+ 1.65 .* log.(polynomial(x))))
        opts = SR.Options(; binary_operators=(+,*), unary_operators=(op,),
            maxsize=40, deterministic=true, save_to_file=false, input_stream=devnull)
        function propose(y)
            data = SR.Dataset(X,y)
            SR.update_baseline_loss!(data,opts)
            return S.short_term_projection_seed(data,opts)
        end
        seed, work = propose(target(X))
        @test seed !== nothing
        @test work > 1
        if seed !== nothing
            predictions, complete = SR.eval_tree_array(seed.tree,probe,opts)
            @test complete
            @test predictions ≈ target(probe) rtol=1e-7
            @test any(n -> n.degree == 1, SR.get_tree(seed.tree))
        end
        shifted = target(X)
        shifted[121:end] .+= 0.35
        @test first(propose(shifted)) === nothing
    end
end
end
