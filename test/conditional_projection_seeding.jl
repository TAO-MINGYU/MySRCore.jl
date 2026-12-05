module ConditionalProjectionSeedTests
using MySRCore, Random, Test
const SR = MySRCore.SymbolicRegression
const S = SR.PopulationSeedingModule

@testset "A nonlinear component can carry a fitted linear amplitude or background" begin
    rng = Xoshiro(73251)
    X = 2rand(rng,4,224) .- 1
    probe = 2.1rand(rng,4,72) .- 1.05
    for (ops,target) in (
        ((exp,), x -> -0.41 .+ (0.72 .+ 0.59 .* x[4,:]) .* exp.(1.26 .* x[1,:] .* x[3,:])),
        ((sin,log), x -> 0.29 .+ 0.74 .* sin.(2.7 .* log.(2.01 .- 1.03 .* x[2,:]) .- 0.67) .+ 0.91 .* x[3,:]),
    )
        opt = SR.Options(; binary_operators=(+,*),unary_operators=ops,maxsize=45,
            deterministic=true, save_to_file=false, input_stream=devnull)
        data = SR.Dataset(X,target(X))
        SR.update_baseline_loss!(data,opt)
        seed,work = S.short_term_projection_seed(data,opt)
        @test work > 1
        @test seed !== nothing
        if seed !== nothing
            v,complete = SR.eval_tree_array(seed.tree,probe,opt)
            @test complete
            @test v ≈ target(probe) rtol=1e-7
        end
        tiny,used = S.short_term_projection_seed(data,opt; remaining=2)
        @test tiny === nothing
        @test used <= 2
    end
end
end
