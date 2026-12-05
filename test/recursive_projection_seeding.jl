module RecursiveProjectionSeedTests
using MySRCore, Random, Test
const SR = MySRCore.SymbolicRegression
const S = SR.PopulationSeedingModule

@testset "Nested and multiplied branches share joint projection and native checks" begin
    X = 2 .* rand(Xoshiro(7210), 3, 160) .- 1
    X[:,1] .= 1
    probe = 2.2 .* rand(Xoshiro(2139), 3, 64) .- 1.1
    targets = (
        ((sin, cos), x -> 0.7 .+ 1.2 .* cos.(1.03 .* sin.(0.96 .* x[1,:] .+ 0.04) .+ 1.07 .* x[2,:])),
        ((log, sqrt), x -> 1.1 .- 0.7 .* sqrt.(1.64 .+ 0.98 .* x[2,:]) .* log.(1.57 .+ 1.03 .* x[1,:])),
    )
    for (unary, target) in targets
        opt = SR.Options(; binary_operators=(+, *, /), unary_operators=unary,
            maxsize=37, deterministic=true, save_to_file=false, input_stream=devnull)
        data = SR.Dataset(X,target(X))
        SR.update_baseline_loss!(data,opt)
        seed, work = S.short_term_projection_seed(data,opt)
        @test seed !== nothing
        @test work > 1
        if seed !== nothing
            v, complete = SR.eval_tree_array(seed.tree,probe,opt)
            @test complete
            @test v ≈ target(probe) rtol=1e-7
        end
    end
    phase = reshape(collect(range(-1.0, 1.0; length=64)), :, 1)
    term = S.ProjectionTerm(:sin, 1, 0, 0, 0.75, 0.0)
    loss, _, _, calls = S._joint_short_fit(phase, sin.(1.4 .* vec(phase)), [term], 2)
    @test isfinite(loss)
    @test calls == 2
end
end
