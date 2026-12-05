module AdditiveProjectionSeedTests

using MySRCore, Random, Test
const SR = MySRCore.SymbolicRegression
const S = SR.PopulationSeedingModule

@testset "Conditional additive projections separate independent links" begin
    train = 1.6 .* rand(Xoshiro(12381), 3, 384) .- 0.8
    probe = 2.3 .* rand(Xoshiro(89911), 3, 80) .- 1.15
    fits = (
        ((log, sqrt), x -> 0.2 .+ 0.73 .* log.(x[1,:] .+ 1.8) .+
            0.61 .* sqrt.(1.4 .+ 0.44 .* x[2,:]) .+ 0.15 .* x[3,:]),
        ((exp,), x -> 0.21 .+ 0.83 .* exp.(0.8 .* x[1,:]) .-
            0.9 ./ (1 .+ 0.6 .* (x[2,:] .+ 0.13).^2)),
    )
    for (unary, target) in fits
        opts = SR.Options(; binary_operators=(+, *, /), unary_operators=unary, maxsize=36,
            deterministic=true, default_plugins=(), save_to_file=false)
        data = SR.Dataset(train, target(train))
        SR.update_baseline_loss!(data, opts)
        seed, work = S.additive_projection_seed(data, opts)
        @test seed !== nothing
        @test work > 1
        if seed !== nothing
            y, valid = SR.eval_tree_array(seed.tree, probe, opts)
            @test valid
            @test y ≈ target(probe) rtol=1e-7
        end
        _, bounded_work = S.additive_projection_seed(data, opts; remaining=30)
        @test bounded_work <= 30
    end
end

end
