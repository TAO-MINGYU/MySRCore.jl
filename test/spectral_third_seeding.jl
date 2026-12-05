module SpectralThirdSeedTests

using MySRCore, Random, Test

const SR = MySRCore.SymbolicRegression
const Seeds = SR.PopulationSeedingModule

@testset "Residual spectra recover weak periodic addends" begin
    rng = Xoshiro(683779)
    X = 2.1 .* rand(rng, 5, 240) .- 1.05
    Z = 2.5 .* rand(rng, 5, 128) .- 1.25
    options = SR.Options(; binary_operators=(+, -, *, /), unary_operators=(sin, cos, exp, log, sqrt),
        maxsize=35, deterministic=true, save_to_file=false)
    functions = (
        x -> 0.87 .* cos.(14.9 .* x[3,:] .+ 0.32) .+ 0.72 .* sqrt.(1.8 .+ x[2,:]) .-
            1.23 .* exp.(0.87 .* x[1,:] .* x[4,:]) .+ 0.24 .* x[5,:],
        x -> -1.17 .* sin.(12.7 .* x[1,:] .- 0.61) .+ 0.82 .* log.(1.71 .+ x[3,:]) .+
            0.79 ./ (1.42 .+ x[5,:].^2),
    )
    for predict in functions
        data = SR.Dataset(X, predict(X))
        SR.update_baseline_loss!(data, options)
        member, work = Seeds.spectral_third_seed(data, options)
        @test member !== nothing
        @test work > 0
        if member !== nothing
            observed, valid = SR.eval_tree_array(member.tree, Z, options)
            @test valid
            @test observed ≈ predict(Z) rtol=1e-8
        end
    end
end

end
