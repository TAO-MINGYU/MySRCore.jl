module DeepCompositionSeedTests

using MySRCore, Random, Test

const SR = MySRCore.SymbolicRegression
const Seeds = SR.PopulationSeedingModule

@testset "Three nonlinear links and squared inputs can be seeded" begin
    rng = Xoshiro(729481)
    X = 2.3 .* rand(rng, 4, 320) .- 1.13
    Z = 2.8 .* rand(rng, 4, 128) .- 1.4
    options = SR.Options(; binary_operators=(+, -, *, /), unary_operators=(sin, cos, exp, sqrt, log),
        deterministic=true, save_to_file=false)
    functions = (
        x -> 0.24 .+ 0.47 .* x[2,:] .+ 1.49 .* sin.(2.31 .* log.(1.48 .+ exp.(0.79 .* x[4,:]))),
        x -> -0.34 .+ 1.32 .* log.(0.94 .+ sqrt.(0.73 .+ x[1,:].^2)),
        x -> 0.24 .+ 0.47 .* x[2,:] .+ 1.49 .* log.(0.79 .+ exp.(0.64 .* sqrt.(1.63 .+ x[4,:]))),
    )
    for predict in functions
        data = SR.Dataset(X, predict(X))
        SR.update_baseline_loss!(data, options)
        member, work = Seeds.deep_composition_seed(data, options)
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
