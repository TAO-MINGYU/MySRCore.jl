module QuotientRoleSeedTests

using MySRCore, Random, Test

const SR = MySRCore.SymbolicRegression
const Seeds = SR.PopulationSeedingModule

@testset "Compound quotient terms can be found in both roles" begin
    rng = Xoshiro(641801)
    X = 2.3 .* rand(rng, 4, 320) .- 1.13
    Z = 2.8 .* rand(rng, 4, 128) .- 1.4
    options = SR.Options(; binary_operators=(+, -, *, /), unary_operators=(sin, cos, exp, sqrt, log),
        deterministic=true, save_to_file=false)
    functions = (
        x -> (1.2 .* log.(1.82 .+ x[1,:]) .+ 0.31) ./ (0.83 .+ exp.(0.55 .* x[3,:].^2)) .- 0.44,
        x -> (0.17 .+ exp.(0.43 .* sqrt.(1.7 .+ x[4,:]))) ./ (0.91 .+ x[2,:].^2) .+ 0.24,
    )
    for predict in functions
        data = SR.Dataset(X, predict(X))
        SR.update_baseline_loss!(data, options)
        member, work = Seeds.sparse_mixed_quotient_seed(data, options; role_pairs=true)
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
