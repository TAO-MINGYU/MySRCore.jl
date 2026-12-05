module MultivariatePhaseSeedTests

using MySRCore, Random, Test
const SR = MySRCore.SymbolicRegression
const Seeds = SR.PopulationSeedingModule

@testset "A fitted link can depend on several cross-variable polynomial terms" begin
    X = 1.7 .* rand(Xoshiro(771236),4,384) .- 0.85
    probe = 2.2 .* rand(Xoshiro(204212),4,128) .- 1.1
    targets = (
        x -> 0.48 .+ 0.29 .* x[4,:] .+ 1.06 .* log.(1.8 .+ 0.61 .* x[1,:] .+
            0.54 .* x[2,:] .* x[3,:] .- 0.34 .* x[3,:].^2),
        x -> -0.27 .+ (0.64 .+ 0.78 .* x[4,:]) .* exp.(0.71 .* x[1,:] .-
            0.26 .* x[2,:].^2 .+ 0.38 .* x[1,:] .* x[3,:]),
        x -> -0.31 .+ 0.26 .* x[4,:] .+ 1.22 .* sin.(0.57 .+ 1.33 .* x[1,:] .+
            0.78 .* x[1,:] .* x[2,:] .- 0.64 .* x[3,:].^2),
    )
    options = SR.Options(;binary_operators=(+, -, *, /),unary_operators=(sin,cos,exp,log,sqrt),
        maxsize=35,deterministic=true,default_plugins=(), save_to_file=false)
    ops = (;add=1,multiply=3,inv=4,sin=1,cos=2,exp=3,log=4,sqrt=5)
    for target in targets
        data = SR.Dataset(X,target(X))
        SR.update_baseline_loss!(data,options)
        seed,work = Seeds.multivariate_phase_seed(data,options,ops)
        @test seed !== nothing
        @test work > 1
        if seed !== nothing
            result,valid = SR.eval_tree_array(seed.tree,probe,options)
            @test valid
            @test result ≈ target(probe) rtol=1e-7
        end
    end
    _,budget_work = Seeds.multivariate_phase_seed(SR.Dataset(X,first(targets)(X)),options,ops;remaining=40)
    @test budget_work <= 40
end

end
