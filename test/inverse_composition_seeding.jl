module InverseCompositionSeedTests
using MySRCore, Test, Random
const SR = MySRCore.SymbolicRegression
const S = SR.PopulationSeedingModule
isdefined(S,:inverse_composition_seed) || Base.include(S,joinpath(@__DIR__,"../src/InverseCompositionSeeding.jl"))

@testset "Projected compositions with independent nonlinear background" begin
    rng=Xoshiro(24017)
    X=2rand(rng,4,224).-1
    Z=2.16rand(rng,4,72).-1.08
    models=(
        ((sqrt,exp),x->-0.91.*exp.(-1.3.*sqrt.(1.5.-x[2,:])).+0.41),
        ((exp,sqrt),x->1.17.*sqrt.(0.83.+exp.(-0.64.*x[2,:])).-0.81.*x[1,:].*x[4,:]),
    )
    for (ops,f) in models
        options=SR.Options(;binary_operators=(+,*),unary_operators=ops,maxsize=35,
            deterministic=true,save_to_file=false,input_stream=devnull)
        data=SR.Dataset(X,f(X)); SR.update_baseline_loss!(data,options)
        seed,work=S.inverse_composition_seed(data,options)
        @test seed!==nothing
        @test work>0
        if seed!==nothing
            pred,ok=SR.eval_tree_array(seed.tree,Z,options)
            @test ok
            @test pred ≈ f(Z) rtol=1e-7
        end
        limited,cost=S.inverse_composition_seed(data,options;remaining=2)
        @test limited===nothing
        @test cost<=2
    end
end

@testset "A composition and its polynomial background can share an input" begin
    rng = Xoshiro(80973)
    X = 2rand(rng,3,256).-1
    Z = 2.24rand(rng,3,96).-1.12
    options = SR.Options(;binary_operators=(+,*),unary_operators=(sin,exp,log),
        deterministic=true,save_to_file=false)
    models = (
        x -> 0.32 .* x[2,:].^2 .+ 1.23 .* exp.(0.83 .* sin.(1.16 .* x[2,:])),
        x -> 1.53 .* log.(0.72 .+ exp.(-1.19 .* x[1,:])) .+ 0.41 .* x[1,:],
    )
    for target in models
        data = SR.Dataset(X,target(X))
        SR.update_baseline_loss!(data,options)
        seed,_ = S.inverse_composition_seed(data,options;shared_background=true)
        @test seed !== nothing
        predicted,valid = SR.eval_tree_array(seed.tree,Z,options)
        @test valid
        @test predicted ≈ target(Z) rtol=1e-8
    end
end
end
