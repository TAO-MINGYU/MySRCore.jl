module DenominatorResponseTests
using MySRCore,Random,Test
const SR=MySRCore.SymbolicRegression
const S=SR.PopulationSeedingModule
isdefined(S,:denominator_projection_seed) || Base.include(S,joinpath(@__DIR__,"../src/DenominatorProjectionSeeding.jl"))
@testset "Nonlinear denominators govern several fitted response coefficients" begin
    rng=Xoshiro(8315)
    X=2rand(rng,4,320).-1
    Z=2.3rand(rng,4,160).-1.15
    for (ops,f) in (
        ((sqrt,),x->0.73 .+ 0.27.*x[3,:] .+ (0.82.*x[1,:].-0.43.*x[2,:].*x[3,:])./(0.67.+sqrt.(1.7.-x[4,:]))),
        ((sin,exp),x->0.61 .+ (0.82.*sin.(1.32.*x[1,:].+0.21) .- 0.47.*x[2,:])./(1.35.+exp.(-0.83.*x[3,:]))),
    )
        options=SR.Options(;binary_operators=(+,*,/),unary_operators=ops,maxsize=36,
            deterministic=true,save_to_file=false,input_stream=devnull)
        data=SR.Dataset(X,f(X));SR.update_baseline_loss!(data,options)
        seed,work=S.denominator_projection_seed(data,options)
        @test seed!==nothing
        @test work>0
        if seed!==nothing
            v,ok=SR.eval_tree_array(seed.tree,Z,options)
            @test ok
            @test v ≈ f(Z) rtol=1e-7
        end
        @test S.denominator_projection_seed(data,options;deadline_ns=0)==(nothing,0.)
        limited,cost=S.denominator_projection_seed(data,options;remaining=2.)
        @test limited===nothing && cost<=2
    end
    options=SR.Options(;binary_operators=(+,*,/),unary_operators=(exp,),maxsize=36,
        deterministic=true,save_to_file=false,input_stream=devnull)
    data=SR.Dataset(X,exp.(X[1,:].*X[2,:].+X[3,:].*X[4,:]))
    SR.update_baseline_loss!(data,options)
    @test first(S.denominator_projection_seed(data,options))===nothing
end
end
