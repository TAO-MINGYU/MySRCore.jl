module LogSumCompositionSeedTests
using MySRCore, Random, Test
const SR=MySRCore.SymbolicRegression
const P=SR.PopulationSeedingModule
isdefined(P,:logsum_composition_seed) || Base.include(P,joinpath(@__DIR__,"../src/LogSumCompositionSeeding.jl"))

@testset "A logarithm can combine two independent nonlinear effects" begin
    rng=Xoshiro(44159)
    X=2.4rand(rng,4,320).-1.15
    Z=2.96rand(rng,4,110).-1.5
    f(x)=0.29 .+0.46.*x[2,:] .+1.54.*log.(exp.(1.72.*x[1,:]) .+
              0.68.*exp.(-0.87.*x[3,:]) .+0.57)
    opts=SR.Options(;binary_operators=(+, *, -),unary_operators=(exp,log),deterministic=true,save_to_file=false)
    data=SR.Dataset(X,f(X))
    SR.update_baseline_loss!(data,opts)
    member,work=P.logsum_composition_seed(data,opts)
    @test member!==nothing
    @test work>0
    if member!==nothing
        v,ok=SR.eval_tree_array(member.tree,Z,opts)
        @test ok
        @test v≈f(Z) rtol=1e-8
    end
end
end
