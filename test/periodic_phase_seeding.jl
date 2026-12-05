module PeriodicPhaseSeedTests
using MySRCore, Random, Test
const SR=MySRCore.SymbolicRegression
const P=SR.PopulationSeedingModule
isdefined(P,:periodic_phase_seed) || Base.include(P,joinpath(@__DIR__,"../src/PeriodicPhaseSeeding.jl"))

@testset "Carrier and modulation frequencies are jointly recovered" begin
    rng=Xoshiro(85029)
    X=4.2rand(rng,3,384).-1.85
    Z=4.9rand(rng,3,120).-2.2
    f(x)=0.21 .+0.14.*x .+1.41.*sin.(7.72.*x.+0.63.*sin.(1.03.*x.-0.23))
    opts=SR.Options(;binary_operators=(+, *, -),unary_operators=(sin,cos),deterministic=true,save_to_file=false)
    data=SR.Dataset(X,f(X[2,:]))
    SR.update_baseline_loss!(data,opts)
    member,work=P.periodic_phase_seed(data,opts)
    @test member!==nothing
    @test work>0
    if member!==nothing
        v,ok=SR.eval_tree_array(member.tree,Z,opts)
        @test ok
        @test v≈f(Z[2,:]) rtol=1e-8
    end
end
end
