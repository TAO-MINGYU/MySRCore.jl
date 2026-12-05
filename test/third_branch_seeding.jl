module ThirdBranchSeedTests
using MySRCore,Random,Test
const SR=MySRCore.SymbolicRegression
const S=SR.PopulationSeedingModule
isdefined(S,:third_branch_seed) || Base.include(S,joinpath(@__DIR__,"../src/ThirdBranchSeeding.jl"))
@testset "Three fitted links can act on raw, quadratic, and interaction coordinates" begin
    rng=Xoshiro(58281)
    X=2.2rand(rng,5,240).-1.1
    Z=2.6rand(rng,5,96).-1.3
    for (ops,f) in (
        ((cos,exp),x->0.8.*cos.(1.4.*x[1,:].-0.24).*exp.(0.89.*x[2,:]) .+
            0.7./(1.8.+0.6.*x[3,:].^2).+0.27.*x[4,:]),
        ((sin,exp,sqrt),x->0.72.*sin.(1.37.*x[1,:].*x[3,:].-0.23) .-
            0.84.*exp.(0.93.*x[2,:]) .+ 0.87.*sqrt.(1.91.+x[4,:])),
    )
        opt=SR.Options(;binary_operators=(+,*,/),unary_operators=ops,maxsize=35,
            deterministic=true,save_to_file=false,input_stream=devnull)
        d=SR.Dataset(X,f(X));SR.update_baseline_loss!(d,opt)
        seed,work=S.third_branch_seed(d,opt)
        @test seed!==nothing
        @test work>0
        if seed!==nothing
            v,ok=SR.eval_tree_array(seed.tree,Z,opt)
            @test ok
            @test v ≈ f(Z) rtol=1e-7
        end
        @test S.third_branch_seed(d,opt;deadline_ns=0)==(nothing,0.)
        limited,cost=S.third_branch_seed(d,opt;remaining=2.)
        @test limited===nothing && cost<=2
    end
end
end
