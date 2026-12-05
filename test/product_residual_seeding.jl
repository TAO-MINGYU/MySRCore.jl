module ProductResidualSeedTests
using MySRCore,Random,Test
const SR=MySRCore.SymbolicRegression
const S=SR.PopulationSeedingModule
isdefined(S,:product_residual_seed) || Base.include(S,joinpath(@__DIR__,"../src/ProductResidualSeeding.jl"))
@testset "A nonlinear product and a separate response fit jointly" begin
    rng=Xoshiro(51942)
    X=2.4rand(rng,4,208).-1.2
    Z=2.9rand(rng,4,94).-1.45
    for (ops,f) in (
        ((cos,sin,exp),x->0.81.*cos.(1.31.*x[2,:].+0.32).*sin.(1.73.*x[4,:].-0.14).-
            0.69.*exp.(-1.13.*x[1,:]).+0.35.*x[3,:]),
        ((log,sin,sqrt),x->0.67.*log.(1.97.+x[1,:]).*sin.(1.31.*x[2,:].+0.23).+
            1.18.*sqrt.(2.32.-x[3,:]).-0.51.*x[4,:]),
    )
        opt=SR.Options(;binary_operators=(+,*),unary_operators=ops,maxsize=36,
            deterministic=true,save_to_file=false,input_stream=devnull)
        d=SR.Dataset(X,f(X));SR.update_baseline_loss!(d,opt)
        seed,work=S.product_residual_seed(d,opt)
        @test work>0
        @test seed!==nothing
        if seed!==nothing
            v,ok=SR.eval_tree_array(seed.tree,Z,opt)
            @test ok
            @test v ≈ f(Z) rtol=1e-7
        end
        @test S.product_residual_seed(d,opt;deadline_ns=0)==(nothing,0.)
        small,cost=S.product_residual_seed(d,opt;remaining=2.)
        @test small===nothing && cost<=2
    end
    opt=SR.Options(;binary_operators=(+,*),unary_operators=(sin,exp),maxsize=36,
        deterministic=true,save_to_file=false,input_stream=devnull)
    d=SR.Dataset(X,exp.(sin.(X[1,:].*X[2,:].+X[3,:].*X[4,:])))
    SR.update_baseline_loss!(d,opt)
    @test first(S.product_residual_seed(d,opt))===nothing
end
end
