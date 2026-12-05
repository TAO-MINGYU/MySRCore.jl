module ResidualPairTests
using MySRCore,Random,Test
const SR=MySRCore.SymbolicRegression
const S=SR.PopulationSeedingModule
isdefined(S,:residual_pair_seed) || Base.include(S,joinpath(@__DIR__,"../src/ResidualPairSeeding.jl"))
@testset "A fitted nonlinear branch nominates a second branch on its residual" begin
    rng=Xoshiro(17393)
    X=2rand(rng,4,256).-1
    Z=2.38rand(rng,4,96).-1.19
    for (operators,f) in (
        ((sin,exp),x->(0.7 .+ 0.5 .* x[3,:]).*sin.(1.31.*x[1,:].+0.3) .+
            (0.6 .- 0.33 .* x[4,:]).*exp.(-0.91.*x[2,:])),
        ((log,sin),x->0.8.*log.(2.1.+x[1,:]).*sin.(1.63.*x[3,:].-0.14) .+ 0.57 .* x[4,:].*x[2,:]),
    )
        opt=SR.Options(;binary_operators=(+,*),unary_operators=operators,maxsize=36,
            deterministic=true,save_to_file=false,input_stream=devnull)
        data=SR.Dataset(X,f(X));SR.update_baseline_loss!(data,opt)
        seed,work=S.residual_pair_seed(data,opt)
        @test seed!==nothing
        @test work>1
        if seed!==nothing
            v,ok=SR.eval_tree_array(seed.tree,Z,opt)
            @test ok
            @test v ≈ f(Z) rtol=1e-7
        end
        limited,cost=S.residual_pair_seed(data,opt;remaining=2.)
        @test limited===nothing && cost<=2
    end
end
end
