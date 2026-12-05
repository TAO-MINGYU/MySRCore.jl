module SparseMixedQuotientTests
using MySRCore,Random,Test
const SR = MySRCore.SymbolicRegression
const S = SR.PopulationSeedingModule
isdefined(S,:sparse_mixed_quotient_seed) || Base.include(S,joinpath(@__DIR__,"../src/SparseQuotientSeeding.jl"))
@testset "Sparse terms can appear on both sides of a quotient" begin
    rng = Xoshiro(91377)
    X = 2rand(rng,4,224).-1
    Z = 2.5rand(rng,4,80).-1.25
    options = SR.Options(;binary_operators=(+,*,/),unary_operators=(sin,exp),
        maxsize=38,deterministic=true,save_to_file=false,input_stream=devnull)
    models = (
        x->(1.2 .+ 0.71.*x[1,:] .- 0.32.*x[2,:].*x[3,:])./(2.4 .+ 0.39.*x[1,:].^2 .+ 0.27.*x[4,:]),
        x->(0.79.*sin.(1.37.*x[2,:].-0.19) .+ 0.55.*x[1,:].*x[4,:])./(2.2 .+ 0.37.*exp.(-0.84.*x[3,:]) .+ 0.21.*x[1,:]),
    )
    for f in models
        data=SR.Dataset(X,f(X)); SR.update_baseline_loss!(data,options)
        seed,work=S.sparse_mixed_quotient_seed(data,options)
        @test seed!==nothing
        @test work>1
        if seed!==nothing
            v,ok=SR.eval_tree_array(seed.tree,Z,options)
            @test ok
            @test v ≈ f(Z) rtol=1e-7
        end
        limited,cost=S.sparse_mixed_quotient_seed(data,options;remaining=2.)
        @test limited===nothing && cost<=2
    end
    d=SR.Dataset(X,sin.(exp.(X[1,:]+X[2,:])).+0.3.*X[3,:])
    SR.update_baseline_loss!(d,options)
    @test first(S.sparse_mixed_quotient_seed(d,options))===nothing
end
end
