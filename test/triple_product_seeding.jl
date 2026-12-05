module TripleProductSeedingTests
using MySRCore, Random, Statistics, Test
const SR=MySRCore.SymbolicRegression
const S=SR.PopulationSeedingModule
isdefined(S,:triple_product_seed) || Base.include(S,joinpath(@__DIR__,"../src/TripleProductSeeding.jl"))
function check_pure_factors()
    rng=Xoshiro(48294)
    X=2rand(rng,5,240).-1
    Z=2.4rand(rng,5,128).-1.2
    opt=SR.Options(;binary_operators=(+,-,*,/),unary_operators=(sin,cos,exp,log,sqrt),
        maxsize=30,deterministic=true,save_to_file=false,input_stream=devnull)
    for f in (
        (x->0.41 .+ exp.(0.73.*x[3,:]).*sin.(9.13.*x[2,:].+0.27)./(1.29.+x[1,:].^2)),
        (x->-0.47 .+sqrt.(1.87.+x[4,:]).*log.(1.64.+x[1,:])./(1.47.+0.69.*x[3,:].^2)))
        d=SR.Dataset(X,f(X)); SR.update_baseline_loss!(d,opt)
        member,work=S.triple_product_seed(d,opt)
        @test work>0
        error=Inf
        if member!==nothing
            v,ok=SR.eval_tree_array(member.tree,Z,opt)
            ok && (error=sqrt(mean(abs2,v-f(Z)))/std(f(Z)))
        end
        @test error < 1e-8
        @test S.triple_product_seed(d,opt;deadline_ns=0)==(nothing,0.)
        limited,cost=S.triple_product_seed(d,opt;remaining=10.)
        @test limited===nothing && cost<=10
    end
end
@testset "Three nonlinear factors with independent arguments" begin
    check_pure_factors()
end
end
