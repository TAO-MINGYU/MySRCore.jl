module PhaseProductTests
using MySRCore
const SR=MySRCore.SymbolicRegression
const S=SR.PopulationSeedingModule
using Random,Statistics,Test
function synth_phase_product()
    rng=Xoshiro(921671)
    X=2rand(rng,5,240).-1
    Z=2.3rand(rng,5,120).-1.15
    opt=SR.Options(;binary_operators=(+,-,*,/),unary_operators=(sin,cos,exp,log,sqrt),
        deterministic=true,save_to_file=false,input_stream=devnull)
    fs=(x->0.37.*x[5,:].^2 .+ 1.24.*sin.(10.7.*x[2,:].+1.43.*x[4,:].+0.27).*log.(1.82.+0.73.*x[1,:]),
        x->0.28.*x[1,:].*x[4,:] .-0.91.*cos.(12.73.*x[3,:].-0.39).*sqrt.(1.61.+x[2,:].*x[5,:]))
    fs=(fs..., x-> 0.38.*x[2,:].^2 .+ 1.15.*log.(1.93.+x[1,:]).*cos.(13.06.*x[4,:].-0.33) .+ 0.72.*sin.(1.37.*x[5,:]))
    for (id,f) in enumerate(fs)
        d=SR.Dataset(X,f(X));SR.update_baseline_loss!(d,opt)
        for (label,fn) in (("existing-pair",S.residual_pair_seed),("phase-product",S.phase_product_seed))
            timed=@timed fn(d,opt);member,used=timed.value
            vals,ok=member===nothing ? (nothing,false) : SR.eval_tree_array(member.tree,Z,opt)
            err=ok ? sqrt(mean(abs2,vals-f(Z)))/std(f(Z)) : Inf
            label=="phase-product" && @test err<1e-8
            println(join((id,label,err,timed.time,used),"\t"));flush(stdout)
        end
        @test S.phase_product_seed(d,opt;deadline_ns=0)==(nothing,0.)
        limited,cost=S.phase_product_seed(d,opt;remaining=10.)
        @test limited===nothing && cost<=10.
    end
end
@testset "Phase products with polynomial and nonlinear residuals" begin
    synth_phase_product()
end
end
