module CarrierPhaseTests
using MySRCore
const SR=MySRCore.SymbolicRegression
const S=SR.PopulationSeedingModule
using Random,Statistics,Test
function synth_carrier()
    rng=Xoshiro(42256)
    X=2rand(rng,5,240).-1
    Z=2.4rand(rng,5,96).-1.2
    opt=SR.Options(;binary_operators=(+,-,*,/),unary_operators=(sin,cos,exp,log,sqrt),
        deterministic=true,save_to_file=false,input_stream=devnull)
    ops=(;add=1,multiply=3,inv=4,sin=1,cos=2,exp=3,log=4,sqrt=5)
    fs=(x-> 0.61 .+ 1.24.*cos.(x[2,:].*(1.75.*exp.(0.83.*x[5,:]).+0.37).+0.41) .+
        0.29.*x[3,:].^2,
        x-> 0.42.*x[1,:].*x[4,:] .-0.91.*sin.(2.31.*x[3,:]./(1.49.-0.54.*x[2,:]).-0.32))
    for (id,f) in enumerate(fs)
        d=SR.Dataset(X,f(X));SR.update_baseline_loss!(d,opt)
        for (label,fn) in (("prior",(d,o)->S.multivariate_phase_seed(d,o,ops)),("carrier",S.carrier_phase_seed))
            timed=@timed fn(d,opt);member,work=timed.value
            vals,ok=member===nothing ? (nothing,false) : SR.eval_tree_array(member.tree,Z,opt)
            err=ok ? sqrt(mean(abs2,vals-f(Z)))/std(f(Z)) : Inf
            println(join((id,label,err,timed.time,work),"\t"));flush(stdout)
            label=="carrier" && @test err<1e-8
        end
        @test S.carrier_phase_seed(d,opt;deadline_ns=0)==(nothing,0.)
        limited,cost=S.carrier_phase_seed(d,opt;remaining=10.)
        @test limited===nothing && cost<=10.
    end
end
@testset "Frequency modulated by exponential and reciprocal links" begin
    synth_carrier()
end
end
