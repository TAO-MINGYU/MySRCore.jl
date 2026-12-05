module WaveEnvelopeSeedTests
using MySRCore, Random, Test
const SR = MySRCore.SymbolicRegression
const P = SR.PopulationSeedingModule
isdefined(P,:wave_envelope_seed) || Base.include(P,joinpath(@__DIR__,"../src/WaveEnvelopeSeeding.jl"))

@testset "A waveform phase, envelope and background are fitted jointly" begin
    rng=Xoshiro(40273)
    opts=SR.Options(;binary_operators=(+, -, *, /),unary_operators=(exp,sin,cos),
        deterministic=true,default_plugins=(),save_to_file=false)
    for (bounds,target) in (
        ((-0.42,0.56), x->1.1 .+ 0.31 .* x.^2 .+
            1.27 .* exp.(-1.9 .* x) .* sin.(17 .* x.+7 .* x.^2 .+0.39)),
        ((-0.32,0.32), x->-0.45 .+ 1.34 .* exp.(-18 .* (x.+0.06).^2) .* cos.(21 .* x .+0.22)),
        ((0.04,0.64), x->1.2 .* exp.(-4.8 .* x) .* cos.(21 .* x .-0.32)./(x.+0.29)),
        ((0.03,0.39), x->1.3 .* exp.(-2.8 .* x) .* cos.(61 .* x .+0.39) .+ 0.19 ./(x.+0.18)),
    )
        lo,hi=bounds
        X=lo .+ (hi-lo).*rand(rng,3,384)
        y=target(X[2,:])
        Z=(lo-0.04) .+ (hi-lo+0.08).*rand(rng,3,112)
        dataset=SR.Dataset(X,y)
        SR.update_baseline_loss!(dataset,opts)
        seed,work=P.wave_envelope_seed(dataset,opts)
        @test work>0
        @test seed!==nothing
        if seed!==nothing
            v,ok=SR.eval_tree_array(seed.tree,Z,opts)
            @test ok
            @test v≈target(Z[2,:]) rtol=1e-8
        end
    end
end
end
