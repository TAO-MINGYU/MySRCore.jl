module ShortTermProjectionSeedTests
using MySRCore, Random, Test
const SR = MySRCore.SymbolicRegression
const S = SR.PopulationSeedingModule

opts(; kws...) = SR.Options(; binary_operators=(+, *, /), unary_operators=(sin, cos, exp),
    maxsize=37, deterministic=true, save_to_file=false, input_stream=devnull, kws...)
function proposal(X, y, options)
    data = SR.Dataset(X, y)
    SR.update_baseline_loss!(data, options)
    return S.short_term_projection_seed(data, options)
end

@testset "Joint projection proposes coupled terms on native inputs" begin
    X = 3.4 .* rand(Xoshiro(8181), 4, 192) .- 1.7
    test = 4.2 .* rand(Xoshiro(9139), 4, 128) .- 2.1
    coupled(x) = 0.4 .+ 1.1 .* x[1,:] .* cos.(1.15 .* x[3,:] .- 0.31) .- 0.6 .* x[2,:]
    product_phase(x) = 0.2 .+ 0.8 .* sin.(0.81 .* x[2,:] .* x[3,:] .+ 0.18) .- 0.7 .* x[1,:] .* x[4,:]
    for target in (coupled, product_phase)
        options = opts()
        seed, work = proposal(X, target(X), options)
        @test seed !== nothing
        @test work > 1
        if seed !== nothing
            v, complete = SR.eval_tree_array(seed.tree, test, options)
            @test complete
            @test v ≈ target(test) rtol=1e-7
        end
    end
    y = coupled(X)
    @test proposal(X, y, opts(unary_operators=())) == (nothing, 0.0)
    @test proposal(X, y, opts(binary_operators=(+,))) == (nothing, 0.0)
    @test proposal(X, y, opts(max_evals=1)) == (nothing, 0.0)
    limited, work = proposal(X, y, opts(max_evals=180))
    @test 0 <= work <= 180
    if limited !== nothing
        @test work > 1
    end
    @test first(proposal(X, y, opts(maxsize=5))) === nothing
    disturbed = copy(y)
    disturbed[145:end] .+= 0.2
    @test first(proposal(X, disturbed, opts())) === nothing
end
end
