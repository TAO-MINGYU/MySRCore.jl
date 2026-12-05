using MySRCore, Test, Random, LinearAlgebra

function projection_workspace_allocations(matrix, target)
    CO = MySRCore.SymbolicRegression.ConstantOptimizationModule
    cache = CO._ProjectionSVDCache()
    for _ in 1:3
        svd(matrix; full=false) \ target
        CO._projection_svd(cache, matrix) \ target
    end
    native = @allocated svd(matrix; full=false) \ target
    cached = @allocated CO._projection_svd(cache, matrix) \ target
    return native, cached
end

@testset "Projection workspaces preserve native factors and weighted solves" begin
    CO = MySRCore.SymbolicRegression.ConstantOptimizationModule
    rng = MersenneTwister(2026101902)
    expected_rng = copy(Random.default_rng())
    for T in (Float32, Float64), n in (16, 128), k in (2, 3, 4),
            family in (:well, :near_rank, :duplicate, :zero), weighted in (false, true)
        cache = CO._ProjectionSVDCache()
        for _ in 1:3
            raw = randn(rng, T, n, k)
            if family === :near_rank
                raw[:, end] = raw[:, 1] .+ T(1e-10) .* randn(rng, T, n)
            elseif family === :duplicate
                raw[:, end] = raw[:, 1]
            elseif family === :zero
                fill!(raw, 0)
            end
            # Native partial-affine designs are Float64 even for Float32 data.
            matrix = Float64.(raw)
            target = Float64.(randn(rng, T, n))
            if weighted
                weights = sqrt.([i % 5 == 0 ? 0.0 : Float64(1 + i % 3) for i in 1:n])
                matrix .*= weights
                target .*= weights
            end
            before, before_target = copy(matrix), copy(target)
            native = svd(matrix; full=false)
            previous = cache.workspace
            actual = CO._projection_svd(cache, matrix)
            @test isequal(actual.U, native.U)
            @test isequal(actual.S, native.S)
            @test isequal(actual.Vt, native.Vt)
            # Rank-zero NaN output must retain the native outcome.
            @test isequal(actual \ target, native \ target)
            @test isequal(matrix, before)
            @test isequal(target, before_target)
            @test previous === nothing || cache.workspace === previous
        end
    end
    @test rand(UInt64, 8) == rand(expected_rng, UInt64, 8)
end

@testset "Projection factor lifetimes, resizing and native fallbacks" begin
    CO = MySRCore.SymbolicRegression.ConstantOptimizationModule
    rng = MersenneTwister(2026101903)
    cache, other = CO._ProjectionSVDCache(), CO._ProjectionSVDCache()
    @test cache.workspace === nothing
    matrix = [1.0 0.0; 0.0 2.0; 0.0 0.0]
    target = [3.0, 8.0, 1.0]
    first_factor = CO._projection_svd(cache, matrix)
    @test first_factor \ target ≈ [3.0, 4.0] rtol=32eps(Float64)
    saved = copy(first_factor.U)
    workspace = cache.workspace
    second = CO._projection_svd(other, matrix .+ 0.3)
    @test isequal(first_factor.U, saved)
    @test other.workspace !== workspace
    @test second.U !== first_factor.U
    @test other.workspace.work !== workspace.work
    @test other.workspace.matrix !== workspace.matrix

    changed = matrix .+ [0.1 0.2; 0.3 0.4; 0.5 0.6]
    current = CO._projection_svd(cache, changed)
    @test cache.workspace === workspace
    @test isequal(saved, svd(matrix; full=false).U)
    @test isequal(current \ target, svd(changed; full=false) \ target)
    for (m,n) in ((2,4), (3,6), (6,2), (5,5), (8,3))
        input = randn(rng, m, n)
        y = randn(rng, m)
        previous = cache.workspace
        native, actual = svd(input; full=false), CO._projection_svd(cache, input)
        @test size(cache.workspace.matrix) == size(input)
        @test cache.workspace !== previous
        @test isequal(actual.U, native.U)
        @test isequal(actual.S, native.S)
        @test isequal(actual.Vt, native.Vt)
        @test isequal(actual \ y, native \ y)
    end
    workspace = cache.workspace
    for input in (Float32.(matrix), view(changed, :, :), transpose(changed),
            zeros(0,2), zeros(2,0), zeros(1,3), zeros(3,1))
        native, actual = svd(input; full=false), CO._projection_svd(cache, input)
        @test isequal(actual.U, native.U)
        @test isequal(actual.S, native.S)
        @test isequal(actual.Vt, native.Vt)
        @test cache.workspace === workspace
    end
    native = CO._projection_svd(nothing, matrix)
    @test isequal(native.U, svd(matrix; full=false).U)
    @test_throws ArgumentError CO._ProjectionSVDWorkspace(zeros(1,3))
    for (m,n) in ((16,2), (128,2), (128,4))
        input, y = randn(rng, m, n), randn(rng, m)
        native_bytes, cached_bytes = projection_workspace_allocations(input, y)
        @test cached_bytes < native_bytes
    end
end
