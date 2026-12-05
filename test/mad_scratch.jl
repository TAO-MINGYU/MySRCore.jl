using Statistics: median

@testset "MAD scratch is private and exactly equivalent" begin
    PS = MySRCore.SymbolicRegression.ParentSelectionModule
    reference(values) = begin
        finite = Float64[x for x in values if isfinite(x)]
        isempty(finite) && return Inf
        center = median(finite)
        max(0.0, median(abs.(finite .- center)))
    end
    rng = MersenneTwister(20261016)
    for T in (Float32, Float64), n in (0, 1, 2, 3, 7, 15, 27, 64, 257), trial in 1:40
        values = randn(rng, T, n + 2)
        if n > 0 && trial % 4 == 0
            values[rand(rng, 2:n+1)] = rand(rng, T[NaN, Inf, -Inf, -0.0, 0.0])
        end
        before = copy(values)
        input = view(values, 2:n+1)
        @test isequal(PS._mad(input), reference(input))
        @test isequal(values, before)
    end
    for values in ([floatmax(Float64),floatmax(Float64)],
        [-floatmax(Float64),floatmax(Float64)], [-0.0,0.0],
        [-Inf,Inf,NaN], [floatmin(Float64),nextfloat(0.0)], fill(3.0, 27))
        before = copy(values)
        @test isequal(PS._mad(values), reference(values))
        @test isequal(values, before)
    end
end
