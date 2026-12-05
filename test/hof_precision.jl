@testset "HOF retains precise losses after cost rounding" begin
    SR = MySRCore.SymbolicRegression
    HOF = SR.HallOfFameModule
    for T in (Float32, Float64)
        X = reshape(T.(range(0.1, 1.0; length=32)), 1, :)
        data = SR.Dataset(X, T(2) .* vec(X) .+ T(1))
        options = SR.Options(binary_operators=(+, *), unary_operators=(),
            default_plugins=(), deterministic=true, parsimony=0.003)
        make_member(text) = SR.strip_metadata(SR.PopMember(data, SR.parse_expression(text;
            operators=options.operators, variable_names=["x1"],
            node_type=SR.Node{T,2}), options; deterministic=true), options, data)
        approximate = make_member(T === Float32 ? "2.0000002*x1+1.0" : "2.0000000001*x1+1.0")
        exact = make_member("2.0*x1+1.0")
        @test approximate.loss > exact.loss
        @test approximate.cost == exact.cost
        complexity = SR.compute_complexity(exact, options)
        @test complexity == SR.compute_complexity(approximate, options)
        hof = HOF.HallOfFame(options, data)
        HOF.update_hall_of_fame!(hof, approximate, data, options)
        @test hof.members[complexity].loss == approximate.loss
        HOF.update_hall_of_fame!(hof, exact, data, options)
        @test hof.members[complexity].loss == exact.loss
        HOF.update_hall_of_fame!(hof, approximate, data, options)
        @test hof.members[complexity].loss == exact.loss
    end
end
