using MySRCore, Test

@testset "Dimension-only API and static validation" begin
    SR = MySRCore.SymbolicRegression
    DA = SR.DimensionalAnalysisModule
    @test !isdefined(DA, :violates_dimensional_constraints)
    X = [1.0 2.0; 2.0 4.0]
    y = [0.5, 0.5]
    dimensions = [[1, 0, 0, 0, 0, 0, 0], [0, 0, 1, 0, 0, 0, 0]]
    dataset = SR.Dataset(X, y; X_dimensions=dimensions,
                         y_dimensions=[1, 0, -1, 0, 0, 0, 0])
    removed = (:X_units, :y_units, :dimensional_constraint_penalty,
               :dimensionless_constants_only)
    for name in removed, value in (nothing, false, true)
        keyword = NamedTuple{(name,)}((value,))
        for constructor in (() -> SR.Options(; keyword...),
                            () -> SR.Dataset(X, y; keyword...))
            error = try
                constructor()
                nothing
            catch exception
                exception
            end
            @test error isa Exception
            @test error isa Exception && occursin(string(name), sprint(showerror, error))
        end
    end
    for mode in (:empirical, :semi_theoretical, :theoretical)
        options = SR.Options(; formula_type=mode, binary_operators=(+, *, /),
                             unary_operators=(), default_plugins=())
        @test all(name -> !hasproperty(options, name), removed)
        valid = SR.parse_expression("x1 / x2"; operators=options.operators,
                                    variable_names=["x1", "x2"],
                                    node_type=SR.Node{Float64,2})
        invalid = SR.parse_expression("x1 + x2"; operators=options.operators,
                                      variable_names=["x1", "x2"],
                                      node_type=SR.Node{Float64,2})
        @test DA.validate_search_candidate(valid, dataset, options)
        @test DA.validate_search_candidate(invalid, dataset, options) == (mode === :empirical)
    end
    @test_throws ArgumentError SR.Dataset(X, y; X_dimensions=["m", "s"])
    @test_throws ArgumentError SR.Dataset(X, y; X_dimensions=dimensions, y_dimensions="m/s")
end
