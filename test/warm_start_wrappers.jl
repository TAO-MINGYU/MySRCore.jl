using MySRCore, Test

@testset "Warm-start contracts survive sampling view order" begin
    SR = MySRCore.SymbolicRegression
    OS = SR.CoreModule.OptionsStructModule
    base(; maxsize=10, binary=(+, *)) = SR.Options(;
        binary_operators=binary, unary_operators=(), maxsize,
        default_plugins=(), save_to_file=false,
    )
    generation(options) = SR.with_operator_generation(options;
        operator_generation_weights=Dict(2 => [1., 2.]))
    sampling(options) = SR.with_feature_sampling(options, [1., 3.])

    original = sampling(generation(base()))
    reordered = generation(sampling(base()))
    @test OS.check_warm_start_compatibility(original, deepcopy(original)) === nothing
    @test OS.check_warm_start_compatibility(original, reordered) === nothing
    @test OS.check_warm_start_compatibility(reordered, original) === nothing

    for (changed_base, field) in ((base(maxsize=12), :maxsize),
                                (base(binary=(+, -)), :operators))
        changed = generation(sampling(changed_base))
        error = try
            OS.check_warm_start_compatibility(original, changed)
            nothing
        catch exception
            exception
        end
        @test error isa OS.WarmStartIncompatibleError
        if error isa OS.WarmStartIncompatibleError
            @test field in error.fields
        end
    end

    # An inner policy remains a real wrapper, not just its unwrapped Options.
    exponent(; bounds=(-2., 2.)) = SR.Options(;
        binary_operators=(+, ^), unary_operators=(), default_plugins=(),
        save_to_file=false, exponent_mode=:integer, exponent_range=bounds,
    )
    before = sampling(generation(exponent()))
    after = generation(sampling(exponent(bounds=(-3., 3.))))
    error = try
        OS.check_warm_start_compatibility(before, after)
        nothing
    catch exception
        exception
    end
    @test error isa OS.WarmStartIncompatibleError
    if error isa OS.WarmStartIncompatibleError
        @test error.fields == [:exponent_policy]
    end
end
