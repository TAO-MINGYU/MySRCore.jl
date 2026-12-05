module IntegerExponentTests

using Test, MySRCore, Random

const SR = MySRCore.SymbolicRegression
const EP = SR.CoreModule.ExponentPolicyModule
const CO = SR.ConstantOptimizationModule
const DE = SR.InterfaceDynamicExpressionsModule.DE

function options_for(mode; kws...)
    return Options(;
        binary_operators=[+, *, ^], exponent_mode=mode,
        default_plugins=(), populations=1, population_size=8,
        tournament_selection_n=2, ncycles_per_iteration=2,
        maxsize=15, deterministic=true, seed=72, save_to_file=false,
        optimizer_nrestarts=0, kws...,
    )
end

power(T, exponent) = Node(; op=3, children=(Node(T; feature=1), Node(; val=T(exponent))))

function integer_nodes(tree)
    return all(DE.get_tree(tree)) do node
        node.degree == 2 && node.op == 3 || return true
        rhs = DE.get_child(node, 2)
        rhs.degree == 0 && rhs.constant && isinteger(rhs.val) && -4 <= rhs.val <= 4
    end
end

@testset "Signed integer domains and invalid input" begin
    for removed in (:integral, :intergral)
        @test_throws ArgumentError options_for(removed)
    end
    for mode in (:integer,)
        options = options_for(mode)
        @test options.exponent_policy.mode === :integer
        @test options.exponent_policy.candidates == collect(-4:4)
        @test options.exponent_policy.max_denominator == 1
        for (bounds, expected) in (((-3, -1), -3:-1), ((1, 3), 1:3),
                                   ((-2.8, 3.2), -2:3), ((0, 0), 0:0))
            @test options_for(mode; exponent_range=bounds).exponent_policy.candidates == collect(expected)
        end
        @test_throws ArgumentError options_for(mode; exponent_range=(0.1, 0.9))
        @test_throws ArgumentError options_for(mode; exponent_max_denominator=2)
        @test_throws ArgumentError Options(; binary_operators=[+], exponent_mode=mode)
        for T in (Float32, Float64)
            for exponent in (-4, -3, -1, 0, 1, 2, 4)
                tree = power(T, exponent)
                @test EP.check_exponents(tree, options)
                X = reshape(T[-2, -1, 1, 2], 1, :)
                values, valid = SR.eval_tree_array(tree, X, options)
                @test valid
                @test values == vec(X) .^ exponent
            end
            @test !EP.check_exponents(power(T, -1.5), options)
            @test !EP.check_exponents(power(T, 0.5), options)
            variable = Node(; op=3, children=(Node(T; feature=1), Node(T; feature=1)))
            @test !EP.check_exponents(variable, options)
            _, valid = SR.eval_tree_array(power(T, -1), reshape(T[0], 1, :), options)
            @test !valid
        end
        for guess in ("x1^(-1.5)", "x1^x1")
            @test_throws r"exponent policy" equation_search(
                reshape([1.0, 2.0], 1, :), [1.0, 2.0]; options, guesses=[guess],
                niterations=0, parallelism=:serial, verbosity=0, progress=false,
            )
        end
    end
end

@testset "Signed integer exponents stay fixed during coefficient fitting" begin
    x = collect(range(-2.0, -0.5; length=24))
    for mode in (:integer,), exponent in (-3, 2)
        options = options_for(mode)
        data = Dataset(reshape(x, 1, :), 1.7 .* x .^ exponent)
        tree = Node(; op=2, children=(Node(; val=0.6), power(Float64, exponent)))
        member = PopMember(data, tree, options; deterministic=true)
        @test length(first(CO.get_search_parameters(member.tree, options))) == 1
        signature = EP.exponent_signature(member.tree, options)
        result, count = CO.optimize_constants(data, member, options; rng=MersenneTwister(11))
        @test count > 0
        @test result.loss < 1e-8
        @test EP.exponent_signature(result.tree, options) == signature
        @test integer_nodes(result.tree)
    end
end

@testset "Short searches preserve signed integer exponents" begin
    for T in (Float32, Float64)
        x = collect(range(T(-2), T(-0.5); length=24))
        for mode in (:integer,)
            options = options_for(mode)
            pops, hof = equation_search(
                reshape(x, 1, :), x .^ -3; options, guesses=["x1^(-3)"],
                niterations=2, return_state=true, parallelism=:serial,
                verbosity=0, progress=false,
            )
            population = only(only(pops)).members
            frontier = hof.members[hof.exists]
            @test !isempty(frontier)
            @test all(m -> integer_nodes(m.tree), population)
            @test all(m -> integer_nodes(m.tree), frontier)
            @test minimum(m.loss for m in frontier) == 0
        end
    end
end

end
