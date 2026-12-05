module OptimizeMutationRNGTests
using MySRCore, Random, Test
const SR = MySRCore.SymbolicRegression

@testset "Optimize mutation uses the supplied RNG" begin
    X = reshape(collect(range(-1.0, 1.0; length=31)), 1, :)
    data = SR.Dataset(X, 1.7 .* vec(X) .+ 0.25)
    options = SR.Options(;
        binary_operators=(+, *), unary_operators=(), default_plugins=(),
        deterministic=true, optimizer_algorithm="NelderMead", optimizer_nrestarts=3,
        optimizer_options=(iterations=1,),
    )
    tree = SR.parse_expression("2.3*x1 + 1.1";
        operators=options.operators, variable_names=["x1"], node_type=SR.Node{Float64,2})
    initial = SR.PopMember(data, tree, options; deterministic=true)
    continuation(rng) = rand(copy(rng), UInt64, 4)
    function trial(global_seed)
        parent = copy(initial)
        rng = MersenneTwister(901)
        SR.UtilsModule.pseudo_time[] = 0
        Random.seed!(global_seed)
        global_before, scoped_before = continuation(Random.default_rng()), continuation(rng)
        result = SR.MutateModule.mutate!(copy(parent.tree), parent, SR.OptimizeMutation(), options;
            trace=nothing, dataset=data, rng)
        return (;
            parameters=bitstring.(first(SR.get_scalar_constants(result.member.tree))),
            loss=bitstring(result.member.loss), cost=bitstring(result.member.cost),
            birth=result.member.birth, evaluations=result.num_evals,
            global_before, global_after=continuation(Random.default_rng()),
            scoped_before, scoped_after=continuation(rng),
        )
    end
    old_birth = SR.UtilsModule.pseudo_time[]
    old_rng = copy(Random.default_rng())
    try
        a,b = trial(11),trial(29)
        @test (a.parameters,a.loss,a.cost,a.birth,a.evaluations,a.scoped_after) ==
            (b.parameters,b.loss,b.cost,b.birth,b.evaluations,b.scoped_after)
        @test a.global_before == a.global_after
        @test b.global_before == b.global_after
        @test a.scoped_before != a.scoped_after
        @test b.scoped_before != b.scoped_after
    finally
        SR.UtilsModule.pseudo_time[] = old_birth
        copy!(Random.default_rng(), old_rng)
    end
end
end
