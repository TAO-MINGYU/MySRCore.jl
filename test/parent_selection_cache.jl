using MySRCore, Test, Random, Statistics

module ParentSelectionCacheOracle
using Random, Statistics

mad(values) = median(abs.(values .- median(values)))

"""Independent matrix oracle with an explicit persistent case permutation."""
function select(errors, cases, rng, mode, epsilon, weights)
    if weights !== nothing
        keys = [log(-log1p(-rand(rng))) - log(Float64(weights[i])) for i in cases]
        cases[:] = cases[sortperm(keys)]
    end
    remaining = collect(axes(errors, 1))
    for position in eachindex(cases)
        if weights === nothing
            other = rand(rng, position:length(cases))
            cases[position], cases[other] = cases[other], cases[position]
        end
        column = cases[position]
        values = Float64[errors[i, column] for i in remaining]
        best = minimum(values)
        tolerance = if mode === :mad_population
            max(mad(Float64[errors[i, column] for i in axes(errors, 1)]), something(epsilon, 0.0))
        elseif mode === :mad
            max(mad(values), something(epsilon, 0.0))
        elseif mode === :absolute
            Float64(epsilon)
        else
            Float64(epsilon) * max(abs(best), mad(values))
        end
        remaining = [i for i in remaining if Float64(errors[i, column]) <= best + tolerance]
        length(remaining) == 1 && return only(remaining)
    end
    return rand(rng, remaining)
end

function first_constant(node)
    node.degree == 0 && return node.constant ? node : nothing
    found = first_constant(node.l)
    found === nothing || return found
    return node.degree == 2 ? first_constant(node.r) : nothing
end
end

@testset "Parent selection cache and unused population signatures" begin
    SR = MySRCore.SymbolicRegression
    PS = SR.ParentSelectionModule
    for T in (Float32, Float64), weighted in (false, true),
        mode in (:mad, :mad_population, :absolute, :relative)
        epsilon = mode in (:mad, :mad_population) ? nothing : 0.025
        options = SR.Options(; binary_operators=(+,*), unary_operators=(sin,),
            parent_selection=:epsilon_lexicase, epsilon_mode=mode, epsilon,
            default_plugins=(), deterministic=true, save_to_file=false, maxsize=30)
        x = T.(range(-1.25, 1.75; length=128))
        X = vcat(reshape(x, 1, :), reshape(sin.(T(1.7).*x), 1, :))
        y = T(0.7).*x .+ T(0.2).*vec(X[2, :])
        weights = weighted ? T.(range(0.1, 2.0; length=128)) : nothing
        weighted && (weights[3:11:end] .= 0)
        full = SR.Dataset(X, y; weights)
        SR.update_baseline_loss!(full, options)
        indexed = weighted != (T === Float32)
        dataset = indexed ? SR.batch(full, collect(1:2:128)) : full
        members = [SR.PopMember(dataset,
            SR.parse_expression("($(0.03*i)*x1+$(0.01*(i-12)))+0.3*sin(x2+$(0.04*i))";
                operators=options.operators, variable_names=["x1","x2"],
                node_type=SR.Node{T,2}), options; deterministic=true, ref=i, parent=0)
            for i in 1:32]
        rng, oracle_rng = MersenneTwister(77301), MersenneTwister(77301)
        context = PS.make_parent_selection_context(dataset, options; rng)
        cases = weighted ? findall(>(0), dataset.weights) : collect(1:dataset.n)
        original_arrays = copy(full.X), copy(full.y), deepcopy(full.weights)
        for (event, expected_misses) in zip((:initial, :inplace, :replacement, :reorder), (32,33,34,34))
            if event === :inplace
                node = ParentSelectionCacheOracle.first_constant(SR.get_tree(members[2].tree))
                node.val += T(0.125)
            elseif event === :replacement
                members[7] = copy(members[8])
                members[7].ref = 7007
            elseif event === :reorder
                reverse!(members)
            end
            losses = [SR.LossFunctionsModule.eval_case_losses(member.tree, dataset, options;
                weighted=false) for member in members]
            errors = permutedims(reduce(hcat, losses))
            before = [(member.ref, member.parent, member.birth,
                SR.string_tree(member.tree, options; pretty=false)) for member in members]
            clock = SR.UtilsModule.pseudo_time[]
            for _ in 1:8
                expected = ParentSelectionCacheOracle.select(errors, cases, oracle_rng,
                    mode, epsilon, weighted ? dataset.weights : nothing)
                actual = PS.epsilon_lexicase_parent(members, dataset, options;
                    plugin_states=(), context)
                @test actual === members[expected]
                @test context.case_indices == cases
                @test rand(copy(rng), UInt64, 8) == rand(copy(oracle_rng), UInt64, 8)
            end
            @test context.cache_misses == expected_misses
            @test context.num_evals == expected_misses * (indexed ? 0.5 : 1.0)
            @test length(context.case_losses) == 32
            @test length(context.population_signature) == (mode === :mad_population ? 32 : 0)
            @test all(isequal(context.case_losses[member], losses[i]) for (i, member) in enumerate(members))
            if mode === :mad_population
                @test all(isequal(context.epsilon_cache[i],
                    ParentSelectionCacheOracle.mad(Float64[errors[j,i] for j in axes(errors,1)]))
                    for i in keys(context.epsilon_cache))
            else
                @test isempty(context.epsilon_cache)
            end
            @test before == [(member.ref, member.parent, member.birth,
                SR.string_tree(member.tree, options; pretty=false)) for member in members]
            @test SR.UtilsModule.pseudo_time[] == clock
        end
        @test isequal((full.X, full.y, full.weights), original_arrays)
    end
end
