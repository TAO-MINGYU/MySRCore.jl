struct InitialFrontierCheckpointStop <: Exception end

@testset "Serial initial frontiers survive interruption" begin
    SR = MySRCore.SymbolicRegression
    X = reshape(collect(range(-1.0, 1.0; length=32)), 1, :)
    y = 2.0 .* vec(X) .+ 0.25
    for batching in (false, true), with_guesses in (false, true)
        mktempdir() do directory
            options = SR.Options(
                binary_operators=(+, *), unary_operators=(), default_plugins=(),
                populations=3, population_size=6, tournament_selection_n=2,
                ncycles_per_iteration=2, maxsize=10, seed=913, deterministic=true,
                parent_selection=:tournament, should_optimize_constants=false,
                should_simplify=false, child_refinement=:none,
                batching=batching, batch_size=8, save_to_file=true,
                output_directory=directory, input_stream=devnull,
            )
            path = joinpath(directory, "initial-checkpoint", "hall_of_fame.csv")
            snapshots = String[]
            stop_at = with_guesses ? 1 : 2
            previous = SR.PopulationSeedingModule.POPULATION_EXECUTION_HOOK[]
            try
                SR.PopulationSeedingModule.POPULATION_EXECUTION_HOOK[] = event -> begin
                    if event.iteration == 0 && event.population == stop_at
                        @test isfile(path)
                        push!(snapshots, read(path, String))
                        @test read(path * ".bak", String) == only(snapshots)
                        throw(InitialFrontierCheckpointStop())
                    end
                end
                @test_throws InitialFrontierCheckpointStop SR.equation_search(
                    X, y; options, niterations=2, parallelism=:serial,
                    runtests=false, verbosity=0, progress=false,
                    run_id="initial-checkpoint",
                    guesses=with_guesses ? ["2.0*x1+0.25"] : nothing,
                )
            finally
                SR.PopulationSeedingModule.POPULATION_EXECUTION_HOOK[] = previous
            end
            lines = split(strip(only(snapshots)), '\n')
            @test first(lines) == "Complexity,Loss,Equation"
            @test length(lines) > 1
            losses = Float64[]
            for line in lines[2:end]
                columns = split(line, ','; limit=3)
                expression = replace(columns[3][2:(end-1)], "\"\"" => "\"")
                tree = SR.parse_expression(expression; operators=options.operators,
                    variable_names=["x1"], node_type=SR.Node{Float64,2})
                prediction, complete = SR.eval_tree_array(tree, X, options)
                @test complete
                loss = sum(abs2, prediction .- y) / length(y)
                @test parse(Float64, columns[2]) ≈ loss atol=1e-12 rtol=1e-12
                push!(losses, loss)
            end
            with_guesses && @test minimum(losses) < 1e-25
        end
    end
end
