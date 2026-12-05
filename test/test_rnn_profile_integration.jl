using Test, Random, MySRCore
const SR_RNN = MySRCore.SymbolicRegression
const PS_RNN = SR_RNN.PopulationSeedingModule
@testset "Conserved profile RNN budgets and true snapshots" begin
    X = rand(MersenneTwister(12), 3, 24)
    y = 1.5 .* X[1, :] .+ X[2, :]
    for groups in (1, 2, 3, 5)
        profiles = [SR_RNN.IslandProfile(; name=Symbol("group", g)) for g in 1:groups]
        options = Options(; default_plugins=(), binary_operators=(+, *), populations=groups,
            population_profiles=profiles, population_size=6, tournament_selection_n=2,
            maxsize=7, rnn_gpsr_seeding=true, rnn_gpsr_seed_strategy=:profile_diverse,
            rnn_gpsr_candidate_count=8, rnn_gpsr_proposal_count=3,
            rnn_gpsr_rounds=2, rnn_gpsr_ncycles_per_iteration=0,
            deterministic=true, seed=11, save_to_file=false)
        snapshots = Any[]
        PS_RNN.INITIALIZATION_SNAPSHOT_HOOK[] = s -> push!(snapshots, s)
        try
            equation_search(X, y; niterations=0, options, rnn_generator=(args...) -> [[2]],
                parallelism=:serial, progress=false, verbosity=0)
        finally
            PS_RNN.INITIALIZATION_SNAPSHOT_HOOK[] = nothing
        end
        @test length(snapshots) == 1
        snapshot = only(snapshots)
        @test length(snapshot.populations[1]) == groups
        @test sum(r["bootstrap_slots"] for r in snapshot.reports) == 8
        @test sum(r["proposal_slots"] for r in snapshot.reports) == 6
        @test sum(r["control_slots"] for r in snapshot.reports) == 6
        @test sum(r["lightweight_slots"] for r in snapshot.reports) == 2
        @test all(r -> r["pool_exact_count"] >= 1, snapshot.reports)
        for report in snapshot.reports, entry in report["populations"]
            @test length(unique(entry["rnn_exact_keys"])) == entry["actual"]
            @test entry["actual"] <= entry["requested"]
            @test length(entry["rnn_first_seen"]) == entry["actual"]
            @test all(>(0), entry["rnn_first_seen"])
            pop = snapshot.populations[1][entry["population"]]
            @test all(m -> SR_RNN.check_constraints(m.tree, SR_RNN.profiled_options(options, entry["population"]), 7), pop.members)
        end
    end
end

@testset "Template-local vocabulary and complete destination legality" begin
    X = rand(MersenneTwister(17), 3, 20)
    dataset = SR_RNN.Dataset(X, copy(X[3, :]); variable_names=["x1", "x2", "x3"])
    structure = TemplateStructure{(:f,)}(((; f), (x1, x2, x3)) -> f(x3); num_features=(; f=1))
    for exponent_mode in (nothing, :integer)
        options = Options(; expression_spec=TemplateExpressionSpec(; structure),
            binary_operators=(+, *, ^), population_profiles=[SR_RNN.IslandProfile(; name=:restricted)],
            populations=1, population_size=6, tournament_selection_n=2, default_plugins=(),
            maxsize=7, rnn_gpsr_seeding=true, rnn_gpsr_seed_strategy=:profile_diverse,
            exponent_mode, deterministic=true, seed=17, save_to_file=false)
        options = SR_RNN.with_feature_scope(options, [1, 2, 3], Dict(:restricted => [false, false, true]))
        local_options = SR_RNN.profiled_options(options, 1)
        tree = SR_RNN.create_expression(SR_RNN.Node(Float64; feature=1), local_options, dataset)
        member = SR_RNN.PopMember(dataset, tree, local_options; deterministic=true)
        @test SR_RNN.check_constraints(member.tree, dataset, local_options, 7)
        @test PS_RNN._training_token_sequences(member.tree, local_options, 1) == [[2]]
        @test PS_RNN._rnn_allowed_token_mask(dataset, local_options, [member])[2]
        prepared = PS_RNN._prepare_generated_seed(SR_RNN.Node(Float64; feature=1), dataset, local_options, MersenneTwister(1))
        @test prepared isa TemplateExpression
        @test SR_RNN.check_constraints(prepared, dataset, local_options, 7)
        @test PS_RNN.exact_expression_key(member) == PS_RNN.exact_expression_key(copy(member))
    end
    multi = TemplateStructure{(:f, :g)}(((; f, g), (x1, x2, x3)) -> f(x1, x3) + g(x3); num_features=(; f=2, g=1))
    options = Options(; expression_spec=TemplateExpressionSpec(; structure=multi), binary_operators=(+, *),
        population_profiles=[SR_RNN.IslandProfile(; name=:restricted)], populations=1,
        population_size=6, tournament_selection_n=2, default_plugins=(), maxsize=9,
        rnn_gpsr_seeding=true, rnn_gpsr_seed_strategy=:profile_diverse, deterministic=true, seed=17, save_to_file=false)
    options = SR_RNN.with_feature_scope(options, [1, 2, 3], Dict(:restricted => [false, false, true]))
    o = SR_RNN.profiled_options(options, 1)
    constant = SR_RNN.create_expression(SR_RNN.Node(Float64; val=0.5), o, dataset)
    member = SR_RNN.PopMember(dataset, constant, o; deterministic=true)
    mask = PS_RNN._rnn_allowed_token_mask(dataset, o, [member])
    @test mask[2] # g's first local argument binds to the permitted third column.
    @test mask[3] # f's second argument also binds to the permitted third column.
    illegal = PS_RNN._prepare_generated_seed(SR_RNN.Node(Float64; feature=1), dataset, o, MersenneTwister(1))
    @test !SR_RNN.check_constraints(illegal, dataset, o, 9) # f would refer to forbidden column 1.
end

@testset "Complex profile-diverse initialization and held-out prediction" begin
    X = reshape(ComplexF64.(range(-1, 1; length=20)) .+ 0.25im, 1, :)
    y = 1.25 .* vec(X) .+ 0.5
    o = Options(; default_plugins=(), binary_operators=(+, *), populations=1,
        population_size=6, tournament_selection_n=2, maxsize=7,
        rnn_gpsr_seeding=true, rnn_gpsr_seed_strategy=:profile_diverse,
        rnn_gpsr_candidate_count=8, rnn_gpsr_proposal_count=2, rnn_gpsr_rounds=1,
        rnn_gpsr_ncycles_per_iteration=0, should_optimize_constants=false,
        deterministic=true, seed=17, save_to_file=false)
    snapshots = Any[]
    PS_RNN.INITIALIZATION_SNAPSHOT_HOOK[] = s -> push!(snapshots, s)
    hof = try
        equation_search(X, y; niterations=0, options=o, guesses=["1.25*x1+0.5"],
            variable_names=["x1"], rnn_generator=(args...) -> [[1]],
            parallelism=:serial, progress=false, verbosity=0)
    finally
        PS_RNN.INITIALIZATION_SNAPSHOT_HOOK[] = nothing
    end
    @test only(snapshots).reports[1]["bootstrap_slots"] == 8
    @test only(snapshots).reports[1]["demand"] > 0
    indices = findall(hof.exists)
    @test !isempty(indices)
    best = indices[argmin([hof.members[i].loss for i in indices])]
    heldout = reshape(ComplexF64[-0.75-0.125im, 0.2-0.125im, 0.85-0.125im], 1, :)
    prediction, valid = SR_RNN.eval_tree_array(hof.members[best].tree, heldout, o.operators)
    @test valid
    @test all(isfinite, prediction)
    @test prediction ≈ 1.25 .* vec(heldout) .+ 0.5
end
