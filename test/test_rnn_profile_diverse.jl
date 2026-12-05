using Test, Random, MySRCore
const RNN_SR = MySRCore.SymbolicRegression
const RNN_PS = RNN_SR.PopulationSeedingModule
@testset "Profile-diverse mechanism regressions" begin
    options = Options(; default_plugins=(), binary_operators=(+, *), population_size=8,
        populations=1, tournament_selection_n=2, maxsize=7, seed=11,
        deterministic=true, rnn_gpsr_seeding=true, rnn_gpsr_seed_fraction=1.0, save_to_file=false)
    dataset = RNN_SR.Dataset(reshape(collect(1.0:16.0), 1, :), collect(1.0:16.0))
    member = RNN_SR.PopMember(dataset, RNN_SR.Node(Float64; feature=1), options; deterministic=true)
    population = RNN_SR.Population([RNN_SR.PopMember(dataset,
        RNN_SR.Node(Float64; val=Float64(k)), options; deterministic=true) for k in 1:8])
    # A one-member seed archive must not consume all eight formal slots.
    if isdefined(RNN_PS, :inject_profile_diverse_seeds!)
        report = RNN_PS.inject_profile_diverse_seeds!(population, [], [member], dataset, options)
        @test report["actual"] == 1
    else
        RNN_PS.inject_initial_seeds!(population, [], [member], options)
        @test count(m -> RNN_PS._expression_tokens(m.tree, options, 1) == [2], population.members) == 1
    end
    # Constant-collapsed replay must copy the true optimized constant.
    original = RNN_SR.PopMember(dataset, RNN_SR.Node(Float64; val=1.23456789012345), options; deterministic=true)
    tied = RNN_SR.PopMember(dataset, RNN_SR.Node(Float64; val=2.5), options; deterministic=true)
    tied.cost = original.cost
    better = RNN_SR.PopMember(dataset, RNN_SR.Node(Float64; val=8.5), options; deterministic=true)
    @test RNN_PS._member_cost(better) < RNN_PS._member_cost(original)
    generator(args...) = [[1],[1],[2]]
    training = fill([1], RNN_PS.MIN_RNN_GPSR_TRAINING_EXAMPLES)
    for (archive, expected) in (([original,tied,member],original),([tied,original,member],tied),
                                ([original,tied,better,member],better))
        rng = MersenneTwister(11)
        proposals = RNN_PS._context_proposals(generator,training,ones(length(training)),dataset,
            options,3,11,1,nothing,rng,archive)
        @test length(proposals) == 2
        @test RNN_SR.get_tree(proposals[1].tree).val === RNN_SR.get_tree(expected.tree).val
        @test proposals[1] !== expected
        @test RNN_PS.exact_expression_key(proposals[2]) == RNN_PS.exact_expression_key(member)
        @test rand(rng) == rand(MersenneTwister(11))
    end
    # Every receiving group must get a separate demand/budget allocation.
    @test isdefined(RNN_PS, :allocate_rnn_budget)
    if isdefined(RNN_PS, :allocate_rnn_budget)
        @test RNN_PS.allocate_rnn_budget(8, [4, 2, 1]) == [4, 2, 2]
    end
end

@testset "Budget allocation and pure report contracts" begin
    for demands in ([1], [1, 2], [1, 2, 3], [4, 1, 3, 2, 1], [0, 2, 0]), total in 0:12, rotation in 0:4
        allocation = RNN_PS.allocate_rnn_budget(total, demands; rotation)
        @test sum(allocation) == total
        @test all(>=(0), allocation)
        @test all(allocation[findall(==(0), demands)] .== 0)
        total >= count(>(0), demands) && @test all(allocation[findall(>(0), demands)] .>= 1)
    end
    options = Options(; default_plugins=(), binary_operators=(+, *), populations=1,
        population_size=6, tournament_selection_n=2, maxsize=7, seed=11,
        deterministic=true, rnn_gpsr_seeding=true, rnn_gpsr_seed_strategy=:profile_diverse, save_to_file=false)
    d = RNN_SR.Dataset(reshape(collect(1.0:12), 1, :), collect(1.0:12))
    members = [RNN_SR.PopMember(d, RNN_SR.Node(Float64; val=v), options; deterministic=true) for v in (1.0, 2.0, 3.0)]
    members[1].cost = 0.1; members[2].cost = 0.2; members[3].cost = 0.3
    feature = RNN_SR.PopMember(d, RNN_SR.Node(Float64; feature=1), options; deterministic=true)
    feature.cost = 10.0
    selected = RNN_PS.select_diverse_members(vcat(members, [feature]), 3, options, 1; fraction=0)
    @test [m.cost for m in selected] == [0.1, 0.2, 0.3]
    pop = RNN_SR.Population(d; population_size=6, options, nlength=3, nfeatures=1, plugin_states=())
    before = RNN_SR.UtilsModule.get_birth_order(; deterministic=true)
    RNN_PS.inject_profile_diverse_seeds!(pop, [], members, d, options; perform_injection=false)
    after = RNN_SR.UtilsModule.get_birth_order(; deterministic=true)
    @test after == before + 1
end

@testset "Tail collisions consume no extra evaluations or RNG" begin
    o = Options(; default_plugins=(), populations=1, population_size=6, tournament_selection_n=2,
        deterministic=true, seed=1, rnn_gpsr_seeding=true, rnn_gpsr_seed_strategy=:profile_diverse,
        rnn_gpsr_seed_fraction=1.0, save_to_file=false)
    d = RNN_SR.Dataset(reshape(collect(1.0:12), 1, :), collect(1.0:12))
    members = [RNN_SR.PopMember(d, RNN_SR.Node(Float64; val=v), o; deterministic=true) for v in 1.0:6.0]
    original = members[[2, 3, 4, 5, 6, 1]]
    pop = RNN_SR.Population(copy.(original))
    receipt = RNN_PS.inject_profile_diverse_seeds!(pop, [], [members[1]], d, o)
    @test receipt["actual"] == 1
    @test receipt["random_tail_repairs"] == 1
    @test length(Set{Any}(RNN_PS.exact_expression_key(m) for m in pop.members)) == 6
    @test RNN_PS.exact_expression_key(first(pop.members)) == RNN_PS.exact_expression_key(members[1])
    repeated = RNN_SR.Population([copy(members[1]) for _ in 1:6])
    receipt = RNN_PS.inject_profile_diverse_seeds!(repeated, [], [members[1]], d, o)
    @test receipt["actual"] == 0
    @test receipt["reason"] == "unrepairable_random_tail_collision"
    @test all(m -> RNN_PS.exact_expression_key(m) == RNN_PS.exact_expression_key(members[1]), repeated.members)
    guesses = RNN_SR.Population(copy.(original))
    receipt = RNN_PS.inject_profile_diverse_seeds!(guesses, [members[2]], [members[1], members[2]], d, o)
    @test receipt["actual"] == 1
    @test RNN_PS.exact_expression_key(first(guesses.members)) == RNN_PS.exact_expression_key(members[2])
    untouched = RNN_SR.Population(copy.(original))
    before = [(RNN_PS.exact_expression_key(m), m.birth, m.ref) for m in untouched.members]
    receipt = RNN_PS.inject_profile_diverse_seeds!(untouched, [], [], d, o)
    @test receipt["actual"] == 0
    @test before == [(RNN_PS.exact_expression_key(m), m.birth, m.ref) for m in untouched.members]
end

@testset "Profile controls resolve inheritance before warm comparison" begin
    common = (; default_plugins=(), population_profiles=[RNN_SR.IslandProfile(; name=:a)],
        populations=1, population_size=6, tournament_selection_n=2, rnn_gpsr_seeding=true,
        rnn_gpsr_seed_strategy=:profile_diverse, save_to_file=false)
    inherited = Options(; common...)
    equivalent = Options(; common..., rnn_profile_controls=Dict(:a => Dict(
        :rnn_gpsr_seeding => true, :rnn_gpsr_seed_fraction => 0.5, :rnn_gpsr_diversity_fraction => 0.25)))
    @test RNN_SR.CoreModule.check_warm_start_compatibility(inherited, equivalent) === nothing
    changed = Options(; common..., rnn_profile_controls=Dict(:a => Dict(:rnn_gpsr_seeding => false)))
    @test !RNN_SR.profiled_options(changed, 1).rnn_gpsr_seeding
    @test_throws RNN_SR.CoreModule.WarmStartIncompatibleError RNN_SR.CoreModule.check_warm_start_compatibility(inherited, changed)
    @test_throws ArgumentError Options(; common..., rnn_profile_controls=Dict(:a => Dict(:rnn_gpsr_seed_fraction => true)))
    off = Options(; default_plugins=(), population_profiles=[RNN_SR.IslandProfile(; name=:a)],
        populations=1, population_size=6, tournament_selection_n=2, rnn_gpsr_seeding=false,
        rnn_gpsr_seed_strategy=:profile_diverse, rnn_profile_controls=Dict(:a => Dict(:rnn_gpsr_seeding => true)), save_to_file=false)
    @test !RNN_SR.profiled_options(off, 1).rnn_gpsr_seeding
    @test_throws ArgumentError Options(; default_plugins=(), population_profiles=[RNN_SR.IslandProfile(; name=:a)],
        populations=1, population_size=6, tournament_selection_n=2,
        rnn_gpsr_seed_strategy=:legacy, rnn_profile_controls=Dict(:a => Dict(:rnn_gpsr_seeding => false)))
end

# Frozen pre-cache selection rule as an independent semantic oracle.
function reference_diverse_selection(members, q, o, nf; fraction=RNN_PS.diversity_fraction(o), excluded=Set{Any}(), rotation=0, usage_counts=Dict{Any,Int}())
    q <= 0 && return RNN_PS.AbstractPopMember[]
    ordered = sort(collect(members); by=RNN_PS._member_cost, alg=MergeSort)
    seen = copy(excluded)
    unique = RNN_PS.AbstractPopMember[]
    for m in ordered
        key = RNN_PS.exact_expression_key(m)
        key in seen && continue
        push!(seen, key); push!(unique, m)
    end
    isempty(unique) && return unique
    (fraction == 0 || length(unique) <= q) && return unique[1:min(q, length(unique))]
    resize!(unique, min(length(unique), max(4q, q + 8)))
    result = RNN_PS.AbstractPopMember[popfirst!(unique)]
    elite_count = max(1, ceil(Int, q * (1 - fraction)))
    structures = Set{Any}([RNN_PS._structure_key(first(result), o, nf)])
    # Prefer one constant instance per structure, then allow distinct constants.
    while !isempty(unique) && length(result) < min(q, elite_count)
        index = findfirst(m -> RNN_PS._structure_key(m, o, nf) ∉ structures, unique)
        index = something(index, 1)
        m = popat!(unique, index); push!(result, m); push!(structures, RNN_PS._structure_key(m, o, nf))
    end
    while !isempty(unique) && length(result) < q
        indices = collect(eachindex(unique))
        sort!(indices; by=k -> (RNN_PS._structure_key(unique[k], o, nf) in structures,
            get(usage_counts, RNN_PS.exact_expression_key(unique[k]), 0),
            -minimum(RNN_PS._seed_distance(unique[k], r, o, nf) for r in result),
            mod(k - 1 - rotation, length(unique)), RNN_PS._member_cost(unique[k]), mod(k - 1 - rotation, length(unique))), alg=MergeSort)
        m = popat!(unique, first(indices)); push!(result, m); push!(structures, RNN_PS._structure_key(m, o, nf))
    end
    return result
end


@testset "Cached selector preserves the frozen selection rule" begin
    o = Options(; default_plugins=(), binary_operators=(+, *), populations=1,
        population_size=8, tournament_selection_n=2, maxsize=9, deterministic=true,
        seed=22, rnn_gpsr_seed_strategy=:profile_diverse, rnn_gpsr_seeding=true, save_to_file=false)
    rng = MersenneTwister(22)
    dataset = RNN_SR.Dataset(rand(rng, 3, 16), rand(rng, 16))
    archive = [RNN_PS._valid_random_member(o.popmember_type, dataset, o, 3, 7, rng) for _ in 1:36]
    append!(archive, copy.(archive[1:4]))
    for (i, member) in enumerate(archive); member.cost = Float64(mod(i, 7)); end
    excluded = Set{Any}(RNN_PS.exact_expression_key(m) for m in archive[1:2])
    usage = Dict{Any,Int}(RNN_PS.exact_expression_key(m) => mod(i, 3) for (i, m) in enumerate(archive))
    for q in (3, 9), fraction in (0.0, 0.25, 1.0), rotation in (0, 3)
        expected = reference_diverse_selection(archive, q, o, 3; fraction, rotation, excluded, usage_counts=usage)
        actual = RNN_PS.select_diverse_members(archive, q, o, 3; fraction, rotation, excluded, usage_counts=usage)
        @test RNN_PS.exact_expression_key.(actual) == RNN_PS.exact_expression_key.(expected)
    end
    @test RNN_PS._seed_descriptor_distance(RNN_PS._seed_descriptor(((2,),), 3),
        RNN_PS._seed_descriptor(((2, 2),), 3)) ≈ 0.3
    @test RNN_PS._seed_descriptor_distance(RNN_PS._seed_descriptor(((2,),), 3),
        RNN_PS._seed_descriptor(((3,),), 3)) ≈ 0.9
end

@testset "Exact duplicates retain the better or earlier real representative" begin
    options = Options(; default_plugins=(), populations=1, population_size=6,
        tournament_selection_n=2, deterministic=true, seed=11,
        rnn_gpsr_seeding=true, rnn_gpsr_seed_strategy=:profile_diverse, save_to_file=false)
    dataset = RNN_SR.Dataset(reshape(collect(1.0:12), 1, :), collect(1.0:12))
    earlier = RNN_SR.PopMember(dataset, RNN_SR.Node(Float64; val=1.5), options; deterministic=true)
    earlier.ref = 101
    earlier.cost = 2.0
    later = copy(earlier)
    later.ref = 202
    later.cost = 1.0
    archive = RNN_PS.AbstractPopMember[earlier]
    RNN_PS._archive!(archive, [later], dataset, options, 8)
    @test length(archive) == 1
    @test only(archive).ref == 202
    earlier.cost = 1.0
    archive = RNN_PS.AbstractPopMember[earlier]
    RNN_PS._archive!(archive, [later], dataset, options, 8)
    @test length(archive) == 1
    @test only(archive).ref == 101
end

@testset "Exact keys retain real representations without shape-specific types" begin
    o = Options(; default_plugins=(), binary_operators=(+, *), unary_operators=(sin,),
        populations=1, population_size=6, tournament_selection_n=2, maxsize=9,
        deterministic=true, seed=31, save_to_file=false)
    rng = MersenneTwister(31)
    d = RNN_SR.Dataset(rand(rng, 3, 16), rand(rng, 16))
    members = [RNN_PS._valid_random_member(o.popmember_type, d, o, 3, 7, rng) for _ in 1:16]
    old = RNN_PS._exact_value_key.(getproperty.(members, :tree))
    current = RNN_PS.exact_expression_key.(members)
    @test length(unique(typeof.(current))) == 1
    @test repr.(current) == repr.(old)
    @test sortperm(repr.(current); alg=MergeSort) == sortperm(repr.(old); alg=MergeSort)
    for (i, member) in enumerate(members)
        @test isequal(current[i], RNN_PS.exact_expression_key(copy(member)))
        @test hash(current[i]) == hash(RNN_PS.exact_expression_key(copy(member)))
    end
    for sample in ((), (1,), (a=Float32[-0.0, NaN],),
        (Float16(-0.0), Float32(NaN), Float64(Inf)))
        @test repr(RNN_PS.stable_exact_value_key(sample)) == repr(RNN_PS._exact_value_key(sample))
    end
end

@testset "Complex constants and Template parameters retain component bits" begin
    structure = RNN_SR.TemplateStructure{(:f,),(:p,)}(
        ((; f), (; p), (x, class)) -> f(x) + p[class];
        num_features=(; f=1), num_parameters=(; p=1))
    o = Options(; binary_operators=(+, *), default_plugins=(), save_to_file=false)
    for T in (ComplexF32, ComplexF64)
        R = typeof(real(zero(T)))
        payload = R === Float32 ? reinterpret(Float32, 0x7fc00001) : reinterpret(Float64, 0x7ff8000000000001)
        values = T[complex(R(1), R(0)), complex(R(1), R(-0.0)),
            complex(R(0), R(1)), complex(R(-0.0), R(1)),
            complex(R(NaN), R(1)), complex(payload, R(1)),
            complex(R(1), R(NaN)), complex(R(1), payload)]
        node_keys = Any[]
        template_keys = Any[]
        for value in values
            node = RNN_SR.Node(T; val=value)
            key = RNN_PS.stable_exact_value_key(node)
            push!(node_keys, key)
            @test repr(key) == repr((:constant, T, (bitstring(real(value)), bitstring(imag(value)))))
            inner = RNN_SR.ComposableExpression(RNN_SR.Node(T; feature=1); operators=o.operators)
            ex = RNN_SR.TemplateExpression((; f=inner); structure, operators=o.operators,
                parameters=(; p=T[value]))
            push!(template_keys, RNN_PS.stable_exact_value_key(ex))
            @test isequal(last(template_keys), RNN_PS.stable_exact_value_key(copy(ex)))
        end
        @test length(Set(node_keys)) == length(values)
        @test length(Set(template_keys)) == length(values)
    end
end

@testset "Shared seed retries until its exact key is received" begin
    o = Options(; default_plugins=(), populations=1, population_size=8,
        tournament_selection_n=2, rnn_gpsr_seeding=true, save_to_file=false)
    d = RNN_SR.Dataset(reshape(collect(1.0:12), 1, :), collect(1.0:12))
    member(c) = RNN_SR.PopMember(d,RNN_SR.Node(Float64;val=c),o;deterministic=true)
    a,b,c = member(1),member(2),member(3)
    archives = [[a], [c,b,a], [b]]
    cursor = RNN_PS.shared_seed_cursor(1,archives,[c],d,o)
    @test RNN_PS.next_shared_seed!(cursor) === b
    @test RNN_PS.next_shared_seed!(cursor) === b
    push!(cursor.received,RNN_PS.exact_expression_key(c))
    @test RNN_PS.next_shared_seed!(cursor) === b
    push!(cursor.received,RNN_PS.exact_expression_key(b))
    @test isnothing(RNN_PS.next_shared_seed!(cursor))
end

@testset "Legal empirical components and named output-stage replay" begin
    X = rand(MersenneTwister(4401),3,64)
    y = sin.(cos.(X[1,:] .* X[2,:]))
    d = RNN_SR.Dataset(X,y; variable_names=["x0","signal","x2"])
    o = Options(; default_plugins=(), binary_operators=(+,*), unary_operators=(sin,cos),
        populations=1, population_size=16, tournament_selection_n=2, maxsize=15,
        seed=4401, deterministic=true, rnn_gpsr_seeding=true, rnn_gpsr_seed_strategy=:profile_diverse,
        rnn_gpsr_candidate_count=32, rnn_gpsr_maxsize=10, rnn_gpsr_proposal_count=16, rnn_gpsr_rounds=2,
        rnn_gpsr_population_size=8, rnn_gpsr_ncycles_per_iteration=0, save_to_file=false)
    donor_tokens = [7,5,6,8,2,3,4] # sin(cos(x1*x2)) + x3
    child_tokens = [5,6,8,2,3]
    node = RNN_PS._decode_expression_tokens(donor_tokens,Float64,o,3,MersenneTwister(2))
    host = RNN_SR.PopMember(d,node,o;deterministic=true)
    donors = [(member=host,source="neural_novel")]
    child = only(RNN_PS.subtree_proposals(donors,[host],Set{Tuple}(),d,o,1))
    @test collect(child.tokens) == child_tokens
    next = only(RNN_PS.subtree_proposals(donors,[host],Set{Tuple}([child.tokens]),d,o,1))
    @test collect(next.tokens) == child_tokens[2:end]
    @test RNN_PS.subtree_score(0.1,0.3,-0.5) < RNN_PS.subtree_score(0.5,0.5,0.5)
    long_child = [fill(5,7); 2]
    long_host = RNN_PS._decode_expression_tokens([7;long_child;4],Float64,o,3,MersenneTwister(3))
    long_member = RNN_SR.PopMember(d,long_host,o;deterministic=true)
    part = only(RNN_PS.subtree_proposals([(member=long_member,source="lightweight")],
        [long_member],Set{Tuple}(),d,o,1))
    @test collect(part.tokens) == long_child
    contexts = Any[]
    generator = function(sequences, costs, arities, count, maxlen, seed, formula, round, source, used, ctx)
        push!(contexts,deepcopy(sequences))
        return [donor_tokens]
    end
    pools, work, reports, guesses = RNN_PS.build_profile_diverse_pools(d,o,(),[];rnn_generator=generator)
    report = only(reports)
    @test length(contexts) == 2
    early=report["corpus_preview"]
    @test length(first(contexts))<=report["bootstrap_slots"]
    @test all(t -> t in first(contexts),early["retained_tokens"])
    @test length(early["retained_tokens"])<=early["native_evaluations"]<=2
    @test sum(values(early["returned_counts"]))==1
    @test all(m -> m.ref != 0,Iterators.flatten(pools))
    @test isempty(get(report,"subtrees",[]))
    @test report["composition_preview"]["stage"] == "output"
    @test report["composition_preview"]["native_evaluations"] <= RNN_PS.COMPOSITION_PROPOSAL_SLOTS
    for item in get(report,"compositions",[])
        replay = RNN_SR.parse_expression(item["expression"]; operators=o.operators,
            variable_names=d.variable_names, node_type=RNN_SR.Node{Float64,2})
        prediction, valid = RNN_SR.eval_tree_array(replay,X,o)
        @test valid
        @test sum(abs2,prediction.-y)/length(y) ≈ item["loss"] atol=1e-15
    end
    @test report["evaluations"]["proposal"] <= report["proposal_slots"] == 32
end

@testset "Paired empirical proposals recover a legal two-atom training signal" begin
    X = randn(MersenneTwister(827),3,96)
    y = 1.25 .* sin.(X[1,:] .* X[2,:]) .- 0.7 .* cos.(X[3,:])
    d = RNN_SR.Dataset(X,y;variable_names=["x0","second","third"])
    o = Options(;default_plugins=(),binary_operators=(+,*),unary_operators=(sin,cos),
        maxsize=16,rnn_gpsr_maxsize=12,save_to_file=false)
    preview = Dict("rows"=>0,"atom_evaluations"=>0,"pair_projections"=>0)
    proposals = RNN_PS.composed_proposals(d,o,6,preview)
    early_report=Dict{String,Any}("evaluations"=>Dict("extra"=>0.0))
    examples=RNN_PS.bootstrap_examples(d,o,o.popmember_type,trues(3),early_report)
    bill=early_report["corpus_preview"]
    @test 1<=length(examples)<=bill["native_evaluations"]<=2
    @test all(m -> m.ref==0 && RNN_PS._seed_legal(m,d,o;maxsize=12),examples)
    @test early_report["evaluations"]["extra"]≈bill["equivalent_evaluations"]+bill["native_evaluations"]
    # Corpus-only members cannot provide exact-constant replay from an empty archive.
    tokens=RNN_PS._tree_tokens(first(examples).tree,o,3)
    call=(args...) -> [tokens]
    known=fill(tokens,RNN_PS.MIN_RNN_GPSR_TRAINING_EXAMPLES)
    replay=RNN_PS._context_proposals(call,known,ones(length(known)),d,o,1,11,1,nothing,
        MersenneTwister(11),RNN_PS.AbstractPopMember[])
    @test length(replay)==1 && !(only(replay) isa RNN_PS.AbstractPopMember)
    label=first(examples)
    label.birth=-10
    archived=copy(label); archived.ref=42
    for (delta,expected) in ((0.0,false),(-1.0,false),(1.0,true))
        archived.cost=label.cost+delta
        receipt=Dict{String,Any}("corpus_preview"=>Dict{String,Any}("retained_tokens"=>[tokens]))
        classes=String[]
        got=only(RNN_PS._context_proposals(call,known,ones(length(known)),d,o,1,11,1,nothing,
            MersenneTwister(11),[archived];report=receipt,return_classes=classes,retained_examples=[label]))
        @test receipt["corpus_preview"]["example_replays"]==Int(expected)
        @test RNN_PS.exact_expression_key(got)==RNN_PS.exact_expression_key(label)
        @test got.loss==label.loss && got.cost==min(archived.cost,label.cost)
        if expected
            @test classes==["example_replay"] && got.ref != 0 && got.birth != label.birth
            @test receipt["corpus_preview"]["example_replay_keys"]==[repr(RNN_PS.exact_expression_key(got))]
        else
            @test classes==["example"] && got.ref==42
        end
    end

    @test 2 <= length(proposals) <= 6
    @test any(p -> p.kind == "sum",proposals)
    @test all(p -> p.kind in ("sum","anchor"),proposals)
    @test preview["rows"] == min(128,d.n)
    @test 0 < preview["atom_evaluations"] <= 96
    @test 0 < preview["pair_projections"] <= binomial(96,2)
    for p in proposals
        @test RNN_PS.check_constraints(p.expr,d,o,12)
    end
    losses = [RNN_SR.PopMember(d,p.expr,o;deterministic=true).loss for p in proposals]
    @test minimum(losses) < 1e-20
end

@testset "AFE metadata compatibility for RNN callbacks" begin
    plain = (;)
    old_callback(args...) = error("metadata must never call the legacy generator")
    @test !RNN_PS.rnn_afe_enabled(plain,nothing)
    @test !RNN_PS.rnn_afe_enabled(plain,old_callback)
    @test RNN_PS.rnn_afe_enabled((;afe_profile=:features),old_callback)
    metadata(::Val{:rnn_afe_enabled}) = true
    @test RNN_PS.rnn_afe_enabled(plain,metadata)
end

@testset "Residual atoms respect destination scope even for an archived donor" begin
    rng = MersenneTwister(803)
    X = randn(rng,3,96)
    X[3,:] .= X[1,:] .* X[2,:]
    d = RNN_SR.Dataset(X,1.1.*sin.(X[3,:]) .+ 0.7.*X[1,:];
        variable_names=["first","second","accepted_feature"])
    profiles = [RNN_SR.IslandProfile(;name=n) for n in (:raw,:afe)]
    o = Options(;default_plugins=(),binary_operators=(+,*),unary_operators=(sin,cos),
        populations=2,population_profiles=profiles,maxsize=16,rnn_gpsr_maxsize=12,save_to_file=false)
    scoped = RNN_SR.with_feature_scope(o,[1,2,0],
        Dict(:raw=>[true,true,false],:afe=>[true,true,true]);afe_profile=:afe)
    N = RNN_SR.Node
    forbidden = N(;op=1,children=(N(Float64;feature=3),))
    donor = RNN_SR.PopMember(d,forbidden,o;deterministic=true)
    raw_mask = Bool[1,1,0]
    for i in 1:2
        local_options = RNN_SR.profiled_options(scoped,i)
        preview = Dict("rows"=>0,"atom_evaluations"=>0,"pair_projections"=>0)
        atoms = RNN_PS.residual_atoms(d,local_options,[donor],raw_mask,collect(1:64),12,2,preview)
        @test any(a -> !a.eng,atoms)
        @test any(a -> a.eng,atoms) == (i==2)
        @test all(a -> RNN_PS.check_constraints(a.node,d,local_options,12),atoms)
    end
end

@testset "AFE-only sixth-slot readout is legal and improves on two-column fits" begin
    rng=MersenneTwister(192)
    X=randn(rng,3,128)
    X[3,:] .= X[1,:] .* X[2,:]
    y=X[1,:] .+ X[2,:] .+ 0.75.*X[3,:] .+ 0.3
    d=RNN_SR.Dataset(X,y;variable_names=["x0","x1","engineered"])
    o=Options(;default_plugins=(),binary_operators=(+,*),unary_operators=(sin,cos),
        maxsize=16,rnn_gpsr_maxsize=10,save_to_file=false)
    counts()=Dict("rows"=>0,"atom_evaluations"=>0,"pair_projections"=>0)
    atoms=RNN_PS.residual_atoms(d,o,(),Bool[1,1,0],collect(1:128),10,2,counts())
    readout=RNN_PS.afe_leaf_readout(atoms,y,[Inf,Inf],d,o,10,1,2)
    @test readout.kind=="afe_readout" && readout.engineered
    @test "engineered" in readout.atoms
    @test RNN_PS.check_constraints(readout.expr,d,o,10)
    @test RNN_SR.PopMember(d,readout.expr,o;deterministic=true).loss < 1e-20
    @test isnothing(RNN_PS.afe_leaf_readout(atoms,y,[0.0,0.0],d,o,10,1,2))
    @test isnothing(RNN_PS.afe_leaf_readout(filter(a->!a.eng,atoms),y,[Inf,Inf],d,o,10,1,2))
end

@testset "Directed unary atoms use the enabled operators and bounded tail" begin
    X=2 .* rand(MersenneTwister(917),2,128) .- 1
    y=sin.(X[1,:].-X[2,:])
    d=RNN_SR.Dataset(X,y)
    for minus in (true,false)
        o=Options(;default_plugins=(),binary_operators=minus ? (+,-,*) : (+,*),
            unary_operators=(sin,),maxsize=12,rnn_gpsr_maxsize=10,save_to_file=false)
        preview=Dict("atom_evaluations"=>0)
        atoms=RNN_PS.residual_atoms(d,o,(),trues(2),collect(1:128),10,minus ? 3 : 2,preview)
        @test any(a -> maximum(abs,a.v.-y)<1e-12,atoms)==minus
        @test 0<=preview["direction_atoms_finite"]<=preview["direction_atoms_added"]<=3
        @test preview["atom_evaluations"]<=96
    end
end

@testset "Unary finalist embeds its exact parent and keeps the anchor without improvement" begin
    X=randn(MersenneTwister(318),2,128)
    N=RNN_SR.Node
    p=N(;op=1,children=(N(Float64;feature=1),N(Float64;feature=2)))
    a=N(Float64;feature=2)
    o=Options(;default_plugins=(),binary_operators=(+,*),unary_operators=(sin,),
        maxsize=16,rnn_gpsr_maxsize=10,save_to_file=false)
    for wrapped in (true,false)
        base=X[1,:]+X[2,:]
        y=wrapped ? sin.(base) : base
        d=RNN_SR.Dataset(X,y)
        candidate(n,k)=(;expr=RNN_PS.create_expression(copy(n),o,d),kind=k,engineered=false)
        out=NamedTuple[candidate(p,"sum"),candidate(a,"anchor")]
        anchor=last(out); preview=Dict{String,Int}()
        RNN_PS.unary_finalist!(out,2,d,o,y,10,preview,[base,X[2,:]])
        @test preview["wrapper_parents_with_room"]==preview["wrapper_legal"]==1
        @test preview["wrapper_both_halves"]==preview["wrapper_selected"]==Int(wrapped)
        if wrapped
            node=RNN_PS.get_tree(last(out).expr)
            @test node.degree==1 && node.op==1 && node.l==p
            @test RNN_SR.PopMember(d,last(out).expr,o;deterministic=true).loss<1e-20
        else
            @test last(out)===anchor
        end
    end
end

@testset "A ranked short sum coexists with the original fifth when the sixth is an anchor" begin
    X=randn(MersenneTwister(844),4,128)
    y=X[1,:].+X[2,:]; d=RNN_SR.Dataset(X,y)
    o=Options(;default_plugins=(),binary_operators=(+,*),maxsize=15,rnn_gpsr_maxsize=10,save_to_file=false)
    nodes=[RNN_SR.Node(Float64;feature=i) for i in 1:4]
    valid=[(;node=nodes[i],v=X[i,:]) for i in 1:4]
    mk(n,k)=(;expr=RNN_PS.create_expression(copy(n),o,d),kind=k,engineered=false)
    values=[X[3,:] for _ in 1:5];push!(values,X[4,:])
    queue=[(;i=1,j=3,gain=0.9,engineered=false),(;i=1,j=2,gain=0.7,engineered=false)]
    for kind in ("anchor","afe_readout","unary_wrapper")
        out=NamedTuple[mk(nodes[3],"sum") for _ in 1:5];push!(out,mk(nodes[4],kind))
        saved=copy(out)
        slot=kind=="anchor" ? 6 : 5
        preview=Dict{String,Int}()
        RNN_PS.joint_fifth!(out,queue,valid,RNN_PS.projection_stats(permutedims(X),y),d,o,
            eachindex(y),10,1,2,copy(values),preview)
        @test preview["joint_fifth_selected"]==1 && preview["joint_ranked_destination"]==slot
        @test length(out)==6 && all(i -> i==slot || out[i]===saved[i],eachindex(out))
        pred,ok=RNN_SR.eval_tree_array(out[slot].expr,X,o)
        @test ok && pred≈y
    end
    @test RNN_PS.affine_copy(y,3 .- 2 .*y,Float64)
    @test !RNN_PS.affine_copy(y,y.+1e-7.*X[4,:],Float64)
end

@testset "One verified accepted AFE column can replace a proper raw subtree" begin
    X=randn(MersenneTwister(207),3,64)
    X[3,:] .= X[1,:].*X[2,:]
    d=RNN_SR.Dataset(X,X[3,:].+0.5;variable_names=["x0","x1","afe_alias"])
    profiles=[RNN_SR.IslandProfile(;name=n) for n in (:raw,:afe)]
    base=Options(;default_plugins=(),binary_operators=(+,*),populations=2,population_profiles=profiles,
        maxsize=15,rnn_gpsr_maxsize=10,save_to_file=false)
    scoped=RNN_SR.with_feature_scope(base,[1,2,0],Dict(:raw=>[true,true,false],:afe=>[true,true,true]);afe_profile=:afe)
    N=RNN_SR.Node
    product=N(;op=2,children=(N(Float64;feature=2),N(Float64;feature=1)))
    original=N(;op=1,children=(N(Float64;val=0.5),product))
    for (i,match) in ((1,true),(2,false),(2,true))
        o=RNN_SR.profiled_options(scoped,i)
        expr=RNN_PS.create_expression(copy(original),o,d)
        c=(;expr,kind="sum",engineered=false)
        pool=NamedTuple[c,c]; preview=Dict{String,Any}()
        # A matching signature alone cannot justify an alias with different values.
        mat=copy(X)
        match || (mat[3,1]+=0.1)
        data=RNN_SR.Dataset(mat,d.y;variable_names=d.variable_names)
        RNN_PS.compress_afe_seed!(pool,Dict(3=>"mul(v1,v2)"),Bool[1,1,0],data,o,preview)
        @test preview["afe_compressed"]==Int(i==2 && match)
        @test pool[2]===c
        if i==2 && match
            receipt=preview["afe_compression"]
            @test receipt["original_nodes"]==5 && receipt["compressed_nodes"]==3
            v,ok=RNN_SR.eval_tree_array(pool[1].expr,X,o)
            @test ok && v≈d.y && pool[1].engineered
            @test RNN_PS.check_constraints(pool[1].expr,data,o,10)
        else
            @test pool[1]===c
        end
    end
end

@testset "Only a legal cross-validated sum bias changes its original candidate" begin
    X=randn(MersenneTwister(613),2,64)
    predictions=X[1,:]+X[2,:]
    o=Options(;default_plugins=(),binary_operators=(+,*),maxsize=16,rnn_gpsr_maxsize=10,save_to_file=false)
    N=RNN_SR.Node
    original=N(;op=1,children=(N(Float64;feature=1),N(Float64;feature=2)))
    for (offset,cap,expected) in ((fill(0.75,64),5,true),(repeat([-1.,1.],32),5,false),
                                   (fill(0.75,64),3,false))
        y=predictions.+offset
        d=RNN_SR.Dataset(X,y)
        sumseed=(;expr=RNN_PS.create_expression(copy(original),o,d),kind="sum",engineered=false,
            atoms=["x0","x1"],coefficients=[1.,1.],gain=1.)
        anchor=merge(sumseed,(;kind="anchor"))
        out=NamedTuple[sumseed,anchor]; preview=Dict{String,Any}()
        RNN_PS.complete_sum_bias!(out,[predictions,predictions],y,d,o,cap,1,preview)
        @test length(out)==2 && out[2]===anchor
        @test preview["bias_selected"]==Int(expected)
        @test preview["bias_rows_checked"]==64
        if expected
            tree=RNN_PS.get_tree(first(out).expr)
            @test tree.l==original && tree.r.val≈0.75 && first(out).kind=="sum"
            @test RNN_PS.check_constraints(first(out).expr,d,o,cap)
            @test RNN_SR.PopMember(d,first(out).expr,o;deterministic=true).loss<1e-20
        else
            @test first(out)===sumseed
        end
    end
end

@testset "Additional scaled directions preserve the original six and feature scope" begin
    X=3 .* randn(MersenneTwister(246),3,128)
    y=sin.(2 .* X[1,:]).+X[2,:]
    d=RNN_SR.Dataset(X,y)
    base=Options(;default_plugins=(),binary_operators=(+,*),unary_operators=(sin,),
        populations=2,population_profiles=[RNN_SR.IslandProfile(;name=n) for n in (:a,:b)],
        seed=246,maxsize=16,rnn_gpsr_maxsize=10,save_to_file=false)
    scoped=RNN_SR.with_feature_scope(base,[1,2,3],Dict(:a=>[true,true,false],:b=>[true,true,true]))
    base=RNN_SR.profiled_options(scoped,1)
    preview()=Dict("atom_evaluations"=>0,"pair_projections"=>0,"rows"=>0)
    original=RNN_PS.composed_proposals(d,base,6,preview())
    extra=NamedTuple[]
    again=RNN_PS.composed_proposals(d,base,6,preview();extra)
    @test [p.expr for p in original]==[p.expr for p in again]
    @test 1<=length(extra)<=3
    @test any(extra) do p
        v,ok=RNN_SR.eval_tree_array(p.expr,X,base)
        tree=RNN_PS.get_tree(p.expr)
        ok && RNN_PS.affine_copy(v,y,Float64) &&
            any(n -> n.degree==1 && any(k -> k.degree==0 && k.constant && k.val==2,n.l),tree)
    end
    @test all(p -> all(n -> n.degree>0 || n.constant || n.feature<=2,RNN_PS.get_tree(p.expr)),extra)
    @test all(p -> RNN_PS.check_constraints(p.expr,d,base,10),extra)
    blocked=NamedTuple[]
    RNN_PS.composed_proposals(d,base,6,preview();extra=blocked,raw_mask=Bool[1,1,0])
    @test isempty(blocked)
end
