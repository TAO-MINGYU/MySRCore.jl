using ..PopMemberModule: generate_reference
using DynamicExpressions: set_node!
# Included inside PopulationSeedingModule. All mutable state is local to one output.
using DynamicExpressions: Expression, Node, get_contents, get_metadata, with_contents
using ..ComplexityModule: compute_complexity
using ..CoreModule: profiled_options, population_profile_indices

const INITIALIZATION_SNAPSHOT_HOOK = Ref{Any}(nothing)
const CYCLE_SNAPSHOT_HOOK = Ref{Any}(nothing)
const POPULATION_EXECUTION_HOOK = Ref{Any}(nothing)
seed_strategy(o) = hasproperty(o, :rnn_gpsr_seed_strategy) ? o.rnn_gpsr_seed_strategy : :legacy
diversity_fraction(o) = hasproperty(o, :rnn_gpsr_diversity_fraction) ? o.rnn_gpsr_diversity_fraction : 0.25

"""Allocate one conserved budget with stable largest remainders and scarce-budget rotation."""
function allocate_rnn_budget(total::Int, demands::AbstractVector{<:Integer}; rotation::Int=0)
    allocation = zeros(Int, length(demands))
    active = findall(>(0), demands)
    isempty(active) && return allocation
    if total < length(active)
        for k in 1:total
            allocation[active[mod1(k + rotation, length(active))]] = 1
        end
        return allocation
    end
    allocation[active] .= 1
    remaining = total - length(active)
    shares = remaining .* Float64.(demands[active]) ./ sum(demands[active])
    floors = floor.(Int, shares)
    allocation[active] .+= floors
    order = sortperm(eachindex(active); by=k -> (-(shares[k] - floors[k]), k))
    for k in Iterators.take(order, remaining - sum(floors))
        allocation[active[k]] += 1
    end
    return allocation
end

function _exact_value_key(x)
    if x isa AbstractExpression
        metadata = get_metadata(x)
        parameters = hasproperty(metadata, :parameters) ? _exact_value_key(metadata.parameters) : nothing
        return (typeof(x), _exact_value_key(get_contents(x)), parameters)
    elseif x isa AbstractExpressionNode
        if x.degree == 0
            extra = hasproperty(x, :is_parameter) ? x.is_parameter : false
            return x.constant ? (:constant, typeof(x.val), bitstring(x.val)) : (:feature, x.feature, extra)
        end
        children = x.degree == 1 ? (x.l,) : (x.l, x.r)
        return (Int(x.degree), Int(x.op), map(_exact_value_key, children))
    elseif x isa NamedTuple
        return (keys(x), map(_exact_value_key, values(x)))
    elseif x isa Tuple || x isa AbstractArray
        return (typeof(x), Tuple(_exact_value_key(v) for v in x))
    elseif x isa AbstractFloat
        return (typeof(x), bitstring(x))
    end
    return x
end
exact_expression_key(member) = stable_exact_value_key(member.tree)
_structure_key(member, o, nf) = Tuple(Tuple(s) for s in _training_token_sequences(member.tree, o, nf))
function _replay_index(members, o, nf)
    index = Dict{Tuple,eltype(members)}()
    for member in members, tokens in _training_token_sequences(member.tree, o, nf)
        key = Tuple(tokens)
        best = get(index, key, nothing)
        if best === nothing || _member_cost(member) < _member_cost(best)
            index[key] = member
        end
    end
    return index
end

_seed_legal(m, d, o; maxsize=o.maxsize) = isfinite(m.cost) && isfinite(m.loss) &&
    check_constraints(m.tree, d, o, maxsize)

"""Destination-compatible guesses, sliced by the population's local index."""
function destination_user_members(members, dataset, o, global_options, population_index)
    if global_options.population_profiles === nothing
        length(members) <= o.population_size && return members
        first = (population_index - 1) * o.population_size + 1
        last = min(population_index * o.population_size, length(members))
        return first <= last ? members[first:last] : members[1:0]
    end
    compatible = filter(m -> check_constraints(m.tree, dataset, o, o.maxsize), members)
    indices = population_profile_indices(global_options, population_index)
    local_index = findfirst(==(population_index), indices)
    length(compatible) <= o.population_size && return compatible
    first = (local_index - 1) * o.population_size + 1
    last = min(local_index * o.population_size, length(compatible))
    return first <= last ? compatible[first:last] : compatible[1:0]
end

function _seed_descriptor(sequences, nf)
    counts = Dict{Int,Int}()
    for sequence in sequences, token in sequence
        counts[token] = get(counts, token, 0) + 1
    end
    occurrences = Set((t, i) for (t, n) in counts for i in 1:n)
    features = Set(t for t in keys(counts) if 2 <= t <= nf + 1)
    return occurrences, features, sum(length, sequences) ÷ 3
end
function _seed_jaccard_distance(a, b)
    total = length(a) + length(b)
    total == 0 && return 0.0
    intersection = count(in(b), a)
    return 1 - intersection / (total - intersection)
end
_seed_descriptor_distance(a, b) = 0.6_seed_jaccard_distance(a[1], b[1]) + 0.3_seed_jaccard_distance(a[2], b[2]) + 0.1(a[3] != b[3])
_seed_distance(a, b, o, nf) = _seed_descriptor_distance(
    _seed_descriptor(_structure_key(a, o, nf), nf),
    _seed_descriptor(_structure_key(b, o, nf), nf))

"""Select the same deterministic members while caching structure work once.

The remaining-vector position, usage, distance, and rotation tie order matches
its original selection rule exactly. Running minima replace repeated scans of
all selected members; no random draws or objective evaluations are involved.
"""
function select_diverse_members(members, q, o, nf; fraction=diversity_fraction(o), excluded=Set{Any}(), rotation=0, usage_counts=Dict{Any,Int}())
    q <= 0 && return AbstractPopMember[]
    ordered = sort(collect(members); by=_member_cost, alg=MergeSort)
    seen = copy(excluded)
    unique = AbstractPopMember[]
    for m in ordered
        key = exact_expression_key(m)
        key in seen && continue
        push!(seen, key); push!(unique, m)
    end
    isempty(unique) && return unique
    (fraction == 0 || length(unique) <= q) && return unique[1:min(q, length(unique))]
    resize!(unique, min(length(unique), max(4q, q + 8)))
    structures_by_index = [_structure_key(m, o, nf) for m in unique]
    exact_keys = [exact_expression_key(m) for m in unique]
    costs = _member_cost.(unique)
    uses = [get(usage_counts, key, 0) for key in exact_keys]
    selected = Int[1]
    remaining = collect(2:length(unique))
    structures = Set{Any}([structures_by_index[1]])
    elite_count = max(1, ceil(Int, q * (1 - fraction)))
    while !isempty(remaining) && length(selected) < min(q, elite_count)
        position = findfirst(k -> structures_by_index[k] ∉ structures, remaining)
        position = something(position, 1)
        k = popat!(remaining, position)
        push!(selected, k); push!(structures, structures_by_index[k])
    end
    descriptors = [_seed_descriptor(key, nf) for key in structures_by_index]
    distances = fill(Inf, length(unique))
    for k in remaining, r in selected
        distances[k] = min(distances[k], _seed_descriptor_distance(descriptors[k], descriptors[r]))
    end
    while !isempty(remaining) && length(selected) < q
        n = length(remaining)
        ordering(position) = begin
            k = remaining[position]
            tie = mod(position - 1 - rotation, n)
            (structures_by_index[k] in structures, uses[k], -distances[k], tie, costs[k], tie)
        end
        best_position = 1
        best_key = ordering(1)
        for position in 2:n
            key = ordering(position)
            if key < best_key
                best_position = position; best_key = key
            end
        end
        k = popat!(remaining, best_position)
        push!(selected, k); push!(structures, structures_by_index[k])
        for candidate in remaining
            distances[candidate] = min(distances[candidate], _seed_descriptor_distance(descriptors[candidate], descriptors[k]))
        end
    end
    return unique[selected]
end

function _archive!(archive, additions, dataset, o, limit)
    append!(archive, (copy(m) for m in additions if _seed_legal(m, dataset, o)))
    nf = max_features(dataset, o)
    selected = select_diverse_members(archive, limit, o, nf)
    if o.rnn_gpsr_quality_gate
        K = min(o.rnn_gpsr_population_size, length(selected))
        baseline = select_diverse_members(archive, K, o, nf; fraction=0)
        if K > 0 && _population_quality(selected[1:K]) > _population_quality(baseline)
            excluded = Set{Any}(exact_expression_key(m) for m in baseline)
            tail = select_diverse_members(selected, limit - K, o, nf; excluded)
            selected = vcat(baseline, tail)
        end
    end
    empty!(archive); append!(archive, selected)
    return archive
end

"""Plan tail repairs using only already evaluated members that will be overwritten."""
function _unique_injection_plan(original_members, user_members, selected_members)
    selected = collect(selected_members)
    collision_shortfall = 0
    while !isempty(selected)
        first_tail = length(user_members) + length(selected) + 1
        seed_keys = Set{Any}(exact_expression_key(m) for m in selected)
        used = union(seed_keys, Set{Any}(exact_expression_key(m) for m in user_members),
            Set{Any}(exact_expression_key(m) for m in original_members[first_tail:end]))
        available = [m for m in original_members[1:(first_tail - 1)] if exact_expression_key(m) ∉ used]
        replacements = Pair{Int,AbstractPopMember}[]
        retry = false
        for index in first_tail:length(original_members)
            key = exact_expression_key(original_members[index])
            key in seed_keys || continue
            replacement_index = findfirst(m -> exact_expression_key(m) ∉ used, available)
            if replacement_index === nothing
                # The best expression still exists in the untouched tail. Avoid
                # claiming it as a second injected copy when there is no repair.
                filter!(m -> exact_expression_key(m) != key, selected)
                collision_shortfall += 1
                retry = true
                break
            end
            member = popat!(available, replacement_index)
            push!(used, exact_expression_key(member))
            push!(replacements, index => member)
        end
        retry || return selected, replacements, collision_shortfall
    end
    return selected, Pair{Int,AbstractPopMember}[], collision_shortfall
end

function inject_profile_diverse_seeds!(population, user_members, seed_members, dataset, o;
    population_index=1, local_population_index=population_index, perform_injection=true)
    length(user_members) <= population.n || throw(ArgumentError("Too many destination guesses."))
    all(m -> check_constraints(m.tree, dataset, o, o.maxsize), user_members) ||
        throw(ArgumentError("Illegal destination guess."))
    requested = o.rnn_gpsr_seeding ? min(population.n - length(user_members), round(Int, population.n * o.rnn_gpsr_seed_fraction)) : 0
    legal = filter(m -> _seed_legal(m, dataset, o), seed_members)
    excluded = Set{Any}(exact_expression_key(m) for m in user_members)
    candidates = select_diverse_members(legal, requested, o, max_features(dataset, o);
        excluded, rotation=local_population_index - 1)
    selected, replacements, collision_shortfall = _unique_injection_plan(population.members, user_members, candidates)
    if perform_injection
        for (location, source) in enumerate(Iterators.flatten((user_members, selected)))
            population.members[location] = copy(source)
            reset_birth!(population.members[location]; deterministic=o.deterministic)
        end
        for (location, source) in replacements
            population.members[location] = copy(source)
        end
    end
    return Dict{String,Any}("population" => population_index, "local_population" => local_population_index,
        "requested" => requested, "actual" => length(selected), "shortfall" => requested - length(selected),
        "user_count" => length(user_members), "random_tail_repairs" => length(replacements),
        "collision_shortfall" => collision_shortfall,
        "reason" => collision_shortfall > 0 ? "unrepairable_random_tail_collision" :
            length(selected) < requested ? "insufficient_unique_legal_candidates" : "complete",
        "rnn_exact_keys" => [repr(exact_expression_key(m)) for m in selected],
        "rnn_structural_keys" => [repr(_structure_key(m, o, max_features(dataset, o))) for m in selected])
end

function _rnn_allowed_token_mask(dataset, o, archive)
    nf = max_features(dataset, o)
    mask = trues(length(_token_arities(o, nf)))
    allowed = hasproperty(o, :allowed_features) ? o.allowed_features : nothing
    allowed === nothing || (mask[2:(nf + 1)] .= [f in allowed for f in 1:nf])
    return collect(mask)
end

function _context_proposals(generator, sequences, costs, dataset, o, count, seed, round, context, rng, archive; report=nothing, return_classes=nothing, retained_examples=())
    count == 0 && return Any[]
    nf = max_features(dataset, o)
    maxsize = min(o.maxsize, o.rnn_gpsr_maxsize)
    raw = if length(sequences) >= MIN_RNN_GPSR_TRAINING_EXAMPLES && generator !== nothing
        args = (sequences, costs, _token_arities(o, nf), count, maxsize, seed, o.formula_type,
            round, :profile_archive, true)
        applicable(generator, args..., context) ? Base.invokelatest(generator, args..., context) :
            applicable(generator, args...) ? Base.invokelatest(generator, args...) :
            applicable(generator, args[1:7]...) ? Base.invokelatest(generator, args[1:7]...) :
            Base.invokelatest(generator, args[1:6]...)
    else
        nothing
    end
    trace = round==1 && report!==nothing ? get(report,"corpus_preview",nothing) : nothing
    if trace!==nothing
        known=Set(Tuple.(sequences))
        examples=Set(Tuple.(trace["retained_tokens"]))
        trace["returned_counts"]=Dict("example"=>0,"other_known"=>0,"outside"=>0)
        trace["scored_returns"]=Dict{String,String}()
        trace["example_replays"]=0
        trace["example_replay_keys"]=String[]
    end
    proposals = Any[]
    replay_index = nothing
    seen_sequences = Set{Tuple}()
    for sequence in something(raw, [])
        length(proposals) >= count && break
        tokens = Int.(collect(sequence))
        key = Tuple(tokens)
        key in seen_sequences && continue
        push!(seen_sequences, key)
        if trace!==nothing
            class=key in examples ? "example" : key in known ? "other_known" : "outside"
            trace["returned_counts"][class]+=1
        end
        if length(tokens) > maxsize
            report === nothing || (report["invalid"] += 1)
            continue
        end
        if replay_index === nothing
            members = round==1 && !isempty(retained_examples) ? vcat(archive,retained_examples) : archive
            replay_index = _replay_index(members, o, nf)
        end
        replay = get(replay_index, key, nothing)
        if replay !== nothing
            member=copy(replay)
            if round==1 && any(m -> m===replay,retained_examples)
                member.ref=generate_reference()
                reset_birth!(member;deterministic=o.deterministic)
                class="example_replay"
                if trace!==nothing
                    trace["example_replays"]+=1
                    push!(trace["example_replay_keys"],repr(exact_expression_key(member)))
                end
            end
            return_classes===nothing || push!(return_classes,class)
            push!(proposals,member); continue
        end
        tree = try
            _decode_expression_tokens(tokens, eltype(dataset.X), o, nf, rng)
        catch err
            err isa ArgumentError || rethrow()
            nothing
        end
        if tree === nothing
            report === nothing || (report["invalid"] += 1)
            continue
        end
        tree = _prepare_generated_seed(tree, dataset, o, rng)
        if !check_constraints(tree, dataset, o, maxsize)
            report === nothing || (report["invalid"] += 1)
            continue
        end
        return_classes===nothing || push!(return_classes,class)
        push!(proposals, tree)
    end
    return proposals
end

# Other groups' archives are fixed while one destination processes its proposal slots.
mutable struct SharedSeedCursor{M}
    candidates::Vector{M}
    received::Set{Any}
    index::Int
end

function shared_seed_cursor(group, archives, round_members, dataset, options)
    received = Set{Any}(exact_expression_key(m) for m in
        Iterators.flatten((archives[group], round_members)))
    maxsize = min(options.maxsize, options.rnn_gpsr_maxsize)
    candidates = [(key=exact_expression_key(m), member=m) for h in eachindex(archives)
        if h != group for m in archives[h] if exact_expression_key(m) ∉ received &&
            check_constraints(m.tree, dataset, options, maxsize)]
    sort!(candidates; by=entry -> repr(entry.key), alg=MergeSort)
    return SharedSeedCursor(candidates, received, 1)
end

function next_shared_seed!(cursor::SharedSeedCursor)
    while cursor.index <= length(cursor.candidates)
        entry = cursor.candidates[cursor.index]
        # Only a successful destination receipt consumes this exact expression.
        entry.key ∉ cursor.received && return entry.member
        cursor.index += 1
    end
    return nothing
end

include("ProfileCompositionSeeding.jl")

# Lower scores win. Training-only calibration may supply another weight tuple.
const SUBTREE_PROPOSAL_SLOTS = 0
const COMPOSITION_PROPOSAL_SLOTS = 6
const SUBTREE_WEIGHTS = (1.0, 0.1, 0.15)
subtree_score(rank, size_fraction, parent_delta, weights=SUBTREE_WEIGHTS) =
    weights[1]*rank + weights[2]*size_fraction + weights[3]*parent_delta

function subtree_proposals(donors, archive, seen, dataset, o, limit)
    out = NamedTuple[]
    isempty(donors) && return out
    nf = max_features(dataset,o)
    cap = min(o.maxsize, o.rnn_gpsr_maxsize)
    known = Set{Tuple}(Tuple(_expression_tokens(m.tree,o,nf)) for m in archive if m.tree isa Expression)
    for donor in sort(donors; by=d -> _member_cost(d.member), alg=MergeSort)
        host = donor.member
        host.tree isa Expression && get_tree(host.tree) isa Node && isfinite(host.loss) || continue
        root = get_tree(host.tree)
        for node in root
            node === root && continue
            tokens = Tuple(_expression_tokens(node,o,nf))
            2 <= length(tokens) <= cap && any(t -> 2 <= t <= nf+1, tokens) || continue
            (tokens in known || tokens in seen) && continue
            expr = with_contents(host.tree,copy(node))
            check_constraints(expr,dataset,o,cap) || continue
            push!(out,(; expr, tokens, parent_loss=Float64(host.loss), parent_source=donor.source,
                         parent_key=repr(exact_expression_key(host))))
            push!(known,tokens)
            length(out) == limit && return out
            break
        end
    end
    return out
end

"""Build bounded true-member archives with one conserved output-wide budget."""
function rnn_metadata(generator,flag,default)
    applicable(generator,flag) || return default
    if applicable(generator,Val(:rnn_unknown_metadata))
        which(generator,Tuple{typeof(flag)}) === which(generator,Tuple{Val{:rnn_unknown_metadata}}) && return default
    end
    return generator(flag)
end
rnn_afe_enabled(options,generator) = (hasproperty(options,:afe_profile) && options.afe_profile !== nothing) ||
    rnn_metadata(generator,Val(:rnn_afe_enabled),false) === true

# Keys describe exact native operators and constants in final column coordinates.
# Only direct addition/multiplication children commute.
function afe_subtree_key(n,o)
    if n.degree==0
        return n.constant ? "c"*bitstring(Float64(n.val)) : "v"*string(n.feature)
    elseif n.degree==1
        f=o.operators.unaops[n.op]
        f in (abs,sin,cos,exp) || return nothing
        child=afe_subtree_key(n.l,o)
        return child===nothing ? nothing : string(nameof(f),"(",child,")")
    end
    f=o.operators.binops[n.op]
    op = f in ((+),plus) ? "add" : f in ((-),sub) ? "sub" :
        f in ((*),mult) ? "mul" : f===(/) ? "div" : nothing
    op===nothing && return nothing
    a,b=afe_subtree_key(n.l,o),afe_subtree_key(n.r,o)
    (a===nothing || b===nothing) && return nothing
    if op in ("add","mul") && b<a
        a,b=b,a
    end
    return string(op,"(",a,",",b,")")
end

function compress_afe_seed!(compounds,definitions,raw_mask,dataset,o,preview)
    preview["afe_compressed"]=0
    preview["afe_column_checks"]=0
    definitions===nothing && return
    allowed = hasproperty(o,:allowed_features) ? o.allowed_features : nothing
    columns=sort!([Int(i) for i in keys(definitions) if !raw_mask[i] && (allowed===nothing || i in allowed)])
    isempty(columns) && return
    cap=min(o.maxsize,o.rnn_gpsr_maxsize)
    T=eltype(dataset.X); N=constructorof(o.node_type)
    for (idx,c) in pairs(compounds)
        c.kind=="sum" && !c.engineered || continue
        check_constraints(c.expr,dataset,o,cap) || continue
        original=get_tree(c.expr)
        for (j,n) in enumerate(original)
            (n===original || n.degree==0) && continue
            key=afe_subtree_key(n,o)
            key===nothing && continue
            for col in columns
                key==definitions[col] || continue
                preview["afe_column_checks"]+=1
                v,ok=eval_tree_array(n,dataset.X,o)
                column=view(dataset.X,col,:)
                ok && all(k -> isfinite(v[k]) && isfinite(column[k]) &&
                    isapprox(v[k],column[k];rtol=8eps(T),atol=0),eachindex(v)) || continue
                root=copy(original)
                set_node!(collect(root)[j],N(T;feature=col))
                expr=with_contents(c.expr,root)
                check_constraints(expr,dataset,o,cap) || continue
                compounds[idx]=merge(c,(;expr,engineered=true))
                preview["afe_compressed"]=1
                preview["afe_compression"]=Dict("candidate"=>idx,"column"=>col,
                    "feature"=>dataset.variable_names[col],"subtree_key"=>key,
                    "original_expression"=>string_tree(c.expr,o;variable_names=dataset.variable_names,pretty=false),
                    "original_nodes"=>length(collect(original)),"compressed_nodes"=>length(collect(root)),
                    "original_complexity"=>compute_complexity(c.expr,o),"compressed_complexity"=>compute_complexity(expr,o))
                return
            end
        end
    end
end

# These members are labels for the first training corpus only. Neither the
# replay lookup nor the native seed archive receives the fitted examples.
function bootstrap_examples(dataset,o,PM,raw_mask,report)
    preview=Dict{String,Any}("rows"=>0,"atom_evaluations"=>0,"pair_projections"=>0,
        "native_evaluations"=>0,"retained_tokens"=>Vector{Int}[])
    report["corpus_preview"]=preview
    start=time_ns()
    proposals=composed_proposals(dataset,o,COMPOSITION_PROPOSAL_SLOTS,preview;raw_mask)
    members=AbstractPopMember[]
    seen=Set{Tuple}()
    atom_sets=Set{String}[]
    nf=max_features(dataset,o)
    for p in proposals
        p.kind=="sum" || continue
        tokens=Tuple(_tree_tokens(p.expr,o,nf))
        tokens in seen && continue
        atoms=Set(a for a in p.atoms if a != "1")
        atoms in atom_sets && continue
        push!(seen,tokens); push!(atom_sets,atoms)
        preview["native_evaluations"]+=1
        m=try
            # Corpus labels must not advance the deterministic population birth order.
            constructorof(PM)(dataset,p.expr,o;ref=0,deterministic=false)
        catch err
            err isa Union{DomainError,OverflowError,InexactError} || rethrow()
            nothing
        end
        if m!==nothing && _seed_legal(m,dataset,o;maxsize=min(o.maxsize,o.rnn_gpsr_maxsize))
            push!(members,m)
        end
        preview["native_evaluations"]==2 && break
    end
    preview["seconds"]=(time_ns()-start)*1e-9
    preview["equivalent_evaluations"]=preview["atom_evaluations"]*preview["rows"]/dataset.n
    report["evaluations"]["extra"]+=preview["equivalent_evaluations"]+preview["native_evaluations"]
    return members
end

function build_profile_diverse_pools(dataset, options, plugin_states, user_members; rnn_generator=nothing, output=1)
    profiles = options.population_profiles
    names = profiles === nothing ? [:default] : unique(p.name for p in profiles)
    indices = [profiles === nothing ? collect(1:options.populations) : findall(p -> p.name === name, profiles) for name in names]
    contexts = [profiled_options(options, first(ids)) for ids in indices]
    guesses = [destination_user_members(user_members, dataset, profiled_options(options, i), options, i) for i in 1:options.populations]
    demands = [sum(o.rnn_gpsr_seeding ? min(o.population_size - length(guesses[i]), round(Int, o.population_size * o.rnn_gpsr_seed_fraction)) : 0 for i in ids) for (o, ids) in zip(contexts, indices)]
    archives = [AbstractPopMember[] for _ in names]
    provenance = [Dict{Any,String}() for _ in names]
    first_seen = [Dict{Any,Int}() for _ in names]
    observation_ordinals = zeros(Int, length(names))
    function record_source!(g, member, source)
        observation_ordinals[g] += 1
        key = exact_expression_key(member)
        if !haskey(provenance[g], key)
            provenance[g][key] = source
            first_seen[g][key] = observation_ordinals[g]
        end
    end
    function trim_sources!(g)
        keys = Set{Any}(exact_expression_key(m) for m in archives[g])
        filter!(pair -> first(pair) in keys, provenance[g])
        filter!(pair -> first(pair) in keys, first_seen[g])
    end
    pools = [AbstractPopMember[] for _ in 1:options.populations]
    reports = [Dict{String,Any}("stage" => "initialization", "output" => output, "profile" => string(name),
        "demand" => demand, "bootstrap_slots" => 0, "proposal_slots" => 0, "control_slots" => 0,
        "lightweight_slots" => 0, "replay" => 0, "novel" => 0, "fallback" => 0, "invalid" => 0, "nonfinite" => 0,
        "evaluations" => Dict("bootstrap" => 0.0, "proposal" => 0.0, "control" => 0.0, "gpsr" => 0.0, "extra" => 0.0),
        "training_reason" => (demand > 0 ? "no_proposal_budget" : "zero_demand"), "populations" => Any[], "rounds" => Any[],
        "pool_exact_count" => 0, "pool_structural_count" => 0, "training_unique_count" => 0,
        "pool_exact_keys" => String[], "pool_sources" => String[], "pool_first_seen" => Int[], "pool_source_histogram" => Dict{String,Int}()) for (name, demand) in zip(names, demands)]
    sum(demands) == 0 && return pools, 0.0, reports, guesses
    base_seed = (isnothing(options.seed) ? rand(default_rng(), 0:typemax(Int32)) : options.seed) + 100_003output
    rngs = [MersenneTwister(base_seed + 7919g) for g in eachindex(names)]
    PM = options.popmember_type
    function score_random(g, stage)
        o = contexts[g]; report = reports[g]
        report["evaluations"][stage] += 1
        try
            member = _valid_random_member(PM, dataset, o, max_features(dataset, o), min(o.maxsize, o.rnn_gpsr_maxsize), rngs[g])
            isfinite(member.cost) && isfinite(member.loss) || (report["nonfinite"] += 1)
            return member
        catch err
            err isa Union{DomainError,OverflowError,InexactError} || rethrow()
            report["invalid"] += 1
            report["last_invalid_reason"] = sprint(showerror, err)
            return nothing
        end
    end
    bootstrap = allocate_rnn_budget(options.rnn_gpsr_candidate_count, demands)
    corpus_sequences = [Vector{Vector{Int}}() for _ in names]
    corpus_costs = [Float64[] for _ in names]
    corpus_limits = copy(bootstrap)
    retained_examples = [AbstractPopMember[] for _ in names]
    function add_corpus!(g, members; limit=typemax(Int))
        o = contexts[g]; nf = max_features(dataset, o)
        best = Dict{Tuple,Float64}()
        for (s, c) in zip(corpus_sequences[g], corpus_costs[g]); best[Tuple(s)] = c; end
        used = 0
        for m in sort(collect(members); by=_member_cost, alg=MergeSort)
            _seed_legal(m, dataset, o) || continue
            used >= limit && break
            for s in _training_token_sequences(m.tree, o, nf)
                key = Tuple(s); best[key] = min(get(best, key, Inf), _member_cost(m))
            end
            used += 1
        end
        # insertion order is independent of Dict hashing
        keys_ordered = sort(collect(keys(best)); by=k -> (best[k], k))
        resize!(keys_ordered, min(length(keys_ordered), corpus_limits[g]))
        corpus_sequences[g] = [collect(k) for k in keys_ordered]
        corpus_costs[g] = [best[k] for k in keys_ordered]
    end
    afe_enabled = rnn_afe_enabled(options, rnn_generator)
    raw_mask = if !afe_enabled
        trues(dataset.nfeatures)
    elseif hasproperty(options,:raw_feature_indices)
        options.raw_feature_indices .> 0
    else
        rnn_metadata(rnn_generator,Val(:rnn_raw_columns),nothing)
    end
    total_proposal = options.rnn_gpsr_populations * options.rnn_gpsr_proposal_count
    first_slots = allocate_rnn_budget(total_proposal,demands)
    for g in eachindex(names)
        reports[g]["bootstrap_slots"] = bootstrap[g]
        bootstrap_members = AbstractPopMember[]
        for _ in 1:bootstrap[g]
            m = score_random(g, "bootstrap")
            if m !== nothing
                push!(bootstrap_members, m)
                record_source!(g, m, "bootstrap")
            end
        end
        _archive!(archives[g], bootstrap_members, dataset, contexts[g], max(options.rnn_gpsr_population_size, 2demands[g]))
        trim_sources!(g)
        o=contexts[g]
        if rnn_generator!==nothing && options.rnn_gpsr_rounds>0 && first_slots[g]>0 &&
                bootstrap[g]>=MIN_RNN_GPSR_TRAINING_EXAMPLES && o.formula_type===:empirical &&
                raw_mask!==nothing && length(raw_mask)==dataset.nfeatures
            examples=bootstrap_examples(dataset,o,PM,raw_mask,reports[g])
            add_corpus!(g,vcat(bootstrap_members,examples))
            retained=reports[g]["corpus_preview"]["retained_tokens"]
            for m in examples
                for tokens in _training_token_sequences(m.tree,o,max_features(dataset,o))
                    i=findfirst(==(tokens),corpus_sequences[g])
                    if i!==nothing && corpus_costs[g][i]==_member_cost(m)
                        push!(retained,tokens)
                        push!(retained_examples[g],m)
                    end
                end
            end
        else
            add_corpus!(g,bootstrap_members)
        end
    end
    deficits = zeros(Float64, length(names))
    feedback_total = ceil(Int, options.rnn_gpsr_populations * options.rnn_gpsr_population_size * options.rnn_gpsr_feedback_fraction)
    for round in 1:options.rnn_gpsr_rounds
        allocated = allocate_rnn_budget(total_proposal, demands; rotation=round - 1)
        round_members = [AbstractPopMember[] for _ in names]
        for g in eachindex(names)
            count = allocated[g]; count == 0 && continue
            o = contexts[g]; report = reports[g]; nf = max_features(dataset, o)
            report["proposal_slots"] += count
            report["training_reason"] = length(corpus_sequences[g]) >= 8 ? "trained" : "insufficient_unique_finite_structures"
            mask = _rnn_allowed_token_mask(dataset, o, archives[g])
            context = (; version=1, strategy=:profile_diverse, output, profile=names[g], allowed_token_mask=collect(mask),
                max_training_rows=corpus_limits[g])
            trace=round==1 ? get(report,"corpus_preview",nothing) : nothing
            return_classes=trace===nothing ? nothing : String[]
            proposed = _context_proposals(rnn_generator, corpus_sequences[g], corpus_costs[g], dataset, o, count,
                base_seed + 1_000_003round + 10_007g, round, context, rngs[g], archives[g]; report,return_classes,retained_examples=retained_examples[g])
            shared_cursor = nothing
            for slot in 1:count
                candidate = slot <= length(proposed) ? proposed[slot] : nothing
                source = candidate isa AbstractPopMember ? "structural_replay" : candidate === nothing ? "random_fallback" : "neural_novel"
                if return_classes!==nothing && slot<=length(proposed) && return_classes[slot]=="example_replay"
                    source="example_replay"
                end
                # Compatible common-archive fallback spends this proposal slot to
                # score the expression in the destination context; never reuse cost.
                if candidate === nothing && length(archives[g]) < demands[g]
                    if shared_cursor === nothing
                        shared_cursor = shared_seed_cursor(g, archives, round_members[g], dataset, o)
                    end
                    shared = next_shared_seed!(shared_cursor)
                    if shared !== nothing
                        candidate = copy(shared.tree)
                        source = "shared_rescored"
                        report["shared_rescored"] = get(report, "shared_rescored", 0) + 1
                    end
                end
                m = if candidate isa AbstractPopMember
                    report["replay"] += 1
                    candidate
                elseif candidate !== nothing
                    report["evaluations"]["proposal"] += 1; report["novel"] += 1
                    try
                        constructorof(PM)(dataset, candidate, o; parent=-1, deterministic=o.deterministic)
                    catch err
                        err isa Union{DomainError,OverflowError,InexactError} || rethrow()
                        report["invalid"] += 1; nothing
                    end
                else
                    report["fallback"] += 1
                    score_random(g, "proposal")
                end
                if m !== nothing
                    if trace!==nothing && slot<=length(proposed)
                        trace["scored_returns"][repr(exact_expression_key(m))]=source=="example_replay" ? "example" : return_classes[slot]
                    end
                    push!(round_members[g], m)
                    shared_cursor === nothing || push!(shared_cursor.received, exact_expression_key(m))
                    record_source!(g, m, source)
                end
            end
            if options.rnn_gpsr_quality_gate
                report["control_slots"] += count
                for _ in 1:count
                    m = score_random(g, "control")
                    if m !== nothing
                        push!(round_members[g], m)
                        record_source!(g, m, "control")
                    end
                end
            end
            finite_round = filter(m -> _seed_legal(m, dataset, o), round_members[g])
            before_quality = isempty(archives[g]) ? nothing : _population_quality(archives[g])
            _archive!(archives[g], round_members[g], dataset, o, max(options.rnn_gpsr_population_size, 2demands[g]))
            trim_sources!(g)
            push!(report["rounds"], Dict("round" => round, "training_unique_count" => length(corpus_sequences[g]),
                "training_rows_budget" => corpus_limits[g], "proposal_slots" => count,
                "quality_before" => before_quality,
                "quality_after" => isempty(archives[g]) ? nothing : _population_quality(archives[g]),
                "finite_candidate_count" => length(finite_round)))
        end
        evolved = [AbstractPopMember[] for _ in names]
        for slot in 1:options.rnn_gpsr_populations
            deficits .+= demands ./ sum(demands)
            eligible = findall(g -> demands[g] > 0 && !isempty(archives[g]), eachindex(names))
            isempty(eligible) && continue
            g = first(sort(eligible; by=g -> (-deficits[g], g))); deficits[g] -= 1
            o = contexts[g]; report = reports[g]; report["lightweight_slots"] += 1
            K = options.rnn_gpsr_population_size
            selected = select_diverse_members(archives[g], K, o, max_features(dataset, o))
            # The control baseline and all archive elites survive independently of evolution.
            cost_best = sort(collect(archives[g]); by=_member_cost, alg=MergeSort)
            length(selected) == K && length(cost_best) >= K && _population_quality(selected) > _population_quality(cost_best[1:K]) && (selected = cost_best[1:K])
            while length(selected) < K; push!(selected, copy(selected[mod1(length(selected) + 1, length(selected))])); end
            population = Population(typeof(first(selected))[copy(m) for m in selected])
            states = _fork_seed_plugin_states(o, plugin_states, dataset)
            for iteration in 1:options.rnn_gpsr_niterations
                options.rnn_gpsr_ncycles_per_iteration == 0 && break
                population, _, evaluations = s_r_cycle(dataset, population, options.rnn_gpsr_ncycles_per_iteration,
                    min(o.maxsize, o.rnn_gpsr_maxsize); verbosity=0, options=o, trace=new_trace(o), plugin_states=states,
                    rng=MersenneTwister(base_seed + 1_000_003round + 10_007slot + 97iteration))
                report["evaluations"]["gpsr"] += evaluations
                for m in population.members
                    record_source!(g, m, "gpsr_evolved")
                end
                _archive!(archives[g], population.members, dataset, o, max(K, 2demands[g]))
                trim_sources!(g)
            end
            append!(evolved[g], population.members)
        end
        feedback = allocate_rnn_budget(feedback_total, demands; rotation=round - 1)
        for g in eachindex(names)
            corpus_limits[g] += feedback[g]
            add_corpus!(g, evolved[g]; limit=feedback[g])
        end
    end
    definitions = afe_enabled ? rnn_metadata(rnn_generator,Val(:rnn_afe_subtrees),nothing) : nothing
    scaled_remaining=3
    for g in eachindex(names)
        o = contexts[g]
        report = reports[g]
        candidates = copy(archives[g])
        scaled_members=AbstractPopMember[]
        discovered = AbstractPopMember[]
        if raw_mask !== nothing && length(raw_mask) == dataset.nfeatures && demands[g] > 0 && COMPOSITION_PROPOSAL_SLOTS > 0 && o.formula_type === :empirical
            preview = Dict{String,Any}("stage"=>"output","rows"=>0,"atom_evaluations"=>0,
                "pair_projections"=>0,"native_evaluations"=>0,"destination_populations"=>Int[])
            started = time_ns()
            # Only even receiving islands can spend a new candidate. Count them
            # using the same quota and elite rule as the handoff below.
            quotas=[min(o.population_size-length(guesses[i]),round(Int,o.population_size*o.rnn_gpsr_seed_fraction))
                    for i in indices[g] if o.rnn_gpsr_seeding]
            receivers=filter(>(0),quotas)
            available=count(q -> q>max(1,ceil(Int,q*(1-diversity_fraction(o)))),receivers[2:2:end])
            extra_limit=afe_enabled ? 0 : min(scaled_remaining,available)
            extra=NamedTuple[]
            compounds = composed_proposals(dataset,o,COMPOSITION_PROPOSAL_SLOTS,preview;archive=archives[g],raw_mask,
                extra=extra_limit>0 ? extra : nothing,extra_limit)

            if definitions !== nothing
                compress_afe_seed!(compounds,definitions,raw_mask,dataset,o,preview)
                report["evaluations"]["extra"] += preview["afe_column_checks"]
            end
            preview["generated"] = length(compounds)
            preview["legal"] = 0
            preview["seconds"] = (time_ns()-started)*1e-9
            preview["equivalent_evaluations"] = (preview["atom_evaluations"]+get(preview,"scaled_preview_evaluations",0))*preview["rows"]/dataset.n
            report["evaluations"]["extra"] += preview["equivalent_evaluations"]
            report["composition_preview"] = preview
            preview["scaled_native_evaluations"]=0
            for compound in Iterators.flatten((compounds,extra))
                is_scaled=compound.kind=="scaled_direction"
                if is_scaled
                    scaled_remaining-=1
                    preview["scaled_native_evaluations"]+=1
                else
                    preview["native_evaluations"]+=1
                end
                report["evaluations"]["extra"] += 1
                m = try
                    constructorof(PM)(dataset,compound.expr,o;parent=-1,deterministic=o.deterministic)
                catch err
                    err isa Union{DomainError,OverflowError,InexactError} || rethrow()
                    report["invalid"] += 1
                    continue
                end
                _seed_legal(m,dataset,o) || continue
                key = exact_expression_key(m)
                if is_scaled
                    push!(scaled_members,m)
                else
                    preview["legal"] += 1
                    push!(discovered,m)
                end
                if !haskey(provenance[g],key)
                    push!(candidates,m)
                    record_source!(g,m,is_scaled ? "scaled_subexpression" : "composed_subexpression")
                end
                push!(get!(() -> Any[],report,"compositions"),Dict("stage"=>"output",
                    "key"=>repr(key),"expression"=>string_tree(m.tree,o;variable_names=dataset.variable_names,pretty=false),
                    "kind"=>compound.kind,"uses_engineered"=>compound.engineered,
                    "atoms"=>compound.atoms,"coefficients"=>collect(compound.coefficients),
                    "preview_gain"=>compound.gain,"loss"=>m.loss,"complexity"=>compute_complexity(m.tree,o)))
            end
        end
        reports[g]["pool_exact_keys"] = [repr(exact_expression_key(m)) for m in candidates]
        reports[g]["pool_sources"] = [get(provenance[g], exact_expression_key(m), "archive") for m in candidates]
        reports[g]["pool_first_seen"] = [first_seen[g][exact_expression_key(m)] for m in candidates]
        reports[g]["source_observations"] = observation_ordinals[g]
        reports[g]["first_seen_scope"] = "first observed during the current bounded archive admission; evicted keys are forgotten"
        histogram = Dict{String,Int}()
        for source in reports[g]["pool_sources"]; histogram[source] = get(histogram, source, 0) + 1; end
        reports[g]["pool_source_histogram"] = histogram
        reports[g]["pool_exact_count"] = length(candidates)
        reports[g]["pool_structural_count"] = length(Set{Any}(_structure_key(m, contexts[g], max_features(dataset, contexts[g])) for m in candidates))
        reports[g]["training_unique_count"] = length(corpus_sequences[g])
        reports[g]["global_budgets"] = Dict("bootstrap" => options.rnn_gpsr_candidate_count,
            "proposal" => total_proposal * options.rnn_gpsr_rounds,
            "control" => options.rnn_gpsr_quality_gate ? total_proposal * options.rnn_gpsr_rounds : 0,
            "lightweight" => options.rnn_gpsr_populations * options.rnn_gpsr_rounds)
        usage = Dict{Any,Int}()
        receiving = 0
        for (local_index, i) in enumerate(indices[g])
            o = contexts[g]
            q = o.rnn_gpsr_seeding ? min(o.population_size - length(guesses[i]), round(Int, o.population_size * o.rnn_gpsr_seed_fraction)) : 0
            selected = select_diverse_members(archives[g], q, o, max_features(dataset, o);
                rotation=local_index - 1, usage_counts=usage, excluded=Set{Any}(exact_expression_key(m) for m in guesses[i]))
            if q > 0
                receiving += 1
            end
            pools[i] = selected
            elite = max(1,ceil(Int,q*(1-diversity_fraction(o))))
            if q > elite && isodd(receiving) && !isempty(discovered)
                excluded = Set(exact_expression_key(m) for m in Iterators.flatten((selected,guesses[i])))
                offset = div(receiving-1,2) + mod(base_seed + g,length(discovered))
                for k in eachindex(discovered)
                    m = discovered[mod1(k+offset,length(discovered))]
                    exact_expression_key(m) in excluded && continue
                    offered = copy(selected)
                    if length(offered) < q
                        push!(offered,m)
                    else
                        offered[end] = m
                    end
                    pools[i] = offered
                    push!(report["composition_preview"]["destination_populations"],i)
                    push!(get!(() -> Any[],report,"residual_offers"),
                        Dict("population"=>i,"key"=>repr(exact_expression_key(m))))
                    break
                end
            end
            if iseven(receiving) && q>elite && length(selected)>elite && !isempty(scaled_members)
                excluded=Set(exact_expression_key(m) for m in Iterators.flatten((selected,guesses[i])))
                k=findfirst(m -> !(exact_expression_key(m) in excluded),scaled_members)
                if k!==nothing
                    m=popat!(scaled_members,k)
                    pools[i]=copy(selected)
                    pools[i][end]=m
                    push!(get!(() -> Any[],report,"scaled_offers"),
                        Dict("population"=>i,"key"=>repr(exact_expression_key(m))))
                end
            end
            for m in Iterators.drop(selected, 1)
                key = exact_expression_key(m); usage[key] = get(usage, key, 0) + 1
            end
        end
    end
    evaluations = sum(sum(values(r["evaluations"])) for r in reports)
    return pools, evaluations, reports, guesses
end

# Retain the tuple-key oracle above for real-representation compatibility checks.
# Uniform internal exact keys; their atoms remain read-only after construction.
struct ExactTupleStart
    length::Int
end
struct StableExactKey
    atoms::Vector{Any}
end
Base.isequal(a::StableExactKey,b::StableExactKey)=isequal(a.atoms,b.atoms)
Base.:(==)(a::StableExactKey,b::StableExactKey)=isequal(a,b)
Base.hash(a::StableExactKey,h::UInt)=hash(a.atoms,h)
function _show_exact_atom(io, atoms, index)
    atom=atoms[index]
    index+=1
    if atom isa ExactTupleStart
        print(io,'(')
        for child in 1:atom.length
            child>1 && print(io,", ")
            index=_show_exact_atom(io,atoms,index)
        end
        atom.length==1 && print(io,',')
        print(io,')')
    else
        show(io,atom)
    end
    return index
end
function Base.show(io::IO,key::StableExactKey)
    _show_exact_atom(io,key.atoms,1)
    return nothing
end
_key_begin!(atoms,n)=push!(atoms,ExactTupleStart(n))
_key_end!(atoms)=nothing
_key_leaf!(atoms,x)=push!(atoms,x)
function _key_mapped_tuple!(w, values)
    _key_begin!(w, length(values))
    for x in values
        _write_exact_value!(w, x)
    end
    _key_end!(w)
end
function _write_exact_value!(w, x)
    if x isa AbstractExpression
        metadata = get_metadata(x)
        _key_begin!(w, 3)
        _key_leaf!(w, typeof(x))
        _write_exact_value!(w, get_contents(x))
        hasproperty(metadata, :parameters) ? _write_exact_value!(w, metadata.parameters) : _key_leaf!(w, nothing)
        _key_end!(w)
    elseif x isa AbstractExpressionNode
        _key_begin!(w, 3)
        if x.degree == 0
            if x.constant
                _key_leaf!(w, :constant)
                _key_leaf!(w, typeof(x.val))
                _key_bitpattern!(w, x.val)
            else
                _key_leaf!(w, :feature)
                _key_leaf!(w, x.feature)
                _key_leaf!(w, hasproperty(x, :is_parameter) ? x.is_parameter : false)
            end
        else
            _key_leaf!(w, Int(x.degree))
            _key_leaf!(w, Int(x.op))
            _key_begin!(w, Int(x.degree))
            _write_exact_value!(w, x.l)
            x.degree == 2 && _write_exact_value!(w, x.r)
            _key_end!(w)
        end
        _key_end!(w)
    elseif x isa NamedTuple
        _key_begin!(w, 2)
        _key_begin!(w, length(x))
        for name in keys(x)
            _key_leaf!(w, name)
        end
        _key_end!(w)
        _key_mapped_tuple!(w, values(x))
        _key_end!(w)
    elseif x isa Tuple || x isa AbstractArray
        _key_begin!(w, 2)
        _key_leaf!(w, typeof(x))
        _key_mapped_tuple!(w, x)
        _key_end!(w)
    elseif x isa Complex
        _key_begin!(w, 2)
        _key_leaf!(w, typeof(x))
        _key_bitpattern!(w, x)
        _key_end!(w)
    elseif x isa AbstractFloat
        _key_begin!(w, 2)
        _key_leaf!(w, typeof(x))
        _key_leaf!(w, bitstring(x))
        _key_end!(w)
    else
        _key_leaf!(w, x)
    end
end
function stable_exact_value_key(x)
    atoms = Any[]
    _write_exact_value!(atoms, x)
    return StableExactKey(atoms)
end
stable_exact_expression_key(m) = stable_exact_value_key(m.tree)

# Complex support fixes candidate3's bitstring(::Complex) boundary.
# Every real-number representation is unchanged.
function _key_bitpattern!(w, value)
    if value isa Complex
        _key_begin!(w, 2)
        _key_leaf!(w, bitstring(real(value)))
        _key_leaf!(w, bitstring(imag(value)))
        _key_end!(w)
    else
        _key_leaf!(w, bitstring(value))
    end
end
