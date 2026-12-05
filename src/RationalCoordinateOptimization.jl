"""Rare rational-coordinate rescue with a strict optimized-endpoint loss guard."""
module RationalCoordinateOptimizationModule

using Random: AbstractRNG, default_rng
using DynamicExpressions: Expression, Node, get_tree, with_contents
using ..CoreModule: AbstractOptions, Dataset, dataset_fraction
using ..PopMemberModule: AbstractPopMember
using ..ComplexityModule: compute_complexity
using ..CheckConstraintsModule: check_constraints
using ..LossFunctionsModule: eval_cost
using DynamicExpressions: eval_tree_array
using ..UtilsModule: get_birth_order
import ..ConstantOptimizationModule as CO
import ..StableAffineFinalizationModule as SA

# Private fixed-reference grammar helpers are inserted here from the verified
# G67 component. They add a method only for this module's own reference type.
const SR = parentmodule(@__MODULE__)

struct FixedRefs{E,R,N} <: AbstractVector{E}
    active::R
    fixed::Vector{N}
end
FixedRefs(active::R,fixed::Vector{N}) where {R,N} = FixedRefs{eltype(R),R,N}(active,fixed)
Base.size(refs::FixedRefs)=size(refs.active)
Base.getindex(refs::FixedRefs,index::Int)=refs.active[index]
Base.IndexStyle(::Type{<:FixedRefs})=IndexLinear()

# The unchanged ordinary method rejects an omitted scalar ref. Only this
# explicit owned type permits its registered, fixed unit pivot to be omitted.
function CO._affine_constant_block(root::SR.Node,refs::FixedRefs,options)
    SA.bounded_unshared_tree(root) || return Int[]
    all(ref->ref isa Base.RefValue && ref[] isa SR.Node,refs) || return Int[]
    positions=IdDict{Any,Int}(ref[]=>i for (i,ref) in enumerate(refs))
    fixed=IdDict{Any,Bool}(node=>true for node in refs.fixed)
    length(positions)==length(refs) && length(fixed)==length(refs.fixed) || return Int[]
    all(node->node.degree==0 && node.constant && isone(node.val) && !haskey(positions,node),refs.fixed) || return Int[]
    seen=IdDict{Any,Bool}();fixed_seen=IdDict{Any,Bool}();valid=Ref(true)
    function visit(node)
        if node.degree==0
            node.constant || return Int[]
            if haskey(fixed,node)
                haskey(fixed_seen,node) && (valid[]=false)
                fixed_seen[node]=true
                return Int[]
            end
            if haskey(seen,node) || !haskey(positions,node)
                valid[]=false
                return Int[]
            end
            seen[node]=true
            return [positions[node]]
        end
        left=visit(node.l)
        kind=SA.kind(node,options)
        node.degree==1 && return kind===:negative ? left : Int[]
        node.degree==2 || return Int[]
        right=visit(node.r)
        kind in (:add,:subtract) && return vcat(left,right)
        kind===:multiply && return length(left)>=length(right) ? left : right
        return kind===:divide ? left : Int[]
    end
    block=visit(root)
    valid[] && length(seen)==length(refs) && length(fixed_seen)==length(fixed) || return Int[]
    return sort!(block)
end

function variable_plus_constant(node,options)
    node.degree==2 || return nothing
    kind=SA.kind(node,options)
    kind in (:add,:subtract) || return nothing
    a,b=node.l,node.r
    if a.degree==0 && !a.constant && b.degree==0 && b.constant
        return a.feature,kind===:add ? b.val : -b.val
    elseif kind===:add && a.degree==0 && a.constant && b.degree==0 && !b.constant
        return b.feature,a.val
    end
    return nothing
end

function match_branch(node,options)
    node.degree==2 || return nothing
    kind=SA.kind(node,options)
    kind in (:add,:subtract) || return nothing
    fraction,constant=node.l,node.r
    if !(constant.degree==0 && constant.constant)
        kind===:add || return nothing
        fraction,constant=constant,fraction
        constant.degree==0 && constant.constant || return nothing
    end
    SA.kind(fraction,options)===:divide || return nothing
    a=variable_plus_constant(fraction.l,options)
    b=variable_plus_constant(fraction.r,options)
    a!==nothing && b!==nothing && a[1]==b[1] || return nothing
    n,d=a[2],b[2];c=kind===:subtract ? -constant.val : constant.val
    isfinite(n) && isfinite(d) && isfinite(c) && !iszero(d) || return nothing
    return (;feature=a[1],n,d,c)
end


function weak_location(node::Node, options, remaining::Base.RefValue{Int})
    remaining[] > 0 || return nothing
    remaining[] -= 1
    node.degree == 0 && return nothing
    found = match_branch(node, options)
    if found !== nothing
        delta = inv(found.d)
        if isfinite(delta) && !iszero(delta) &&
            abs(delta) <= cbrt(eps(typeof(delta))) * max(one(delta), abs(delta))
            return (; path=(), found)
        end
    end
    SA.kind(node, options) === :opaque && return nothing
    left = weak_location(node.l, options, remaining)
    left === nothing || return (; path=(1, left.path...), left.found)
    node.degree == 2 || return nothing
    right = weak_location(node.r, options, remaining)
    return right === nothing ? nothing : (; path=(2, right.path...), right.found)
end

function at_path(root, path)
    node = root
    for side in path
        node = side == 1 ? node.l : node.r
    end
    return node
end

function replace_at(root, path, replacement)
    isempty(path) && return replacement
    parent = at_path(root, path[1:(end-1)])
    if path[end] == 1
        parent.l = replacement
    else
        parent.r = replacement
    end
    return root
end

function normalize(expression, location, options)
    root = copy(get_tree(expression))
    N, T = typeof(root), eltype(root)
    found = location.found
    n, d, c = SA.exact(found.n), SA.exact(found.d), SA.exact(found.c)
    alpha = SA.rounded(T, (1+c)/d)
    beta = SA.rounded(T, (n+c*d)/d)
    delta = SA.rounded(T, inv(d))
    add = SA.binary_index(options, :add)
    multiply = SA.binary_index(options, :multiply)
    divide = findfirst(op -> op === (/), options.operators.binops)
    any(isnothing, (add, multiply, divide)) && return nothing
    numerator = N(; op=add, children=(N(; op=multiply,
        children=(N(; val=alpha), N(; feature=found.feature))), N(; val=beta)))
    pivot = N(; val=one(T))
    denominator = N(; op=add, children=(pivot, N(; op=multiply,
        children=(N(; val=delta), N(; feature=found.feature)))))
    branch = N(; op=divide, children=(numerator, denominator))
    normalized = with_contents(expression, replace_at(root, location.path, branch))
    _, allrefs = CO.get_search_parameters(normalized, options)
    allrefs isa AbstractVector || return nothing
    all(ref -> ref isa Base.RefValue, allrefs) || return nothing
    active = [ref for ref in allrefs if ref[] !== pivot]
    length(active) + 1 == length(allrefs) || return nothing
    refs = FixedRefs(active, [pivot])
    parameters = [ref[].val for ref in active]
    return (; expression=normalized, parameters, refs, path=location.path)
end

function zero_proposals(expression, path, options)
    branch = at_path(get_tree(expression), path)
    numerator, denominator = branch.l, branch.r
    beta, delta = numerator.r.val, denominator.r.l.val
    small(value) = isfinite(value) &&
        abs(value) <= cbrt(eps(typeof(value))) * max(one(value), abs(value))
    proposals = typeof(expression)[]
    for (zero_beta, zero_delta) in ((false,true), (true,false), (true,true))
        zero_beta && !small(beta) && continue
        zero_delta && !small(delta) && continue
        root = copy(get_tree(expression))
        local_branch = at_path(root, path)
        local_numerator = zero_beta ? local_branch.l.l : local_branch.l
        local_denominator = local_branch.r
        replacement = zero_delta ? local_numerator :
            typeof(root)(; op=local_branch.op, children=(local_numerator, local_denominator))
        push!(proposals, with_contents(expression, replace_at(root, path, replacement)))
    end
    return proposals
end

function score!(member, dataset, options, ledger)
    ledger.objective_attempts += 1
    CO._record_optimizer_call!(ledger, Val(:scalar))
    member.cost, member.loss = eval_cost(dataset, member, options)
    return isfinite(member.cost) && isfinite(member.loss)
end

function verify_prediction(member, dataset, options, ledger)
    ledger.objective_attempts += 1
    CO._record_optimizer_call!(ledger, Val(:scalar))
    values, valid = eval_tree_array(member.tree, dataset.X, options)
    return valid && values !== nothing && all(isfinite, values)
end

function bounded_effective(effective, limit)
    names = fieldnames(typeof(effective))
    values = ntuple(i -> getfield(effective, names[i]), length(names))
    return CO.Optim.Options(; merge(NamedTuple{names}(values), (f_calls_limit=limit,))...)
end

function supported(dataset, member, options, effective, restart_count)
    options.optimizer_algorithm isa CO.FrontierLeastSquaresBFGSOptimizer || return false
    restart_count == 0 || return false
    effective.iterations > 0 && effective.callback === nothing || return false
    (effective.f_calls_limit <= 0 || effective.f_calls_limit >= 32) || return false
    options.autodiff_backend === nothing || return false
    options.complexity_mapping isa Function && return false
    SA.eligible(options) || return false
    dataset.y === nothing && return false
    member.tree isa Expression || return false
    root = get_tree(member.tree)
    return root isa Node && eltype(root) === Float64
end

function admissible(candidate, parent, dataset, options)
    complexity = compute_complexity(candidate, options)
    complexity <= compute_complexity(parent, options) || return false
    check_constraints(candidate.tree, dataset, options, options.maxsize, complexity) || return false
    return isfinite(candidate.loss) && isfinite(candidate.cost) &&
        candidate.loss <= parent.loss && candidate.cost <= parent.cost &&
        (candidate.loss < parent.loss || candidate.cost < parent.cost)
end

function commit!(member, candidate, parent, options)
    member.tree = candidate.tree
    member.loss, member.cost = candidate.loss, candidate.cost
    candidate.loss < parent.loss &&
        (member.birth = get_birth_order(; deterministic=options.deterministic))
    return member
end

"""Delegate unsupported genotypes before copying trees or evaluating targets.

Only a visible, unshared, weak reciprocal-scale branch enters this owner.
Physical work is shared across normalization, native optimization, hypotheses,
polish and fallback. No tolerance is added to the optimized-intermediate guard.
"""
function CO.optimize_constants_boundary(
    dataset::Dataset, member::P, options::AbstractOptions;
    rng::AbstractRNG=default_rng(), optimizer_options_override=nothing,
    optimizer_nrestarts_override=nothing, call_ledger=nothing, optimizer_context=nothing,
)::Tuple{P,Float64} where {P<:AbstractPopMember}
    raw = CO._optimize_constants_unstabilized
    effective = something(optimizer_options_override, options.optimizer_options)
    restarts = something(optimizer_nrestarts_override, options.optimizer_nrestarts)
    legacy() = raw(dataset, member, options; rng, optimizer_options_override,
        optimizer_nrestarts_override, call_ledger, optimizer_context)
    supported(dataset, member, options, effective, restarts) || return legacy()
    location = weak_location(get_tree(member.tree), options, Ref(512))
    location === nothing && return legacy()
    SA.bounded_unshared_tree(get_tree(member.tree)) || return legacy()
    CO.can_optimize(member.tree, options) || return (member, 0.0)
    normalized = try
        normalize(member.tree, location, options)
    catch error
        error isa SA.UnsupportedAffineRepair || rethrow()
        nothing
    end
    normalized === nothing && return legacy()
    temporary_complexity = compute_complexity(normalized.expression, options)
    temporary_complexity <= options.maxsize && check_constraints(normalized.expression,
        dataset, options, options.maxsize, temporary_complexity) || return legacy()
    ledger = call_ledger === nothing ? CO.OptimizerCallLedger() : call_ledger
    before = CO._optimizer_physical_work(ledger)
    old_limit = ledger.physical_call_limit
    configured = effective.f_calls_limit
    ceiling = configured > 0 ? before + configured : -1
    old_limit < 0 || (ceiling = ceiling < 0 ? old_limit : min(ceiling, old_limit))
    available = ceiling < 0 ? -1 : ceiling - before
    0 <= available < 32 && return legacy()
    total() = Float64(CO._optimizer_physical_work(ledger) - before) * dataset_fraction(dataset)
    remaining() = ceiling < 0 ? -1 : max(0, ceiling - CO._optimizer_physical_work(ledger))
    parent = copy(member)
    candidate = copy(member)
    candidate.tree = normalized.expression
    ledger.physical_call_limit = ceiling
    try
        score!(parent, dataset, options, ledger) || return (member, total())
        score!(candidate, dataset, options, ledger) || return (member, total())
        # Preserve the verified raw optimizer schedule and reserve all later
        # score/prediction calls inside the same physical ceiling.
        ledger.physical_call_limit = ceiling < 0 ? -1 : ceiling - 10
        native_limit = available < 0 ? 0 : available - 4
        effective_native = bounded_effective(effective, native_limit)
        CO._optimize_constants(dataset, candidate, normalized.parameters, normalized.refs,
            CO.specialized_options(options), options.optimizer_algorithm,
            options.optimizer_options, rng; optimizer_options_override=effective_native,
            optimizer_nrestarts_override=0, call_ledger=ledger, update_birth=false)
        ledger.physical_call_limit = ceiling
        score!(candidate, dataset, options, ledger) &&
            verify_prediction(candidate, dataset, options, ledger) || return (member, total())
        reference_loss = candidate.loss
        best = nothing
        best_strict = nothing
        for expression in zero_proposals(candidate.tree, normalized.path, options)
            proposal = copy(parent)
            proposal.tree = expression
            # Constraint failures need no target-dependent work.
            complexity = compute_complexity(proposal, options)
            complexity <= compute_complexity(parent, options) || continue
            check_constraints(expression, dataset, options, options.maxsize, complexity) || continue
            score!(proposal, dataset, options, ledger) &&
                verify_prediction(proposal, dataset, options, ledger) || continue
            admissible(proposal, parent, dataset, options) || continue
            if best === nothing || proposal.cost < best.cost
                best = proposal
            end
            if proposal.loss <= reference_loss &&
                (best_strict === nothing || proposal.cost < best_strict.cost)
                best_strict = proposal
            end
        end
        best_strict === nothing || return (commit!(member, best_strict, parent, options), total())
        if best !== nothing && (remaining() < 0 || remaining() > 2)
            budget = remaining() < 0 ? 0 : remaining() - 2
            ledger.physical_call_limit = ceiling < 0 ? -1 : ceiling - 2
            polished = copy(best)
            raw(dataset, polished, options; rng,
                optimizer_options_override=bounded_effective(effective, budget),
                optimizer_nrestarts_override=0, call_ledger=ledger, update_birth=false)
            ledger.physical_call_limit = ceiling
            if score!(polished, dataset, options, ledger) &&
                verify_prediction(polished, dataset, options, ledger) &&
                admissible(polished, parent, dataset, options) && polished.loss <= reference_loss
                return (commit!(member, polished, parent, options), total())
            end
        end
        # A genuine small denominator coefficient can make every simplified
        # model worse than the normalized intermediate. Retain the original
        # representation and use only any unconsumed budget for its raw solve.
        if remaining() < 0 || remaining() > 2
            fallback = copy(parent)
            budget = remaining() < 0 ? 0 : remaining() - 2
            ledger.physical_call_limit = ceiling < 0 ? -1 : ceiling - 2
            raw(dataset, fallback, options; rng,
                optimizer_options_override=bounded_effective(effective, budget),
                optimizer_nrestarts_override=0, call_ledger=ledger, update_birth=false)
            ledger.physical_call_limit = ceiling
            if score!(fallback, dataset, options, ledger) &&
                verify_prediction(fallback, dataset, options, ledger) &&
                admissible(fallback, parent, dataset, options)
                commit!(member, fallback, parent, options)
            end
        end
        return (member, total())
    catch error
        error isa CO.OptimizerWorkLimitReached || rethrow()
        return (member, total())
    finally
        ledger.physical_call_limit = old_limit
    end
end

end
