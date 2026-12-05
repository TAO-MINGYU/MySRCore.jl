"""Data-free affine representation repair at the final, head-owned HOF boundary."""
module StableAffineFinalizationModule

using DynamicExpressions: Expression, Node, get_tree, with_contents, count_nodes
using LossFunctions: L2DistLoss
using ..CoreModule: AbstractOptions
using ..CoreModule.OperatorsModule: plus, sub, mult, neg
using ..ComplexityModule: compute_complexity
using ..CheckConstraintsModule: check_constraints
using ..LossFunctionsModule: eval_cost
using ..HallOfFameModule: update_hall_of_fame!

const ExactCoefficient = Rational{BigInt}
struct UnsupportedAffineRepair <: Exception end

# These limits bound private symbolic work, not scheduler or search resources.
function bounded(q::ExactCoefficient)
    max(ndigits(numerator(q); base=2), ndigits(denominator(q); base=2)) <= 4096 ||
        throw(UnsupportedAffineRepair())
    return q
end

"""Exact IEEE binary value, without depending on the global BigFloat precision."""
function exact(x::T) where {T<:Union{Float32,Float64}}
    isfinite(x) || throw(UnsupportedAffineRepair())
    iszero(x) && return BigInt(0)//BigInt(1)
    fraction, power = frexp(x)
    bits = precision(T)
    integer = BigInt(ldexp(fraction, bits))
    return power >= bits ? bounded((integer << (power-bits))//BigInt(1)) :
        bounded(integer//(BigInt(1) << (bits-power)))
end

"""One correctly rounded IEEE encoding of an exact rational coefficient."""
function rounded(::Type{T}, q::ExactCoefficient) where {T<:Union{Float32,Float64}}
    iszero(q) && return zero(T)
    n, d = abs(numerator(q)), denominator(q)
    power = ndigits(n; base=2)-ndigits(d; base=2)
    below = power >= 0 ? n < (d << power) : (n << (-power)) < d
    below && (power -= 1)
    shift = max(power-(precision(T)-1), exponent(floatmin(T))-(precision(T)-1))
    a, b = shift >= 0 ? (n, d << shift) : (n << (-shift), d)
    quotient, remainder = divrem(a, b)
    twice = remainder << 1
    (twice > b || (twice == b && isodd(quotient))) && (quotient += 1)
    value = ldexp(T(quotient), shift)
    numerator(q) < 0 && (value = -value)
    isfinite(value) && !iszero(value) || throw(UnsupportedAffineRepair())
    abs(exact(value)-q) <= exact(eps(abs(value)))/2 || throw(UnsupportedAffineRepair())
    return value
end

function kind(node::Node, options)
    node.degree == 0 && return :leaf
    if node.degree == 1
        op = options.operators.unaops[node.op]
        return op === neg || op === (-) ? :negative : :opaque
    end
    node.degree == 2 || return :opaque
    op = options.operators.binops[node.op]
    return op === (+) || op === plus ? :add :
        op === (-) || op === sub ? :subtract :
        op === (*) || op === mult ? :multiply : op === (/) ? :divide : :opaque
end

function degree(node::Node, options)
    node.degree == 0 && return node.constant ? 0 : 1
    op = kind(node, options)
    op === :negative && return degree(node.l, options)
    op === :opaque && return 1
    a, b = degree(node.l, options), degree(node.r, options)
    return op in (:add, :subtract) ? max(a,b) :
        op === :multiply ? min(2,a+b) : b == 0 ? a : 2
end

function key(node::Node)
    node.degree == 0 && return node.constant ? (:constant,node.val) : (:variable,node.feature)
    node.degree == 1 && return (:unary,node.op,key(node.l))
    return (:binary,node.op,key(node.l),key(node.r))
end

struct AffineForm{N,T}
    atoms::Vector{N}
    keys::Vector{Any}
    coefficients::Vector{ExactCoefficient}
    offset::ExactCoefficient
    native_offset::T
    absolute_offsets::ExactCoefficient
end

function atom_form(node::N, ::Type{T}) where {N,T}
    return AffineForm(N[node],Any[key(node)],ExactCoefficient[BigInt(1)//BigInt(1)],
        BigInt(0)//BigInt(1),zero(T),BigInt(0)//BigInt(1))
end

function affine(node::N, options, ::Type{T}) where {N,T}
    if node.degree == 0
        node.constant || return atom_form(node,T)
        q = exact(node.val)
        return AffineForm(N[],Any[],ExactCoefficient[],q,node.val,abs(q))
    end
    op = kind(node,options)
    op === :opaque && return atom_form(node,T)
    left = affine(node.l,options,T)
    if op === :negative
        return AffineForm(left.atoms,left.keys,[-c for c in left.coefficients],
            -left.offset,-left.native_offset,left.absolute_offsets)
    end
    right = affine(node.r,options,T)
    if op in (:add,:subtract)
        atoms, keys, coefficients = copy(left.atoms),copy(left.keys),copy(left.coefficients)
        sign = op === :add ? 1 : -1
        for i in eachindex(right.atoms)
            location = findfirst(isequal(right.keys[i]),keys)
            if location === nothing
                push!(atoms,right.atoms[i]);push!(keys,right.keys[i])
                push!(coefficients,bounded(sign*right.coefficients[i]))
            else
                coefficients[location] = bounded(coefficients[location]+sign*right.coefficients[i])
            end
        end
        length(atoms) <= 64 || throw(UnsupportedAffineRepair())
        native = op === :add ? left.native_offset+right.native_offset : left.native_offset-right.native_offset
        isfinite(native) || throw(UnsupportedAffineRepair())
        return AffineForm(atoms,keys,coefficients,bounded(left.offset+sign*right.offset),
            native,bounded(left.absolute_offsets+right.absolute_offsets))
    end
    if op === :multiply
        if degree(node.l,options) == 0
            scalar,other = left.offset,right
        elseif degree(node.r,options) == 0
            scalar,other = right.offset,left
        else
            throw(UnsupportedAffineRepair())
        end
        bound = isempty(left.atoms) && isempty(right.atoms) ?
            bounded(left.absolute_offsets*right.absolute_offsets) : bounded(abs(scalar)*other.absolute_offsets)
        native = left.native_offset*right.native_offset
    else
        degree(node.r,options) == 0 && !iszero(right.offset) || throw(UnsupportedAffineRepair())
        scalar,other = inv(right.offset),left
        bound = bounded(left.absolute_offsets/abs(right.offset))
        native = left.native_offset/right.native_offset
    end
    isfinite(native) || throw(UnsupportedAffineRepair())
    return AffineForm(other.atoms,other.keys,[bounded(scalar*c) for c in other.coefficients],
        bounded(scalar*other.offset),native,bound)
end

function binary_index(options, wanted)
    return findfirst(op -> wanted === :add ? (op === (+) || op === plus) :
        (op === (*) || op === mult), options.operators.binops)
end

function repair_branch(node::N, options, ::Type{T}) where {N,T}
    form = affine(node,options,T)
    offset = rounded(T,form.offset)
    coefficient_values = [rounded(T,c) for c in form.coefficients]
    scale = maximum(abs,coefficient_values;init=abs(offset))
    contribution = rounded(T,form.absolute_offsets)
    abs(form.native_offset-offset) <= eps(abs(offset)) && eps(contribution) <= eps(scale) &&
        return node,false
    add_index,multiply_index = binary_index(options,:add),binary_index(options,:multiply)
    (add_index === nothing || multiply_index === nothing) && throw(UnsupportedAffineRepair())
    terms = N[]
    for i in eachindex(form.atoms)
        # Retain zero-atom domain restrictions, including raw NaN inputs.
        iszero(form.coefficients[i]) && throw(UnsupportedAffineRepair())
        atom = copy(form.atoms[i])
        push!(terms,form.coefficients[i] == 1 ? atom :
            N(;op=multiply_index,children=(atom,N(;val=coefficient_values[i]))))
    end
    (!iszero(form.offset) || isempty(terms)) && push!(terms,N(;val=offset))
    result = first(terms)
    for term in Iterators.drop(terms,1)
        result = N(;op=add_index,children=(result,term))
    end
    count_nodes(result) <= count_nodes(node) || throw(UnsupportedAffineRepair())
    return result,true
end

function visit(node::N, options, ::Type{T}) where {N,T}
    node.degree == 0 && return node,false
    # Nonlinear arguments and variable denominators are domain boundaries.
    kind(node,options) === :opaque && return node,false
    degree(node,options) <= 1 && return repair_branch(node,options,T)
    left,left_changed = visit(node.l,options,T)
    if node.degree == 1
        left_changed || return node,false
        result=copy(node);result.l=left
        return result,true
    end
    right,right_changed = kind(node,options) === :divide ? (node.r,false) : visit(node.r,options,T)
    (left_changed || right_changed) || return node,false
    result = copy(node)
    result.l = left
    result.r = right
    return result,true
end

function bounded_unshared_tree(root::Node)
    pending=[root];seen=IdDict{Any,Bool}()
    while !isempty(pending)
        node=pop!(pending)
        haskey(seen,node) && return false
        seen[node]=true
        length(seen)>512 && return false
        node.degree==0 && node.constant && !isfinite(node.val) && return false
        node.degree>=1 && push!(pending,node.l)
        node.degree==2 && push!(pending,node.r)
    end
    return true
end

"""Return a repaired copy or `nothing`; no arrays, targets or fitting are used."""
function stable_affine_expression(expression,options)
    expression isa Expression || return nothing
    root=get_tree(expression)
    root isa Node || return nothing
    T=eltype(root)
    T <: Union{Float32,Float64} || return nothing
    bounded_unshared_tree(root) || return nothing
    try
        result,changed=visit(root,options,T)
        changed || return nothing
        return with_contents(expression,result)
    catch error
        error isa UnsupportedAffineRepair || rethrow()
        return nothing
    end
end

function eligible(options)
    return options.should_simplify && options.loss_function === nothing && options.loss_function_expression === nothing &&
        options.uncertainty_mode === :none && options.loss_preset in (:default,:l2) &&
        (options.loss_preset === :l2 || options.elementwise_loss isa L2DistLoss)
end

"""Re-score repaired trees and re-index HOF in place, preserving member lineage.

A repaired real formula can have a larger loss than its old rounded artifact.
Recompute that loss, rather than keeping the falsely low value or treating
representation repair as an optimization proposal. Last populations stay intact.
"""
function stabilize_hall_of_fame!(hof,dataset,options;expression_repair=stable_affine_expression)
    eligible(options) || return (;rewritten_members=0,loss_evaluations=0,declined_members=0)
    pool=eltype(hof)[];rewritten=0;evaluations=0;declined=0
    for index in eachindex(hof.exists)
        hof.exists[index] || continue
        member=hof.members[index]
        expression=expression_repair(member.tree,options)
        if expression === nothing
            push!(pool,member);continue
        end
        candidate=copy(member);candidate.tree=expression
        complexity=compute_complexity(candidate,options)
        if complexity > compute_complexity(member,options) ||
            !check_constraints(candidate.tree,dataset,options,options.maxsize,complexity)
            declined+=1;push!(pool,member);continue
        end
        evaluations+=1
        cost,loss=eval_cost(dataset,candidate,options;complexity)
        if !isfinite(cost) || !isfinite(loss)
            declined+=1;push!(pool,member);continue
        end
        candidate.cost=cost;candidate.loss=loss
        push!(pool,candidate);rewritten+=1
    end
    if rewritten>0
        rebuilt=copy(hof);fill!(rebuilt.exists,false)
        update_hall_of_fame!(rebuilt,pool,dataset,options)
        copyto!(hof.members,rebuilt.members);copyto!(hof.exists,rebuilt.exists)
    end
    return (;rewritten_members=rewritten,loss_evaluations=evaluations,declined_members=declined)
end

function stabilize_search_hofs!(halls,datasets,options;expression_repair=stable_affine_expression)
    reports=map((hof,data)->stabilize_hall_of_fame!(hof,data,options;expression_repair),halls,datasets)
    evaluations=sum(row.loss_evaluations for row in reports)
    minima=if evaluations==0
        fill(nothing,length(halls))
    else
        map(halls) do hof
            values=Float64[member.loss for (member,exists) in zip(hof.members,hof.exists) if exists && isfinite(member.loss)]
            isempty(values) ? nothing : minimum(values)
        end
    end
    return (;schema_version=1,scope=:numerical_finalization,
        rewritten_members=sum(row.rewritten_members for row in reports),
        loss_evaluations=evaluations,
        declined_members=sum(row.declined_members for row in reports),
        final_minimum_losses=minima,stop_reason_scope=:search_loop,
        loss_threshold_rechecked=false)
end

end
