"""Bounded, data-free rational representation repair at the final HOF boundary."""
module StableRationalFinalizationModule

using DynamicExpressions: Expression, Node, get_tree, with_contents, count_nodes
using ..StableAffineFinalizationModule: exact, rounded, UnsupportedAffineRepair
import ..StableAffineFinalizationModule as SA
import ..DimensionalAnalysisModule as DA
using ..CoreModule: dimension_policy

const Coefficient = Rational{BigInt}
# Keys are sorted vectors that are never mutated after insertion. Their concrete
# runtime type avoids specializing dictionary keys on AST/monomial topology.
const Polynomial = Dict{Vector{Int},Coefficient}
struct UnsupportedRationalRepair <: Exception end

mutable struct Budget
    remaining::Int
    terms::Int
    bits::Int
end
mutable struct PolynomialWork{N}
    budget::Budget
    atoms::Vector{N}
    atom_keys::Dict{String,Int}
    keys::IdDict{N,String}
end
PolynomialWork(::Type{N},budget) where {N} = PolynomialWork(budget,N[],Dict{String,Int}(),IdDict{N,String}())

function tick!(work)
    work.budget.remaining>0 || throw(UnsupportedRationalRepair())
    work.budget.remaining-=1
    return nothing
end
function check(polynomial::Polynomial,work)
    length(polynomial)<=work.budget.terms || throw(UnsupportedRationalRepair())
    for value in values(polynomial)
        iszero(denominator(value)) && throw(UnsupportedRationalRepair())
        max(ndigits(numerator(value);base=2),ndigits(denominator(value);base=2))<=work.budget.bits ||
            throw(UnsupportedRationalRepair())
    end
    return polynomial
end
constant_polynomial(value::Coefficient) = iszero(value) ? Polynomial() : Polynomial(Int[]=>value)

function node_key(node::N,cache::IdDict{N,String}) where {N}
    return get!(cache,node) do
        if node.degree==0
            return node.constant ? "c:"*string(typeof(node.val))*":"*bitstring(node.val) : "v:"*string(node.feature)
        end
        left=node_key(node.l,cache)
        prefix=string(node.degree)*":"*string(node.op)*":"*string(ncodeunits(left))*":"*left
        node.degree==1 && return prefix
        right=node_key(node.r,cache)
        return prefix*string(ncodeunits(right))*":"*right
    end
end
function atom(node,work)
    tick!(work)
    key=node_key(node,work.keys)
    index=get(work.atom_keys,key,0)
    if index==0
        length(work.atoms)<64 || throw(UnsupportedRationalRepair())
        push!(work.atoms,node)
        index=length(work.atoms);work.atom_keys[key]=index
    end
    return Polynomial(Int[index]=>one(Coefficient))
end
function add(left::Polynomial,right::Polynomial,work;sign=1)
    result=copy(left)
    for (monomial,value) in right
        tick!(work)
        combined=get(result,monomial,zero(Coefficient))+sign*value
        iszero(combined) ? delete!(result,monomial) : (result[monomial]=combined)
    end
    return check(result,work)
end
function scale(polynomial::Polynomial,value::Coefficient,work)
    result=Polynomial()
    for (monomial,coefficient) in polynomial
        tick!(work)
        product=coefficient*value
        iszero(product) || (result[monomial]=product)
    end
    return check(result,work)
end
function multiply(left::Polynomial,right::Polynomial,work)
    result=Polynomial()
    for (a,coefficient_a) in left,(b,coefficient_b) in right
        tick!(work)
        monomial=sort!(vcat(a,b))
        combined=get(result,monomial,zero(Coefficient))+coefficient_a*coefficient_b
        iszero(combined) ? delete!(result,monomial) : (result[monomial]=combined)
        check(result,work)
    end
    return result
end
function constant_value(node,options,work)
    if node.degree==0
        node.constant || throw(UnsupportedRationalRepair())
        return exact(node.val)
    end
    kind=SA.kind(node,options)
    kind===:negative && return -constant_value(node.l,options,work)
    kind in (:add,:subtract,:multiply,:divide) || throw(UnsupportedRationalRepair())
    tick!(work)
    a,b=constant_value(node.l,options,work),constant_value(node.r,options,work)
    kind===:divide && iszero(b) && throw(UnsupportedRationalRepair())
    value=kind===:add ? a+b : kind===:subtract ? a-b : kind===:multiply ? a*b : a/b
    check(constant_polynomial(value),work)
    return value
end
function polynomial(node,options,work,opaque_divisions=false)
    node.degree==0 && node.constant && return constant_polynomial(exact(node.val))
    kind=SA.kind(node,options)
    kind===:negative && return scale(polynomial(node.l,options,work,opaque_divisions),-one(Coefficient),work)
    if kind in (:add,:subtract)
        return add(polynomial(node.l,options,work,opaque_divisions),polynomial(node.r,options,work,opaque_divisions),work;
            sign=kind===:subtract ? -1 : 1)
    elseif kind===:multiply
        return multiply(polynomial(node.l,options,work,opaque_divisions),polynomial(node.r,options,work,opaque_divisions),work)
    elseif kind===:divide
        denominator=try
            constant_value(node.r,options,work)
        catch error
            opaque_divisions && error isa UnsupportedRationalRepair || rethrow()
            return atom(node,work)
        end
        iszero(denominator) && throw(UnsupportedRationalRepair())
        return scale(polynomial(node.l,options,work,opaque_divisions),inv(denominator),work)
    end
    return atom(node,work)
end

function exponent_greater(a,b,natoms)
    for index in 1:natoms
        na=count(==(index),a);nb=count(==(index),b)
        na==nb || return na>nb
    end
    return false
end
function leading(polynomial,work)
    best=first(keys(polynomial))
    for key in keys(polynomial)
        exponent_greater(key,best,length(work.atoms)) && (best=key)
    end
    return best
end
function monomial_difference(a,b)
    result=Int[];i=j=1
    while i<=length(a) && j<=length(b)
        if a[i]==b[j]
            i+=1;j+=1
        elseif a[i]<b[j]
            push!(result,a[i]);i+=1
        else
            return nothing
        end
    end
    j<=length(b) && return nothing
    append!(result,view(a,i:length(a)))
    return result
end
function divide(numerator::Polynomial,denominator::Polynomial,work)
    lead_d=leading(denominator,work)
    isempty(lead_d) && throw(UnsupportedRationalRepair())
    quotient=Polynomial();remainder=Polynomial();pending=copy(numerator)
    while !isempty(pending)
        tick!(work)
        lead=leading(pending,work)
        monomial=monomial_difference(lead,lead_d)
        if monomial===nothing
            remainder[lead]=pop!(pending,lead);check(remainder,work)
        else
            term=Polynomial(monomial=>(pending[lead]/denominator[lead_d]))
            quotient=add(quotient,term,work)
            pending=add(pending,multiply(term,denominator,work),work;sign=-1)
        end
    end
    return quotient,remainder
end

function discover!(denominators,node,options,work)
    kind=SA.kind(node,options)
    if kind===:negative
        discover!(denominators,node.l,options,work)
    elseif kind in (:add,:subtract,:multiply,:divide)
        discover!(denominators,node.l,options,work)
        if kind===:divide
            try
                constant_value(node.r,options,work)
            catch error
                error isa UnsupportedRationalRepair || rethrow()
                denominators[node_key(node.r,work.keys)]=node.r
            end
        else
            discover!(denominators,node.r,options,work)
        end
    end
    return nothing
end
function rational_pair(node,denominator,denominator_key,options,work)
    kind=SA.kind(node,options)
    if kind===:negative
        p,power=rational_pair(node.l,denominator,denominator_key,options,work)
        return scale(p,-one(Coefficient),work),power
    elseif kind in (:add,:subtract,:multiply,:divide)
        left,a=rational_pair(node.l,denominator,denominator_key,options,work)
        if kind===:divide
            if node_key(node.r,work.keys)==denominator_key
                a==0 || throw(UnsupportedRationalRepair())
                return left,1
            end
            value=constant_value(node.r,options,work)
            iszero(value) && throw(UnsupportedRationalRepair())
            return scale(left,inv(value),work),a
        end
        right,b=rational_pair(node.r,denominator,denominator_key,options,work)
        if kind===:multiply
            a+b<=1 || throw(UnsupportedRationalRepair())
            return multiply(left,right,work),a+b
        end
        a<b && (left=multiply(left,denominator,work))
        b<a && (right=multiply(right,denominator,work))
        return add(left,right,work;sign=kind===:subtract ? -1 : 1),max(a,b)
    end
    return polynomial(node,options,work),0
end

function monomial_less(a,b)
    isempty(a) && return false
    isempty(b) && return true
    for index in 1:min(length(a),length(b))
        a[index]==b[index] || return a[index]<b[index]
    end
    return length(a)<length(b)
end
function emitted_cost(polynomial,work)
    isempty(polynomial) && return 1
    cost=length(polynomial)-1
    for (monomial,coefficient) in polynomial
        factors=length(monomial)+(isempty(monomial) || coefficient!=1)
        cost+=sum(count_nodes(work.atoms[index]) for index in monomial;init=0)
        cost+=(isempty(monomial) || coefficient!=1)+(factors-1)
    end
    return cost
end
function emit(polynomial,options,work,::Type{T}) where {T}
    N=eltype(work.atoms)
    isempty(polynomial) && return N(;val=zero(T))
    add_index=SA.binary_index(options,:add);multiply_index=SA.binary_index(options,:multiply)
    (add_index===nothing || multiply_index===nothing) && throw(UnsupportedRationalRepair())
    terms=N[]
    for monomial in sort!(collect(keys(polynomial));lt=monomial_less)
        coefficient=polynomial[monomial];value=rounded(T,coefficient)
        factors=N[copy(work.atoms[index]) for index in monomial]
        (isempty(factors) || coefficient!=1) && push!(factors,N(;val=value))
        term=first(factors)
        for factor in Iterators.drop(factors,1)
            term=N(;op=multiply_index,children=(term,factor))
        end
        push!(terms,term)
    end
    result=first(terms)
    for term in Iterators.drop(terms,1)
        result=N(;op=add_index,children=(result,term))
    end
    return result
end
function largest_constant(node::N) where {N}
    T=eltype(node)
    node.degree==0 && return node.constant ? abs(node.val) : zero(T)
    left=largest_constant(node.l)
    return node.degree==1 ? left : max(left,largest_constant(node.r))
end
function repair_branch(branch::N,options,budget,::Type{T}) where {N,T}
    work=PolynomialWork(N,budget);denominators=Dict{String,N}()
    discover!(denominators,branch,options,work)
    length(denominators)==1 || throw(UnsupportedRationalRepair())
    denominator_key,denominator_node=first(denominators)
    denominator=polynomial(denominator_node,options,work)
    isempty(denominator) && throw(UnsupportedRationalRepair())
    all(isempty,keys(denominator)) && throw(UnsupportedRationalRepair())
    # Even atoms cancelled symbolically inside the original denominator remain
    # physically evaluated because that exact denominator subtree is retained.
    denominator_atoms=length(work.atoms)
    numerator,power=rational_pair(branch,denominator,denominator_key,options,work)
    power==1 || throw(UnsupportedRationalRepair())
    quotient,remainder=divide(numerator,denominator,work)
    add(multiply(quotient,denominator,work),remainder,work)==numerator ||
        throw(UnsupportedRationalRepair())
    present=Set(1:denominator_atoms)
    for p in (quotient,remainder),monomial in keys(p),index in monomial
        push!(present,index)
    end
    length(present)==length(work.atoms) || throw(UnsupportedRationalRepair())
    proposed_cost=emitted_cost(remainder,work)+count_nodes(denominator_node)+1
    !isempty(quotient) && (proposed_cost+=emitted_cost(quotient,work)+1)
    proposed_cost<=count_nodes(branch) || throw(UnsupportedRationalRepair())
    division_index=findfirst(op->op===(/),options.operators.binops)
    division_index===nothing && throw(UnsupportedRationalRepair())
    fraction=N(;op=division_index,children=(emit(remainder,options,work,T),copy(denominator_node)))
    result=isempty(quotient) ? fraction : N(;op=SA.binary_index(options,:add),
        children=(emit(quotient,options,work,T),fraction))
    eps(largest_constant(branch))>eps(largest_constant(result)) || throw(UnsupportedRationalRepair())
    count_nodes(result)<=count_nodes(branch) || throw(UnsupportedRationalRepair())
    return result
end

function syntax_constant(node,options,cache)
    return get!(cache,node) do
        node.degree==0 && return node.constant
        kind=SA.kind(node,options)
        kind===:negative && return syntax_constant(node.l,options,cache)
        return kind in (:add,:subtract,:multiply,:divide) &&
            syntax_constant(node.l,options,cache) && syntax_constant(node.r,options,cache)
    end
end
function has_candidate(node,options,candidates,constants)
    return get!(candidates,node) do
        kind=SA.kind(node,options)
        kind===:negative && return has_candidate(node.l,options,candidates,constants)
        kind in (:add,:subtract,:multiply,:divide) || return false
        return has_candidate(node.l,options,candidates,constants) ||
            (kind===:divide ? !syntax_constant(node.r,options,constants) :
                has_candidate(node.r,options,candidates,constants))
    end
end
function visit(node::N,options,budget,candidates,constants,::Type{T}) where {N,T}
    (budget.remaining<=0 || !has_candidate(node,options,candidates,constants)) && return node,false
    try
        return repair_branch(node,options,budget,T),true
    catch error
        error isa Union{UnsupportedRationalRepair,UnsupportedAffineRepair,DivideError,OverflowError} || rethrow()
    end
    left,a=visit(node.l,options,budget,candidates,constants,T)
    if node.degree==1
        a || return node,false
        result=copy(node);result.l=left
        return result,true
    end
    right,b=SA.kind(node,options)===:divide ? (node.r,false) :
        visit(node.r,options,budget,candidates,constants,T)
    (a || b) || return node,false
    result=copy(node);result.l=left;result.r=right
    return result,true
end

function stable_rational_expression(expression,options;operation_limit=4096,term_limit=64,bit_limit=4096)
    expression isa Expression || return nothing
    root=get_tree(expression)
    root isa Node || return nothing
    T=eltype(root)
    T <: Union{Float32,Float64} || return nothing
    SA.bounded_unshared_tree(root) || return nothing
    N=typeof(root);budget=Budget(operation_limit,term_limit,bit_limit)
    result,changed=visit(root,options,budget,IdDict{N,Bool}(),IdDict{N,Bool}(),T)
    return changed ? with_contents(expression,result) : nothing
end
function repair_internal(expression,options)
    affine=SA.stable_affine_expression(expression,options)
    rational=stable_rational_expression(affine===nothing ? expression : affine,options)
    return rational===nothing ? affine : rational
end
"""Combine the two repairs while retaining an existing protected outer C_dim."""
function stable_numerical_expression(expression,options)
    expression isa Expression || return nothing
    root=get_tree(expression)
    root isa Node && eltype(root)<:Union{Float32,Float64} || return nothing
    SA.bounded_unshared_tree(root) || return nothing
    if dimension_policy(options)===:compatible
        coefficient=DA.dimensional_scale_coefficient(expression,options)
        coefficient===nothing && return nothing
        internal=DA.unwrap_dimensional_scale(expression,options)
        result=repair_internal(internal,options)
        result===nothing && return nothing
        return with_contents(expression,DA._construct_dimensional_scale(get_tree(result),options;coefficient))
    end
    return repair_internal(expression,options)
end

end
