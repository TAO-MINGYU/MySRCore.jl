using LinearAlgebra: dot, norm, pinv, diag
using DynamicQuantities: dimension
using ..DimensionalAnalysisModule: wrap_dimensional_scale
using ..CoreModule.OptionsStructModule: allowed_feature_indices

# The tree always uses original input indices, even while numerical projection
# operates on dimensionless coordinates. Complexity and export need no map back.
struct _CoordinateAtom{N}
    tree::N
    values::Vector{Float64}
    size::Int
end

function _coordinate_ops(options)
    binary, unary = options.operators.binops, options.operators.unaops
    return (; add=findfirst(==(+), binary), sub=findfirst(==(-), binary),
        mul=findfirst(==(*), binary), div=findfirst(==(/), binary),
        unary=[(i, op) for (i, op) in enumerate(unary)
               if op in (safe_log, safe_sqrt, log, sqrt, exp, sin, cos)])
end

function _coordinate_dictionary(coords, options, op, evaluations, row_fraction, limit; sparse=false)
    T = eltype(first(coords).tree)
    node = constructorof(options.node_type)
    one_node = node(; val=one(T))
    zero_node = node(; val=zero(T))
    atoms = empty(coords)
    seen = Dict{NTuple{8,Int},Int}()
    probes = round.(Int, range(1, length(first(coords).values); length=8))
    function add(tree, v)
        evaluations[] + row_fraction <= limit || return
        evaluations[] += row_fraction
        all(isfinite,v) || return
        scale = maximum(abs,v)
        0 < scale < 1e8 || return
        key = ntuple(i -> round(Int,1e8*v[probes[i]]/scale),8)
        size = compute_complexity(tree,options)
        size <= options.maxsize || return
        index = get(seen,key,0)
        if index == 0
            push!(atoms,_CoordinateAtom(tree,v,size))
            seen[key]=length(atoms)
        elseif size < atoms[index].size
            atoms[index]=_CoordinateAtom(tree,v,size)
        end
        return
    end
    for a in coords
        evaluations[] + row_fraction <= limit || break
        add(a.tree,a.values)
    end
    for (i,a) in enumerate(coords), (j,b) in enumerate(coords)
        evaluations[] + row_fraction <= limit || break
        if i <= j
            add(node(;op=op.add,l=a.tree,r=b.tree), a.values+b.values)
            add(node(;op=op.mul,l=a.tree,r=b.tree), a.values.*b.values)
        end
        if i != j
            op.sub === nothing || add(node(;op=op.sub,l=a.tree,r=b.tree), a.values-b.values)
            add(node(;op=op.div,l=a.tree,r=b.tree), a.values./b.values)
        end
    end
    short = copy(atoms)
    for a in short
        evaluations[] + row_fraction <= limit || break
        add(node(;op=op.add,l=one_node,r=a.tree),1 .+ a.values)
        add(node(;op=op.mul,l=a.tree,r=a.tree),a.values.^2)
        op.sub === nothing || add(node(;op=op.sub,l=zero_node,r=a.tree),-a.values)
        add(node(;op=op.mul,l=node(;val=T(0.5)),r=a.tree),0.5 .* a.values)
    end
    for a in copy(atoms), (oi,func) in op.unary
        evaluations[] + row_fraction <= limit || break
        func in (log,safe_log) && minimum(a.values)<=0 && continue
        func in (sqrt,safe_sqrt) && minimum(a.values)<0 && continue
        v = func.(a.values)
        tree = node(;op=oi,l=a.tree)
        add(tree,v)
        add(node(;op=op.add,l=one_node,r=tree),1 .+ v)
    end
    if sparse
        for (oi,func) in op.unary
            for a in short
                evaluations[] + row_fraction <= limit || break
                # A free coefficient after a nonlinear operator does not absorb
                # the scale or offset of its argument. Deduplicate its output.
                for coefficient in (-2.0,-0.5,0.5,2.0)
                    v = coefficient .* a.values
                    func in (log,safe_log) && minimum(v)<=0 && continue
                    func in (sqrt,safe_sqrt) && minimum(v)<0 && continue
                    arg = node(;op=op.mul,l=node(;val=T(coefficient)),r=a.tree)
                    add(node(;op=oi,l=arg),func.(v))
                end
                v = 2 .+ a.values
                func in (log,safe_log) && minimum(v)<=0 && continue
                func in (sqrt,safe_sqrt) && minimum(v)<0 && continue
                arg=node(;op=op.add,l=node(;val=T(2)),r=a.tree)
                add(node(;op=oi,l=arg),func.(v))
            end
            for a in coords, b in coords
                evaluations[] + row_fraction <= limit || break
                func in (log,safe_log) && minimum(b.values)<=0 && continue
                func in (sqrt,safe_sqrt) && minimum(b.values)<0 && continue
                unary=node(;op=oi,l=b.tree)
                add(node(;op=op.mul,l=a.tree,r=unary),a.values.*func.(b.values))
            end
        end
    end
    add(one_node,ones(length(first(coords).values)))
    sort!(atoms;by=a->a.size,alg=Base.Sort.MergeSort)
    resize!(atoms,min(length(atoms),sparse ? 640 : 384))
    return atoms
end

# Choose the highest-scoring entries without sorting the whole pair matrix.
function _coordinate_top(scores)
    flat=vec(scores)
    return CartesianIndices(scores)[partialsortperm(flat,1:min(8,length(flat));rev=true)]
end

function _coordinate_coefficient(x)
    abs(x) <= 1e-12 && return 0.0
    abs(x) < 1e8 || return x
    for denominator in 1:16
        nearby=round(x*denominator)/denominator
        abs(nearby-x)<=1e-10*max(1.0,abs(x)) && return nearby
    end
    return x
end

function _coordinate_scale(tree, coefficient, node, mul, ::Type{T}) where {T}
    return coefficient == 1 ? tree : node(;op=mul,l=node(;val=T(coefficient)),r=tree)
end

function _coordinate_linear(offer, X, y, atoms, scale_tree, add_tree)
    norms=vec(sqrt.(sum(abs2,X;dims=1)))
    D=X ./ transpose(map(n -> n>1e-12 ? n : 1.0,norms))
    q=transpose(D)*y
    gram=transpose(D)*D
    gain=fill(-Inf,length(q),length(q))
    for j in eachindex(q), i in 1:(j-1)
        z=gram[i,j]; det=1-z*z
        if det>1e-8 && min(norms[i],norms[j])>1e-12
            gain[i,j]=(q[i]^2+q[j]^2-2*z*q[i]*q[j])/det
        end
    end
    i=argmax(abs.(q))
    c=_coordinate_coefficient(q[i]/max(norms[i],1e-30))
    offer(c .* atoms[i].values,scale_tree(atoms[i].tree,c))
    for ix in _coordinate_top(gain)
        isfinite(gain[ix]) || continue
        i,j=Tuple(ix)
        z=gram[i,j]; det=1-z^2
        c=_coordinate_coefficient((q[i]-z*q[j])/(det*norms[i]))
        d=_coordinate_coefficient((q[j]-z*q[i])/(det*norms[j]))
        v=c .* atoms[i].values .+ d .* atoms[j].values
        offer(v,add_tree(scale_tree(atoms[i].tree,c),scale_tree(atoms[j].tree,d)))
    end
end

function _coordinate_products(offer,X,Q,y,weights,atoms,indices,build;offset=false)
    weighted=weights.^2
    cross=transpose(X)*((weighted.*y).*Q)
    denom=transpose(X.^2)*(weighted.*(Q.^2))
    mass=sum(weighted)
    means=offset ? (transpose(X)*(weighted.*Q))./mass : nothing
    avg=offset ? dot(weighted,y)/mass : 0.0
    if offset
        cross .-= (mass*avg).*means
    end
    gain=fill(-Inf,size(cross))
    for k in eachindex(gain)
        original=denom[k]
        offset && (denom[k]-=mass*means[k]^2)
        denom[k]>1e-10*max(original,1e-25) && (gain[k]=cross[k]^2/denom[k])
    end
    for ix in _coordinate_top(gain)
        isfinite(gain[ix]) || continue
        i,j=Tuple(ix)
        c=_coordinate_coefficient(cross[ix]/denom[ix])
        bias=offset ? avg-c*means[ix] : 0.0
        abs(bias)<80 || continue
        a,b=atoms[i],atoms[indices[j]]
        v,tree=build(a,b)
        offer(c,v,tree,bias)
    end
end

function _coordinate_chart!(consider, carrier, coords, y, fit, options, op, evaluations, fraction, limit)
    atoms=_coordinate_dictionary(coords,options,op,evaluations,fraction,limit)
    (isempty(atoms) || evaluations[] + fraction > limit) && return
    T=eltype(carrier.tree)
    node=constructorof(options.node_type)
    times(a,b)=node(;op=op.mul,l=a,r=b)
    plus(a,b)=node(;op=op.add,l=a,r=b)
    scaled(a,c)=_coordinate_scale(a,c,node,op.mul,T)
    F=reduce(hcat,(a.values for a in atoms))
    F=reshape(F,length(y),:)
    X=F[fit,:]; g=carrier.values; w=g[fit]; h=y./g; n=size(F,2)
    function offer(v,tree,c=1.0)
        consider(c .* g .* v,times(carrier.tree,tree),c)
    end
    _coordinate_linear(offer,w.*X,y[fit],atoms,scaled,plus)
    mult(a,b)=(a.values.*b.values,times(a.tree,b.tree))
    function ordinary(c,v,tree,_)
        offer(v,tree,c)
    end
    _coordinate_products(ordinary,X,X,h[fit],w,atoms,1:n,mult)
    safe=findall(a->minimum(abs,a.values)>1e-9,atoms)
    if !isempty(safe)
        div(a,b)=(a.values./b.values,node(;op=op.div,l=a.tree,r=b.tree))
        _coordinate_products(ordinary,X,1.0./X[:,safe],h[fit],w,atoms,safe,div)
    end
    expindex=findfirst(==(exp),options.operators.unaops)
    expindex===nothing && return
    if all(>(0),h)
        function exponential(c,v,tree,bias)
            offer(exp.(c.*v),node(;op=expindex,l=scaled(tree,c)),_coordinate_coefficient(exp(bias)))
        end
        _coordinate_products(exponential,X,X,log.(h[fit]),ones(length(fit)),atoms,1:n,mult;offset=true)
    end
    # A simple factor may expose an additive relation after taking logs.
    small=filter(a->a.size<=11,atoms)
    resize!(small,min(150,length(small)))
    A=reduce(hcat,(a.values[fit] for a in small))
    A=reshape(A,length(fit),:)
    centered=A .- mean(A;dims=1)
    count=0
    for a in atoms
        a.size<=8 || break
        minimum(abs,a.values)>1e-9 || continue
        ratio=h./a.values
        all(>(0),ratio) || continue
        count+=1; count>24 && break
        logtarget=log.(ratio[fit]); avg=mean(logtarget)
        function factored(v,tree)
            shift=avg-mean(v[fit])
            abs(shift)<80 || return
            offer(a.values.*exp.(v),times(a.tree,node(;op=expindex,l=tree)),_coordinate_coefficient(exp(shift)))
        end
        _coordinate_linear(factored,centered,logtarget.-avg,small,scaled,plus)
    end
end

# Screen supports with the implicit linear equation g N = y D. A column of
# D is anchored at one to remove the common scale ambiguity. Only promising
# supports are rebuilt and evaluated as quotients on the original response.
function _sparse_support_chart!(
    consider, carrier, chart, y, fit, options, op, evaluations, fraction, limit, stop,
)
    atoms = _coordinate_dictionary(chart, options, op, evaluations, fraction, limit; sparse=true)
    isempty(atoms) && return
    stop() && return
    g = carrier.values
    F = reduce(hcat, (a.values for a in atoms))
    F = reshape(F, length(y), :)
    A = g[fit] .* F[fit,:]
    B = y[fit] .* F[fit,:]
    gram = transpose(A)*A
    cov = transpose(A)*B
    energy = vec(sum(abs2,B;dims=1))
    one_col = findfirst(a -> a.tree.degree==0 && a.tree.constant && isone(a.tree.val), atoms)
    one_col === nothing && return
    T = eltype(carrier.tree)
    node = constructorof(options.node_type)
    function linear_tree(columns, coefficients)
        total = nothing
        for (index,value) in zip(columns,coefficients)
            iszero(value) && continue
            term = _coordinate_scale(atoms[index].tree,value,node,op.mul,T)
            total = isnothing(total) ? term : node(;op=op.add,l=total,r=term)
        end
        return total
    end
    function refit(numerator, anchor, free)
        stop() && return
        design = isempty(free) ? A[:,numerator] : hcat(A[:,numerator],-B[:,free])
        coeff = _coordinate_coefficient.(pinv(design)*B[:,anchor])
        all(isfinite,coeff) || return
        count = length(numerator)
        ncoef = coeff[1:count]
        denominator = [anchor;free]
        dcoef = [1.0;coeff[count+1:end]]
        d = F[:,denominator]*dcoef
        minimum(abs,d)>1e-9*max(1e-12,maximum(abs,d)) || return
        top = linear_tree(numerator,ncoef)
        bottom = linear_tree(denominator,dcoef)
        (top===nothing || bottom===nothing) && return
        quotient = bottom.degree==0 && bottom.constant && isone(bottom.val) ? top :
            node(;op=op.div,l=top,r=bottom)
        consider(g.*(F[:,numerator]*ncoef)./d,node(;op=op.mul,l=carrier.tree,r=quotient),1.0)
    end
    # Screen pairs jointly. This keeps subtractive atoms whose individual
    # correlation with the target can be much smaller than their joint fit.
    function best_pair(G,q,e,ids; skip=0)
        best_error = Inf
        best_i, best_j = 0, 0
        for (pos,i) in enumerate(ids)
            i==skip && continue
            vi=G[i,i]
            vi>1e-18 || continue
            single=e-q[i]^2/vi
            if single < best_error
                best_error,best_i,best_j=single,i,0
            end
            for k in 1:pos-1
                j=ids[k]
                j==skip && continue
                vj=G[j,j]; cross=G[i,j]; det=vi*vj-cross^2
                det>1e-9*vi*vj && vj>1e-18 || continue
                err=e-(vj*q[i]^2+vi*q[j]^2-2cross*q[i]*q[j])/det
                if err<best_error
                    best_error,best_i,best_j=err,i,j
                end
            end
        end
        best_i>0 && best_error<=1e-7*max(e,eps()) || return Int[]
        return best_j==0 ? [best_i] : [best_i,best_j]
    end
    ids = collect(1:min(96,length(atoms)))
    for (i,a) in enumerate(atoms)
        t = a.tree
        if t.degree==2 && t.op==op.mul && (t.l.degree==1 || t.r.degree==1)
            push!(ids,i)
        end
    end
    unique!(ids)
    fixed = Int[]
    norm2 = max.(diag(gram), 1e-20)
    for anchor in eachindex(atoms)
        stop() && return
        q = view(cov,:,anchor)
        # The short structural list guards cancellations; the strongest
        # conditional marginal fits admit longer atoms for this denominator.
        ranked = partialsortperm((q.^2)./norm2,1:min(18,length(q));rev=true)
        eligible = union(ids,ranked)
        support=best_pair(gram,q,energy[anchor],eligible)
        isempty(support) || refit(support,anchor,fixed)
    end
    # Permit one or two free denominator terms in addition to the intercept.
    # Remove them from both sides by orthogonal projection before screening N.
    den = findall(atoms) do atom
        atom.size<=15 && all(t -> t.degree!=1 && !(t.degree==0 && t.constant),atom.tree)
    end
    resize!(den,min(length(den),18))
    small_gram = gram[ids,ids]
    small_design = A[:,ids]
    small_rhs = cov[ids,one_col]
    for (pos,i) in enumerate(den), k in 0:pos-1
        stop() && return
        free = k==0 ? [i] : [i,den[k]]
        design = B[:,free]
        fac = qr(design)
        minimum(abs,diag(fac.R))>1e-10*maximum(abs,fac.R) || continue
        Q = Matrix(fac.Q)
        removed = transpose(small_design)*Q
        rhs = transpose(Q)*view(B,:,one_col)
        q = small_rhs-removed*rhs
        support=best_pair(small_gram-removed*transpose(removed), q,
            max(0.,energy[one_col]-dot(rhs,rhs)), eachindex(ids))
        isempty(support) || refit(ids[support],one_col,free)
    end
    # For a third numerator term, compare triples from the same unary family.
    # Compute the Gram matrix once per family to bound this final search.
    for (oi,_) in op.unary
        group = findall(a -> a.tree.degree==1 && a.tree.op==oi, atoms)
        resize!(group,min(length(group),80))
        length(group)>=3 || continue
        for first in group
            stop() && return
            v = gram[first,first]
            v>1e-18 || continue
            column=view(gram,:,first)./sqrt(v)
            target=cov[first,one_col]/sqrt(v)
            # The caller needs global indices, but the projection is read only
            # for entries in this small group.
            G = gram[group,group] - column[group]*transpose(column[group])
            q = cov[group,one_col] - column[group]*target
            e = max(0.,energy[one_col]-target^2)
            support=best_pair(G,q,e,eachindex(group);skip=findfirst(==(first),group))
            isempty(support) || refit([first;group[support]],one_col,fixed)
        end
    end
end

"""Fit a short dimensionless expression to the response divided by a compatible carrier."""
function dimensional_structure_seed(
    dataset::Dataset{T}, options::AbstractOptions; remaining_evaluations=Inf
) where {T}
    policy=dimension_policy(options)
    policy in (:strict,:compatible) || return nothing,0.0
    _unweighted_l2_seed_problem(dataset,options) || return nothing,0.0
    options.population_profiles===nothing && !options.rnn_gpsr_seeding || return nothing,0.0
    dataset.X_dimensions===nothing && return nothing,0.0
    dataset.y_dimensions===nothing && return nothing,0.0
    2<=dataset.nfeatures<=12 && dataset.n>=32 || return nothing,0.0
    op=_coordinate_ops(options)
    any(isnothing,(op.add,op.mul,op.div)) && return nothing,0.0
    # Reserve one full native evaluation for the final tree and leave most of
    # any finite search budget for the ordinary populations and generations.
    search_budget = something(options.max_evals, Inf)
    limit = min(remaining_evaluations, search_budget/4) - 1
    limit >= 1 || return nothing, 0.0
    rows=round.(Int,range(1,dataset.n;length=min(dataset.n,128)))
    fit=[i for i in eachindex(rows) if i%5!=0]
    valid=5:5:length(rows)
    fraction=length(rows)/dataset.n
    y=Float64.(dataset.y[rows])
    all(isfinite,y) || return nothing,0.0
    node=constructorof(options.node_type)
    indices=allowed_feature_indices(options,dataset.nfeatures)
    features=[_CoordinateAtom(node(T;feature=i),Float64.(dataset.X[i,rows]),1) for i in indices]
    all(a->all(isfinite,a.values) && minimum(a.values)>0,features) || return nothing,0.0
    dims=dimension.(dataset.X_dimensions[indices]); goal=dimension(dataset.y_dimensions)
    possible(unit)=policy===:compatible || unit==goal
    carriers=[(a,[i]) for (i,a) in enumerate(features) if possible(dims[i])]
    pair_carriers=empty(carriers)
    for (i,a) in enumerate(features), (j,b) in enumerate(features)
        if i!=j && possible(dims[i]/dims[j])
            push!(pair_carriers,(_CoordinateAtom(node(;op=op.div,l=a.tree,r=b.tree),a.values./b.values,3),[i,j]))
        end
        if i<=j && possible(dims[i]*dims[j])
            push!(pair_carriers,(_CoordinateAtom(node(;op=op.mul,l=a.tree,r=b.tree),a.values.*b.values,3),[i,j]))
        end
    end
    function carrier_error(pair)
        v=first(pair).values[fit]
        return sum(abs2,y[fit] .- v.*(dot(y[fit],v)/dot(v,v)))
    end
    if isfinite(limit)
        resize!(pair_carriers,min(length(pair_carriers),floor(Int,limit*dataset.n/length(fit))))
    end
    ranked = sortperm(map(carrier_error, pair_carriers))
    append!(carriers, (pair_carriers[i] for i in Iterators.take(ranked, 2)))
    evaluations=Ref(length(pair_carriers)*length(fit)/dataset.n)
    best=nothing; best_rank=(Inf,typemax(Int)); best_size=0
    function consider(prediction,tree,c)
        evaluations[]+fraction<=limit || return
        evaluations[]+=fraction
        all(isfinite,prediction) || return
        score=mean(abs2,prediction[valid]-y[valid])+0.25*mean(abs2,prediction[fit]-y[fit])
        score=max(score,1e-15*dataset.baseline_loss)
        score<=first(best_rank) || return
        full=policy===:compatible ? wrap_dimensional_scale(tree,options;coefficient=c) :
            _coordinate_scale(tree,c,node,op.mul,T)
        size=compute_complexity(full,options)
        (score,size)<best_rank && check_constraints(full,dataset,options,options.maxsize,size) || return
        best=full;best_size=size;best_rank=(score,size)
    end
    started = time()
    raw=features[findall(iszero,dims)]
    for (carrier,involved) in carriers
        ratios=empty(features)
        for i in eachindex(features), j in (i+1):length(features)
            (i in involved || j in involved || dims[i]!=dims[j]) && continue
            a,b=features[i],features[j]
            push!(ratios,_CoordinateAtom(node(;op=op.div,l=a.tree,r=b.tree),a.values./b.values,3))
        end
        for chart in (raw,ratios)
            evaluations[]+fraction<=limit || break
            isempty(chart) && continue
            visible=chart[1:min(length(chart),6)]
            _coordinate_chart!(consider,carrier,visible,y,fit,options,op,evaluations,fraction,limit)
        end
    end
    initial, evaluations[] = _score_initial_seed(
        dataset,options,best,best_size,evaluations[];max_relative_loss=0.05,
    )
    exact = 1e-12*dataset.baseline_loss
    initial!==nothing && initial.loss<=exact && return initial,evaluations[]
    # Reuse the remaining initialization allowance, and give the ordinary
    # population the bulk of a caller's wall-clock limit.
    deadline = started + 0.1*something(options.timeout_in_seconds,Inf)
    expired() = time()>=deadline || evaluations[]+64*fraction>limit
    expired() && return initial,evaluations[]
    previous = best
    for (carrier,involved) in carriers
        expired() && break
        edges = [(i,j) for i in eachindex(features) for j in i+1:length(features)
                 if !(i in involved || j in involved) && dims[i]==dims[j]]
        function ratio(i,j)
            a,b=features[i],features[j]
            return _CoordinateAtom(node(;op=op.div,l=a.tree,r=b.tree),a.values./b.values,3)
        end
        charts=Vector{typeof(features)}()
        for (k,(i,j)) in enumerate(edges), (p,q) in Iterators.drop(edges,k)
            (i in (p,q) || j in (p,q)) && continue
            length(charts)<6 && push!(charts,[ratio(i,j),ratio(p,q)])
        end
        if isempty(charts) && !isempty(edges)
            push!(charts,[ratio(i,j) for (i,j) in Iterators.take(edges,3)])
        end
        raw_chart=[features[i] for i in eachindex(dims) if iszero(dims[i]) && !(i in involved)]
        1<=length(raw_chart)<=3 && push!(charts,raw_chart)
        for chart in charts
            expired() && break
            _sparse_support_chart!(consider,carrier,chart,y,fit,options,op,evaluations,
                fraction,limit,() -> expired() || first(best_rank)<=1e-15*dataset.baseline_loss)
        end
        first(best_rank)<=1e-15*dataset.baseline_loss && break
    end
    function retain(incumbent)
        member, evaluations[] = _score_initial_seed(
            dataset,options,best,best_size,evaluations[];max_relative_loss=0.05,
        )
        return member===nothing || (incumbent!==nothing && incumbent.loss<=member.loss) ?
            incumbent : member
    end
    incumbent = best===previous ? initial : retain(initial)
    incumbent!==nothing && incumbent.loss<=exact && return incumbent,evaluations[]
    expired() && return incumbent,evaluations[]
    before_inverse = best
    solved() = best!==before_inverse && first(best_rank)<=1e-15*dataset.baseline_loss
    _inverse_factor_search!(consider,features,dims,carriers,y,fit,valid,options,op,
        evaluations,fraction,limit,() -> expired() || solved())
    incumbent = best===before_inverse ? incumbent : retain(incumbent)
    incumbent!==nothing && incumbent.loss<=exact && return incumbent,evaluations[]
    expired() && return incumbent,evaluations[]
    before_monomials = best
    _monomial_chart_search!(consider,features,dims,goal,policy,y,fit,valid,options,op,
        evaluations,fraction,limit,() -> expired() || (best!==before_monomials &&
            first(best_rank)<=1e-15*dataset.baseline_loss))
    return (best===before_monomials ? incumbent : retain(incumbent)), evaluations[]
end
