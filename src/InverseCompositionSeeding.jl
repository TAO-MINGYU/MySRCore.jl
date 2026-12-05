using LinearAlgebra: Diagonal, diag

# Fit y = A(x) + b * outer(inner(u)) with a scalar or two-input product phase.
# Start with a complementary polynomial background. If needed, allow the
# background to use the same input as a single-input phase.
const _IC_POSITIVE = (:log,:sqrt,:inv)

function _composition_phases(X,y,charge; include_squares=false)
    n,d = size(X)
    phases = NamedTuple[]
    pairs = vcat([(i,0) for i in 1:d],
        [(i,j) for i in 1:d for j in (i+Int(!include_squares)):d])
    for (i,j) in pairs
        u = j == 0 ? X[:,i] : X[:,i] .* X[:,j]
        lo,hi = extrema(u)
        hi-lo > 1e-10 || continue
        mid,scale = (hi+lo)/2,(hi-lo)/2
        z = (u .- mid)./scale
        others = [k for k in 1:d if k != i && k != j]
        terms = NTuple{3,Int}[(0,0,0)]
        for a in others
            push!(terms,(a,0,0))
            for b in others
                a<=b || continue
                push!(terms,(a,b,0))
                for c in others
                    b<=c && push!(terms,(a,b,c))
                end
            end
        end
        nf = 2n÷3
        length(terms)+9 < nf || continue
        B = ones(n,length(terms))
        for (k,t) in enumerate(terms), a in t
            a==0 || (B[:,k] .*= view(X,:,a))
        end
        proxy = ones(n,10)
        proxy[:,2] = z
        for k in 3:10
            proxy[:,k] .= 2 .* z .* view(proxy,:,k-1) .- view(proxy,:,k-2)
        end
        design = hcat(B,proxy[:,2:end])
        charge()
        w = qr(design[1:nf,:],ColumnNorm()) \ y[1:nf]
        error = sqrt(mean(abs2,design[nf+1:end,:]*w-y[nf+1:end]))
        error < 0.075 || continue
        strength = [abs(w[k])*std(view(B,:,k)) for k in axes(B,2)]
        keep = sort(findall(>(min(0.03,max(0.001,error/2))),strength); by=k -> -strength[k])
        ids = [1;first(keep,min(7,length(keep)))]
        push!(phases,(;error,i,j,mid,scale,z,terms=terms[ids],B=B[:,ids]))
    end
    sort!(phases; by=phase->phase.error)
    isempty(phases) && return phases
    ceiling = max(0.001,10*phases[1].error)
    filter!(f->f.error<=ceiling,phases)
    return first(phases,min(3,length(phases)))
end

function _composition_starts(op)
    op === :id && return [(1,Float64[])]
    op in _IC_POSITIVE && return [(s,[k]) for s in (1,-1) for k in (-1.4,0.5)]
    op === :exp && return [(s,[Float64(s)]) for s in (-1,1)]
    return [(1,[k,b]) for k in (1.5,4.) for b in (0.,1.4)]
end

function _composition_link(x,op,sign,p)
    if op === :id
        return x,zeros(length(x),0),1.,0.,nothing,ones(length(x))
    elseif op in _IC_POSITIVE
        idx = sign > 0 ? argmin(x) : argmax(x)
        margin = exp(p[1])
        bias = margin-sign*x[idx]
        slope = Float64(sign)
    else
        slope = p[1]
        bias = op === :exp ? 0. : p[2]
        idx = nothing
    end
    z = slope .* x .+ bias
    v = _link_value.(op,z)
    g = _link_slope.(op,z,v)
    J = if op in _IC_POSITIVE
        reshape(g .* margin,:,1)
    elseif op === :exp
        reshape(g .* x,:,1)
    else
        hcat(g .* x,g)
    end
    return v,J,slope,bias,idx,g
end

function _composition_values(x,shape,p)
    a,b,sa,sb,L = shape
    h,J,m,c,_,_ = _composition_link(x,a,sa,view(p,1:L))
    v,G,k,d,idx,g = _composition_link(h,b,sb,view(p,L+1:length(p)))
    if b !== :id
        idx === nothing || (J = J .- transpose(J[idx,:]))
        J .*= k .* g
    end
    return v,hcat(J,G),((m,c),(k,d))
end

function _composition_profile(x,Q,y,shape,p,charge)
    charge()
    v,J,meta = _composition_values(x,shape,p)
    all(t->isfinite(t)&&abs(t)<1e40,v) && all(isfinite,J) || return nothing
    h = v-Q*(Q'*v)
    h2 = dot(h,h)
    h2 > 1e-18 || return nothing
    gain = dot(h,y)/h2
    r = gain*h-y
    J -= Q*(Q'*J)
    J -= h*(h'*J/h2)
    return (; loss=mean(abs2,r),J=J.*gain,r,v,meta)
end

function _composition_fit(x,Q,y,shape,start,steps,charge)
    p = copy(start)
    cur = _composition_profile(x,Q,y,shape,p,charge)
    cur === nothing && return nothing
    λ = 1e-3
    for _ in 1:steps
        cur.loss < 1e-29 && break
        G = cur.J'*cur.J
        gradient = cur.J'*cur.r
        all(isfinite,G) && all(isfinite,gradient) || return nothing
        delta = (G + Diagonal(λ .* (diag(G) .+ 1e-14))) \ gradient
        pnew = p .- delta
        trial = all(v->abs(v)<25,pnew) ? _composition_profile(x,Q,y,shape,pnew,charge) : nothing
        if trial !== nothing && trial.loss < cur.loss
            p,cur = pnew,trial
            λ = max(1e-13,λ*0.3)
        else
            λ *= 5
            λ > 1e12 && break
        end
    end
    return (; shape,p,cur.loss,cur.v,cur.meta)
end

function _composition_shortlist(phase,y,links,charge)
    x,B = phase.z,phase.B
    Q = Matrix(qr(B).Q)
    target = y-Q*(Q'*y)
    singles = NamedTuple[]
    for a in links, b in (:id,links...)
        (a===b && a in (:inv,:sin,:cos)) && continue
        for (sa,pa) in _composition_starts(a),(sb,pb) in _composition_starts(b)
            p = [pa;pb]
            r = _composition_fit(x,Q,target,(a,b,sa,sb,length(pa)),p,16,charge)
            r === nothing || push!(singles,r)
        end
    end
    sort!(singles;by=r->r.loss)
    choices = NamedTuple[]
    seen = Set{Tuple{Symbol,Symbol}}()
    for (i,r) in enumerate(singles)
        key = (r.shape[1],r.shape[2])
        if i<=14 || !(key in seen)
            push!(choices,r)
            push!(seen,key)
        end
    end
    return Q,target,choices
end

function _composition_tree(dataset::Dataset{T}, options, ops, phase, scales, fit,w,mid,amp;
    links=fit.shape[1:2]) where {T}
    node = constructorof(options.node_type)
    val(c) = node(; val=T(c))
    var(j) = node(T;feature=j)
    mul(a,b) = node(; op=ops.multiply,l=a,r=b)
    add(a,b) = a === nothing ? b : b === nothing ? a : node(; op=ops.add,l=a,r=b)
    gain(c,t) = abs(c-1)<1e-11 ? t : mul(val(c),t)
    shift(t,b) = abs(b)<1e-11 ? t : add(t,val(b))
    i,j = phase.i,phase.j
    tree = j == 0 ? var(i) : mul(var(i),var(j))
    m = inv(phase.scale*scales[i]*(j == 0 ? 1.0 : scales[j]))
    c = -phase.mid/phase.scale
    for (op,(k,b)) in zip(links,fit.meta)
        op === :id && continue
        m,c = k*m,k*c+b
        if op === :exp
            tree = node(;op=ops.exp,l=gain(m,tree))
            m,c = exp(c),0.
        elseif op in _IC_POSITIVE
            h = abs(m)
            h>0 || return nothing
            if op === :inv
                tree = node(;op=ops.inv,l=val(1),r=shift(tree,c/m))
                m,c = inv(m),0.
            else
                arg = shift(gain(sign(m),tree),c/h)
                tree = node(;op=getproperty(ops,op),l=arg)
                m,c = op===:sqrt ? (sqrt(h),0.) : (1.,log(h))
            end
        else
            # Equivalent half-period shifts differ by the sign of the readout.
            signout = op === :sin && m < 0 ? -1. : 1.
            if m < 0
                m,c = -m,-c
            end
            angle = rem2pi(c,RoundNearest)
            halfturn = round(Int,angle/π)
            tree = node(;op=getproperty(ops,op),l=shift(gain(m,tree),angle-halfturn*π))
            m,c = isodd(halfturn) ? -signout : signout,0.
        end
    end
    offset = mid+amp*(w[1]+w[end]*c)
    result = gain(amp*w[end]*m,tree)
    for k in 2:length(phase.terms)
        abs(w[k])>1e-10 || continue
        coeff = amp*w[k]
        term = nothing
        for idx in phase.terms[k]
            idx == 0 && continue
            coeff /= scales[idx]
            term = term === nothing ? var(idx) : mul(term,var(idx))
        end
        result = add(result,gain(coeff,term))
    end
    return abs(offset)<=1e-11*amp ? result : add(result,val(offset))
end

function inverse_composition_seed(dataset::Dataset{T},options::AbstractOptions;
    remaining=something(options.max_evals,Inf), deadline_ns=Inf,
    shared_background=false) where {T}
    time_ns() < deadline_ns || return nothing,0.0
    _ordinary_seed_problem(dataset,options) || return nothing,0.0
    1 <= dataset.nfeatures <= 6 && dataset.n >= 96 || return nothing,0.0
    bin,un = options.operators.binops,options.operators.unaops
    ops = (; add=findfirst(==(+),bin),multiply=findfirst(==(*),bin),inv=findfirst(==(/),bin),
        sin=findfirst(==(sin),un),cos=findfirst(==(cos),un),exp=findfirst(==(exp),un),
        sqrt=findfirst(f->f===sqrt||f===safe_sqrt,un), log=findfirst(f->f===log||f===safe_log,un))
    any(isnothing,(ops.add,ops.multiply)) && return nothing,0.0
    trig = ops.sin === nothing ? :cos : :sin
    links = filter(op->getproperty(ops,op)!==nothing,(trig,:exp,:sqrt,:log,:inv))
    isempty(links) && return nothing,0.0
    n = min(160,dataset.n)
    nf = 3n÷4
    rows = round.(Int,range(1,dataset.n;length=n))
    fitrows,hold = rows[1:nf],rows[nf+1:end]
    X = Matrix{Float64}(transpose(dataset.X[:,fitrows]))
    y = Float64.(dataset.y[fitrows])
    mid,amp = mean(y),std(y;corrected=false)
    isfinite(amp) && amp>0 && all(isfinite,X) || return nothing,0.0
    scales = max.(vec(maximum(abs,X;dims=1)),1e-12)
    X ./= transpose(scales)
    y .= (y.-mid)./amp
    used = Ref(0.0)
    function charge(len=nf)
        cost = len/dataset.n
        used[]+cost+1 <= remaining && time_ns() < deadline_ns || throw(LinkSeedBudgetExhausted())
        used[] += cost
    end
    best = nothing
    bestsize = typemax(Int)
    try
        for phase in _composition_phases(X,y,charge)
            if shared_background
                phase.j == 0 || continue
                i = phase.i
                x = view(X,:,i)
                phase = (;phase..., B=hcat(phase.B,x,x.^2),
                          terms=vcat(phase.terms,[(i,0,0),(i,i,0)]))
            end
            Q,target,starts = _composition_shortlist(phase,y,links,charge)
            for initial in starts
                fit = _composition_fit(phase.z,Q,target,initial.shape,initial.p,135,charge)
                tol = max(2e-9,32eps(T))
                (fit===nothing || fit.loss>tol^2) && continue
                w = qr(hcat(phase.B,fit.v),ColumnNorm()) \ y
                tree = _composition_tree(dataset,options,ops,phase,scales,fit,w,mid,amp)
                tree === nothing && continue
                expr = create_expression(tree,options,dataset)
                size = compute_complexity(expr,options)
                size < bestsize && check_constraints(expr,dataset,options,options.maxsize,size) || continue
                charge(length(hold))
                v,ok = eval_tree_array(expr,dataset.X[:,hold],options)
                ok && maximum(abs,v-dataset.y[hold]) < tol*amp || continue
                member,used[] = _score_initial_seed(dataset,options,tree,size,used[])
                if member!==nothing
                    best,bestsize = member,size
                end
            end
        end
    catch e
        e isa LinkSeedBudgetExhausted || rethrow()
    end
    return best,used[]
end
