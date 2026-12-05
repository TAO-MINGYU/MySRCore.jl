# Fit a short modulation of one coordinate's local frequency by a second
# coordinate. The readout may also contain a low-degree polynomial background.
struct CarrierPhaseTerm
    outer::Symbol
    inner::Symbol
    carrier::Int
    modulator::Int
end

function _conditional_free(t::CarrierPhaseTerm,p)
    t.inner===:exp && return [1,2,4,5]
    t.inner in (:log,:sqrt,:inv) && return [1,3,4,5]
    return collect(1:5)
end

function _short_column(X,t::CarrierPhaseTerm,p;derivatives=false)
    x=view(X,:,t.carrier)
    z=view(X,:,t.modulator)
    w,k,b,base,phase=p
    u=k.*z.+b
    modulation=_link_value.(t.inner,u)
    angle=x.*(w.*modulation.+base).+phase
    h=_link_value.(t.outer,angle)
    derivatives || return h,nothing
    slope=_link_slope.(t.outer,angle,h)
    inner=slope.*x.*w.*_link_slope.(t.inner,u,modulation)
    return h,(slope.*x.*modulation,inner.*z,inner,slope.*x,slope)
end

function _carrier_starts(X,Q,y,other,ops,charge)
    starts=ConditionalShortFit[]
    d=size(X,2)
    widths=[0.65,1.15,1.9,2.9,4.2,6.,8.5,12.,17.,23.]
    for j in 1:d, op in (:sqrt,:log,:inv,:exp,:sin,:cos)
        getproperty(ops,op)===nothing && continue
        z=view(X,:,j)
        for sign in (-1.,1.)
            k,b=_conditional_start(op,z,sign)
            for offset in (op in (:sqrt,:log,:inv) ? (0.,1.6) : (0.,))
                shift=b+offset
                g=_link_value.(op,k.*z.+shift)
                _valid_conditional(g) || continue
                for i in 1:d
                    i==j && continue
                    phase=view(X,:,i).*g
                    radius=(maximum(phase)-minimum(phase))/2
                    radius>1e-10 || continue
                    charge(2length(y)*length(widths))
                    frequencies=widths./radius
                    angle=phase.*transpose(frequencies)
                    S=_pair_complement(Q,sin.(angle))
                    C=_pair_complement(Q,cos.(angle))
                    best=-Inf
                    pick=0
                    phi=0.
                    for f in eachindex(frequencies)
                        u,v=view(S,:,f),view(C,:,f)
                        ss,cc,sc=dot(u,u),dot(v,v),dot(u,v)
                        det=ss*cc-sc^2
                        det>1e-14*ss*cc || continue
                        a,beta=dot(u,y),dot(v,y)
                        cs=(cc*a-sc*beta)/det
                        sn=(ss*beta-sc*a)/det
                        gain=cs*a+sn*beta
                        if gain>best
                            best,pick,phi=gain,f,atan(sn,cs)
                        end
                    end
                    pick==0 && continue
                    # Both quadratures give the same family. Choose the
                    # allowed operator with the smaller phase modulo pi.
                    usecos=ops.sin===nothing || (ops.cos!==nothing && abs(sin(phi))>abs(cos(phi)))
                    outer=usecos ? :cos : :sin
                    p=[frequencies[pick],k,shift,0.,phi-(usecos ? pi/2 : 0.)]
                    t=CarrierPhaseTerm(outer,op,i,j)
                    push!(starts,ConditionalShortFit(t,1,other,p,-best))
                end
            end
        end
    end
    sort!(starts;by=f->f.loss)
    seen=Dict{Tuple{Symbol,Int,Int},Int}()
    out=ConditionalShortFit[]
    for f in starts
        key=(f.term.inner,f.term.carrier,f.term.modulator)
        n=get(seen,key,0)
        n>=2 && continue
        seen[key]=n+1
        push!(out,f)
        length(out)>=40 && break
    end
    return out
end

function _carrier_tree(dataset::Dataset{T},options,ops,primitive,scales,fit,w,mid,amp) where {T}
    t=fit.term
    node=constructorof(options.node_type)
    val(c)=node(;val=T(c))
    var(i)=node(T;feature=i)
    add(a,b)=a===nothing ? b : b===nothing ? a : node(;op=ops.add,l=a,r=b)
    mul(a,b)=node(;op=ops.multiply,l=a,r=b)
    tol=max(2e-9,8eps(T))
    scale(a,c)=abs(c)<tol ? nothing : abs(c-1)<tol ? a : mul(val(c),a)
    shift(a,c)=abs(c)<tol ? a : add(a,val(c))
    omega,k,b,base,offset=fit.p
    k/=scales[t.modulator]
    omega/=scales[t.carrier]
    base/=scales[t.carrier]
    if t.inner in (:sqrt,:log,:inv)
        factor=abs(k)
        b/=factor
        k=sign(k)
        t.inner===:log && (base+=omega*log(factor))
        t.inner===:sqrt && (omega*=sqrt(factor))
        t.inner===:inv && (omega/=factor)
    elseif t.inner===:exp
        omega*=exp(b)
        b=0.
    end
    arg=shift(scale(var(t.modulator),k),b)
    arg===nothing && return nothing
    g=t.inner===:inv ? node(;op=ops.inv,l=val(1),r=arg) : node(;op=getproperty(ops,t.inner),l=arg)
    rate=shift(scale(g,omega),base)
    rate===nothing && return nothing
    angle=mul(var(t.carrier),rate)
    phase=rem2pi(offset,RoundNearest)
    gain=amp*w[end]
    turns=round(Int,phase/pi)
    phase-=turns*pi
    isodd(turns) && (gain=-gain)
    outer=t.outer
    if abs(abs(phase)-pi/2)<tol && ops.sin!==nothing && ops.cos!==nothing
        gain*=outer===:sin ? sign(phase) : -sign(phase)
        outer=outer===:sin ? :cos : :sin
        phase=0.
    end
    h=node(;op=getproperty(ops,outer),l=shift(angle,phase))
    bg=_residual_pair_tree(dataset,options,ops,primitive,scales,
        (;branches=ResidualBranch[],w=Float64[]),w[1:end-1],mid,amp)
    return add(bg,scale(h,gain))
end

function carrier_phase_seed(dataset::Dataset{T},options;remaining=something(options.max_evals,Inf),deadline_ns=Inf) where {T}
    time_ns()<deadline_ns && _ordinary_seed_problem(dataset,options) || return nothing,0.
    d=dataset.nfeatures
    2<=d<=6 && dataset.n>=96 || return nothing,0.
    bin,una=options.operators.binops,options.operators.unaops
    ops=(;add=findfirst(==(+),bin),multiply=findfirst(==(*),bin),inv=findfirst(==(/),bin),
        sin=findfirst(==(sin),una),cos=findfirst(==(cos),una),exp=findfirst(==(exp),una),
        log=findfirst(f->f===log || f===safe_log,una),sqrt=findfirst(f->f===sqrt || f===safe_sqrt,una))
    any(isnothing,(ops.add,ops.multiply)) && return nothing,0.
    ops.sin===nothing && ops.cos===nothing && return nothing,0.
    rows=round.(Int,range(1,dataset.n;length=min(dataset.n,160)))
    n=3length(rows)÷4
    train,hold=rows[1:n],rows[n+1:end]
    X=Matrix{Float64}(transpose(dataset.X[:,train]))
    target=Float64.(dataset.y[train])
    mid,amp=mean(target),std(target;corrected=false)
    isfinite(amp) && amp>0 && all(isfinite,X) || return nothing,0.
    target=(target.-mid)./amp
    scales=max.(vec(maximum(abs,X;dims=1)),1e-12)
    X./=transpose(scales)
    primitive=[(i,0) for i in 1:d]
    append!(primitive,[(i,j) for i in 1:d for j in i:d])
    P=hcat(X,(X[:,i].*X[:,j] for (i,j) in primitive[d+1:end])...)
    F=qr(hcat(ones(n),P),ColumnNorm())
    Q=Matrix(F.Q)[:,1:rank(F.R)]
    y=_pair_complement(Q,target)
    work=Ref(0.)
    function charge(count=n)
        amount=count/dataset.n
        work[]+amount+1<=remaining && time_ns()<deadline_ns || throw(LinkSeedBudgetExhausted())
        work[]+=amount
    end
    try
        mean(abs2,y)>1e-17 || return nothing,work[]
        starts=_carrier_starts(X,Q,y,collect(axes(P,2)),ops,charge)
        finalists=ConditionalShortFit[]
        for f in starts
            fit=_conditional_refine(X,P,target,f,25,charge)
            fit===nothing || push!(finalists,first(fit))
        end
        sort!(finalists;by=f->f.loss)
        tol=max(2e-9,32eps(T))
        for initial in Iterators.take(finalists,10)
            fitted=_conditional_refine(X,P,target,initial,80,charge)
            fitted===nothing && continue
            f,w=fitted
            f.loss<=tol^2 || continue
            tree=_carrier_tree(dataset,options,ops,primitive,scales,f,w,mid,amp)
            tree===nothing && continue
            expr=create_expression(tree,options,dataset)
            size=compute_complexity(expr,options)
            check_constraints(expr,dataset,options,options.maxsize,size) || continue
            charge(length(hold))
            v,ok=eval_tree_array(expr,dataset.X[:,hold],options)
            ok && maximum(abs,v-dataset.y[hold])<=tol*amp || continue
            member,work[]=_score_initial_seed(dataset,options,tree,size,work[])
            member===nothing || return member,work[]
        end
    catch error
        error isa LinkSeedBudgetExhausted || rethrow()
    end
    return nothing,work[]
end
