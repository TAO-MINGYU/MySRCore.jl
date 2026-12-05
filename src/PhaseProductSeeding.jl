function _conditioned_product_parents!(fits,P,X,A,Q,target,y,links,B,raw,primitive,charge)
    # If a mixed-coordinate wave dominates the residual, fit the envelope
    # product conditionally on that wave, which need not be one of its factors.
    mixed=findall(links) do link
        a,b=primitive[link.term.a]
        b!=0 && a!=b && link.term.op in (:sin,:cos)
    end
    isempty(mixed) && return
    charge(length(y)*length(mixed))
    C=_pair_complement(Q,B[:,mixed])
    gain=(C'*y).^2 ./ max.(1e-18,vec(sum(abs2,C;dims=1)))
    chosen=Set{Int}()
    smooth=_product_background(X,A)
    for k in sortperm(gain;rev=true)
        b=links[mixed[k]]
        b.term.a in chosen && continue
        push!(chosen,b.term.a)
        fit=_pair_refine(P,X,Q,y,[ResidualBranch(b.term,b.p,Int[])],32,charge)
        fit===nothing && continue
        wave=only(fit.branches)
        F=qr(hcat(smooth,only(fit.H)),ColumnNorm())
        U=Matrix(F.Q)[:,1:rank(F.R)]
        parents=_product_nominations(P,X,U,_pair_complement(U,target),links[raw],B[:,raw],charge)
        for parent in parents
            pair=_pair_refine(P,X,Q,y,[only(parent.branches),wave],36,charge)
            pair===nothing || push!(fits,pair)
        end
        length(chosen)>=2 && break
    end
    return
end

function _phase_product_companions(P,X,A,Q,target,y,previous,atoms,primitive,ops,charge)
    d=size(X,2)
    links=filter(t->t.term.kind===:single,atoms)
    # A short wave can be an independent addend or a modulator, including
    # on an interaction coordinate. Use the same profile for either role.
    append!(links,_triple_product_starts(P,target,size(P,2),ops,charge))
    charge(length(y)*length(links))
    B=hcat((first(_short_column(P,b.term,b.p)) for b in links)...)
    valid=findall(_valid_conditional,eachcol(B))
    links,B=links[valid],B[:,valid]
    raw=findall(b->b.term.a<=d,links)
    smooth=_product_background(X,A)
    parents=_product_nominations(P,X,smooth,_pair_complement(smooth,target),links[raw],B[:,raw],charge)
    direct=NamedTuple[]
    taken=Set{Tuple{Symbol,Symbol,Int,Int}}()
    for f in previous
        wave,b= f.branches
        key=(wave.term.op,b.term.op,wave.term.a,b.term.a)
        key in taken && continue
        push!(taken,key)
        term=RecursiveProjectionTerm(:product,key...)
        branch=ResidualBranch(term,[wave.p[1:2];b.p],Int[])
        fit=_pair_refine(P,X,Q,y,[branch],25,charge)
        fit===nothing || push!(direct,fit)
    end
    fits=NamedTuple[]
    for parent in [direct;parents]
        h=only(parent.H)
        F=qr(hcat(A,h),ColumnNorm())
        U=Matrix(F.Q)[:,1:rank(F.R)]
        r=_pair_complement(U,y)
        charge(2length(y)*size(B,2))
        gain=_rank_pair_partners(B,view(X,:,1:0),U,h,r)
        seen=Set{Tuple{Symbol,Int}}()
        for k in sortperm(gain;rev=true)
            b=links[k]
            key=(b.term.op,b.term.a)
            key in seen && continue
            push!(seen,key)
            branch=ResidualBranch(b.term,b.p,Int[])
            fit=_pair_refine(P,X,Q,y,[only(parent.branches),branch],32,charge)
            fit===nothing || push!(fits,fit)
            length(seen)>=10 && break
        end
    end
    if !any(f->f.loss<1e-18,fits)
        _conditioned_product_parents!(fits,P,X,A,Q,target,y,links,B,raw,primitive,charge)
    end
    sort!(fits;by=f->f.loss)
    return first(fits,min(15,length(fits)))
end

function _joint_phase_starts(X,Q,y,ops,charge)
    d=size(X,2)
    n=length(y)
    bounds=extrema.(eachcol(X))
    widths=[(hi-lo)/2 for (lo,hi) in bounds]
    centers=[(hi+lo)/2 for (lo,hi) in bounds]
    normalized=(X.-transpose(centers))./transpose(max.(widths,1e-12))
    frequencies=collect(4.:1.:34.)
    starts=ResidualBranch[]
    for i in 1:d,j in 1:d
        (i==j || min(widths[i],widths[j])<1e-8) && continue
        base=normalized[:,i].*transpose(frequencies)
        best=-Inf
        start=nothing
        for side in (-5.,-3.,-1.5,1.5,3.,5.)
            charge(2n*length(frequencies))
            angle=base.+side.*view(normalized,:,j)
            S=_pair_complement(Q,sin.(angle))
            C=_pair_complement(Q,cos.(angle))
            for k in eachindex(frequencies)
                u,v=view(S,:,k),view(C,:,k)
                ss,cc,sc=dot(u,u),dot(v,v),dot(u,v)
                det=ss*cc-sc^2
                det>1e-13*ss*cc || continue
                a,b=dot(u,y),dot(v,y)
                si=(cc*a-sc*b)/det
                co=(ss*b-sc*a)/det
                gain=si*a+co*b
                gain>best || continue
                best=gain
                w=frequencies[k]/widths[i]
                q=side/widths[j]
                phi=atan(co,si)-w*centers[i]-q*centers[j]
                usecos=ops.sin===nothing || (ops.cos!==nothing && abs(sin(phi))>abs(cos(phi)))
                t=RecursiveProjectionTerm(:phase,usecos ? :cos : :sin,:none,i,j)
                start=ResidualBranch(t,[w,rem2pi(phi-(usecos ? pi/2 : 0.),RoundNearest),q],Int[])
            end
        end
        start===nothing || push!(starts,start)
    end
    return starts
end

function _factored_phase_tree(dataset::Dataset{T},options,ops,primitive,scales,fit,bg,mid,amp) where {T}
    node=constructorof(options.node_type)
    val(c)=node(;val=T(c))
    tol=max(1e-9,8eps(T))
    mul(a,b)=a===nothing || b===nothing ? nothing : node(;op=ops.multiply,l=a,r=b)
    add(a,b)=a===nothing ? b : b===nothing ? a : node(;op=ops.add,l=a,r=b)
    scaled(b,c)=abs(c)<tol ? nothing : abs(c-1)<tol ? b : mul(val(c),b)
    wave,link=fit.branches
    wa,wb,wab=fit.w
    background=copy(bg)
    if link.term.op===:log
        factor=abs(link.p[1])/prod(scales[k] for k in primitive[link.term.a] if k!=0)
        offset=log(factor)
        background[1]+=wb*offset
        wa+=wab*offset
        link=ResidualBranch(link.term,link.p./factor,Int[])
    end
    blank=zeros(length(bg))
    function tree(branches,coef,background,offset,gain)
        return _residual_pair_tree(dataset,options,ops,primitive,scales,(;branches,w=coef),background,offset,gain)
    end
    h=tree([wave],[1.],blank,0.,1.)
    g=tree([link],[1.],blank,0.,1.)
    # h*(wa+wab*g) represents the same fitted readout with a single copy of
    # a multivariate phase. The caller checks the resulting native tree.
    product=mul(h,add(abs(wa*amp)<tol ? nothing : val(wa*amp),scaled(g,wab*amp)))
    rest=tree([link],[wb],background,mid,amp)
    return add(product,rest)
end

# Keep the ordinary pair optimizer and its polynomial background. Propose an
# oscillatory factor first, then rank a second link by what its product adds.
function _phase_product_candidates(P,X,A,Q,target,y,atoms,ops,charge)
    waves,_=_periodic_additive_starts(X,A,target,ops,charge)
    isempty(waves) && return NamedTuple[]
    parents=NamedTuple[]
    for i in axes(X,2)
        pool=filter(f->f.term.a==i,waves)
        isempty(pool) && continue
        start=pool[argmin(abs(sin(f.p[2])) for f in pool)]
        for j in 0:size(X,2)
            j==i && continue
            t=j==0 ? start.term : RecursiveProjectionTerm(:phase,start.term.op,:none,i,j)
            p=j==0 ? start.p : [start.p;0.]
            f=_pair_refine(P,X,Q,y,[ResidualBranch(t,p,Int[])],24,charge)
            f===nothing || push!(parents,f)
        end
    end
    for wave in _joint_phase_starts(X,Q,y,ops,charge)
        f=_pair_refine(P,X,Q,y,[wave],24,charge)
        f===nothing || push!(parents,f)
    end
    sort!(parents;by=f->f.loss)
    parents=first(parents,min(12,length(parents)))
    links=filter(t->t.term.kind===:single,atoms)
    charge(length(y)*length(links))
    B=hcat((first(_short_column(P,b.term,b.p)) for b in links)...)
    valid=findall(_valid_conditional,eachcol(B))
    isempty(valid) && return NamedTuple[]
    links,B=links[valid],B[:,valid]
    fits=NamedTuple[]
    for f in parents
        wave=only(f.branches)
        h=only(f.H)
        F=qr(hcat(A,h),ColumnNorm())
        U=Matrix(F.Q)[:,1:rank(F.R)]
        r=_pair_complement(U,y)
        charge(2length(y)*length(links))
        V=_pair_complement(U,B)
        W=_pair_complement(U,B.*h)
        vv=max.(vec(sum(abs2,V;dims=1)),1e-18)
        vw=vec(sum(V.*W;dims=1))
        ww=vec(sum(abs2,W;dims=1))
        # Conditional gain of h*g after fitting both the carrier and g.
        gain=(W'*r.-(V'*r).*vw./vv).^2 ./ max.(ww.-vw.^2 ./vv,1e-18)
        seen=Set{Tuple{Symbol,Int}}()
        for k in sortperm(gain;rev=true)
            link=links[k]
            key=(link.term.op,link.term.a)
            key in seen && continue
            push!(seen,key)
            b=ResidualBranch(link.term,link.p,Int[])
            fit=_pair_refine(P,X,Q,y,[wave,b],32,charge)
            fit===nothing || push!(fits,fit)
            length(seen)>=9 && break
        end
    end
    sort!(fits;by=f->f.loss)
    return first(fits,min(12,length(fits)))
end

function phase_product_seed(dataset::Dataset{T},options::AbstractOptions;
    remaining=something(options.max_evals,Inf), deadline_ns=Inf) where {T}
    time_ns() < deadline_ns || return nothing,0.0
    _ordinary_seed_problem(dataset,options) || return nothing,0.
    1<=dataset.nfeatures<=6 && dataset.n>=96 || return nothing,0.
    bin,una = options.operators.binops,options.operators.unaops
    ops = (; add=findfirst(==(+),bin),multiply=findfirst(==(*),bin),inv=findfirst(==(/),bin),
        sin=findfirst(==(sin),una),cos=findfirst(==(cos),una),exp=findfirst(==(exp),una),
        log=findfirst(f->f===log||f===safe_log,una),sqrt=findfirst(f->f===sqrt||f===safe_sqrt,una))
    any(isnothing,(ops.add,ops.multiply)) && return nothing,0.
    all(isnothing,(ops.inv,ops.sin,ops.cos,ops.exp,ops.log,ops.sqrt)) && return nothing,0.
    (dataset.nfeatures<2 || (ops.sin===nothing && ops.cos===nothing)) && return nothing,0.
    n = min(dataset.n,160)
    nf = 3n÷4
    rows = round.(Int,range(1,dataset.n;length=n))
    train,hold = rows[1:nf],rows[nf+1:end]
    X = Matrix{Float64}(transpose(dataset.X[:,train]))
    target = Float64.(dataset.y[train])
    mid,amp = mean(target),std(target;corrected=false)
    all(isfinite,X) && isfinite(amp) && amp>0 || return nothing,0.
    target = (target.-mid)./amp
    scales = max.(vec(maximum(abs,X;dims=1)),1e-12)
    X ./= transpose(scales)
    d = size(X,2)
    primitive = [(i,0) for i in 1:d]
    append!(primitive,[(i,j) for i in 1:d for j in i:d])
    P = hcat(X,(X[:,i].*X[:,j] for (i,j) in primitive[d+1:end])...)
    A = hcat(ones(nf),P)
    F = qr(A,ColumnNorm())
    Q = Matrix(F.Q)[:,1:rank(F.R)]
    y = _pair_complement(Q,target)
    used = Ref(0.)
    best = nothing
    bestsize = typemax(Int)
    function charge(len=nf)
        increment = len/dataset.n
        used[]+increment+1<=remaining && time_ns() < deadline_ns || throw(LinkSeedBudgetExhausted())
        used[] += increment
    end
    try
        charge()
        mean(abs2,y)>1e-18 || return nothing,used[]
        atoms = _pair_dictionary(P,primitive,d,ops)
        first_pass=_phase_product_candidates(P,X,A,Q,target,y,atoms,ops,charge)
        for pass in 1:2
            proposals=if pass==1
                first_pass
            else
                _phase_product_companions(P,X,A,Q,target,y,first_pass,atoms,primitive,ops,charge)
            end
            for start in proposals
                fit = _pair_refine(P,X,Q,y,start.branches,110,charge)
                tolerance = max(2e-9,32eps(T))
                (fit===nothing || fit.loss>tolerance^2) && continue
                bg = F \ (target-fit.cols*fit.w)
                builder=pass==1 ? _factored_phase_tree : _triple_product_tree
                tree=builder(dataset,options,ops,primitive,scales,fit,bg,mid,amp)
                tree===nothing && continue
                expr = create_expression(tree,options,dataset)
                size = compute_complexity(expr,options)
                size<bestsize && check_constraints(expr,dataset,options,options.maxsize,size) || continue
                charge(length(hold))
                v,ok = eval_tree_array(expr,dataset.X[:,hold],options)
                ok && maximum(abs,v-dataset.y[hold])<tolerance*amp || continue
                member,used[] = _score_initial_seed(dataset,options,tree,size,used[])
                if member!==nothing
                    best,bestsize=member,size
                end
            end
            best===nothing || return best,used[]
        end
    catch e
        e isa LinkSeedBudgetExhausted || rethrow()
    end
    return best,used[]
end
