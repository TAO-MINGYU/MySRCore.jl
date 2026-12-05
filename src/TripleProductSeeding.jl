function _triple_product_starts(P,y,d,ops,charge)
    extra=ResidualBranch[]
    ops.sin===nothing && ops.cos===nothing && return extra
    for j in 1:d
        x=P[:,j];lo,hi=extrema(x);hi>lo || continue
        best=-Inf
        args=(0.,0.)
        for r in 3.:0.35:19.
            charge()
            w=2r/(hi-lo)
            Z=hcat(sin.(w.*x),cos.(w.*x))
            beta=qr(Z,ColumnNorm()) \ y
            score=dot(Z*beta,y)
            if score>best
                args=(w,atan(beta[2],beta[1]));best=score
            end
        end
        op=ops.sin===nothing ? :cos : :sin
        w,phase=args
        push!(extra,ResidualBranch(RecursiveProjectionTerm(:single,op,:none,j),[w,phase-(op===:cos ? pi/2 : 0)],Int[]))
    end
    return extra
end

function _triple_product_fits(P,X,Q,target,y,atoms,B,primitive,charge)
    n=size(X,2)
    centered=target.-mean(target)
    proposals=NamedTuple[]
    for i in 1:n, j in i+1:n
        lhs=findall(b->b.term.a==i,atoms); rhs=findall(b->b.term.a==j,atoms)
        others=findall(b->begin a,k=primitive[b.term.a];(k==0 || k==a) && a!=i && a!=j end,atoms)
        (isempty(lhs) || isempty(rhs) || isempty(others)) && continue
        pairs=[(a,b) for a in lhs for b in rhs]
        charge(length(y)*length(pairs)*length(others))
        # Centered correlation of y with every complete three-factor product.
        # Matrix products give its centered norm and its inner product
        # without allocating a sample vector for every triple.
        H=hcat((view(B,:,a).*view(B,:,b) for (a,b) in pairs)...)
        C=B[:,others]
        sums=H'*C
        variance=(H.^2)'*(C.^2).-sums.^2/length(y)
        gain=(H'*(C.*centered)).^2 ./ max.(variance,1e-18)
        # Keep operator and coordinate alternatives even for similar starts.
        seen=Set{Tuple{Symbol,Symbol,Symbol,Int}}()
        perm=partialsortperm(vec(gain),1:min(240,length(gain));rev=true)
        for id in perm
            h,k=Tuple(CartesianIndices(gain)[id])
            a,b=pairs[h];c=others[k]
            u,v,w=atoms[a],atoms[b],atoms[c]
            key=(u.term.op,v.term.op,w.term.op,w.term.a)
            key in seen && continue
            push!(seen,key)
            push!(proposals,(;gain=gain[id],u,v,w))
            length(seen)>=26 && break
        end
    end
    sort!(proposals;by=r->-r.gain)
    fits=NamedTuple[]
    for s in first(proposals,min(70,length(proposals)))
        u,v,w=s.u,s.v,s.w
        part=RecursiveProjectionTerm(:product,u.term.op,v.term.op,u.term.a,v.term.a)
        branch=ResidualBranch(part,[u.p;v.p],Int[])
        single=ResidualBranch(w.term,w.p,Int[])
        f=_pair_refine(P,X,Q,y,[branch,single],34,charge)
        f===nothing || push!(fits,f)
        f!==nothing && f.loss<1e-23 && break
    end
    sort!(fits;by=f->f.loss)
    return first(fits,min(8,length(fits)))
end

# A logarithm's phase scale adds a constant to its output. Move that
# constant into the two existing readout coefficients before making the tree.
function _triple_product_tree(dataset,options,ops,primitive,scales,fit,bg,mid,amp)
    parent,last=fit.branches
    if last.term.op===:log
        scale=abs(last.p[1])/prod(scales[i] for i in primitive[last.term.a] if i!=0)
        offset=log(scale)
        wa,wb,wab=fit.w
        last=ResidualBranch(last.term,last.p./scale,last.carriers)
        fit=(;branches=[parent,last],w=[wa+wab*offset,wb,wab])
        bg[1] += wb*offset
    end
    return _product_residual_tree(dataset,options,ops,primitive,scales,fit,bg,mid,amp)
end

function triple_product_seed(dataset::Dataset{T},options::AbstractOptions;
    remaining=something(options.max_evals,Inf),deadline_ns=Inf) where {T}
    time_ns()<deadline_ns && _ordinary_seed_problem(dataset,options) || return nothing,0.
    3<=dataset.nfeatures<=6 && dataset.n>=96 || return nothing,0.
    bin,una=options.operators.binops,options.operators.unaops
    ops=(;add=findfirst(==(+),bin),multiply=findfirst(==(*),bin),inv=findfirst(==(/),bin),
        sin=findfirst(==(sin),una),cos=findfirst(==(cos),una),exp=findfirst(==(exp),una),
        log=findfirst(f->f===log||f===safe_log,una),sqrt=findfirst(f->f===sqrt||f===safe_sqrt,una))
    any(isnothing,(ops.add,ops.multiply)) && return nothing,0.
    all(isnothing,(ops.sin,ops.cos,ops.exp,ops.log,ops.sqrt,ops.inv)) && return nothing,0.
    n=min(160,dataset.n)
    nf=3n÷4
    rows=round.(Int,range(1,dataset.n;length=n))
    train,hold=rows[1:nf],rows[nf+1:end]
    X=Matrix{Float64}(transpose(dataset.X[:,train]))
    target=Float64.(dataset.y[train])
    mid,amp=mean(target),std(target;corrected=false)
    all(isfinite,X) && isfinite(amp) && amp>0 || return nothing,0.
    target=(target.-mid)./amp
    scales=max.(vec(maximum(abs,X;dims=1)),1e-12)
    X./=transpose(scales)
    d=size(X,2)
    primitive=[(i,0) for i in 1:d]
    append!(primitive,[(i,j) for i in 1:d for j in i:d])
    P=hcat(X,(X[:,i].*X[:,j] for (i,j) in primitive[d+1:end])...)
    A=hcat(ones(nf),P)
    F=qr(A,ColumnNorm())
    Q=Matrix(F.Q)[:,1:rank(F.R)]
    y=_pair_complement(Q,target)
    used=Ref(0.)
    function charge(len=nf)
        inc=len/dataset.n
        used[]+inc+1<=remaining && time_ns()<deadline_ns || throw(LinkSeedBudgetExhausted())
        used[]+=inc
    end
    best=nothing
    bestsize=typemax(Int)
    function admit(start)
        fit=_pair_refine(P,X,Q,y,start.branches,100,charge)
        tolerance=max(2e-9,32eps(T))
        (fit===nothing || fit.loss>tolerance^2) && return
        bg=F \ (target-fit.cols*fit.w)
        tree=_triple_product_tree(dataset,options,ops,primitive,scales,fit,bg,mid,amp)
        tree===nothing && return
        expr=create_expression(tree,options,dataset)
        size=compute_complexity(expr,options)
        size<bestsize && check_constraints(expr,dataset,options,options.maxsize,size) || return
        charge(length(hold))
        v,ok=eval_tree_array(expr,dataset.X[:,hold],options)
        ok && maximum(abs,v-dataset.y[hold])<tolerance*amp || return
        member,used[]=_score_initial_seed(dataset,options,tree,size,used[])
        if member!==nothing
            best,bestsize=member,size
        end
        return
    end
    try
        charge()
        mean(abs2,y)>1e-17 || return nothing,used[]
        atoms=filter(_pair_dictionary(P,primitive,d,ops)) do branch
            i,j=primitive[branch.term.a]
            branch.term.kind===:single && (j==0 || i==j)
        end
        # Broaden the intercepts of links with a restricted input domain.
        dom=filter(b->b.term.op in (:sqrt,:log,:inv),atoms)
        for h in dom,q in (1.4,3.2)
            push!(atoms,ResidualBranch(h.term,[h.p[1],h.p[2]+q],Int[]))
        end
        append!(atoms,_triple_product_starts(P,target,d,ops,charge))
        charge(nf*length(atoms))
        B=hcat((first(_short_column(P,b.term,b.p)) for b in atoms)...)
        valid=findall(_valid_conditional,eachcol(B))
        isempty(valid) && return nothing,used[]
        atoms,B=atoms[valid],B[:,valid]
        for f in _triple_product_fits(P,X,Q,target,y,atoms,B,primitive,charge)
            admit(f)
        end
    catch e
        e isa LinkSeedBudgetExhausted || rethrow()
    end
    return best,used[]
end
