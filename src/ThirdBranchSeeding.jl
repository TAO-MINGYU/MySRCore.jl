# Screen addends by the training residual of a smooth proxy, so that a weak
# link need not compete directly with the unfinished fit of a stronger one.
function _third_effect_basis(x)
    lo,hi=extrema(x)
    hi>lo || return zeros(length(x),0)
    z=(2 .* x.-(lo+hi))./(hi-lo)
    out=ones(length(x),11)
    out[:,2]=z
    for k in 3:11
        out[:,k].=2 .* z .* view(out,:,k-1).-view(out,:,k-2)
    end
    return out[:,2:end]
end

function _third_phase_groups(A,P,primitive,target,charge,periodic_bases=())
    # A smooth dependence on x also accounts for its square. Raw and square
    # phases are both restored when testing the actual links below.
    ids=findall(t->t[1]!=t[2],primitive)
    C=[_third_effect_basis(view(P,:,j)) for j in axes(P,2)]
    for j in eachindex(periodic_bases)
        C[j]=hcat(C[j],periodic_bases[j])
    end
    n=length(target)
    check=3:3:n
    build=setdiff(1:n,check)
    level=[Int[]]
    for depth in 1:3
        children=Dict{Vector{Int},Float64}()
        for state in level,j in ids
            j in state && continue
            next=sort([state;j])
            haskey(children,next) && continue
            Z=hcat(A,(C[k] for k in next)...)
            size(Z,2)<length(build)-3 || continue
            charge()
            w=qr(Z[build,:],ColumnNorm()) \ target[build]
            loss=mean(abs2,Z[check,:]*w-target[check])
            isfinite(loss) && (children[next]=loss)
        end
        level=sort!(collect(keys(children));by=g->(children[g],g))
        # Separate near alternatives early; only a few complete triples
        # proceed into nonlinear refinement.
        level=first(level,min(depth==3 ? 4 : 8,length(level)))
    end
    return level,C
end

function _third_role_links(P,X,A,C,target,support,j,atoms,B,primitive,charge)
    other=filter(!=(j),support)
    F=qr(hcat(A,(C[k] for k in other)...),ColumnNorm())
    U=Matrix(F.Q)[:,1:rank(F.R)]
    y=_pair_complement(U,target)
    a,b=primitive[j]
    ids=findall(t->t.term.a==j || (b==0 && primitive[t.term.a]==(a,a)),atoms)
    isempty(ids) && return NamedTuple[]
    charge(length(y)*length(ids))
    Z=_pair_complement(U,B[:,ids])
    gains=(Z'*y).^2 ./ max.(1e-18,vec(sum(abs2,Z;dims=1)))
    seen=Set{Tuple{Symbol,Int}}()
    ranked=NamedTuple[]
    for i in sortperm(gains;rev=true)
        atom=atoms[ids[i]]
        key=(atom.term.op,atom.term.a)
        key in seen && continue
        push!(seen,key)
        branch=ResidualBranch(atom.term,atom.p,Int[])
        fit=_pair_refine(P,X,U,y,[branch],24,charge)
        fit===nothing || push!(ranked,(;loss=fit.loss,b=only(fit.branches),v=only(fit.H)))
        length(seen)>=12 && break
    end
    sort!(ranked;by=r->r.loss)
    choices=first(ranked,min(3,length(ranked)))
    # A smooth weak effect can resemble several links after subtraction of
    # the quadratic background. Keep a fitted raw-coordinate start for each
    # available link until the other two effects have been fitted jointly.
    for r in ranked
        t=r.b.term
        t.a==j || continue
        any(c->c.b.term.op==t.op && c.b.term.a==j,choices) || push!(choices,r)
    end
    return choices
end

function _third_candidates(P,X,A,Q,primitive,target,y,atoms,B,charge,periodic_bases=())
    groups,C=_third_phase_groups(A,P,primitive,target,charge,periodic_bases)
    triples=NamedTuple[]
    for g in groups
        links=[_third_role_links(P,X,A,C,target,g,j,atoms,B,primitive,charge) for j in g]
        any(isempty,links) && continue
        for (a,b,c) in Iterators.product(links...)
            charge()
            H=_pair_complement(Q,hcat(a.v,b.v,c.v))
            score=mean(abs2,H*(qr(H,ColumnNorm()) \ y)-y)
            push!(triples,(;score,branches=[a.b,b.b,c.b]))
        end
    end
    sort!(triples;by=r->r.score)
    return first(triples,min(22,length(triples)))
end

function _periodic_additive_starts(X,A,target,ops,charge)
    d=size(X,2)
    smooth=[_third_effect_basis(view(X,:,j))[:,1:6] for j in 1:d]
    atoms=ResidualBranch[]
    extra=[zeros(length(target),0) for j in 1:d]
    for j in 1:d
        x=view(X,:,j)
        lo,hi=extrema(x)
        hi>lo || continue
        F=qr(hcat(A,(smooth[k] for k in 1:d if k!=j)...),ColumnNorm())
        Q=Matrix(F.Q)[:,1:rank(F.R)]
        y=_pair_complement(Q,target)
        z=(2 .* x .- (hi+lo))./(hi-lo)
        function profile(w)
            charge()
            H=hcat(sin.(w.*z),cos.(w.*z))
            Z=_pair_complement(Q,H)
            beta=qr(Z,ColumnNorm()) \ y
            gain=dot(Z*beta,y)
            return (;gain,beta,H)
        end
        frequencies=4.:0.5:32.
        w=frequencies[argmax([profile(f).gain for f in frequencies])]
        fit=Optim.optimize(f->-profile(f).gain,w-0.5,w+0.5,Optim.Brent();iterations=18)
        w=Optim.minimizer(fit)
        f=profile(w)
        phase=atan(f.beta[2],f.beta[1])-w*(hi+lo)/(hi-lo)
        slope=2w/(hi-lo)
        extra[j]=f.H
        for (op,shift) in ((:sin,0.),(:cos,-pi/2))
            getproperty(ops,op)===nothing && continue
            p=[slope,rem2pi(phase+shift,RoundNearest)]
            push!(atoms,ResidualBranch(RecursiveProjectionTerm(:single,op,:none,j),p,Int[]))
        end
    end
    return atoms,extra
end

function third_branch_seed(dataset::Dataset{T},options::AbstractOptions;
    remaining=something(options.max_evals,Inf),deadline_ns=Inf,spectral_only=false) where {T}
    time_ns()<deadline_ns && _ordinary_seed_problem(dataset,options) || return nothing,0.
    2<=dataset.nfeatures<=6 && dataset.n>=96 || return nothing,0.
    bin,una=options.operators.binops,options.operators.unaops
    ops=(;add=findfirst(==(+),bin),multiply=findfirst(==(*),bin),inv=findfirst(==(/),bin),
        sin=findfirst(==(sin),una),cos=findfirst(==(cos),una),exp=findfirst(==(exp),una),
        log=findfirst(f->f===log||f===safe_log,una),sqrt=findfirst(f->f===sqrt||f===safe_sqrt,una))
    any(isnothing,(ops.add,ops.multiply)) && return nothing,0.
    all(isnothing,(ops.sin,ops.cos,ops.exp,ops.log,ops.sqrt,ops.inv)) && return nothing,0.
    spectral_only && ops.sin===nothing && ops.cos===nothing && return nothing,0.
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
    function admit(start,product)
        fit=_pair_refine(P,X,Q,y,start.branches,100,charge)
        tolerance=max(2e-9,32eps(T))
        (fit===nothing || fit.loss>tolerance^2) && return
        bg=F \ (target-fit.cols*fit.w)
        tree=product ? _product_residual_tree(dataset,options,ops,primitive,scales,fit,bg,mid,amp) :
            _residual_pair_tree(dataset,options,ops,primitive,scales,fit,bg,mid,amp;
                compact_quadrature=spectral_only)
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
        atoms=filter(b->b.term.kind===:single,_pair_dictionary(P,primitive,d,ops))
        charge(nf*length(atoms))
        B=hcat((first(_short_column(P,b.term,b.p)) for b in atoms)...)
        valid=findall(_valid_conditional,eachcol(B))
        isempty(valid) && return nothing,used[]
        atoms,B=atoms[valid],B[:,valid]
        if spectral_only
            periodic,bases=_periodic_additive_starts(X,A,target,ops,charge)
            isempty(periodic) && return nothing,used[]
            charge(nf*length(periodic))
            extra=hcat((first(_short_column(P,b.term,b.p)) for b in periodic)...)
            all_atoms=[atoms;periodic]
            starts=_third_candidates(P,X,A,Q,primitive,target,y,all_atoms,hcat(B,extra),charge,bases)
            for start in starts
                best!==nothing && start.score>1e-14 && break
                admit(start,false)
            end
            return best,used[]
        end
        for start in _third_candidates(P,X,A,Q,primitive,target,y,atoms,B,charge)
            best!==nothing && start.score>1e-14 && break
            admit(start,false)
        end
        best!==nothing && return best,used[]
        smooth=_product_background(X,A)
        interaction=_pair_complement(smooth,target)
        mean(abs2,interaction)>1e-16 || return nothing,used[]
        raw=findall(t->t.term.a<=d,atoms)
        wide=findall(t->t.term.a>d,atoms)
        parents=_product_nominations(P,X,smooth,interaction,atoms[raw],B[:,raw],charge)
        for start in _product_residual_pairs(P,X,A,Q,y,parents,atoms[wide],B[:,wide],charge)
            best!==nothing && start.loss>1e-14 && break
            admit(start,true)
        end
    catch e
        e isa LinkSeedBudgetExhausted || rethrow()
    end
    return best,used[]
end

function spectral_third_seed(dataset,options;remaining=something(options.max_evals,Inf),deadline_ns=Inf)
    return third_branch_seed(dataset,options;remaining,deadline_ns,spectral_only=true)
end
