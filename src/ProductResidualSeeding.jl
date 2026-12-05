# Temporarily remove smooth additive effects before searching for interactions.
# After the product selects a third branch, their parameters are jointly fitted
# using only the polynomial background allowed in the final expression.
function _product_background(X,A)
    cols = Vector{Float64}[]
    for x in eachcol(X)
        lo,hi=extrema(x)
        hi>lo || continue
        z=(2 .* x .- (lo+hi))./(hi-lo)
        prev=copy(z)
        cur=2 .* z.^2 .- 1
        for _ in 3:6
            next=2 .* z.*cur.-prev
            push!(cols,next)
            prev,cur=cur,next
        end
    end
    F=qr(hcat(A,cols...),ColumnNorm())
    return Matrix(F.Q)[:,1:rank(F.R)]
end

function _product_nominations(P,X,Q,y,atoms,B,charge)
    # Batch orthogonalization by feature pair; starts may share the same
    # structure but have different initial frequencies and domains.
    bycol=[findall(b->b.term.a==i,atoms) for i in axes(X,2)]
    proposals=NamedTuple[]
    for i in axes(X,2),j in (i+1):size(X,2)
        pairs=[(a,b) for a in bycol[i] for b in bycol[j]]
        isempty(pairs) && continue
        charge(length(y)*length(pairs))
        products=hcat((view(B,:,a).*view(B,:,b) for (a,b) in pairs)...)
        C=_pair_complement(Q,products)
        gain=(C'*y).^2 ./ max.(vec(sum(abs2,C;dims=1)),1e-18)
        seen=Set{Tuple{Symbol,Symbol}}()
        for idx in sortperm(gain;rev=true)
            a,b=pairs[idx]
            op,outer=atoms[a].term.op,atoms[b].term.op
            (op,outer) in seen && continue
            push!(seen,(op,outer))
            term=RecursiveProjectionTerm(:product,op,outer,i,j)
            branch=ResidualBranch(term,[atoms[a].p;atoms[b].p],Int[])
            push!(proposals,(;gain=gain[idx],branch))
            length(seen)>=10 && break
        end
    end
    sort!(proposals;by=r->-r.gain)
    fits=NamedTuple[]
    seen=Dict{Tuple{Int,Int},Int}()
    for (i,r) in enumerate(proposals)
        t=r.branch.term
        key=(t.a,t.b)
        n=get(seen,key,0)
        (i<=18 || n<2) || continue
        seen[key]=n+1
        fit=_pair_refine(P,X,Q,y,[r.branch],25,charge)
        fit===nothing || push!(fits,fit)
        length(fits)>=40 && break
    end
    sort!(fits;by=f->f.loss)
    return first(fits,min(length(fits),12))
end

function _product_residual_pairs(P,X,A,Q,y,products,atoms,B,charge)
    fits=NamedTuple[]
    for parent in products
        h=only(parent.H)
        F=qr(hcat(A,h),ColumnNorm())
        U=Matrix(F.Q)[:,1:rank(F.R)]
        r=_pair_complement(U,y)
        charge(length(y)*size(B,2))
        C=_pair_complement(U,B)
        gain=(C'*r).^2 ./ max.(vec(sum(abs2,C;dims=1)),1e-18)
        seen=Set{Tuple{Symbol,Int}}()
        for k in sortperm(gain;rev=true)
            b=atoms[k]
            key=(b.term.op,b.term.a)
            key in seen && continue
            push!(seen,key)
            single=ResidualBranch(b.term,b.p,Int[])
            fit=_pair_refine(P,X,Q,y,[only(parent.branches),single],25,charge)
            fit===nothing || push!(fits,fit)
            length(seen)>=7 && break
        end
    end
    sort!(fits;by=f->f.loss)
    return first(fits,min(12,length(fits)))
end

function _product_residual_tree(dataset::Dataset{T},options,ops,primitive,scales,fit,bg,mid,amp) where {T}
    product,single=fit.branches
    t,p=product.term,product.p
    factors=[ResidualBranch(RecursiveProjectionTerm(:single,op,:none,j),params,Int[])
        for (op,j,params) in ((t.op,t.a,p[1:2]),(t.outer,t.b,p[3:4]))]
    node=constructorof(options.node_type)
    add(a,b)=a===nothing ? b : b===nothing ? a : node(;op=ops.add,l=a,r=b)
    mul(a,b)=node(;op=ops.multiply,l=a,r=b)
    blank=zeros(length(bg))
    tol=max(1e-9,8eps(T))
    function render(branches,w,background,offset)
        return _residual_pair_tree(dataset,options,ops,primitive,scales,
            (;branches,w),background,offset,amp)
    end
    wa,wb,wab=fit.w
    product_tree=render(factors,[0.,0.,wa],blank,0.)
    rest=render([single],[wb],bg,mid)
    tree=add(product_tree,rest)
    if abs(wab)>tol
        lhs=render(factors,[0.,0.,wab],blank,0.)
        rhs=_residual_pair_tree(dataset,options,ops,primitive,scales,
            (;branches=[single],w=[1.]),blank,0.,1.)
        if lhs!==nothing && rhs!==nothing
            tree=add(tree,mul(lhs,rhs))
        end
    end
    return tree
end

function product_residual_seed(dataset::Dataset{T},options::AbstractOptions;
    remaining=something(options.max_evals,Inf),deadline_ns=Inf) where {T}
    time_ns()<deadline_ns && _ordinary_seed_problem(dataset,options) || return nothing,0.
    2<=dataset.nfeatures<=6 && dataset.n>=96 || return nothing,0.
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
    used=Ref(0.)
    function charge(len=nf)
        inc=len/dataset.n
        used[]+inc+1<=remaining && time_ns()<deadline_ns || throw(LinkSeedBudgetExhausted())
        used[]+=inc
    end
    best=nothing
    bestsize=typemax(Int)
    try
        charge()
        smooth=_product_background(X,A)
        interaction=_pair_complement(smooth,target)
        mean(abs2,interaction)>1e-16 || return nothing,used[]
        atoms=filter(b->b.term.kind===:single && b.term.a<=d,_pair_dictionary(P,primitive,d,ops))
        charge(nf*length(atoms))
        B=hcat((first(_short_column(P,b.term,b.p)) for b in atoms)...)
        valid=findall(_valid_conditional,eachcol(B))
        isempty(valid) && return nothing,used[]
        atoms,B=atoms[valid],B[:,valid]
        parents=_product_nominations(P,X,smooth,interaction,atoms,B,charge)
        F=qr(A,ColumnNorm())
        Q=Matrix(F.Q)[:,1:rank(F.R)]
        y=_pair_complement(Q,target)
        for start in _product_residual_pairs(P,X,A,Q,y,parents,atoms,B,charge)
            best!==nothing && start.loss>1e-14 && break
            fit=_pair_refine(P,X,Q,y,start.branches,105,charge)
            tolerance=max(2e-9,32eps(T))
            (fit===nothing || fit.loss>tolerance^2) && continue
            bg=F \ (target-fit.cols*fit.w)
            tree=_product_residual_tree(dataset,options,ops,primitive,scales,fit,bg,mid,amp)
            tree===nothing && continue
            expr=create_expression(tree,options,dataset)
            size=compute_complexity(expr,options)
            size<bestsize && check_constraints(expr,dataset,options,options.maxsize,size) || continue
            charge(length(hold))
            v,ok=eval_tree_array(expr,dataset.X[:,hold],options)
            ok && maximum(abs,v-dataset.y[hold])<tolerance*amp || continue
            member,used[]=_score_initial_seed(dataset,options,tree,size,used[])
            if member!==nothing
                best,bestsize=member,size
            end
        end
    catch e
        e isa LinkSeedBudgetExhausted || rethrow()
    end
    return best,used[]
end
