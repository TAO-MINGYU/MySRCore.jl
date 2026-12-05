# For y = A + B/(c+h), y*h = A*h + (c*A+B) - c*y.
# Estimate the denominator shift, background and numerator together. A short
# nonlinear term may join the low-order polynomial basis on either side.
struct ResponseDenominatorAtom
    op::Symbol
    col::Int
    k::Float64
    bias::Float64
end

function _response_atoms(P,d,ops)
    atoms = ResponseDenominatorAtom[]
    for i in axes(P,2)
        push!(atoms,ResponseDenominatorAtom(:id,i,1.,0.))
        i<=d || continue
        lo,hi = extrema(view(P,:,i))
        for op in (:log,:sqrt,:exp,:sin,:cos)
            getproperty(ops,op)===nothing && continue
            if op in (:log,:sqrt)
                for sign in (-1.,1.)
                    lower = min(sign*lo,sign*hi)
                    lower>=0 && (op===:sqrt || lower>0) &&
                        push!(atoms,ResponseDenominatorAtom(op,i,sign,0.))
                    push!(atoms,ResponseDenominatorAtom(op,i,sign,0.45-lower))
                end
            else
                for k in (op===:exp ? (-1.,1.) : (1.,2.7))
                    push!(atoms,ResponseDenominatorAtom(op,i,k,0.))
                end
            end
        end
    end
    return atoms
end

function _response_params(t)
    t.op===:id && return Float64[]
    t.op in (:log,:sqrt) && return iszero(t.bias) ? Float64[] : [t.bias]
    return t.op===:exp ? [t.k] : [t.k,t.bias]
end

function _response_column(P,t,p)
    u=view(P,:,t.col)
    t.op===:id && return u,zeros(length(u),0)
    positive=t.op in (:log,:sqrt)
    k=positive ? t.k : p[1]
    bias=positive ? (isempty(p) ? 0. : p[1]) : t.op===:exp ? 0. : p[2]
    z=k.*u.+bias
    v=_link_value.(t.op,z)
    isempty(p) && return v,zeros(length(u),0)
    g=_link_slope.(t.op,z,v)
    J=positive ? reshape(g,:,1) : t.op===:exp ? reshape(g.*u,:,1) : hcat(g.*u,g)
    return v,J
end

function _response_implicit(Z,y,h,charge)
    charge()
    n,k=size(Z)
    M=hcat(Z,Z.*h,-y)
    rhs=y.*h
    w=qr(M,ColumnNorm()) \ rhs
    c=w[end]
    den=c.+h
    std(h)>1e-9 && maximum(abs,den)<1e6*std(h) || return nothing
    A=w[k+1:2k]
    B=w[1:k].-c.*A
    residual=M*w-rhs
    loss=mean(abs2,residual./den)
    implicit=mean(abs2,residual)/(var(h;corrected=false)+c^2+mean(h)^2)
    all(isfinite,(loss,implicit)) || return nothing
    influence = [abs(A[i])*std(view(Z,:,i)) + abs(B[i])*std(view(Z,:,i)./den) for i in 1:k]
    support=sort(first(sortperm(view(influence,2:k);rev=true),min(5,k-1)).+1)
    return (; loss,implicit,c,residual,support=[1;support])
end

function _response_refine(P,Z,y,g,f,support,c,steps,charge)
    gh=_response_params(g)
    fh=f===nothing ? Float64[] : _response_params(f)
    θ=[c;gh;fh]
    s1=2:(1+length(gh))
    s2=(2+length(gh)):length(θ)
    A=Z[:,support]
    function evaluate(p)
        charge()
        h,Jg=_response_column(P,g,view(p,s1))
        den=p[1].+h
        minimum(abs,den)>1e-10 && all(isfinite,den) && all(isfinite,Jg) || return nothing
        if f===nothing
            M=A
            Jf=zeros(length(y),0)
        else
            u,Jf=_response_column(P,f,view(p,s2))
            all(isfinite,u) && all(isfinite,Jf) || return nothing
            M=hcat(A,u)
        end
        H=hcat(M,M./den)
        F=qr(H,ColumnNorm())
        w=F \ y
        k=size(M,2)
        r=H*w-y
        numerator=M*w[k+1:2k]
        gain=-numerator./den.^2
        J=hcat(gain,Jg.*gain)
        f===nothing || (J=hcat(J,Jf.*(w[k].+w[end]./den)))
        J-=H*(F \ J)
        all(isfinite,J) && all(isfinite,r) || return nothing
        return (;loss=mean(abs2,r),J,r,w)
    end
    cur=evaluate(θ)
    cur===nothing && return nothing
    λ=1e-3
    for _ in 1:steps
        cur.loss<1e-26 && break
        G=cur.J'*cur.J
        δ=(G+Diagonal(λ.*(diag(G).+1e-13))) \ (cur.J'*cur.r)
        q=θ-δ
        next=all(v->isfinite(v)&&abs(v)<1e4,q) ? evaluate(q) : nothing
        if next!==nothing && next.loss<cur.loss
            θ,cur=q,next
            λ=max(1e-12,0.3λ)
        else
            λ*=5
            λ>1e10 && break
        end
    end
    return (;cur.loss,cur.w,c=θ[1],pg=θ[s1],pf=θ[s2])
end

function _response_tree(dataset::Dataset{T},options,ops,primitive,scale,g,f,support,fit,amp) where {T}
    node=constructorof(options.node_type)
    val(x)=node(;val=T(x))
    var(i)=node(T;feature=i)
    mul(a,b)=node(;op=ops.multiply,l=a,r=b)
    add(a,b)=a===nothing ? b : b===nothing ? a : node(;op=ops.add,l=a,r=b)
    tol=max(1e-10,4eps(T))
    weigh(x,c)=abs(c)<=tol || x===nothing ? nothing : abs(c-1)<tol ? x : mul(val(c),x)
    shift(x,k)=abs(k)<tol ? x : add(x,val(k))
    monomial(j)=primitive[j][2]==0 ? var(primitive[j][1]) : mul(var(primitive[j][1]),var(primitive[j][2]))
    physical(j)=prod(scale[i] for i in primitive[j] if i!=0)
    function component(t,p)
        x=monomial(t.col)
        m=physical(t.col)
        t.op===:id && return x,0.,inv(m)
        if t.op in (:sqrt,:log)
            z=shift(weigh(x,t.k),isempty(p) ? 0. : p[1]*m)
            h=node(;op=getproperty(ops,t.op),l=z)
            return h,t.op===:log ? -log(m) : 0.,t.op===:sqrt ? inv(sqrt(m)) : 1.
        end
        z=weigh(x,p[1]/m)
        z===nothing && return nothing,0.,0.
        length(p)==2 && (z=shift(z,p[2]))
        return node(;op=getproperty(ops,t.op),l=z),0.,1.
    end
    h,off,gain=component(g,fit.pg)
    h===nothing && return nothing
    den=shift(h,(fit.c+off)/gain)
    u,uf,ug=f===nothing ? (nothing,0.,0.) : component(f,fit.pf)
    function polynomial(w,coeff)
        offset=w[1]+(f===nothing ? 0. : uf*w[end])
        out=shift(nothing,offset*coeff)
        for k in 2:length(support)
            j=support[k]-1
            abs(w[k])<=tol && continue
            out=add(out,weigh(monomial(j),w[k]*coeff/physical(j)))
        end
        f===nothing || (out=add(out,weigh(u,w[end]*ug*coeff)))
        return out
    end
    k=length(fit.w)÷2
    num=polynomial(view(fit.w,k+1:2k),amp/gain)
    num===nothing && return nothing
    return add(polynomial(view(fit.w,1:k),amp),node(;op=ops.inv,l=num,r=den))
end

function denominator_projection_seed(dataset::Dataset{T},options::AbstractOptions;
    remaining=something(options.max_evals,Inf),deadline_ns=Inf) where {T}
    _ordinary_seed_problem(dataset,options) && time_ns()<deadline_ns || return nothing,0.
    1<=dataset.nfeatures<=6 && dataset.n>=96 || return nothing,0.
    bin,una=options.operators.binops,options.operators.unaops
    ops=(;add=findfirst(==(+),bin),multiply=findfirst(==(*),bin),inv=findfirst(==(/),bin),
        exp=findfirst(==(exp),una),sin=findfirst(==(sin),una),cos=findfirst(==(cos),una),
        sqrt=findfirst(f->f===sqrt||f===safe_sqrt,una),log=findfirst(f->f===log||f===safe_log,una))
    any(isnothing,(ops.add,ops.multiply,ops.inv)) && return nothing,0.
    n=min(160,dataset.n)
    nf=3n÷4
    rows=round.(Int,range(1,dataset.n;length=n))
    train,hold=rows[1:nf],rows[nf+1:end]
    X=Matrix{Float64}(transpose(dataset.X[:,train]))
    y=Float64.(dataset.y[train])
    amp=std(y;corrected=false)
    all(isfinite,X) && isfinite(amp) && amp>0 || return nothing,0.
    y./=amp
    scales=max.(vec(maximum(abs,X;dims=1)),1e-12)
    X./=transpose(scales)
    d=size(X,2)
    primitive=[(i,0) for i in 1:d]
    append!(primitive,[(i,j) for i in 1:d for j in i:d])
    P=hcat(X,(X[:,i].*X[:,j] for (i,j) in primitive[d+1:end])...)
    Z=hcat(ones(nf),P)
    used=Ref(0.)
    function charge(len=nf)
        inc=len/dataset.n
        used[]+inc+1<=remaining && time_ns()<deadline_ns || throw(LinkSeedBudgetExhausted())
        used[]+=inc
    end
    best=nothing
    bestsize=typemax(Int)
    try
        atoms=_response_atoms(P,d,ops)
        charge(nf*length(atoms))
        C=hcat((first(_response_column(P,t,_response_params(t))) for t in atoms)...)
        valid=findall(_valid_conditional,eachcol(C))
        atoms,C=atoms[valid],C[:,valid]
        proposals=NamedTuple[]
        for j in eachindex(atoms)
            s=_response_implicit(Z,y,view(C,:,j),charge)
            s===nothing || push!(proposals,(;g=j,f=0,s))
        end
        sort!(proposals;by=r->r.s.implicit)
        simple=first(proposals,min(32,length(proposals)))
        for level in 1:2
            for (j,k,s) in simple
                # Once a native exact fit exists, only other nearly exact
                # implicit starts can improve its representation in this pass.
                best!==nothing && s.implicit>1e-14 && break
                g=atoms[j]
                f=k==0 ? nothing : atoms[k]
                r=_response_refine(P,Z,y,g,f,s.support,s.c,80,charge)
                tol=max(2e-9,32eps(T))
                (r===nothing || r.loss>tol^2) && continue
                tree=_response_tree(dataset,options,ops,primitive,scales,g,f,s.support,r,amp)
                tree===nothing && continue
                expr=create_expression(tree,options,dataset)
                size=compute_complexity(expr,options)
                size<bestsize && check_constraints(expr,dataset,options,options.maxsize,size) || continue
                charge(length(hold))
                v,ok=eval_tree_array(expr,dataset.X[:,hold],options)
                ok && maximum(abs,v-dataset.y[hold])<tol*amp || continue
                member,used[]=_score_initial_seed(dataset,options,tree,size,used[])
                if member!==nothing
                    best,bestsize=member,size
                end
            end
            (best!==nothing || level==2) && break
            extended=NamedTuple[]
            for (j,_,s) in Iterators.take(simple,14)
                charge(nf*size(C,2))
                h=view(C,:,j)
                F=qr(hcat(Z,h.*Z,-y),ColumnNorm())
                Q=Matrix(F.Q)[:,1:rank(F.R)]
                G=C-Q*(Q'*C)
                H=h.*C
                H-=Q*(Q'*H)
                u=max.(1e-18,vec(sum(abs2,G;dims=1)))
                v=vec(sum(abs2,H;dims=1))
                uv=vec(sum(G.*H;dims=1))
                a,b=G'*s.residual,H'*s.residual
                score=a.^2 ./u + (b.-a.*uv./u).^2 ./max.(1e-18,v.-uv.^2 ./u)
                count=0
                for k in sortperm(score;rev=true)
                    (atoms[k].op===:id || k==j) && continue
                    z=hcat(Z,view(C,:,k))
                    r=_response_implicit(z,y,h,charge)
                    r===nothing && continue
                    support=filter(i->i<=size(Z,2),r.support)
                    push!(extended,(;g=j,f=k,s=merge(r,(;support))))
                    (count+=1)>=3 && break
                end
            end
            sort!(extended;by=r->r.s.implicit)
            simple=first(extended,min(32,length(extended)))
        end
    catch e
        e isa LinkSeedBudgetExhausted || rethrow()
    end
    return best,used[]
end
