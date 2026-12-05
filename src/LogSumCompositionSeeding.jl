# Fit a logarithm over separate exponential effects. The background and final
# logarithmic weight are profiled out while the inner parameters are refined.
function _logsum_profile(x,z,Q,y,p)
    a,b,ratio,offset=p
    left=exp.(a.*x)
    right=exp.(ratio.+b.*z)
    floor=exp(offset)
    sum_exp=left.+right.+floor
    link=log.(sum_exp)
    h=link-Q*(Q'*link)
    energy=dot(h,h)
    energy>1e-20 || return nothing
    gain=dot(h,y)/energy
    r=h.*gain.-y
    J=hcat(left.*x,right.*z,right,fill(floor,length(x)))./sum_exp
    J-=Q*(Q'*J)
    J-=h*(h'*J/energy)
    return (;loss=mean(abs2,r),link,r,J=J.*gain)
end

function _logsum_refine(x,z,Q,y,start,steps,charge)
    p=copy(start)
    charge()
    fit=_logsum_profile(x,z,Q,y,p)
    fit===nothing && return nothing
    λ=1e-3
    for _ in 1:steps
        fit.loss<1e-28 && break
        G=fit.J'*fit.J
        delta=(G+Diagonal(λ.*(diag(G).+1e-16)))\(fit.J'*fit.r)
        next=p-delta
        trial=nothing
        if abs(next[1])<30 && abs(next[2])<30 && abs(next[3])<15 && abs(next[4])<15
            charge()
            trial=_logsum_profile(x,z,Q,y,next)
        end
        if trial!==nothing && trial.loss<fit.loss
            p,fit=next,trial
            λ=max(1e-12,0.3λ)
        else
            λ*=5.
            λ>1e11 && break
        end
    end
    return (;p,fit.loss,fit.link)
end

function _logsum_tree(dataset::Dataset{T},options,ops,i,j,midpoints,scales,fit,w,terms,mid,amp) where {T}
    node=constructorof(options.node_type)
    value(x)=node(;val=T(x))
    var(k)=node(T;feature=k)
    add(a,b)=node(;op=ops.add,l=a,r=b)
    mul(a,b)=node(;op=ops.multiply,l=a,r=b)
    tol=max(1e-9,32eps(T))
    scale_node(x,z)=abs(x-1)<=tol ? z : mul(value(x),z)
    a,b,ratio,offset=fit.p
    k,l=a/scales[i],b/scales[j]
    c,d=-k*midpoints[i],ratio-l*midpoints[j]
    left=node(;op=ops.exp,l=scale_node(k,var(i)))
    right=node(;op=ops.exp,l=scale_node(l,var(j)))
    inner=add(add(left,scale_node(exp(d-c),right)),value(exp(offset-c)))
    tree=scale_node(w[end]*amp,node(;op=ops.log,l=inner))
    bias=mid+amp*(w[1]+w[end]*c)
    for (k,(a,b)) in enumerate(terms)
        coefficient=w[k+1]*amp
        k1,m1=midpoints[a],scales[a]
        if b==0
            slope=coefficient/m1
            abs(slope)>tol && (tree=add(tree,scale_node(slope,var(a))))
            bias-=slope*k1
        else
            k2,m2=midpoints[b],scales[b]
            factor=coefficient/(m1*m2)
            abs(factor)>tol || continue
            u=abs(k1)<=tol ? var(a) : add(var(a),value(-k1))
            v=abs(k2)<=tol ? var(b) : add(var(b),value(-k2))
            tree=add(tree,scale_node(factor,mul(u,v)))
        end
    end
    return abs(bias)<=tol ? tree : add(tree,value(bias))
end

function logsum_composition_seed(dataset::Dataset{T},options::AbstractOptions;
    remaining=something(options.max_evals,Inf),deadline_ns=Inf) where {T}
    time_ns()<deadline_ns && _ordinary_seed_problem(dataset,options) || return nothing,0.
    2<=dataset.nfeatures<=6 && dataset.n>=96 || return nothing,0.
    bin,un=options.operators.binops,options.operators.unaops
    ops=(;add=findfirst(==(+),bin),multiply=findfirst(==(*),bin),exp=findfirst(==(exp),un),
        log=findfirst(f->f===log||f===safe_log,un))
    any(isnothing,values(ops)) && return nothing,0.
    n=min(160,dataset.n);nf=3n÷4
    rows=round.(Int,range(1,dataset.n;length=n))
    fitrows,hold=rows[1:nf],rows[nf+1:end]
    X=Matrix{Float64}(transpose(dataset.X[:,fitrows]))
    y=Float64.(dataset.y[fitrows])
    mid,amp=mean(y),std(y;corrected=false)
    all(isfinite,X) && isfinite(amp) && amp>0 || return nothing,0.
    y=(y.-mid)./amp
    lows=vec(minimum(X;dims=1));highs=vec(maximum(X;dims=1))
    centers=(highs.+lows)./2
    scales=max.((highs.-lows)./2,1e-12)
    X=(X.-transpose(centers))./transpose(scales)
    d=dataset.nfeatures
    used=Ref(0.)
    function charge(len=nf)
        cost=len/dataset.n
        used[]+cost+1<=remaining && time_ns()<deadline_ns || throw(LinkSeedBudgetExhausted())
        used[]+=cost
    end
    proposals=NamedTuple[]
    best=nothing
    bestsize=typemax(Int)
    try
        for i in 1:d,j in (i+1):d
            other=[k for k in 1:d if k!=i && k!=j]
            terms=[(k,0) for k in other]
            append!(terms,[(a,b) for a in other for b in other if a<=b])
            B=hcat(ones(nf),(b==0 ? X[:,a] : X[:,a].*X[:,b] for (a,b) in terms)...)
            F=qr(B,ColumnNorm())
            Q=Matrix(F.Q)[:,1:rank(F.R)]
            target=y-Q*(Q'*y)
            x,z=X[:,i],X[:,j]
            starts=NamedTuple[]
            for a in (-3.,-1.,1.,3.),b in (-3.,-1.,1.,3.), offset in (-1.,0.8)
                p=[a,b,0.,offset]
                charge()
                fit=_logsum_profile(x,z,Q,target,p)
                fit===nothing || push!(starts,(;p,fit.loss))
            end
            sort!(starts;by=s->s.loss)
            for start in Iterators.take(starts,4)
                f=_logsum_refine(x,z,Q,target,start.p,20,charge)
                f===nothing || push!(proposals,(;i,j,x,z,F,Q,B,target,terms,f))
            end
        end
        sort!(proposals;by=p->p.f.loss)
        for p in Iterators.take(proposals,12)
            fit=_logsum_refine(p.x,p.z,p.Q,p.target,p.f.p,90,charge)
            tol=max(2e-9,32eps(T))
            (fit===nothing || fit.loss>tol^2) && continue
            w=qr(hcat(p.B,fit.link),ColumnNorm())\y
            tree=_logsum_tree(dataset,options,ops,p.i,p.j,centers,scales,fit,w,p.terms,mid,amp)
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
    catch error
        error isa LinkSeedBudgetExhausted || rethrow()
    end
    return best,used[]
end
