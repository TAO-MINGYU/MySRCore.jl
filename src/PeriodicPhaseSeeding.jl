# Profile a periodic readout with an affine carrier phase and a smooth periodic
# phase displacement. The linear fit also accounts for a polynomial background.
function _periodic_phase_profile(z,Q,y,p)
    carrier,depth,frequency,offset=p
    shifted=frequency.*z.+offset
    modulation=sin.(shifted)
    phase=carrier.*z.+depth.*modulation
    sine,cosine=sin.(phase),cos.(phase)
    H=hcat(sine,cosine)
    H0=H-Q*(Q'*H)
    G=H0'*H0
    G[1,1]*G[2,2]-G[1,2]^2>1e-14 || return nothing
    gain=G\(H0'*y)
    residual=H0*gain-y
    return (;loss=mean(abs2,residual),H,H0,gain,residual,sine,cosine,modulation,shifted)
end

function _periodic_phase_refine(z,Q,y,start,charge)
    p=copy(start)
    charge()
    fit=_periodic_phase_profile(z,Q,y,p)
    fit===nothing && return nothing
    damping=1e-3
    for _ in 1:85
        fit.loss<1e-28 && break
        slope=fit.gain[1].*fit.cosine.-fit.gain[2].*fit.sine
        inner=p[2].*cos.(fit.shifted)
        J=hcat(z.*slope,fit.modulation.*slope,z.*inner.*slope,inner.*slope)
        J-=Q*(Q'*J)
        J-=fit.H0*(fit.H0\J)
        G=J'*J
        delta=(G+Diagonal(damping.*(diag(G).+1e-16)))\(J'*fit.residual)
        next=p-delta
        trial=nothing
        if 0.1<next[1]<90 && abs(next[2])<8 && 0.15<next[3]<25
            charge()
            trial=_periodic_phase_profile(z,Q,y,next)
        end
        if trial!==nothing && trial.loss<fit.loss
            p,fit=next,trial
            damping=max(1e-12,0.3damping)
        else
            damping*=5
            damping>1e11 && break
        end
    end
    return (;p,fit.loss,fit.H,fit.gain)
end

function _periodic_phase_starts(z,Q,y,charge)
    carriers=NamedTuple[]
    for frequency in 0.75:0.75:45.
        p=[frequency,0.,1.,0.]
        charge()
        fit=_periodic_phase_profile(z,Q,y,p)
        fit===nothing || push!(carriers,(;frequency,fit.loss))
    end
    sort!(carriers;by=x->x.loss)
    starts=NamedTuple[]
    for candidate in Iterators.take(carriers,8), frequency in 0.6:0.65:7.1,
        depth in (-0.75,0.75), offset in (0.,π/2)
        p=[candidate.frequency,depth,frequency,offset]
        charge()
        fit=_periodic_phase_profile(z,Q,y,p)
        fit===nothing || push!(starts,(;p,fit.loss))
    end
    sort!(starts;by=x->x.loss)
    return Iterators.take(starts,24)
end

function _periodic_phase_tree(dataset::Dataset{T},options,ops,feature,center,scale,fit,bg,mid,amp) where {T}
    node=constructorof(options.node_type)
    constant(x)=node(;val=T(x))
    x()=node(T;feature)
    add(a,b)=node(;op=ops.add,l=a,r=b)
    mul(a,b)=node(;op=ops.multiply,l=a,r=b)
    tol=max(1e-9,32eps(T))
    gain(a,t)=abs(a-1)<=tol ? t : mul(constant(a),t)
    offset(t,b)=abs(b)<=tol ? t : add(t,constant(b))
    w,m,v,c=fit.p
    outer=atan(fit.gain[2],fit.gain[1])-w*center/scale
    inner=c-v*center/scale
    primitive=ops.sin===nothing ? ops.cos : ops.sin
    if ops.sin===nothing
        outer-=π/2
        inner-=π/2
    end
    inside=offset(gain(v/scale,x()),rem2pi(inner,RoundNearest))
    phase=add(gain(w/scale,x()),gain(m,node(;op=primitive,l=inside)))
    phase=offset(phase,rem2pi(outer,RoundNearest))
    result=gain(amp*hypot(fit.gain...),node(;op=primitive,l=phase))
    square=amp*bg[3]/scale^2
    linear=amp*bg[2]/scale-2square*center
    bias=mid+amp*(bg[1]-bg[2]*center/scale)+square*center^2
    abs(linear)>tol && (result=add(result,gain(linear,x())))
    abs(square)>tol && (result=add(result,gain(square,mul(x(),x()))))
    return offset(result,bias)
end

function periodic_phase_seed(dataset::Dataset{T},options::AbstractOptions;
    remaining=something(options.max_evals,Inf),deadline_ns=Inf) where {T}
    time_ns()<deadline_ns && _ordinary_seed_problem(dataset,options) || return nothing,0.
    1<=dataset.nfeatures<=6 && dataset.n>=96 || return nothing,0.
    bin,una=options.operators.binops,options.operators.unaops
    ops=(;add=findfirst(==(+),bin),multiply=findfirst(==(*),bin),
        sin=findfirst(==(sin),una),cos=findfirst(==(cos),una))
    any(isnothing,(ops.add,ops.multiply)) && return nothing,0.
    all(isnothing,(ops.sin,ops.cos)) && return nothing,0.
    n=min(224,dataset.n)
    nf=3n÷4
    rows=round.(Int,range(1,dataset.n;length=n))
    train,hold=rows[1:nf],rows[nf+1:end]
    X=Matrix{Float64}(transpose(dataset.X[:,train]))
    y=Float64.(dataset.y[train])
    mid,amp=mean(y),std(y;corrected=false)
    all(isfinite,X) && isfinite(amp) && amp>0 || return nothing,0.
    y=(y.-mid)./amp
    order=sortperm([mean(abs2,diff(y[sortperm(x)])) for x in eachcol(X)])
    used=Ref(0.)
    function charge(len=nf)
        cost=len/dataset.n
        used[]+cost+1<=remaining && time_ns()<deadline_ns || throw(LinkSeedBudgetExhausted())
        used[]+=cost
    end
    best=nothing
    size_limit=typemax(Int)
    try
        for feature in Iterators.take(order,2)
            x=X[:,feature]
            lo,hi=extrema(x)
            hi>lo || continue
            center,scale=(hi+lo)/2,(hi-lo)/2
            z=(x.-center)./scale
            A=hcat(ones(nf),z,z.^2)
            F=qr(A);Q=Matrix(F.Q)
            target=y-Q*(Q'*y)
            for trial in _periodic_phase_starts(z,Q,target,charge)
                fit=_periodic_phase_refine(z,Q,target,trial.p,charge)
                tolerance=max(2e-9,32eps(T))
                (fit===nothing || fit.loss>tolerance^2) && continue
                bg=F\(y-fit.H*fit.gain)
                tree=_periodic_phase_tree(dataset,options,ops,feature,center,scale,fit,bg,mid,amp)
                expression=create_expression(tree,options,dataset)
                size=compute_complexity(expression,options)
                size<size_limit && check_constraints(expression,dataset,options,options.maxsize,size) || continue
                charge(length(hold))
                predicted,ok=eval_tree_array(expression,dataset.X[:,hold],options)
                ok && maximum(abs,predicted-dataset.y[hold])<tolerance*amp || continue
                member,used[]=_score_initial_seed(dataset,options,tree,size,used[])
                if member!==nothing
                    best,size_limit=member,size
                    break
                end
            end
            best===nothing || break
        end
    catch error
        error isa LinkSeedBudgetExhausted || rethrow()
    end
    return best,used[]
end
