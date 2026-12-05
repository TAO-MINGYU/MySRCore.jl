# Profile the low-degree background and both quadratures while fitting the phase
# and envelope of a localized or damped oscillation on one input.
function _wave_projection(z,z2,Q,y,p,pole_background=false)
    w,q,a,b,r=p
    denominator=1 .+ r.*z
    envelope=exp.(a.*z.+b.*z2)
    pole_background || (envelope ./= denominator)
    phase=w.*z.+q.*z2
    sine,cosine=sin.(phase),cos.(phase)
    H=hcat(envelope.*sine,envelope.*cosine)
    pole_background && (H=hcat(H,inv.(denominator)))
    H0=H-Q*(Q'*H)
    if pole_background
        F=qr(H0)
        minimum(abs,diag(F.R))>1e-8 || return nothing
        gains=F\y
        residual=H0*gains-y
        return (;loss=mean(abs2,residual),residual,H,H0,gains,sine,cosine,envelope,denominator)
    end
    G=H0'*H0
    det=G[1,1]*G[2,2]-G[1,2]^2
    det>1e-14 || return nothing
    c=H0'*y
    gains=[G[2,2]*c[1]-G[1,2]*c[2],G[1,1]*c[2]-G[1,2]*c[1]]./det
    residual=H0*gains-y
    return (;loss=mean(abs2,residual),residual,H,H0,gains,sine,cosine,envelope,denominator)
end

function _wave_refine(z,z2,Q,y,start,active,pole_background,steps,charge)
    function profile(p)
        charge()
        return _wave_projection(z,z2,Q,y,p,pole_background)
    end
    p=copy(start)
    fit=profile(p)
    fit===nothing && return nothing
    λ=1e-3
    for _ in 1:steps
        fit.loss<1e-28 && break
        sine,cosine=fit.sine,fit.cosine
        a,b=fit.gains[1:2]
        signed=fit.envelope.*(a.*cosine.-b.*sine)
        value=fit.envelope.*(a.*sine.+b.*cosine)
        pole_slope=pole_background ?
            -z.*fit.gains[3]./fit.denominator.^2 : -z.*value./fit.denominator
        J=hcat(z.*signed,z2.*signed,z.*value,z2.*value,pole_slope)[:,active]
        J-=Q*(Q'*J)
        J-=fit.H0*(fit.H0\J)
        G=J'*J
        step=(G+Diagonal(λ.*(diag(G).+1e-16)))\(J'*fit.residual)
        trial=copy(p)
        trial[active].-=step
        allowed=abs(trial[1])<100 && abs(trial[2])<45 && abs(trial[3])<12 &&
            abs(trial[4])<40 && abs(trial[5])<0.985
        revised=allowed ? profile(trial) : nothing
        if revised!==nothing && revised.loss<fit.loss
            p,fit=trial,revised
            λ=max(1e-12,0.3λ)
        else
            λ*=5.
            λ>1e11 && break
        end
    end
    return (;p,active,pole_background,fit.loss,fit.H,fit.gains)
end

function _wave_starts(z,z2,Q,y,charge)
    shortlist=NamedTuple[]
    for chirp in -12:3:12, frequency in 0.75:0.75:39
        charge()
        p=[frequency,Float64(chirp),0.,0.,0.]
        fit=_wave_projection(z,z2,Q,y,p)
        fit===nothing || push!(shortlist,(;p,fit.loss))
    end
    sort!(shortlist;by=f->f.loss)
    best=first(shortlist,min(8,length(shortlist)))
    seen=Set{Float64}(fit.p[2] for fit in best)
    for fit in shortlist
        chirp=fit.p[2]
        chirp in seen && continue
        push!(seen,chirp)
        push!(best,fit)
    end
    return best
end

function _wave_tree(dataset::Dataset{T},options,ops,feature,center,scale,fit,bg,mid,amp) where {T}
    node=constructorof(options.node_type)
    value(c)=node(;val=T(c))
    x()=node(T;feature)
    add(a,b)=node(;op=ops.add,l=a,r=b)
    mul(a,b)=node(;op=ops.multiply,l=a,r=b)
    tol=max(1e-9,32eps(T))
    scale_node(c,t)=abs(c-1)<=tol ? t : mul(value(c),t)
    bias_node(t,c)=abs(c)<=tol ? t : add(t,value(c))
    function quadratic(linear,square,bias=0.)
        u=scale_node(linear,x())
        v=scale_node(square,mul(x(),x()))
        t=abs(square)<=tol ? u : abs(linear)<=tol ? v : add(u,v)
        return bias_node(t,bias)
    end
    w,q,a,b,r=fit.p
    sine,cosine=fit.gains[1:2]
    magnitude=hypot(sine,cosine)
    isfinite(magnitude) || return nothing
    gain=amp*magnitude
    frequency,chirp=w/scale,q/scale^2
    bias=atan(cosine,sine)-frequency*center+chirp*center^2
    frequency-=2chirp*center
    if frequency<0 || (iszero(frequency) && chirp<0)
        frequency,chirp,bias=-frequency,-chirp,-bias
        gain=-gain
    end
    function readout(operator,offset)
        angle=rem2pi(bias+offset,RoundNearest)
        half_turns=round(Int,angle/π)
        angle-=half_turns*π
        digits=findfirst(i->abs(round(angle;digits=i)-angle)<5e-11,0:10)
        return (;operator,angle,sign=isodd(half_turns) ? -1 : 1,
                 quality=(something(digits,13),abs(angle)))
    end
    sine_form=ops.sin===nothing ? nothing : readout(ops.sin,0.)
    cosine_form=ops.cos===nothing ? nothing : readout(ops.cos,-π/2)
    form=sine_form===nothing || (cosine_form!==nothing && cosine_form.quality<sine_form.quality) ?
        cosine_form : sine_form
    gain*=form.sign
    phase=quadratic(frequency,chirp,form.angle)
    branch=node(;op=form.operator,l=phase)
    linear,square=a/scale,b/scale^2
    if abs(a)>tol || abs(b)>tol
        ops.exp===nothing && return nothing
        if abs(b)>tol
            shift=center-linear/(2square)
            gain*=exp(-linear^2/(4square))
            delta=bias_node(x(),-shift)
            envelope=scale_node(square,mul(delta,copy(delta)))
        else
            gain*=exp(-linear*center)
            envelope=scale_node(linear,x())
        end
        branch=mul(node(;op=ops.exp,l=envelope),branch)
    end
    if abs(r)>tol && !fit.pole_background
        ops.inv===nothing && return nothing
        gain*=scale/r
        branch=node(;op=ops.inv,l=branch,r=bias_node(x(),scale/r-center))
    end
    fitted=scale_node(gain,branch)
    if fit.pole_background
        ops.inv===nothing && return nothing
        pole=node(;op=ops.inv,l=value(amp*fit.gains[3]*scale/r),r=bias_node(x(),scale/r-center))
        fitted=add(fitted,pole)
    end
    constant=mid+amp*(bg[1]-bg[2]*center/scale+bg[3]*(center/scale)^2)
    linear=amp*(bg[2]/scale-2bg[3]*center/scale^2)
    square=amp*bg[3]/scale^2
    if abs(linear)>tol || abs(square)>tol
        fitted=add(fitted,quadratic(linear,square))
    end
    return bias_node(fitted,constant)
end

function wave_envelope_seed(dataset::Dataset{T},options::AbstractOptions;
    remaining=something(options.max_evals,Inf),deadline_ns=Inf) where {T}
    time_ns()<deadline_ns && _ordinary_seed_problem(dataset,options) || return nothing,0.
    1<=dataset.nfeatures<=6 && dataset.n>=96 || return nothing,0.
    bin,un=options.operators.binops,options.operators.unaops
    ops=(;add=findfirst(==(+),bin),multiply=findfirst(==(*),bin),inv=findfirst(==(/),bin),
        sin=findfirst(==(sin),un),cos=findfirst(==(cos),un),exp=findfirst(==(exp),un))
    any(isnothing,(ops.add,ops.multiply)) && return nothing,0.
    all(isnothing,(ops.sin,ops.cos)) && return nothing,0.
    n=min(224,dataset.n)
    nf=3n÷4
    rows=round.(Int,range(1,dataset.n;length=n))
    fitrows,hold=rows[1:nf],rows[nf+1:end]
    X=Matrix{Float64}(transpose(dataset.X[:,fitrows]))
    y=Float64.(dataset.y[fitrows])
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
    bestsize=typemax(Int)
    try
        for feature in Iterators.take(order,2)
            x=X[:,feature]
            lo,hi=extrema(x)
            hi>lo || continue
            center,scale=(hi+lo)/2,(hi-lo)/2
            z=(x.-center)./scale
            z2=z.^2
            A=hcat(ones(nf),z,z2)
            F=qr(A)
            Q=Matrix(F.Q)
            target=y-Q*(Q'*y)
            mean(abs2,target)>1e-12 || continue
            proposals=NamedTuple[]
            for start in _wave_starts(z,z2,Q,target,charge)
                for (shape,active,pole_background) in (([0.,0.,0.],[1,2,3],false),
                        ([0.,-1.,0.],[1,2,3,4],false), ([0.,0.,0.35],[1,2,3,5],false),
                        ([0.,0.,-0.35],[1,2,3,5],false), ([0.,0.,0.35],[1,2,3,5],true),
                        ([0.,0.,-0.35],[1,2,3,5],true))
                    last(active)==5 && ops.inv===nothing && continue
                    fit=_wave_refine(z,z2,Q,target,[start.p[1:2];shape],active,pole_background,35,charge)
                    fit===nothing || push!(proposals,fit)
                end
            end
            sort!(proposals;by=f->f.loss)
            for start in Iterators.take(proposals,8)
                fit=_wave_refine(z,z2,Q,target,start.p,start.active,start.pole_background,105,charge)
                tol=max(2e-9,32eps(T))
                (fit===nothing || fit.loss>tol^2) && continue
                bg=F\(y-fit.H*fit.gains)
                tree=_wave_tree(dataset,options,ops,feature,center,scale,fit,bg,mid,amp)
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
            best===nothing || break
        end
    catch e
        e isa LinkSeedBudgetExhausted || rethrow()
    end
    return best,used[]
end
