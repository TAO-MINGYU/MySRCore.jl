# For y = carrier * factor * outer(h), invert the measured residual and
# project h on dimensionless atoms. All trial trees still use raw input indices.
function _inverse_chart(coords, options, op, fit)
    node = constructorof(options.node_type)
    basic = copy(coords)
    for (i,a) in enumerate(coords), b in @view(coords[i:end])
        for (operator,func) in ((op.add,+),(op.sub,-),(op.mul,*))
            operator===nothing && continue
            tree=node(;op=operator,l=a.tree,r=b.tree)
            push!(basic,_CoordinateAtom(tree,func.(a.values,b.values),a.size+b.size+1))
        end
    end
    P=hcat(ones(length(first(coords).values)),(a.values for a in basic)...)
    all(isfinite,P) || return nothing
    return (; coords,basic,P,inverse=pinv(P[fit,:]))
end

function _inverse_targets(y,base,options)
    h=y./base
    all(isfinite,h) && (all(>(0),h) || all(<(0),h)) || return Tuple{Int,Bool,Float64,Vector{Float64}}[]
    s=Float64(sign(first(h)))
    targets=Tuple{Int,Bool,Float64,Vector{Float64}}[]
    for (i,op) in pairs(options.operators.unaops)
        op===exp && push!(targets,(i,true,s,log.(s.*h)))
        op in (sqrt,safe_sqrt) && push!(targets,(i,false,s,h.^2))
    end
    return targets
end

function _inverse_screen(chart,base,y,fit,valid,options,evaluations,fraction)
    best=Inf
    for (_,exponential,s,target) in _inverse_targets(y,base,options)
        h=chart.P*(chart.inverse*target[fit])
        pred=s.*base.*(exponential ? exp.(h) : sqrt.(max.(0.,h)))
        evaluations[]+=fraction
        loss=mean(abs2,pred[valid]-y[valid])+0.25*mean(abs2,pred[fit]-y[fit])
        isfinite(loss) && (best=min(best,loss))
    end
    return best
end

# With a fixed exponent slope the two multiplier coefficients are linear.
# Project their directions out of the slope derivative for the next update.
function _inverse_affine_fit(g,f,h,y,k,evaluations,cost,stop)
    function evaluate(slope)
        stop() && return nothing
        v=g.*exp.(slope.*h)
        all(isfinite,v) || return nothing
        A=hcat(v,v.*f)
        fac=_full_rank_fit(A)
        fac===nothing && return nothing
        coefficients=fac\y
        pred=A*coefficients
        evaluations[]+=cost
        residual=y-pred
        return (;coefficients,residual,loss=sum(abs2,residual),fac,A,gradient=h.*pred)
    end
    current=evaluate(k)
    current===nothing && return nothing
    for _ in 1:8
        direction=current.gradient-current.A*(current.fac\current.gradient)
        curvature=dot(direction,direction)
        curvature>eps()*dot(current.gradient,current.gradient) || break
        step=dot(direction,current.residual)/curvature
        abs(step)>16eps()*max(1.,abs(k)) || break
        accepted=false
        for scale in (1.,0.5,0.25)
            trial=evaluate(k+scale*step)
            trial===nothing && continue
            if trial.loss<current.loss
                current=trial; k+=scale*step; accepted=true; break
            end
        end
        accepted || break
    end
    return k,current.coefficients
end

function _inverse_chart_fit!(
    consider,chart,carrier,y,fit,valid,options,op,evaluations,fraction,limit,stop,
)
    node=constructorof(options.node_type)
    T=eltype(carrier.tree)
    one_atom=_CoordinateAtom(node(;val=one(T)),ones(length(y)),1)
    times(a,b)=a.degree==0 && a.constant && isone(a.val) ? b :
        b.degree==0 && b.constant && isone(b.val) ? a : node(;op=op.mul,l=a,r=b)
    scaled(a,c)=_coordinate_scale(a,c,node,op.mul,T)
    g=carrier.values
    factors=[one_atom;chart.basic]
    for a in chart.basic
        push!(factors,_CoordinateAtom(node(;op=op.add,l=one_atom.tree,r=a.tree),1 .+ a.values,a.size+2))
    end
    ranks=fill(Inf,length(factors))
    for (i,a) in enumerate(factors)
        stop() && return
        minimum(abs,a.values)>1e-9*maximum(abs,a.values) || continue
        ranks[i]=_inverse_screen(chart,g.*a.values,y,fit,valid,options,evaluations,fraction)
    end
    atoms=_coordinate_dictionary(chart.coords,options,op,evaluations,fraction,limit)
    (isempty(atoms) || stop()) && return
    F=reduce(hcat,(a.values[fit] for a in atoms))
    F=reshape(F,length(fit),:)
    for i in unique([1;partialsortperm(ranks,1:min(5,length(ranks)))])
        a=factors[i]
        for (oi,exponential,s,target) in _inverse_targets(y,g.*a.values,options)
            stop() && return
            function offer(c,v,tree,bias)
                stop() && return
                c=_coordinate_coefficient(c)
                inside=scaled(tree,c)
                h=c.*v
                outer_scale=s
                if exponential
                    outer_scale=_coordinate_coefficient(s*exp(bias))
                    transformed=exp.(h)
                else
                    bias=_coordinate_coefficient(bias)
                    iszero(bias) || (inside=node(;op=op.add,l=node(;val=T(bias)),r=inside))
                    h=h .+ bias
                    minimum(h)>=0 || return
                    transformed=sqrt.(h)
                end
                outer=node(;op=oi,l=inside)
                body=times(times(carrier.tree,a.tree),outer)
                consider(outer_scale.*g.*a.values.*transformed,body,outer_scale)
            end
            product(a,b)=(a.values.*b.values,times(a.tree,b.tree))
            _coordinate_products(offer,F,F,target[fit],ones(length(fit)),atoms,
                eachindex(atoms),product;offset=true)
        end
    end
    stop() && return
    exp_idx=findfirst(==(exp),options.operators.unaops)
    exp_idx===nothing && return

    # Linearize the log of (1 + beta*f) at beta=1. Its derivative f/(1+f)
    # screens exponent atoms before the continuous factor coefficient is fitted.
    terms=copy(chart.basic)
    for a in chart.basic
        push!(terms,_CoordinateAtom(times(a.tree,a.tree),a.values.^2,2a.size+1))
    end
    models=Tuple{Float64,Int,Int,Float64}[]
    for (i,a) in enumerate(chart.basic)
        stop() && return
        f=a.values
        res=y./(g.*(1 .+ f))
        all(isfinite,res) && (all(>(0),res) || all(<(0),res)) || continue
        logres=log.(abs.(res[fit]))
        deriv=f[fit]./(1 .+ f[fit])
        for (j,t) in enumerate(terms)
            stop() && return
            A=hcat(ones(length(fit)),deriv,t.values[fit])
            qrfit=_full_rank_fit(A)
            qrfit===nothing && continue
            bias,step,k=qrfit\logres
            abs(bias)<60 && abs(step)<50 || continue
            pred=g.*sign(first(res)).*exp(bias).*(1 .+ (1+step).*f).*exp.(k.*t.values)
            loss=mean(abs2,pred[valid]-y[valid])+0.25*mean(abs2,pred[fit]-y[fit])
            evaluations[]+=fraction
            isfinite(loss) && push!(models,(loss,i,j,k))
        end
    end
    sort!(models;by=first)
    for (_,i,j,k) in Iterators.take(models,8)
        stop() && return
        a,t=chart.basic[i],terms[j]
        sol=_inverse_affine_fit(g[fit],a.values[fit],t.values[fit],y[fit],k,
            evaluations,fraction*length(fit)/length(y),stop)
        sol===nothing && continue
        slope,(offset,linear)=sol
        abs(offset)>1e-12 || continue
        slope,beta,C=_coordinate_coefficient.((slope,linear/offset,offset))
        b=node(;op=op.add,l=one_atom.tree,r=scaled(a.tree,beta))
        tree=times(times(carrier.tree,b),node(;op=exp_idx,l=scaled(t.tree,slope)))
        consider(C.*g.*(1 .+ beta.*a.values).*exp.(slope.*t.values),tree,C)
    end
end

function _inverse_factor_search!(
    consider,features,dims,carriers,y,fit,valid,options,op,evaluations,fraction,limit,stop,
)
    any(f->f in (exp,sqrt,safe_sqrt),options.operators.unaops) || return
    node=constructorof(options.node_type)
    coords=features[findall(iszero,dims)]
    for (i,a) in enumerate(features), j in i+1:length(features)
        dims[i]==dims[j] || continue
        b=features[j]
        push!(coords,_CoordinateAtom(node(;op=op.div,l=a.tree,r=b.tree),a.values./b.values,3))
    end
    isempty(coords) && return
    pairs=[(i,j) for i in eachindex(coords) for j in i+1:length(coords)]
    if length(pairs)>256
        pairs=pairs[round.(Int,range(1,length(pairs);length=256))]
    end
    selected = isempty(pairs) ? [coords] : [coords[[i,j]] for (i,j) in pairs]
    charts = map(selected) do pair
        stop() ? nothing : _inverse_chart(pair,options,op,fit)
    end
    filter!(!isnothing,charts)
    (isempty(charts) || stop()) && return
    for (carrier,_) in carriers
        stop() && return
        ranks=fill(Inf,length(charts))
        for (i,chart) in enumerate(charts)
            stop() && return
            ranks[i]=_inverse_screen(chart,carrier.values,y,fit,valid,options,evaluations,fraction)
        end
        for i in partialsortperm(ranks,1:min(5,length(ranks)))
            stop() && return
            _inverse_chart_fit!(consider,charts[i],carrier,y,fit,valid,options,op,
                evaluations,fraction,limit,stop)
        end
    end
end
