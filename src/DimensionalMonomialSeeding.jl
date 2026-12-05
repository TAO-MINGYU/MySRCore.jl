# Enumerate primitive dimensionless coordinates and carriers through three
# leaves. A dimensionless proper subproduct belongs to a shorter chart.
function _monomial_chart_search!(consider,features,dims,goal,policy,y,fit,valid,
                                 options,op,evaluations,fraction,limit,stop)
    node = constructorof(options.node_type)
    T = eltype(first(features).tree)
    coords = empty(features)
    carriers = empty(features)
    function collect_atom(atom, unit)
        iszero(unit) && push!(coords,atom)
        (policy === :compatible || unit == goal) && push!(carriers,atom)
    end
    for (i,a) in pairs(features)
        collect_atom(a,dims[i])
    end
    for i in eachindex(features), j in eachindex(features), divide in (false,true)
        stop() && return
        u,v = dims[i],dims[j]
        (iszero(u) || iszero(v) || (divide ? i==j : i>j)) && continue
        d = divide ? u/v : u*v
        a,b = features[i],features[j]
        pair = _CoordinateAtom(node(;op=divide ? op.div : op.mul,l=a.tree,r=b.tree),
                               divide ? a.values./b.values : a.values.*b.values,3)
        collect_atom(pair,d)
        iszero(d) && continue
        for (k,c) in pairs(features), denominator in (false,true)
            # Positive factors precede negatives. Repeated same-sign factors
            # are allowed; the two orderings of equal-sign factors are identical.
            divide && (!denominator || k<j || k==i) && continue
            !divide && (denominator ? k in (i,j) : k<j) && continue
            w=dims[k]
            iszero(w) && continue
            iszero(denominator ? u/w : u*w) && continue
            iszero(denominator != divide ? v/w : v*w) && continue
            out = denominator ? d/w : d*w
            (iszero(out) || policy===:compatible || out==goal) || continue
            tree=node(;op=denominator ? op.div : op.mul,l=pair.tree,r=c.tree)
            values=denominator ? pair.values./c.values : pair.values.*c.values
            all(isfinite,values) && collect_atom(_CoordinateAtom(tree,values,5),out)
        end
    end
    any(a->a.size==5,coords) || any(a->a.size==5,carriers) || return
    function carrier_loss(a)
        v=a.values[fit]
        evaluations[]+=fraction*length(fit)/length(y)
        return sum(abs2,y[fit] .- v.*(dot(v,y[fit])/dot(v,v)))
    end
    ranked=Tuple{Float64,Int}[]
    for (i,a) in pairs(carriers)
        stop() && return
        a.size>1 && push!(ranked,(carrier_loss(a),i))
    end
    visible=[filter(a->a.size==1,carriers); [carriers[i] for (_,i) in Iterators.take(sort!(ranked),10)]]
    charts=[[a] for a in coords]
    append!(charts, ([coords[i],coords[j]] for i in eachindex(coords) for j in i+1:length(coords)))
    if length(charts)>192
        charts=charts[round.(Int,range(1,length(charts);length=192))]
    end
    ranks=Tuple{Float64,Int,Int}[]
    for (j,g) in pairs(visible)
        stop() && return
        if g.size==5
            v=g.values[fit]
            c=_coordinate_coefficient(dot(v,y[fit])/dot(v,v))
            consider(c.*g.values,g.tree,c)
        end
    end
    for (i,coords_i) in pairs(charts)
        stop() && return
        chart=_inverse_chart(coords_i,options,op,fit)
        isnothing(chart) && continue
        for (j,g) in pairs(visible)
            stop() && return
            (g.size==5 || any(a->a.size==5,coords_i)) || continue
            h=y./g.values
            pred=g.values.*(chart.P*(chart.inverse*h[fit]))
            evaluations[]+=fraction
            score=mean(abs2,pred[valid]-y[valid])+0.25*mean(abs2,pred[fit]-y[fit])
            invscore=_inverse_screen(chart,g.values,y,fit,valid,options,evaluations,fraction)
            push!(ranks,(min(score,invscore),i,j))
        end
    end
    for (_,i,j) in Iterators.take(sort!(ranks),12)
        stop() && return
        g=visible[j]
        atoms=_coordinate_dictionary(charts[i],options,op,evaluations,fraction,limit)
        stop() && return
        pushfirst!(atoms,_CoordinateAtom(node(;val=one(T)),ones(length(y)),1))
        X=reduce(hcat,(a.values[fit] for a in atoms))
        plus(a,b)=node(;op=op.add,l=a,r=b)
        scale(a,c)=_coordinate_scale(a,c,node,op.mul,T)
        function offer(v,t,c=1.)
            consider(c.*g.values.*v,node(;op=op.mul,l=g.tree,r=t),c)
        end
        _coordinate_linear(offer,g.values[fit].*X,y[fit],atoms,scale,plus)
        for (oi,exponential,s,h) in _inverse_targets(y,g.values,options)
            stop() && return
            function outer(v,t)
                z=exponential ? exp.(v) : sqrt.(max.(0.,v))
                !exponential && minimum(v)<0 && return
                offer(z,node(;op=oi,l=t),s)
            end
            _coordinate_linear(outer,X,h[fit],atoms,scale,plus)
        end
    end
end
