# A good two-link profile supplies a starting inner phase for a third link.
struct DeepCompositionShape
    inner::Tuple{Symbol,Symbol,Int,Int,Int}
    outer::Symbol
    sign::Int
    split::Int
end

_deep_links(shape::DeepCompositionShape)=(shape.inner[1:2]...,shape.outer)
_deep_links(shape::Tuple)=shape[1:2]

function _composition_values(x,shape::DeepCompositionShape,p)
    h,J,inner = _composition_values(x,shape.inner,view(p,1:shape.split))
    value,G,k,b,edge,slope = _composition_link(h,shape.outer,shape.sign,
        view(p,shape.split+1:length(p)))
    edge === nothing || (J = J .- transpose(J[edge,:]))
    J .*= k .* slope
    return value,hcat(J,G),(inner...,(k,b))
end

function _deep_composition_starts(x,Q,y,links,shallow,charge)
    starts = NamedTuple[]
    for pair in shallow
        middle = pair.shape[2]
        middle === :id && continue
        for outer in links
            for (sign,p) in _composition_starts(outer)
                shape = DeepCompositionShape(pair.shape,outer,sign,length(pair.p))
                proposal = _composition_fit(x,Q,y,shape,[pair.p;p],12,charge)
                proposal === nothing || push!(starts,proposal)
            end
        end
    end
    sort!(starts;by=start->start.loss)
    shortlisted = NamedTuple[]
    classes = Set{NTuple{3,Symbol}}()
    for (i,start) in enumerate(starts)
        order = _deep_links(start.shape)
        if i<=18 || !(order in classes)
            push!(shortlisted,start)
            push!(classes,order)
        end
    end
    return shortlisted
end

function deep_composition_seed(dataset::Dataset{T},options::AbstractOptions;
    remaining=something(options.max_evals,Inf),deadline_ns=Inf) where {T}
    time_ns()<deadline_ns && _ordinary_seed_problem(dataset,options) || return nothing,0.
    1<=dataset.nfeatures<=6 && dataset.n>=96 || return nothing,0.
    bin,un=options.operators.binops,options.operators.unaops
    ops=(;add=findfirst(==(+),bin),multiply=findfirst(==(*),bin),inv=findfirst(==(/),bin),
        sin=findfirst(==(sin),un),cos=findfirst(==(cos),un),exp=findfirst(==(exp),un),
        sqrt=findfirst(f->f===sqrt||f===safe_sqrt,un),log=findfirst(f->f===log||f===safe_log,un))
    any(isnothing,(ops.add,ops.multiply)) && return nothing,0.
    trig=ops.sin===nothing ? :cos : :sin
    links=filter(op->getproperty(ops,op)!==nothing,(trig,:exp,:sqrt,:log,:inv))
    length(links)>=2 || return nothing,0.
    n=min(160,dataset.n)
    nf=3n÷4
    rows=round.(Int,range(1,dataset.n;length=n))
    train,check=rows[1:nf],rows[nf+1:end]
    X=Matrix{Float64}(transpose(dataset.X[:,train]))
    y=Float64.(dataset.y[train])
    mid,amp=mean(y),std(y;corrected=false)
    isfinite(amp) && amp>0 && all(isfinite,X) || return nothing,0.
    scales=max.(vec(maximum(abs,X;dims=1)),1e-12)
    X./=transpose(scales)
    y.=(y.-mid)./amp
    used=Ref(0.)
    function charge(len=nf)
        cost=len/dataset.n
        used[]+cost+1<=remaining && time_ns()<deadline_ns || throw(LinkSeedBudgetExhausted())
        used[]+=cost
    end
    best=nothing
    bestsize=typemax(Int)
    try
        for phase in _composition_phases(X,y,charge;include_squares=true)
            Q,target,shallow=_composition_shortlist(phase,y,links,charge)
            function admit(initial)
                fit=_composition_fit(phase.z,Q,target,initial.shape,initial.p,140,charge)
                tolerance=max(2e-9,32eps(T))
                (fit===nothing || fit.loss>tolerance^2) && return
                w=qr(hcat(phase.B,fit.v),ColumnNorm())\y
                tree=_composition_tree(dataset,options,ops,phase,scales,fit,w,mid,amp;
                    links=_deep_links(fit.shape))
                tree===nothing && return
                expr=create_expression(tree,options,dataset)
                size=compute_complexity(expr,options)
                size<bestsize && check_constraints(expr,dataset,options,options.maxsize,size) || return
                charge(length(check))
                v,ok=eval_tree_array(expr,dataset.X[:,check],options)
                ok && maximum(abs,v-dataset.y[check])<tolerance*amp || return
                candidate,used[]=_score_initial_seed(dataset,options,tree,size,used[])
                if candidate!==nothing
                    best,bestsize=candidate,size
                end
            end
            if phase.i==phase.j
                foreach(admit,shallow)
                best===nothing || return best,used[]
            end
            for initial in _deep_composition_starts(phase.z,Q,target,links,shallow,charge)
                best!==nothing && initial.loss>1e-12 && break
                admit(initial)
            end
        end
    catch error
        error isa LinkSeedBudgetExhausted || rethrow()
    end
    return best,used[]
end
