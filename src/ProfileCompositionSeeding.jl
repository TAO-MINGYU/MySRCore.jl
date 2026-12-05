# Included in PopulationSeedingModule.
using DynamicExpressions: eval_tree_array
using LinearAlgebra: dot, norm
using ..CoreModule.OperatorsModule: plus, mult, sub

# The training half sets three cut points and four means. Compare predictions
# on the opposite half with the constant prediction from that same training half.
function direction_gain(u,y,train,check)
    order=sort(u[train]); n=length(order)
    cuts=[order[cld(k*n,4)] for k in 1:3]
    totals=zeros(4); counts=zeros(Int,4); center=mean(y[train])
    for i in train
        b=searchsortedfirst(cuts,u[i])
        totals[b]+=y[i]; counts[b]+=1
    end
    means=[counts[b]>0 ? totals[b]/counts[b] : center for b in 1:4]
    baseline=sum(i -> abs2(y[i]-center),check)
    baseline>0 || return 0.0
    return 1-sum(i -> abs2(y[i]-means[searchsortedfirst(cuts,u[i])]),check)/baseline
end

function direction_atoms!(atoms,start,cols,leaves,X,y,dataset,o,cap,preview)
    limit=min(16,length(atoms)-start)
    created=Set{Tuple}()
    preview["direction_pairs_tested"]=0
    preview["directions_added"]=0
    preview["direction_atoms_added"]=0
    preview["direction_atoms_finite"]=0
    (limit>0 && o.formula_type===:empirical && !isempty(o.operators.unaops)) || return created
    operations=findall(f -> f===(+) || f===plus || f===(-) || f===sub,o.operators.binops)
    odd=1:2:length(y); even=2:2:length(y)
    ranked=NamedTuple[]
    for (a,i) in enumerate(cols), b in (a+1):length(cols), op in operations
        f=o.operators.binops[op]
        u=f.(X[i,:],X[cols[b],:])
        all(isfinite,u) || continue
        preview["direction_pairs_tested"]+=1
        gain=min(direction_gain(u,y,odd,even),direction_gain(u,y,even,odd))
        gain>0 && push!(ranked,(;a,b,op,gain))
    end
    sort!(ranked;by=d -> -d.gain,alg=MergeSort)
    nf=max_features(dataset,o)
    known=Set{Tuple}(Tuple(_expression_tokens(n,o,nf)) for n in atoms)
    N=constructorof(o.node_type)
    additions=eltype(atoms)[]
    used=Set{Int}()
    # Use a small group of directions at a time, cycling unary operators
    # across that group. Only occupied tail positions are eligible to change.
    for group in Iterators.partition(eachindex(ranked),4), op in eachindex(o.operators.unaops), id in group
        length(additions)>=limit && break
        d=ranked[id]
        direction=N(;op=d.op,children=(leaves[d.a],leaves[d.b]))
        node=N(;op,children=(direction,))
        key=Tuple(_expression_tokens(node,o,nf))
        key in known && continue
        check_constraints(node,dataset,o,cap) || continue
        push!(additions,node); push!(known,key); push!(created,key); push!(used,id)
    end
    if !isempty(additions)
        resize!(atoms,length(atoms)-length(additions))
        append!(atoms,additions)
    end
    preview["directions_added"]=length(used)
    preview["direction_atoms_added"]=length(additions)
    return created
end

function residual_atoms(dataset,o,archive,raw_mask,rows,cap,mul,preview)
    X = dataset.X[:,rows]
    T = eltype(X)
    nf = max_features(dataset,o)
    allowed = hasproperty(o,:allowed_features) && o.allowed_features !== nothing ?
        collect(o.allowed_features) : collect(1:nf)
    raw = filter(i -> raw_mask[i],allowed)
    engineered = filter(i -> !raw_mask[i],allowed)
    # Reserve input positions for both routes when accepted AFE columns are available.
    fit = 1:2:length(rows)
    y = Float64.(dataset.y[rows[fit]])
    y .-= mean(y)
    function shortlist(cols,k)
        length(cols) <= k && return cols
        return first(sort(cols;by=i -> begin
            x = Float64.(X[i,fit]); x .-= mean(x)
            -abs(dot(x,y))/max(norm(x),eps())
        end,alg=MergeSort),k)
    end
    raw_cols = shortlist(raw,8-min(3,length(engineered)))
    cols = vcat(raw_cols,shortlist(engineered,8-length(raw_cols)))
    N = constructorof(o.node_type)
    leaves = [N(T;feature=i) for i in cols]
    products = [N(;op=mul,children=(leaves[i],leaves[j])) for i in eachindex(leaves) for j in i:length(leaves)]
    atoms = copy(leaves)
    # Admit up to eight short structures from the destination's existing archive.
    seen = Set{Tuple}(Tuple(_expression_tokens(n,o,nf)) for n in atoms)
    taken = 0
    for m in sort(collect(archive);by=_member_cost,alg=MergeSort)
        m.tree isa Expression || continue
        for n in get_tree(m.tree)
            t = Tuple(_expression_tokens(n,o,nf))
            2 <= length(t) <= min(cap,6) && any(x -> 2 <= x <= nf+1,t) || continue
            t in seen && continue
            push!(seen,t); push!(atoms,copy(n)); taken += 1
            break
        end
        taken >= 8 && break
    end
    append!(atoms,products)
    tail_start=min(96,length(atoms)+length(leaves)*length(o.operators.unaops))
    for base in Iterators.flatten((leaves,products)), op in eachindex(o.operators.unaops)
        length(atoms) >= 96 && break
        push!(atoms,N(;op,children=(base,)))
    end
    added = direction_atoms!(atoms,tail_start,cols,leaves,X,Float64.(dataset.y[rows]),dataset,o,cap,preview)
    valid = NamedTuple[]
    empty!(seen)
    for node in atoms
        t = Tuple(_expression_tokens(node,o,nf))
        t in seen && continue
        push!(seen,t)
        check_constraints(node,dataset,o,cap) || continue
        preview["atom_evaluations"] += 1
        values,ok = eval_tree_array(node,X,o)
        ok && all(isfinite,values) || continue
        v = Float64.(values)
        all(==(first(v)),v) && continue
        t in added && (preview["direction_atoms_finite"]+=1)
        features = Tuple(sort!(unique([x-1 for x in t if 2 <= x <= nf+1])))
        eng = any(i -> !raw_mask[i],features)
        topology = Tuple(2 <= x <= nf+1 ? 0 : x for x in t)
        push!(valid,(;node,v,features,eng,topology))
    end
    return valid
end

# Sufficient statistics for fitting both terms with an intercept. A single
# matrix product supplies all pairwise inner products for one set of rows.
function projection_stats(X,y)
    mu = vec(mean(X;dims=1)); ym = mean(y)
    centered = X .- transpose(mu); target = y .- ym
    return (;mu,ym,n=length(y),gram=transpose(centered)*centered,
        signal=transpose(centered)*target,energy=dot(target,target))
end

function joint_projection(s,i,j)
    u,v,c = s.gram[i,i],s.gram[j,j],s.gram[i,j]
    det = u*v-c*c
    det > 0.10*u*v || return nothing
    a = (v*s.signal[i]-c*s.signal[j])/det
    b = (u*s.signal[j]-c*s.signal[i])/det
    return (a,b)
end

function fold_gain(train,check,i,j,weights)
    a,b = weights
    offset = train.ym-check.ym + a*(check.mu[i]-train.mu[i])+b*(check.mu[j]-train.mu[j])
    gain = 2*(a*check.signal[i]+b*check.signal[j]) -
        a*a*check.gram[i,i]-2*a*b*check.gram[i,j]-b*b*check.gram[j,j]-check.n*offset^2
    return gain/max(eps(),check.energy)
end

# Read existing AFE columns directly. Fixed unit slopes are refitted as constraints
# on the other coefficients, enabling compact ordinary trees under a small seed cap.
function afe_leaf_readout(valid,y,reference_error,dataset,o,cap,add,mul)
    leaves = filter(a -> a.node.degree==0 && !a.node.constant,valid)
    length(leaves)>=3 && any(a -> a.eng,leaves) || return nothing
    X = hcat((a.v for a in leaves)...)
    odd,even = 1:2:length(y),2:2:length(y)
    halves = (odd,even)
    baseline = collect(reference_error)
    # Compare against every two-column linear fit with an intercept on the same rows.
    for j in 2:length(leaves), i in 1:j-1
        design = hcat(X[:,i],X[:,j],ones(length(y)))
        for h in 1:2
            train,check = halves[h],halves[3-h]
            weights = design[train,:] \ y[train]
            baseline[h] = min(baseline[h],sum(abs2,y[check]-design[check,:]*weights))
        end
    end
    T=eltype(dataset.X); N=constructorof(o.node_type)
    function tree(ids,weights,bias)
        terms = [isone(w) ? copy(leaves[id].node) :
            N(;op=mul,children=(N(T;val=w),copy(leaves[id].node))) for (id,w) in zip(ids,weights)]
        root = reduce((a,b)->N(;op=add,children=(a,b)),terms)
        return iszero(bias) ? root : N(;op=add,children=(root,N(T;val=bias)))
    end
    triples=NamedTuple[]
    for k in 3:length(leaves), j in 2:k-1, i in 1:j-1
        ids=[i,j,k]
        any(id -> leaves[id].eng,ids) || continue
        design=hcat(X[:,ids],ones(length(y)))
        error=sum(sum(abs2,y[halves[3-h]]-design[halves[3-h],:]*
            (design[halves[h],:] \ y[halves[h]])) for h in 1:2)
        isfinite(error) && push!(triples,(;ids,error))
    end
    sort!(triples;by=p -> p.error,alg=MergeSort)
    best=nothing; best_gain=0.0
    for triple in Iterators.take(triples,4)
        ids=triple.ids
        for mask in 0:7, intercept in (true,false)
            free = [t for t in 1:3 if !iszero(mask & (1<<(t-1)))]
            fixed = setdiff(1:3,free)
            isempty(free) && !intercept && continue
            template=ones(T,3); template[free].=T(0.5)
            check_constraints(tree(ids,template,intercept ? T(0.5) : zero(T)),dataset,o,cap) || continue
            target = y - vec(sum(X[:,ids[fixed]];dims=2))
            design = X[:,ids[free]]
            intercept && (design=hcat(design,ones(length(y))))
            gain=0.0
            for h in 1:2
                train,check = halves[h],halves[3-h]
                w=design[train,:] \ target[train]
                error=sum(abs2,target[check]-design[check,:]*w)
                improvement=(baseline[h]-error)/max(eps(),sum(abs2,y[check].-mean(y[check])))
                if !(improvement>sqrt(eps(T)))
                    gain=-Inf
                    break
                end
                gain+=improvement/2
            end
            gain>best_gain || continue
            w=design \ target; weights=ones(T,3); weights[free]=T.(w[1:length(free)])
            bias=intercept ? T(last(w)) : zero(T)
            all(isfinite,weights) && all(!iszero,weights) && isfinite(bias) || continue
            node=tree(ids,weights,bias)
            check_constraints(node,dataset,o,cap) || continue
            names=[string_tree(leaves[id].node,o;variable_names=dataset.variable_names,pretty=false) for id in ids]
            coeff=collect(weights)
            if !iszero(bias)
                push!(names,"1"); push!(coeff,bias)
            end
            best=(;expr=create_expression(node,o,dataset),kind="afe_readout",engineered=true,
                atoms=names,coefficients=coeff,gain)
            best_gain=gain
        end
    end
    return best
end

# This is split-sample agreement, not a refit: each wrapped native prediction
# must beat both its unmodified parent and the single it would replace.
function unary_finalist!(out,limit,dataset,o,y,cap,preview,predictions)
    preview["wrapper_parents_with_room"]=0
    preview["wrapper_legal"]=0
    preview["wrapper_both_halves"]=0
    preview["wrapper_selected"]=0
    preview["wrapper_scalar_evaluations"]=0
    length(out)==limit && last(out).kind=="anchor" || return
    enabled=findall(f -> f in (sin,cos,tan,tanh,sinh,cosh,exp,atan,asinh,abs),o.operators.unaops)
    unary=Iterators.take(enabled,4)
    isempty(unary) && return
    halves=(1:2:length(y),2:2:length(y))
    errors(v)=map(h -> sum(i -> abs2(y[i]-v[i]),h),halves)
    anchor_error=errors(last(predictions))
    best=nothing; best_gain=0.0
    used=Set{Bool}()
    N=constructorof(o.node_type)
    for (parent,parent_prediction) in zip(out,predictions)
        parent.kind=="sum" && !(parent.engineered in used) || continue
        root=get_tree(parent.expr)
        baseline=min.(errors(parent_prediction),anchor_error)
        for op in unary
            tree=N(;op,children=(copy(root),))
            compute_complexity(tree,o)<=cap || continue
            if parent.engineered ∉ used
                push!(used,parent.engineered)
                preview["wrapper_parents_with_room"]+=1
            end
            check_constraints(tree,dataset,o,cap) || continue
            preview["wrapper_legal"]+=1
            values=o.operators.unaops[op].(parent_prediction)
            preview["wrapper_scalar_evaluations"]+=length(values)
            all(isfinite,values) || continue
            loss=errors(values)
            gain=minimum((baseline[h]-loss[h])/max(eps(),baseline[h]) for h in 1:2)
            gain>0 && isfinite(gain) || continue
            preview["wrapper_both_halves"]+=1
            if gain>best_gain
                best_gain=gain
                best=(;expr=create_expression(tree,o,dataset),kind="unary_wrapper",
                    engineered=parent.engineered,atoms=[string_tree(root,o;
                        variable_names=dataset.variable_names,pretty=false)],coefficients=[1],gain)
            end
        end
    end
    if !isnothing(best)
        out[end]=best
        preview["wrapper_selected"]=1
    end
    return
end

# An affine copy has no independent prediction direction. Use a residual norm,
# rather than a near-unit correlation cutoff, so close but distinct trees survive.
function affine_copy(x,reference,T)
    u=x.-mean(x); v=reference.-mean(reference)
    nv=norm(v); nu=norm(u)
    nu>0 && nv>0 || return nu==nv
    scale=dot(u,v)/(nv*nv)
    return norm(u.-scale.*v)<=32*eps(T)*nu
end

function joint_fifth!(out,ranked,valid,full,dataset,o,rows,cap,add,mul,values,preview)
    preview["joint_fifth_ranked"]=0
    preview["joint_fifth_legal"]=0
    preview["joint_fifth_equivalent"]=0
    preview["joint_fifth_selected"]=0
    preview["joint_ranked_destination"]=0
    length(out)>=5 && out[5].kind=="sum" || return
    role=out[5].engineered
    T=eltype(dataset.X); N=constructorof(o.node_type)
    queue=NamedTuple[]
    for p in ranked
        p.engineered==role || continue
        weights=joint_projection(full,p.i,p.j)
        isnothing(weights) && continue
        a,b=weights
        ca,cb=T.(weights)
        all(isfinite,(ca,cb)) && !iszero(ca) && !iszero(cb) || continue
        # With a fitted intercept, this is the residual SSE of the joint fit.
        error=full.energy-a*full.signal[p.i]-b*full.signal[p.j]
        isfinite(error) && push!(queue,(;p,ca,cb,error))
    end
    preview["joint_fifth_ranked"]=length(queue)
    retained=[Float64.(values[i]) for i in 1:4]
    if length(out)>=6
        if out[6].kind=="anchor"
            push!(retained,Float64.(values[6]))
        else
            # This is prediction of an already selected seed on preview rows only.
            v,ok=eval_tree_array(out[6].expr,dataset.X[:,rows],o)
            ok && all(isfinite,v) || return
            push!(retained,Float64.(v))
        end
    end
    term(c,n)=isone(c) ? copy(n) : N(;op=mul,children=(N(T;val=c),copy(n)))
    name(n)=string_tree(n,o;variable_names=dataset.variable_names,pretty=false)
    for entry in sort!(queue;by=q -> q.error,alg=MergeSort)
        p=entry.p; a,b=valid[p.i],valid[p.j]; ca,cb=entry.ca,entry.cb
        for (x,z) in ((ca,cb),(one(T),cb/ca),(ca/cb,one(T)))
            all(isfinite,(x,z)) && !iszero(x) && !iszero(z) || continue
            tree=N(;op=add,children=(term(x,a.node),term(z,b.node)))
            check_constraints(tree,dataset,o,cap) || continue
            prediction=Float64.(x.*T.(a.v) .+ z.*T.(b.v))
            all(isfinite,prediction) || continue
            preview["joint_fifth_legal"]+=1
            if any(r -> affine_copy(prediction,r,T),retained)
                preview["joint_fifth_equivalent"]+=1
                break
            end
            # If the incumbent already represents the best direction, keep its
            # native scaling, expression and original ordering untouched.
            affine_copy(prediction,Float64.(values[5]),T) && return
            destination = length(out)==6 && out[6].kind=="anchor" ? 6 : 5
            out[destination]=(;expr=create_expression(tree,o,dataset),kind="sum",engineered=role,
                atoms=[name(a.node),name(b.node)],coefficients=[x,z],gain=p.gain)
            values[destination]=T.(prediction)
            preview["joint_ranked_destination"]=destination
            preview["joint_fifth_selected"]=1
            return
        end
    end
end

# Fit the missing intercept in each half and test it on the opposite half.
# The cached values include the native coefficient scale and any ranked replacement.
function complete_sum_bias!(out,values,y,dataset,o,cap,add,preview)
    started=time_ns()
    preview["bias_sums_checked"]=0
    preview["bias_rows_checked"]=0
    preview["bias_both_halves"]=0
    preview["bias_selected"]=0
    T=eltype(dataset.X); N=constructorof(o.node_type)
    odd=1:2:length(y); even=2:2:length(y)
    for (i,p) in pairs(out)
        p.kind=="sum" || continue
        v=values[i]
        preview["bias_sums_checked"]+=1
        preview["bias_rows_checked"]+=length(v)
        residual=y.-v
        a=T(mean(residual[odd])); b=T(mean(residual[even]))
        isfinite(a) && isfinite(b) || continue
        improves(h,offset)=sum(j -> abs2(y[j]-(v[j]+offset)),h)<sum(j -> abs2(residual[j]),h)
        improves(even,a) && improves(odd,b) || continue
        preview["bias_both_halves"]+=1
        bias=T(mean(residual))
        isfinite(bias) && !iszero(bias) || continue
        tree=N(;op=add,children=(copy(get_tree(p.expr)),N(T;val=bias)))
        check_constraints(tree,dataset,o,cap) || continue
        out[i]=merge(p,(;expr=create_expression(tree,o,dataset),
            atoms=[p.atoms;"1"],coefficients=[p.coefficients;bias]))
        preview["bias_selected"]+=1
    end
    preview["bias_nanoseconds"]=Int(time_ns()-started)
    return
end

# New directions use one scaled argument under an active unary operator.
# Only one new atom per pair; the second term comes from the original dictionary.
function scaled_directions!(extra,original,valid,X,full,y,rows,dataset,o,cap,add,mul,limit,preview)
    limit>0 || return
    leaf_ids=findall(a -> a.node.degree==0 && !a.node.constant && !a.eng,valid)
    # Centered one-term explained energy, with dictionary order breaking ties.
    sort!(leaf_ids;by=i -> -abs(full.signal[i])/sqrt(full.gram[i,i]),alg=MergeSort)
    leaves=[valid[i].node for i in Iterators.take(leaf_ids,3)]
    unary=first(collect(eachindex(o.operators.unaops)),4)
    isempty(leaves) && return
    isempty(unary) && return
    T=eltype(dataset.X); N=constructorof(o.node_type)
    term(c,n)=isone(c) ? copy(n) : N(;op=mul,children=(N(T;val=c),copy(n)))
    new_atoms=typeof(first(leaves))[]
    columns=Vector{Float64}[]
    data=dataset.X[:,rows]
    for scale in T[0.5,2,-1], i in eachindex(leaves)
        x=leaves[i]
        arguments=[term(scale,x)]
        for j in eachindex(leaves)
            z=leaves[j]
            j != i && push!(arguments,N(;op=add,children=(copy(x),term(scale,z))))
            j>=i && push!(arguments,term(scale,N(;op=mul,children=(copy(x),copy(z)))))
        end
        for arg in arguments, op in unary
            tree=N(;op,children=(arg,))
            check_constraints(tree,dataset,o,cap) || continue
            preview["scaled_preview_evaluations"]+=1
            v,ok=eval_tree_array(tree,data,o)
            ok && all(isfinite,v) && !all(==(first(v)),v) || continue
            push!(new_atoms,tree); push!(columns,Float64.(v))
        end
    end
    isempty(columns) && return
    V=hcat(X,columns...)
    halves=(1:2:length(y),2:2:length(y))
    folds=map(h -> projection_stats(V[h,:],y[h]),halves)
    full=projection_stats(V,y)
    n=size(X,2)
    weights(s,i,j)=i==j ? (s.signal[j]/s.gram[j,j],0.0) : joint_projection(s,i,j)
    queue=NamedTuple[]
    for j in n+1:size(V,2), i in Iterators.flatten(((j,),1:n))
        preview["scaled_projections"]+=1
        a=weights(folds[1],i,j); b=weights(folds[2],i,j)
        (isnothing(a) || isnothing(b)) && continue
        gain=min(fold_gain(folds[1],folds[2],i,j,a),fold_gain(folds[2],folds[1],i,j,b))
        isfinite(gain) && gain>0 && push!(queue,(;i,j,gain))
    end
    refs=Vector{Float64}[]
    function direction(v)
        u=Float64.(v).-mean(v); magnitude=norm(u)
        return magnitude>0 && isfinite(magnitude) ? u./magnitude : nothing
    end
    for p in original
        preview["scaled_preview_evaluations"]+=1
        v,ok=eval_tree_array(p.expr,data,o)
        ok && all(isfinite,v) || continue
        u=direction(v); isnothing(u) || push!(refs,u)
    end
    name(node)=string_tree(node,o;variable_names=dataset.variable_names,pretty=false)
    for p in sort!(queue;by=q -> -q.gain,alg=MergeSort)
        i,j=p.i,p.j
        fitted=weights(full,i,j); isnothing(fitted) && continue
        a,b=T.(fitted)
        node=new_atoms[j-n]
        forms=i==j ? ((one(T),zero(T)),) : ((a,b),(one(T),b/a),(a/b,one(T)))
        for (u,v) in forms
            all(isfinite,(u,v)) && !iszero(u) && (i==j || !iszero(v)) || continue
            tree=i==j ? node : N(;op=add,children=(term(u,valid[i].node),term(v,node)))
            check_constraints(tree,dataset,o,cap) || continue
            pred=i==j ? V[:,j] : u.*T.(V[:,i]).+v.*T.(V[:,j])
            d=direction(pred)
            isnothing(d) && break
            any(r -> abs(dot(r,d))>0.999,refs) && break
            push!(refs,d)
            push!(extra,(;expr=create_expression(tree,o,dataset),kind="scaled_direction",engineered=false,
                atoms=i==j ? [name(node)] : [name(valid[i].node),name(node)],
                coefficients=i==j ? [u] : [u,v],gain=p.gain))
            break
        end
        length(extra)>=limit && break
    end
end

function composed_proposals(dataset,o,limit,preview;archive=(),raw_mask=trues(max_features(dataset,o)),
                            extra=nothing,extra_limit=3)
    out = NamedTuple[]
    T = eltype(dataset.X)
    (limit > 0 && o.formula_type === :empirical && T <: Union{Float32,Float64} &&
        o.expression_type === Expression && o.node_type <: Node && dataset.weights === nothing &&
        dataset.y !== nothing && dataset.n >= 8 && exponent_policy(o) === nothing &&
        o.loss_function === nothing && o.loss_function_expression === nothing &&
        o.uncertainty_mode === :none && (o.loss_preset === :l2 ||
            (o.loss_preset === :default && o.elementwise_loss isa L2DistLoss))) || return out
    add = findfirst(f -> f === (+) || f === plus,o.operators.binops)
    mul = findfirst(f -> f === (*) || f === mult,o.operators.binops)
    (add === nothing || mul === nothing) && return out
    cap = min(o.maxsize,o.rnn_gpsr_maxsize)
    rows = round.(Int,range(1,dataset.n;length=min(128,dataset.n)))
    y = Float64.(dataset.y[rows])
    all(isfinite,y) && !all(==(first(y)),y) || return out
    preview["rows"] = length(rows)
    valid = residual_atoms(dataset,o,archive,raw_mask,rows,cap,mul,preview)
    isempty(valid) && return out
    X = hcat((a.v for a in valid)...)
    odd = 1:2:length(y); even = 2:2:length(y)
    folds = (projection_stats(X[odd,:],y[odd]),projection_stats(X[even,:],y[even]))
    full = projection_stats(X,y)
    ranked = NamedTuple[]
    for j in 2:length(valid), i in 1:j-1
        preview["pair_projections"] += 1
        ab = joint_projection(folds[1],i,j); ba = joint_projection(folds[2],i,j)
        (isnothing(ab) || isnothing(ba)) && continue
        g1 = fold_gain(folds[1],folds[2],i,j,ab); g2 = fold_gain(folds[2],folds[1],i,j,ba)
        min(g1,g2) > 0 && isfinite(g1+g2) || continue
        push!(ranked,(;i,j,gain=(g1+g2)/2,engineered=valid[i].eng||valid[j].eng))
    end
    sort!(ranked;by=p -> -p.gain,alg=MergeSort)
    predictions = Vector{Float64}[]
    emitted_values = Vector{T}[]
    function emit(node,v,kind,engineered,atoms,coefficients,gain;near_duplicate=0.999)
        u = v .- mean(v); nv=norm(u)
        isfinite(nv) && nv>0 || return false
        u ./= nv
        any(p -> abs(dot(p,u))>near_duplicate,predictions) && return false
        push!(predictions,u)
        push!(emitted_values,T.(v))
        push!(out,(;expr=create_expression(node,o,dataset),kind,engineered,atoms,coefficients,gain))
        return true
    end
    N = constructorof(o.node_type)
    term(c,n) = isone(c) ? copy(n) : N(;op=mul,children=(N(T;val=c),copy(n)))
    name(n) = string_tree(n,o;variable_names=dataset.variable_names,pretty=false)
    footprints = Set{Tuple}()
    engineered_error = [Inf,Inf]
    primary_footprint = nothing
    primary_topologies = Set{Tuple}()
    # One alternative uses unpenalized held-out gain, another discounts each
    # atom node by one preview observation. Both must differ in operator topology.
    compact = sort(ranked;by=p -> -p.gain +
        (length(valid[p.i].topology)+length(valid[p.j].topology))/length(rows),alg=MergeSort)
    for pass in (:raw,:engineered,:same_gain,:distinct,:same_compact,:any)
        queue = pass === :same_compact ? compact : ranked
        same = pass in (:same_gain,:same_compact)
        for pair in queue
            length(out) >= max(1,limit-1) && break
            pass === :raw && pair.engineered && continue
            pass === :engineered && !pair.engineered && continue
            a,b = valid[pair.i],valid[pair.j]
            foot = Tuple(sort!(unique([a.features...;b.features...])))
            topology = minmax(a.topology,b.topology)
            same && (foot != primary_footprint || topology in primary_topologies) && continue
            pass === :distinct && foot in footprints && continue
            weights = joint_projection(full,pair.i,pair.j)
            isnothing(weights) && continue
            ca,cb = T.(weights)
            all(isfinite,(ca,cb)) && !iszero(ca) && !iszero(cb) || continue
            anchor = abs(ca)>=abs(cb) ? ca : cb
            accepted = false
            for (x,z) in ((ca,cb),(ca/anchor,cb/anchor))
                node = N(;op=add,children=(term(x,a.node),term(z,b.node)))
                check_constraints(node,dataset,o,cap) || continue
                accepted = emit(node,x.*a.v .+ z.*b.v,"sum",pair.engineered,
                    [name(a.node),name(b.node)],[x,z],pair.gain;
                    near_duplicate=same ? 1-1e-12 : 0.999)
                if accepted && T!==Float64
                    emitted_values[end] .= x .* T.(a.v) .+ z .* T.(b.v)
                end
                if accepted && pair.engineered
                    residual = y .- x.*a.v .- z.*b.v
                    engineered_error .= min.(engineered_error,(sum(abs2,residual[even]),sum(abs2,residual[odd])))
                end
                break
            end
            accepted || continue
            push!(footprints,foot)
            isnothing(primary_footprint) && (primary_footprint = foot)
            foot == primary_footprint && push!(primary_topologies,topology)
            pass !== :any && break
        end
    end
    if length(out)==limit-1 && any(a -> a.eng,valid)
        readout = afe_leaf_readout(valid,y,engineered_error,dataset,o,cap,add,mul)
        readout === nothing || push!(out,readout)
    end
    # Keep one or more single atoms only when they generalize across both halves.
    singles = NamedTuple[]
    for i in eachindex(valid)
        a,b = folds
        a.gram[i,i]>0 && b.gram[i,i]>0 || continue
        g1=fold_gain(a,b,i,i,(a.signal[i]/a.gram[i,i],0.0))
        g2=fold_gain(b,a,i,i,(b.signal[i]/b.gram[i,i],0.0))
        min(g1,g2)>0 && isfinite(g1+g2) && push!(singles,(;i,gain=(g1+g2)/2))
    end
    for single in sort!(singles;by=s -> -s.gain,alg=MergeSort)
        length(out)>=limit && break
        a=valid[single.i]
        emit(copy(a.node),a.v,"anchor",a.eng,[name(a.node)],[one(T)],single.gain)
    end
    unary_finalist!(out,limit,dataset,o,y,cap,preview,emitted_values)
    joint_fifth!(out,ranked,valid,full,dataset,o,rows,cap,add,mul,emitted_values,preview)
    complete_sum_bias!(out,emitted_values,y,dataset,o,cap,add,preview)
    if extra!==nothing && all(raw_mask)
        preview["scaled_preview_evaluations"]=0
        preview["scaled_projections"]=0
        scaled_directions!(extra,out,valid,X,full,y,rows,dataset,o,cap,add,mul,min(3,extra_limit),preview)
    end
    return out
end
