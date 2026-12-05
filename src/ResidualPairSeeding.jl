using LinearAlgebra: Diagonal, diag

struct ResidualBranch
    term::RecursiveProjectionTerm
    p::Vector{Float64}
    carriers::Vector{Int}
end

function _pair_dictionary(P,primitive,d,ops)
    atoms = ResidualBranch[]
    function propose(t,p)
        used = primitive[t.a]
        other = [i for i in 1:d if i ∉ used && (t.b==0 || i ∉ primitive[t.b])]
        push!(atoms,ResidualBranch(t,p,other))
    end
    for i in axes(P,2), op in (:sin,:cos,:exp,:log,:sqrt,:inv)
        getproperty(ops,op)===nothing && continue
        lo,hi = extrema(view(P,:,i))
        k = 2/max(0.01,hi-lo)
        slopes = op in (:sin,:cos) ? (0.8k,2k,3.3k) : (-k,k)
        for slope in slopes
            c = op in (:log,:sqrt,:inv) ? 0.6-min(slope*lo,slope*hi) : 0.
            propose(RecursiveProjectionTerm(:single,op,:none,i),[slope,c])
        end
    end
    for i in 1:d,j in (i+1):d,op in (:sin,:cos,:exp),sign in (-1.,1.)
        getproperty(ops,op)===nothing && continue
        propose(RecursiveProjectionTerm(:phase,op,:none,i,j),[1.,0.,sign])
    end
    return atoms
end

_pair_complement(Q,Z) = Z-Q*(Q'*Z)

function _pair_refine(P,X,Q,y,branches,steps,charge)
    n = length(y)
    carriers = [hcat(ones(n),X[:,b.carriers]) for b in branches]
    masks = [_conditional_free(b.term,b.p) for b in branches]
    stops = cumsum(length.(masks))
    slices = [(k-length(m)+1):k for (k,m) in zip(stops,masks)]
    p = reduce(vcat,[b.p[m] for (b,m) in zip(branches,masks)])
    function profile(p)
        charge()
        H = Vector{Float64}[]
        parts = Matrix{Float64}[]
        parsed = Vector{Float64}[]
        for (b,m,s) in zip(branches,masks,slices)
            θ = copy(b.p)
            θ[m] = p[s]
            h,D = _short_column(P,b.term,θ;derivatives=true)
            _valid_conditional(h) && all(i->_valid_conditional(D[i]),m) || return nothing
            push!(H,h)
            push!(parts,hcat((D[i] for i in m)...))
            push!(parsed,θ)
        end
        cols = hcat((C.*h for (C,h) in zip(carriers,H))...)
        length(H)==2 && (cols = hcat(cols,H[1].*H[2]))
        Z = _pair_complement(Q,cols)
        F = qr(Z,ColumnNorm())
        w = F \ y
        r = Z*w-y
        J = zeros(n,length(p))
        start = 1
        for (i,(C,G,s)) in enumerate(zip(carriers,parts,slices))
            stop = start+size(C,2)-1
            gain = C*w[start:stop]
            length(H)==2 && (gain .+= w[end].*H[3-i])
            J[:,s] = G.*gain
            start = stop+1
        end
        J = _pair_complement(Q,J)
        J -= Z*(F \ J)
        return (; loss=mean(abs2,r),r,J,w,cols,H,parsed)
    end
    cur = profile(p)
    cur===nothing && return nothing
    λ = 1e-3
    for _ in 1:steps
        cur.loss < 1e-28 && break
        G = cur.J'*cur.J
        δ = (G+Diagonal(λ.*(diag(G).+1e-14))) \ (cur.J'*cur.r)
        p1 = p-δ
        trial = all(v->abs(v)<40,p1) ? profile(p1) : nothing
        if trial!==nothing && trial.loss < cur.loss
            p,cur = p1,trial
            λ = max(1e-12,0.3λ)
        else
            λ *= 5
            λ>1e11 && break
        end
    end
    return (; cur.loss,cur.r,cur.w,cur.cols,cur.H,
        branches=[ResidualBranch(b.term,θ,b.carriers) for (b,θ) in zip(branches,cur.parsed)])
end

function _rank_pair_partners(B,X,Q,h,r)
    H = _pair_complement(Q,B)
    u = max.(1e-20,vec(sum(abs2,H;dims=1)))
    a = H'*r
    solo = a.^2 ./ u
    gain = copy(solo)
    for modulator in (h,eachcol(X)...)
        V = _pair_complement(Q,B.*modulator)
        v = vec(sum(abs2,V;dims=1))
        uv = vec(sum(H.*V;dims=1))
        b = V'*r
        gain = max.(gain,solo+(b.-a.*uv./u).^2 ./max.(1e-20,v.-uv.^2 ./u))
    end
    return gain
end

function _pair_candidates(P,X,A,Q,y,atoms,charge)
    charge(length(y)*length(atoms))
    B = hcat((first(_short_column(P,b.term,b.p)) for b in atoms)...)
    valid = findall(_valid_conditional,eachcol(B))
    B,atoms = B[:,valid],atoms[valid]
    scores = map(eachindex(atoms)) do i
        charge()
        Z = _pair_complement(Q,hcat(ones(length(y)),X[:,atoms[i].carriers]).*view(B,:,i))
        return mean(abs2,Z*(qr(Z,ColumnNorm()) \ y)-y)
    end
    singles = NamedTuple[]
    seen = Set{Tuple{Symbol,Int,Int}}()
    quota = Dict{Tuple{Symbol,Bool},Int}()
    for i in sortperm(scores)
        b = atoms[i]
        t = b.term
        key = (t.op,t.a,t.b)
        group = (t.op,t.b!=0)
        key in seen && continue
        n = get(quota,group,0)
        n>=5 && continue
        push!(seen,key)
        quota[group]=n+1
        fit = _pair_refine(P,X,Q,y,[b],25,charge)
        fit===nothing || push!(singles,fit)
        length(singles)>=35 && break
    end
    sort!(singles;by=f->f.loss)
    pairs = NamedTuple[]
    parents = first(singles,min(10,length(singles)))
    # A two-input phase can approximate a one-input phase closely. Reserve
    # a simple parent for each active link so its full modulation is visible.
    seenlinks = Set{Symbol}()
    for f in singles
        t = only(f.branches).term
        t.kind===:single && t.a<=size(X,2) && !(t.op in seenlinks) || continue
        push!(seenlinks,t.op)
        f in parents || push!(parents,f)
    end
    for f in parents
        Q1 = qr(hcat(A,f.cols),ColumnNorm())
        q = Matrix(Q1.Q)[:,1:rank(Q1.R)]
        charge(length(y)*size(B,2))
        gain = _rank_pair_partners(B,X,q,only(f.H),f.r)
        firstb = only(f.branches)
        chosen = Set{Tuple{Symbol,Int,Int}}()
        ops = Set{Symbol}()
        for i in sortperm(gain;rev=true)
            t = atoms[i].term
            key = (t.op,t.a,t.b)
            (key in chosen || key==(firstb.term.op,firstb.term.a,firstb.term.b)) && continue
            length(chosen)>=8 && t.op in ops && continue
            push!(chosen,key)
            push!(ops,t.op)
            fit = _pair_refine(P,X,Q,y,[firstb,atoms[i]],23,charge)
            fit===nothing || push!(pairs,fit)
            length(chosen)>=12 && break
        end
    end
    sort!(pairs;by=f->f.loss)
    return [first(singles,min(5,length(singles)));first(pairs,min(12,length(pairs)))]
end

function _residual_pair_tree(dataset::Dataset{T},options,ops,primitive,scales,fit,background,mid,amp;
    compact_quadrature=false) where {T}
    node = constructorof(options.node_type)
    val(c) = node(;val=T(c))
    var(i) = node(T;feature=i)
    mul(a,b) = node(;op=ops.multiply,l=a,r=b)
    add(a,b) = a===nothing ? b : b===nothing ? a : node(;op=ops.add,l=a,r=b)
    tol= max(1e-9,8eps(T))
    scale(v,t) = abs(v)<=tol || t===nothing ? nothing : abs(v-1)<tol ? t : mul(val(v),t)
    shift(t,v) = abs(v)<=tol ? t : add(t,val(v))
    function atom(j)
        a,b = primitive[j]
        return b==0 ? var(a) : mul(var(a),var(b))
    end
    physical(j) = prod(scales[i] for i in primitive[j] if i!=0)
    function link(branch)
        t,p = branch.term,branch.p
        k,c = p[1]/physical(t.a),p[2]
        k2 = t.b==0 ? 0. : p[3]/physical(t.b)
        # A fit can set either direction of a two-input phase to zero.
        z = scale(k,atom(t.a))
        t.b==0 || (z = add(z,scale(k2,atom(t.b))))
        z===nothing && return nothing,0.,0.
        if t.op===:exp
            return node(;op=ops.exp,l=z),0.,exp(c)
        elseif t.op in (:sin,:cos)
            out = 1.
            if k < -tol || (abs(k)<=tol && k2<0.)
                z = scale(-k,atom(t.a))
                t.b==0 || (z=add(z,scale(-k2,atom(t.b))))
                c = -c
                t.op===:sin && (out=-1.)
            end
            angle = rem2pi(c,RoundNearest)
            turns = round(Int,angle/π)
            phase = angle-turns*π
            gain = isodd(turns) ? -out : out
            op = getproperty(ops,t.op)
            if compact_quadrature && abs(abs(phase)-π/2)<=tol
                alternate = t.op===:sin ? ops.cos : ops.sin
                if alternate!==nothing
                    gain *= t.op===:sin ? sign(phase) : -sign(phase)
                    op,phase = alternate,0.
                end
            end
            return node(;op,l=shift(z,phase)),0.,gain
        end
        factor = abs(k)
        arg = shift(scale(sign(k),atom(t.a)),c/factor)
        expr = t.op===:inv ? node(;op=ops.inv,l=val(1),r=arg) :
            node(;op=getproperty(ops,t.op),l=arg)
        return expr,t.op===:log ? log(factor) : 0.,
            t.op===:sqrt ? sqrt(factor) : t.op===:inv ? inv(factor) : 1.
    end
    parts = link.(fit.branches)
    polys = copy(background)
    amplitudes = Vector{Float64}[]
    w = fit.w
    cursor = 1
    for (b,(_,offset,gain)) in zip(fit.branches,parts)
        coefficients = w[cursor:(cursor+length(b.carriers))]
        cursor += length(coefficients)
        polys[1] += offset*coefficients[1]
        polys[1 .+ b.carriers] .+= offset.*coefficients[2:end]
        push!(amplitudes,coefficients.*gain)
    end
    interaction = length(parts)==2 ? w[end] : 0.
    if length(parts)==2
        (_,off1,g1),(_,off2,g2)=parts
        polys[1] += interaction*off1*off2
        amplitudes[1][1] += interaction*g1*off2
        amplitudes[2][1] += interaction*g2*off1
        interaction *= g1*g2
    end
    tree = nothing
    for j in eachindex(primitive)
        abs(polys[j+1])<=tol && continue
        tree = add(tree,scale(amp*polys[j+1]/physical(j),atom(j)))
    end
    for (b,(h,_,_),w) in zip(fit.branches,parts,amplitudes)
        h===nothing && continue
        # One coefficient multiplying h can reach h directly.
        coeff = nothing
        for (j,k) in zip(b.carriers,w[2:end])
            abs(k)<=tol && continue
            coeff = add(coeff,scale(amp*k/scales[j],var(j)))
        end
        scaled = coeff===nothing ? scale(amp*w[1],h) : mul(shift(coeff,amp*w[1]),h)
        tree = add(tree,scaled)
    end
    if abs(interaction)>tol && all(q->q[1]!==nothing,parts)
        tree = add(tree,scale(amp*interaction,mul(copy(parts[1][1]),copy(parts[2][1]))))
    end
    return shift(tree,mid+amp*polys[1])
end

function residual_pair_seed(dataset::Dataset{T},options::AbstractOptions;
    remaining=something(options.max_evals,Inf), deadline_ns=Inf) where {T}
    time_ns() < deadline_ns || return nothing,0.0
    _ordinary_seed_problem(dataset,options) || return nothing,0.
    1<=dataset.nfeatures<=6 && dataset.n>=96 || return nothing,0.
    bin,una = options.operators.binops,options.operators.unaops
    ops = (; add=findfirst(==(+),bin),multiply=findfirst(==(*),bin),inv=findfirst(==(/),bin),
        sin=findfirst(==(sin),una),cos=findfirst(==(cos),una),exp=findfirst(==(exp),una),
        log=findfirst(f->f===log||f===safe_log,una),sqrt=findfirst(f->f===sqrt||f===safe_sqrt,una))
    any(isnothing,(ops.add,ops.multiply)) && return nothing,0.
    all(isnothing,(ops.inv,ops.sin,ops.cos,ops.exp,ops.log,ops.sqrt)) && return nothing,0.
    n = min(dataset.n,160)
    nf = 3n÷4
    rows = round.(Int,range(1,dataset.n;length=n))
    train,hold = rows[1:nf],rows[nf+1:end]
    X = Matrix{Float64}(transpose(dataset.X[:,train]))
    target = Float64.(dataset.y[train])
    mid,amp = mean(target),std(target;corrected=false)
    all(isfinite,X) && isfinite(amp) && amp>0 || return nothing,0.
    target = (target.-mid)./amp
    scales = max.(vec(maximum(abs,X;dims=1)),1e-12)
    X ./= transpose(scales)
    d = size(X,2)
    primitive = [(i,0) for i in 1:d]
    append!(primitive,[(i,j) for i in 1:d for j in i:d])
    P = hcat(X,(X[:,i].*X[:,j] for (i,j) in primitive[d+1:end])...)
    A = hcat(ones(nf),P)
    F = qr(A,ColumnNorm())
    Q = Matrix(F.Q)[:,1:rank(F.R)]
    y = _pair_complement(Q,target)
    used = Ref(0.)
    best = nothing
    bestsize = typemax(Int)
    function charge(len=nf)
        increment = len/dataset.n
        used[]+increment+1<=remaining && time_ns() < deadline_ns || throw(LinkSeedBudgetExhausted())
        used[] += increment
    end
    try
        charge()
        mean(abs2,y)>1e-18 || return nothing,used[]
        atoms = _pair_dictionary(P,primitive,d,ops)
        for start in _pair_candidates(P,X,A,Q,y,atoms,charge)
            fit = _pair_refine(P,X,Q,y,start.branches,110,charge)
            tolerance = max(2e-9,32eps(T))
            (fit===nothing || fit.loss>tolerance^2) && continue
            bg = F \ (target-fit.cols*fit.w)
            tree = _residual_pair_tree(dataset,options,ops,primitive,scales,fit,bg,mid,amp)
            tree===nothing && continue
            expr = create_expression(tree,options,dataset)
            size = compute_complexity(expr,options)
            size<bestsize && check_constraints(expr,dataset,options,options.maxsize,size) || continue
            charge(length(hold))
            v,ok = eval_tree_array(expr,dataset.X[:,hold],options)
            ok && maximum(abs,v-dataset.y[hold])<tolerance*amp || continue
            member,used[] = _score_initial_seed(dataset,options,tree,size,used[])
            if member!==nothing
                best,bestsize=member,size
            end
        end
    catch e
        e isa LinkSeedBudgetExhausted || rethrow()
    end
    return best,used[]
end
