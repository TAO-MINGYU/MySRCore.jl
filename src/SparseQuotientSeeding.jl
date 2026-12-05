using LinearAlgebra: Diagonal, diag

struct QuotientSupport
    numerator::Vector{Int}
    denominator::Vector{Int}
    actual::Float64
    implicit::Float64
end

function _quotient_terms(d,primitive,ops)
    atoms = Union{ProjectionTerm,RecursiveProjectionTerm}[]
    for (idx,(i,j)) in enumerate(primitive)
        push!(atoms,ProjectionTerm(:id,idx,0,0,0.,0.))
        j==0 && continue
        for k in j:d
            push!(atoms,ProjectionTerm(:id,idx,0,k,0.,0.))
        end
    end
    for i in 1:d, op in (:sin,:cos,:exp,:log,:sqrt)
        getproperty(ops,op)===nothing && continue
        if op in (:log,:sqrt)
            for sign in (-1.,1.)
                push!(atoms,RecursiveProjectionTerm(:single,op,:none,i,0,0,sign))
            end
        else
            for k in (op===:exp ? (-1.,1.) : (0.85,2.3,3.8))
                push!(atoms,ProjectionTerm(op,i,0,0,k,0.))
            end
        end
    end
    return atoms
end

function _quotient_link_terms(d,primitive,ops)
    atoms = filter(t -> t.carrier==0,_quotient_terms(d,primitive,ops))
    links = filter(op -> getproperty(ops,op)!==nothing,(:exp,:log,:sqrt))
    for i in eachindex(primitive)
        if i>d
            for op in links, sign in (1.,-1.)
                push!(atoms,RecursiveProjectionTerm(:single,op,:none,i,0,0,sign))
            end
        end
        a,b = primitive[i]
        b==0 || a==b || continue
        for inner in links, outer in links
            inner===outer && continue
            push!(atoms,RecursiveProjectionTerm(:nested,inner,outer,i))
        end
    end
    return atoms
end

_quotient_family(t::ProjectionTerm) = (t.op,:none)
_quotient_family(t::RecursiveProjectionTerm) = (t.op,t.outer)

# For each denominator, profile its contribution and then rank numerator
# columns against the complementary residual in one matrix projection.
function _quotient_pairs(B,atoms,y,means,charge)
    proposals = QuotientSupport[]
    representatives = Dict{Tuple,QuotientSupport}()
    term_families = _quotient_family.(atoms)
    shapes = _shape.(atoms)
    for j in axes(B,2)
        den = B[:,j]
        F = qr(hcat(ones(length(y)),den,y.*(den.-means[j])), ColumnNorm())
        rank(F.R)==3 || continue
        Q = Matrix(F.Q)[:,1:3]
        target = y-Q*(Q'*y)
        charge(length(y)*size(B,2))
        C = B-Q*(Q'*B)
        gains = (C'*target).^2 ./ max.(1e-16,vec(sum(abs2,C;dims=1)))
        loss = mean(abs2,target)
        for i in Iterators.take(sortperm(gains;rev=true),8)
            shapes[i]==shapes[j] && continue
            fit = max(0.,loss-gains[i]/length(y))
            pair = QuotientSupport([i],[j],fit,fit)
            push!(proposals,pair)
            family = (term_families[i],term_families[j])
            previous = get(representatives,family,nothing)
            if previous===nothing || fit<previous.implicit
                representatives[family] = pair
            end
        end
    end
    sort!(proposals;by=p->(p.implicit,p.numerator,p.denominator))
    groups = sort!(collect(values(representatives));by=p->(p.implicit,p.numerator,p.denominator))
    return [first(proposals,min(32,length(proposals)));first(groups,min(48,length(groups)))]
end

function _quotient_design(B,R,y,N,D)
    A = hcat(ones(length(y)),B[:,N],B[:,D],R[:,D])
    return A,qr(A,ColumnNorm())
end

function _quotient_linear(B,R,y,N,D,means)
    A,F = _quotient_design(B,R,y,N,D)
    diagR = abs.(diag(F.R))
    minimum(diagR) > 1e-11*maximum(diagR) || return nothing
    w = F \ y
    n = 1+length(N)+length(D)
    den = 1 .+ (B[:,D].-transpose(means[D]))*w[n+1:end]
    prediction = (A[:,1:n]*view(w,1:n))./den
    all(isfinite,prediction) || return nothing
    return (mean(abs2,prediction-y),mean(abs2,A*w-y),w)
end

# A denominator atom can contribute to both sides, allowing a constant
# outside the fraction. Rank its two columns jointly against the residual.
function _quotient_beam(B,atoms,y,means,charge)
    R = -y .* (B .- transpose(means))
    shapes = _shape.(atoms)
    ids = [findfirst(==(s),shapes) for s in shapes]
    layers = Dict((0,0)=>[QuotientSupport(Int[],Int[],1.,1.)])
    final = QuotientSupport[]
    for _ in 1:5
        children = Dict{Tuple{Int,Int},Dict{Tuple{Tuple,Tuple},QuotientSupport}}()
        for key in sort!(collect(keys(layers))), current in layers[key]
            N,D = current.numerator,current.denominator
            _,F = _quotient_design(B,R,y,N,D)
            Q = Matrix(F.Q)
            residual = y-Q*(Q'*y)
            A = B-Q*(Q'*B)
            V = R-Q*(Q'*R)
            u = max.(vec(sum(abs2,A;dims=1)),1e-16)
            v = vec(sum(abs2,V;dims=1))
            cross = vec(sum(A.*V;dims=1))
            a,b = A'*residual,V'*residual
            g = a.^2 ./ u
            h = g + (b-a.*cross./u).^2 ./ max.(v-cross.^2 ./u,1e-16)
            used = ids[[N;D]]
            for (den,gains) in ((false,g),(true,h))
                (den ? length(D)>=2 : length(N)>=3) && continue
                count = 0
                for j in sortperm(gains;rev=true)
                    ids[j] in used && continue
                    N2 = den ? N : sort([N;j])
                    D2 = den ? sort([D;j]) : D
                    charge()
                    fit = _quotient_linear(B,R,y,N2,D2,means)
                    if fit !== nothing
                        score,imp,_ = fit
                        bucket = get!(() -> Dict{Tuple{Tuple,Tuple},QuotientSupport}(),
                            children,(length(N2),length(D2)))
                        shape = (Tuple(sort(ids[N2])),Tuple(sort(ids[D2])))
                        if !haskey(bucket,shape) || bucket[shape].actual>score
                            bucket[shape] = QuotientSupport(N2,D2,score,imp)
                        end
                    end
                    count += 1
                    count == 8 && break
                end
            end
        end
        empty!(layers)
        for key in sort!(collect(keys(children)))
            states = collect(values(children[key]))
            sort!(states;by=s->(s.actual,s.numerator,s.denominator))
            chosen = first(states,min(12,length(states)))
            !iszero(key[2]) && append!(final,first(chosen,min(8,length(chosen))))
            sort!(states;by=s->(s.implicit,s.numerator,s.denominator))
            for state in Iterators.take(states,3)
                state ∉ chosen && push!(chosen,state)
            end
            layers[key] = chosen
        end
    end
    sort!(final;by=s->(s.actual,length(s.numerator)+length(s.denominator),
        s.numerator,s.denominator))
    return first(final,min(64,length(final)))
end

function _quotient_partials(P,t,p)
    v,g = _short_column(P,t,p;derivatives=true)
    t.op===:id && return v,zeros(length(v),0)
    if t isa RecursiveProjectionTerm
        return v,hcat(g...)
    end
    firstcol = g .* view(P,:,t.a)
    return v,t.op===:exp ? reshape(firstcol,:,1) : hcat(firstcol,g)
end

function _refine_sparse_quotient(P,terms,num,means,y,charge; fixed_scales=false)
    initial = _initial_parameters.(terms)
    stops = cumsum(length.(initial))
    slices = [(k-length(p)+1):k for (k,p) in zip(stops,initial)]
    z = reduce(vcat,initial)
    free = if fixed_scales
        reduce(vcat, (first(s)-1 .+ (t isa RecursiveProjectionTerm ?
            _conditional_free(t,p) : eachindex(p)) for (t,p,s) in zip(terms,initial,slices)))
    else
        collect(eachindex(z))
    end
    m = length(terms)
    function profile(params)
        charge()
        values = [_quotient_partials(P,t,view(params,s)) for (t,s) in zip(terms,slices)]
        all(pair->all(isfinite,pair[1]) && all(isfinite,pair[2]),values) || return nothing
        V = hcat(first.(values)...)
        Vd = V[:,(num+1):m] .- transpose(means)
        design = hcat(ones(length(y)),V,-y.*Vd)
        F = qr(design,ColumnNorm())
        diagonal = abs.(diag(F.R))
        minimum(diagonal)>1e-11*maximum(diagonal) || return nothing
        w = F \ y
        r = design*w-y
        J = zeros(length(y),length(z))
        for (i,(_,dg)) in enumerate(values)
            isempty(slices[i]) && continue
            c = i<=num ? w[i+1] : w[i+1] .- y.*w[1+m+i-num]
            J[:,slices[i]] = c.*dg
        end
        J = J[:,free]
        J -= design*(F \ J)
        den = 1 .+ Vd*w[(m+2):end]
        return (; loss=mean(abs2,r),actual=mean(abs2,r./den),r,J,w)
    end
    cur = profile(z)
    cur===nothing && return nothing
    λ = 1e-3
    for _ in 1:(fixed_scales ? 110 : 56)
        (isempty(free) || (cur.loss<1e-27 && cur.actual<1e-25)) && break
        G = cur.J'*cur.J
        gradient = cur.J'*cur.r
        all(isfinite,G) && all(isfinite,gradient) || return nothing
        step = (G+Diagonal(λ.*(diag(G).+1e-14))) \ gradient
        z1 = copy(z)
        z1[free] .-= step
        trial = all(t->abs(t)<32,z1) ? profile(z1) : nothing
        if trial!==nothing && trial.loss < cur.loss
            z,cur = z1,trial
            λ = max(1e-12,λ*0.3)
        else
            λ *= 5
            λ>1e10 && break
        end
    end
    return cur.actual,cur.w,[z[s] for s in slices]
end

function _sparse_quotient_trees(dataset::Dataset{T},options,ops,primitive,scales,
    terms,params,num,means,w,amp) where {T}
    m = length(terms)
    ids = collect(eachindex(scales))
    ncoef,dcoef = w[2:(m+1)],w[(m+2):end]
    d0 = 1-dot(means,dcoef)
    factor = abs(d0)>1e-7*maximum(abs,w) ? d0 : dcoef[argmax(abs.(dcoef))]
    abs(factor)>1e-14 || return []
    tol = max(3e-10,8eps(T))
    function poly(group,p,c,offset,gain)
        keep = findall(v -> abs(v)>tol*max(1.,maximum(abs,c)),c)
        return _short_tree(dataset,options,ops,primitive,ids,scales,group[keep],p[keep],
            [offset; c[keep]]./factor,0.,gain)
    end
    den = poly(terms[num+1:m],params[num+1:m],dcoef,d0,1.)
    den===nothing && return []
    node = constructorof(options.node_type)
    trees = typeof(den)[]
    # Extracting a common denominator coefficient as an outside constant
    # often shortens the native tree while preserving the same quotient.
    for offset in (0., (ncoef[num+j]/dcoef[j] for j in eachindex(dcoef) if abs(dcoef[j])>tol)...)
        coeffs = copy(ncoef)
        coeffs[num+1:end] .-= offset .* dcoef
        numerator = poly(terms,params,coeffs,w[1]-offset*d0,amp)
        numerator===nothing && continue
        q = node(;op=ops.inv,l=numerator,r=copy(den))
        abs(offset)>tol && (q = node(;op=ops.add,l=node(;val=T(offset*amp)),r=q))
        push!(trees,q)
    end
    return trees
end

function sparse_mixed_quotient_seed(dataset::Dataset{T},options::AbstractOptions;
    remaining=something(options.max_evals,Inf), deadline_ns=Inf, role_pairs=false) where {T}
    time_ns() < deadline_ns || return nothing,0.0
    _ordinary_seed_problem(dataset,options) || return nothing,0.0
    1<=dataset.nfeatures<=6 && dataset.n>=80 || return nothing,0.0
    bin,una = options.operators.binops,options.operators.unaops
    ops = (; add=findfirst(==(+),bin),multiply=findfirst(==(*),bin),inv=findfirst(==(/),bin),
        sin=findfirst(==(sin),una),cos=findfirst(==(cos),una),exp=findfirst(==(exp),una),
        log=findfirst(f->f===log||f===safe_log,una),sqrt=findfirst(f->f===sqrt||f===safe_sqrt,una))
    any(isnothing,(ops.add,ops.multiply,ops.inv)) && return nothing,0.0
    n = min(dataset.n,144)
    nf = 3n÷4
    rows = round.(Int,range(1,dataset.n;length=n))
    fitrows,hold = rows[1:nf],rows[nf+1:end]
    X = Matrix{Float64}(transpose(dataset.X[:,fitrows]))
    y = Float64.(dataset.y[fitrows])
    amp = std(y;corrected=false)
    all(isfinite,X) && isfinite(amp) && amp>0 || return nothing,0.0
    y ./= amp
    scales = max.(vec(maximum(abs,X;dims=1)),1e-12)
    X ./= transpose(scales)
    d = size(X,2)
    primitive = [(i,0) for i in 1:d]
    append!(primitive,[(i,j) for i in 1:d for j in i:d])
    P = hcat(X,(X[:,i].*X[:,j] for (i,j) in primitive[d+1:end])...)
    atoms = role_pairs ? _quotient_link_terms(d,primitive,ops) : _quotient_terms(d,primitive,ops)
    used = Ref(0.)
    function charge(len=nf)
        amount = len/dataset.n
        used[]+amount+1<=remaining && time_ns() < deadline_ns || throw(LinkSeedBudgetExhausted())
        used[] += amount
    end
    best = nothing
    bestsize = typemax(Int)
    try
        charge(nf*length(atoms))
        B = hcat((first(_short_column(P,t,_initial_parameters(t))) for t in atoms)...)
        valid = findall(b->all(isfinite,b),eachcol(B))
        B,atoms = B[:,valid],atoms[valid]
        means = vec(mean(B;dims=1))
        proposals = role_pairs ? _quotient_pairs(B,atoms,y,means,charge) :
            _quotient_beam(B,atoms,y,means,charge)
        # First fits can admit an irrelevant, nearly collinear link. Refit
        # one-term deletions and the purely polynomial beam on equal footing.
        revisits = QuotientSupport[]
        for s in Iterators.take(proposals,role_pairs ? 0 : 18)
            for i in eachindex(s.numerator)
                push!(revisits,QuotientSupport(s.numerator[eachindex(s.numerator).!=i],s.denominator,s.actual,s.implicit))
            end
        end
        polynomial = findall(t->t.op===:id,atoms)
        if !role_pairs && length(polynomial)<length(atoms)
            for s in _quotient_beam(B[:,polynomial],atoms[polynomial],y,means[polynomial],charge)
                push!(revisits,QuotientSupport(polynomial[s.numerator],polynomial[s.denominator],s.actual,s.implicit))
            end
        end
        append!(proposals,revisits)
        sort!(proposals;by=s->(s.actual,length(s.numerator),s.numerator,s.denominator))
        seen = Set{Tuple{Vector{Int},Vector{Int}}}()
        for s in proposals
            N,D = s.numerator,s.denominator
            (N,D) in seen && continue
            push!(seen,(N,D))
            terms = atoms[[N;D]]
            fit = _refine_sparse_quotient(P,terms,length(N),means[D],y,charge;fixed_scales=role_pairs)
            tol = max(2e-9,32eps(T))
            (fit===nothing || fit[1]>tol^2) && continue
            _,w,params = fit
            dw = w[(2+length(terms)):end]
            maximum(abs,dw)>1e-7 || continue
            for root in _sparse_quotient_trees(dataset,options,ops,primitive,scales,
                terms,params,length(N),means[D],w,amp)
                expression = create_expression(root,options,dataset)
                size = compute_complexity(expression,options)
                size<bestsize && check_constraints(expression,dataset,options,options.maxsize,size) || continue
                charge(length(hold))
                v,ok = eval_tree_array(expression,dataset.X[:,hold],options)
                ok && maximum(abs,v-dataset.y[hold])<tol*amp || continue
                member,used[] = _score_initial_seed(dataset,options,root,size,used[])
                if member!==nothing
                    best,bestsize = member,size
                end
            end
        end
    catch e
        e isa LinkSeedBudgetExhausted || rethrow()
    end
    return best,used[]
end
