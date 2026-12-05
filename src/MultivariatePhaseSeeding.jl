using LinearAlgebra: svd

struct PolynomialPhaseTerm
    op::Symbol
    columns::Vector{Int}
end

_conditional_free(::PolynomialPhaseTerm,p) = collect(eachindex(p))

function _short_column(P, term::PolynomialPhaseTerm, p; derivatives=false)
    count = length(term.columns)
    columns = view(P,:,term.columns)
    z = columns * view(p,1:count)
    trig = term.op in (:sin,:cos)
    z .+= trig ? p[end] : term.op===:exp ? 0.0 : 1.0
    h = _link_value.(term.op,z)
    derivatives || return h,nothing
    slope = _link_slope.(term.op,z,h)
    partials = [slope .* col for col in eachcol(columns)]
    trig && push!(partials,slope)
    return h,partials
end

function _phase_partitions(X,P,y,primitive,charge)
    d = size(X,2)
    groups = [Int[i] for i in 1:d]
    append!(groups,[Int[i,j] for i in 1:d for j in (i+1):d])
    append!(groups,[Int[i,j,k] for i in 1:d for j in (i+1):d for k in (j+1):d])
    d > 3 && push!(groups,collect(1:d))
    check = 3:4:length(y)
    fit = setdiff(eachindex(y),check)
    plans = NamedTuple[]
    for group in groups
        cols = findall(((i,j),) -> i in group && (j==0 || j in group),primitive)
        other = setdiff(1:d,group)
        A = hcat(ones(length(y)),X[:,other])
        phase = P[:,cols]
        M = hcat(A,phase,(phase .* view(X,:,j) for j in other)...)
        charge(length(fit))
        weights = qr(M[fit,:],ColumnNorm()) \ y[fit]
        loss = mean(abs2,M[check,:]*weights-y[check])
        push!(plans,(; loss,cols,A,M))
    end
    sort!(plans;by=p -> p.loss + 8e-4*length(p.cols))
    return first(plans,min(10,length(plans)))
end

function _phase_directions(plans,P,y,charge)
    directions = Dict{Vector{Int},Vector{Vector{Float64}}}()
    for plan in plans
        (; cols,A,M) = plan
        charge(length(y))
        w = qr(M,ColumnNorm()) \ y
        effect = y - A*w[1:size(A,2)]
        modulation = reshape(w[(size(A,2)+1):end],length(cols),:)
        direction = svd(modulation).U[:,1]
        magnitude = abs.(direction) .* vec(std(P[:,cols];dims=1))
        order = sortperm(magnitude;rev=true)
        widths = unique([min(w,length(cols)) for w in (2,3,5,10)])
        for width in widths
            chosen = sort!(order[1:width])
            push!(get!(directions,cols[chosen],Vector{Float64}[]),direction[chosen])
        end
        C = P[:,cols] .- mean(P[:,cols];dims=1)
        C ./= max.(sqrt.(sum(abs2,C;dims=1)),1e-12)
        support = Int[]
        for _ in 1:min(4,length(cols))
            strength = abs.(C' * effect)
            strength[support] .= -Inf
            push!(support,argmax(strength))
            chosen = sort(support)
            D = P[:,cols[chosen]]
            charge(length(y))
            w = qr(hcat(A,D),ColumnNorm()) \ y
            effect = y - hcat(A,D)*w
            push!(get!(directions,cols[chosen],Vector{Float64}[]),w[(size(A,2)+1):end])
        end
    end
    return directions
end

function _phase_shortlist(P,X,y,primitive,ops,directions,charge)
    ranks = ConditionalShortFit[]
    for (cols,starts) in directions
        involved = unique([i for k in cols for i in primitive[k] if i != 0])
        other = setdiff(axes(X,2),involved)
        for start in Iterators.take(starts,3)
            unit = start / max(maximum(abs,P[:,cols]*start),1e-12)
            for op in (:sin,:cos,:exp,:log,:sqrt,:inv)
                getproperty(ops,op) === nothing && continue
                trig = op in (:sin,:cos)
                phases = trig ? (0.0,0.8,1.6) : (0.0,)
                widths = op in (:log,:sqrt,:inv) ? (-0.8,0.8) : (-1.3,0.8,2.5)
                term = PolynomialPhaseTerm(op,cols)
                for width in widths, phase in phases
                    p = clamp.(trig ? [width .* unit; phase] : width .* unit,-12.,12.)
                    charge(length(y))
                    h,_ = _short_column(P,term,p)
                    _valid_conditional(h) || continue
                    for mode in 0:(isempty(other) ? 0 : 2)
                        charge(length(y))
                        M = _conditional_design(X,h,other,mode)
                        r = M*(qr(M,ColumnNorm()) \ y)-y
                        push!(ranks,ConditionalShortFit(term,mode,other,p,mean(abs2,r)))
                    end
                end
            end
        end
    end
    sort!(ranks;by=f -> f.loss)
    categories = Dict{Tuple{Symbol,Int,Bool},Int}()
    seen = Set{Tuple{Symbol,Int,Vector{Int},BitVector}}()
    shortlist = ConditionalShortFit[]
    for f in ranks
        key = (f.term.op,f.mode,f.term.columns,BitVector(signbit.(f.p)))
        key in seen && continue
        push!(seen,key)
        kind = (f.term.op,f.mode,length(f.term.columns)>5)
        count = get(categories,kind,0)
        count >= 9 && continue
        categories[kind] = count+1
        push!(shortlist,f)
        length(shortlist) >= 220 && break
    end
    return shortlist
end

function _phase_physical_tree(dataset::Dataset{T},options,ops,basis,centers,scales,f,w,mid,spread) where {T}
    node = constructorof(options.node_type)
    var(i) = node(T;feature=i)
    c(x) = node(;val=T(x))
    add(x,y) = node(;op=ops.add,l=x,r=y)
    mul(x,y) = node(;op=ops.multiply,l=x,r=y)
    scale(x,k) = abs(k-1) <= 1e-12 ? x : mul(c(k),x)
    input_scale(i) = i==0 ? 1.0 : abs(centers[i])+scales[i]
    magnitude(pair,value) = abs(value)*input_scale(first(pair))*input_scale(last(pair))
    function emit(poly)
        limit = 1e-11 * maximum(magnitude(pair,value) for (pair,value) in poly;init=0.)
        used = filter(k -> magnitude(k,poly[k]) > limit,sort!(collect(keys(poly))))
        isempty(used) && return c(0)
        terms = map(used) do pair
            i,j = pair
            value = poly[pair]
            i==0 ? c(value) : j==0 ? scale(var(i),value) : scale(mul(var(i),var(j)),value)
        end
        return reduce(add,terms)
    end
    op = f.term.op
    bias = op in (:sin,:cos) ? last(f.p) : op===:exp ? 0.0 : 1.0
    poly = Dict{Tuple{Int,Int},Float64}((0,0)=>bias)
    function accumulate(i,j,value)
        poly[(i,j)] = get(poly,(i,j),0.0) + value
    end
    for ((i,j),weight) in zip(basis[f.term.columns],f.p)
        abs(weight) > 1e-11 || continue
        physical = weight/scales[i]
        if j==0
            accumulate(i,0,physical)
            accumulate(0,0,-physical*centers[i])
        else
            physical /= scales[j]
            accumulate(i,j,physical)
            accumulate(i,0,-physical*centers[j])
            accumulate(j,0,-physical*centers[i])
            accumulate(0,0,physical*centers[i]*centers[j])
        end
    end
    count = f.mode == 0 ? 1 : 1+length(f.other)
    A = spread .* w[1:count]
    B = spread .* w[(count+1):end]
    A[1] += mid
    if op===:exp
        B .*= exp(pop!(poly,(0,0)))
    elseif op in (:log,:sqrt,:inv)
        factor = maximum(abs(value) for (key,value) in poly if key!=(0,0);init=0.)
        if factor > 0
            for k in keys(poly)
                poly[k] /= factor
            end
            if op===:log
                A[1:length(B)] .+= log(factor) .* B
            elseif op===:sqrt
                B .*= sqrt(factor)
            else
                B ./= factor
            end
        end
    end
    function affine(coefficients)
        out = Dict{Tuple{Int,Int},Float64}((0,0)=>first(coefficients))
        for (i,value) in zip(f.other,Iterators.drop(coefficients,1))
            out[(i,0)] = value/scales[i]
            out[(0,0)] -= value*centers[i]/scales[i]
        end
        return emit(out)
    end
    phase = emit(poly)
    h = op===:inv ? node(;op=ops.inv,l=c(1),r=phase) : node(;op=getproperty(ops,op),l=phase)
    A_tree, B_tree = affine(A),affine(B)
    product = B_tree.degree==0 && B_tree.constant && isone(B_tree.val) ? h : mul(B_tree,h)
    return A_tree.degree==0 && A_tree.constant && iszero(A_tree.val) ? product : add(A_tree,product)
end

function multivariate_phase_seed(dataset::Dataset{T},options,ops;
    remaining=something(options.max_evals,Inf), deadline_ns=Inf) where {T}
    time_ns() < deadline_ns || return nothing,0.0
    _ordinary_seed_problem(dataset,options) || return nothing,0.
    d = dataset.nfeatures
    2 <= d <= 6 && dataset.n >= 96 || return nothing,0.
    sample = round.(Int,range(1,dataset.n;length=min(144,dataset.n)))
    n = 3length(sample)÷4
    rows,verify = sample[1:n],sample[n+1:end]
    X = Float64.(transpose(dataset.X[:,rows]))
    y = Float64.(dataset.y[rows])
    mid,spread = mean(y),std(y;corrected=false)
    all(isfinite,X) && isfinite(spread) && spread>0 || return nothing,0.
    bounds = extrema.(eachcol(X))
    lo,hi = first.(bounds),last.(bounds)
    centers,scales = (lo+hi)/2,(hi-lo)/2
    scales[iszero.(scales)] .= 1
    X .= (X .- transpose(centers)) ./ transpose(scales)
    y .= (y .- mid) ./ spread
    primitive = [(i,0) for i in 1:d]
    append!(primitive,[(i,j) for i in 1:d for j in i:d])
    P = hcat(X,(X[:,i].*X[:,j] for (i,j) in primitive[(d+1):end])...)
    small = round.(Int,range(1,n;length=min(48,n)))
    work = Ref(0.)
    function charge(rows)
        units = rows/dataset.n
        work[]+units+1 <= remaining && time_ns() < deadline_ns || throw(LinkSeedBudgetExhausted())
        work[] += units
    end
    try
        plans = _phase_partitions(X,P,y,primitive,charge)
        choices = _phase_directions(plans,P,y,charge)
        X0,P0,y0 = X[small,:],P[small,:],y[small]
        coarse() = charge(length(small))
        fine() = charge(n)
        proposals = _phase_shortlist(P0,X0,y0,primitive,ops,choices,charge)
        finalists = ConditionalShortFit[]
        for f in proposals
            fit = _conditional_refine(P0,X0,y0,f,22,coarse)
            fit === nothing || push!(finalists,first(fit))
        end
        sort!(finalists;by=f -> f.loss)
        tol = max(2e-9,32eps(T))
        for f in Iterators.take(finalists,24)
            solution = _conditional_refine(P,X,y,f,86,fine)
            solution === nothing && continue
            f,w = solution
            f.loss <= tol^2 || continue
            root = _phase_physical_tree(dataset,options,ops,primitive,centers,scales,f,w,mid,spread)
            expr = create_expression(root,options,dataset)
            size = compute_complexity(expr,options)
            check_constraints(expr,dataset,options,options.maxsize,size) || continue
            charge(length(verify))
            v,valid = eval_tree_array(expr,dataset.X[:,verify],options)
            valid && maximum(abs,v .- dataset.y[verify]) <= tol*spread || continue
            member,work[] = _score_initial_seed(dataset,options,root,size,work[])
            member === nothing || return member,work[]
        end
    catch error
        error isa LinkSeedBudgetExhausted || rethrow()
    end
    return nothing,work[]
end
