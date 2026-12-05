using LinearAlgebra: Diagonal, diag

struct AdditiveProjectionTerm
    op::Symbol
    feature::Int
    quadratic::Bool
    start::Vector{Float64}
end

_initial_parameters(t::AdditiveProjectionTerm) = t.start

function _short_column(P, term::AdditiveProjectionTerm, p; derivatives=false)
    x = view(P, :, term.feature)
    trig = term.op in (:sin, :cos)
    q = term.quadratic ? p[2] : 0.0
    bias = trig ? last(p) : term.op === :exp ? 0.0 : 1.0
    z = @. x * (p[1] + q * x) + bias
    v = _link_value.(term.op, z)
    if !derivatives
        return v, nothing
    end
    slope = _link_slope.(term.op, z, v)
    cols = (slope .* x,)
    term.quadratic && (cols = (cols..., slope .* x.^2))
    trig && (cols = (cols..., slope))
    return v, cols
end

function _refine_additive(X, y, terms, quota, deadline_ns)
    starts = _initial_parameters.(terms)
    p = reduce(vcat,starts)
    lengths = length.(starts)
    stops = cumsum(lengths)
    slices = [(stop-n+1):stop for (stop,n) in zip(stops,lengths)]
    calls = 0
    function profile(theta)
        calls += 1
        columns = [_short_column(X,t,view(theta,s); derivatives=true) for (t,s) in zip(terms,slices)]
        all(c -> all(v -> isfinite(v) && abs(v)<1e80,c[1]) && _valid_short_slope(c[2]),columns) ||
            return nothing
        A = hcat(ones(length(y)),first.(columns)...)
        qr_A = qr(A,ColumnNorm())
        weights = qr_A \ y
        r = A*weights-y
        J = hcat((weights[i+1] .* partial for i in eachindex(terms) if !isempty(slices[i])
                  for partial in columns[i][2])...)
        J -= A*(qr_A \ J)
        return (; loss=sum(abs2,r)/length(y), weights, r, J)
    end
    best = profile(p)
    best === nothing && return Inf,Float64[],starts,calls
    damping = 1e-3
    while calls + 1 <= quota && best.loss > 1e-26 && damping < 1e10 && time_ns() < deadline_ns
        normal = best.J' * best.J
        step = (normal + Diagonal(damping .* (diag(normal) .+ 1e-12))) \ (best.J' * best.r)
        candidate = clamp.(p-step,-12.,12.)
        new_fit = profile(candidate)
        if new_fit !== nothing && new_fit.loss < best.loss
            p,best = candidate,new_fit
            damping = max(0.3damping,1e-12)
        else
            damping *= 5
        end
    end
    return best.loss,best.weights,[p[s] for s in slices],calls
end

function _conditional_effects(X, y)
    n, d = size(X)
    M = ones(n, 1 + 7d)
    for j in 1:d
        x = view(X, :, j)
        k = 1 + 7(j-1)
        M[:,k+1] = x
        M[:,k+2] .= 2 .* x.^2 .- 1
        for order in 3:7
            M[:,k+order] .= 2 .* x .* view(M,:,k+order-1) .- view(M,:,k+order-2)
        end
    end
    weights = qr(M, ColumnNorm()) \ y
    effects = hcat((view(M,:,(2+7(j-1)):(1+7j)) * view(weights,(2+7(j-1)):(1+7j))
                    for j in 1:d)...)
    strength = [std(view(effects,:,j) .- weights[2+7(j-1)] .* view(X,:,j)) for j in 1:d]
    residual = y - M * weights
    return effects, residual, strength
end

function _additive_starts(P, target, feature, ops, limit, deadline_ns)
    proposals = Tuple{Float64,AdditiveProjectionTerm}[]
    x = view(P,:,feature)
    A = hcat(ones(length(target)), x)
    calls = 0
    for op in (:sin, :cos, :exp, :log, :sqrt, :inv)
        getproperty(ops, op) === nothing && continue
        trig = op in (:sin, :cos)
        for quadratic in (false, true)
            slopes = trig ? (0.8, 2.0, 4.0) : (-0.7, 0.7, 0.2)
            shifts = quadratic ? (-0.3, 0.3, 1.0) : (0.0,)
            variants = Tuple{Float64,AdditiveProjectionTerm}[]
            for k in slopes, q in shifts
                calls + 1 <= limit && time_ns() < deadline_ns || break
                calls += 1
                p = quadratic ? [k, q] : [k]
                trig && push!(p, 0.0)
                t = AdditiveProjectionTerm(op, feature, quadratic, p)
                v = first(_short_column(P, t, p))
                all(isfinite, v) || continue
                M = hcat(A, v)
                w = qr(M, ColumnNorm()) \ target
                push!(variants, (sum(abs2, M*w-target), t))
            end
            sort!(variants; by=first)
            append!(proposals, Iterators.take(variants, 2))
        end
    end
    return proposals,calls
end

function _additive_tree(dataset::Dataset{T}, options, ops, ids, centers, scales,
    group, parameters, weights, mid, spread) where {T}
    node = constructorof(options.node_type)
    var(i) = node(T; feature=ids[i])
    constant(c) = node(; val=T(c))
    add(x,y) = node(; op=ops.add, l=x, r=y)
    multiply(x,y) = node(; op=ops.multiply, l=x, r=y)
    affine(x,c) = abs(c) <= 1e-12 ? x : add(x,constant(c))
    scale(x,c) = isone(T(c)) ? x : multiply(constant(c),x)
    offset = mid + spread * weights[1]
    terms = typeof(var(1))[]
    for (j, t) in enumerate(group)
        gain = spread * weights[j+1]
        abs(gain) <= 1e-11 * spread && continue
        if t isa ProjectionTerm
            push!(terms, scale(var(t.a),gain/scales[t.a]))
            offset -= gain * centers[t.a] / scales[t.a]
            continue
        end
        i = t.feature
        p = parameters[j]
        trig = t.op in (:sin, :cos)
        a = t.quadratic ? p[2]/scales[i]^2 : 0.0
        b = p[1]/scales[i] - 2a*centers[i]
        initial = trig ? last(p) : t.op === :exp ? 0.0 : 1.0
        c = initial - p[1]*centers[i]/scales[i] + a*centers[i]^2
        if t.op in (:log,:sqrt,:inv)
            factor = abs(a) > 1e-8 ? abs(a) : abs(b)
            iszero(factor) && continue
            a,b,c = a/factor,b/factor,c/factor
            if t.op === :log
                offset += gain*log(factor)
            else
                gain *= t.op === :sqrt ? sqrt(factor) : inv(factor)
            end
        elseif t.op === :exp
            gain *= exp(c)
            c = 0.0
        end
        stable_square = abs(a) > 1e-8 && abs(b/(2a)) <= 8 * max(1,abs(centers[i]),scales[i])
        if stable_square && t.op in (:log,:sqrt,:inv)
            shift = b/(2a)
            x = affine(var(i), shift)
            phase = affine(scale(multiply(x,copy(x)),a), c-a*shift^2)
        else
            phase = scale(var(i),b)
            abs(a) > 1e-10 && (phase = add(phase,scale(multiply(var(i),var(i)),a)))
            phase = affine(phase,c)
        end
        atom = t.op === :inv ? node(; op=ops.inv,l=constant(1),r=phase) :
            node(; op=getproperty(ops,t.op), l=phase)
        push!(terms, scale(atom,gain))
    end
    (abs(offset) > 1e-12 * spread || isempty(terms)) && push!(terms,constant(offset))
    return reduce(add,terms)
end

"""Use conditional marginal fits to nominate a jointly optimized additive seed."""
function additive_projection_seed(dataset::Dataset{T}, options;
    remaining=something(options.max_evals, Inf), near=nothing, deadline_ns=Inf) where {T}
    time_ns() < deadline_ns || return nothing,0.0
    _ordinary_seed_problem(dataset, options) || return nothing, 0.0
    bin, una = options.operators.binops, options.operators.unaops
    ops = (; add=findfirst(==(+),bin), multiply=findfirst(==(*),bin),
        sin=findfirst(==(sin),una), cos=findfirst(==(cos),una), exp=findfirst(==(exp),una),
        log=findfirst(f -> f === safe_log || f === log, una),
        sqrt=findfirst(f -> f === safe_sqrt || f === sqrt, una), inv=findfirst(==(/),bin))
    any(isnothing,(ops.add,ops.multiply)) && return nothing, 0.0
    d = dataset.nfeatures
    1 <= d <= 6 && dataset.n >= 96 || return nothing, 0.0
    sample = round.(Int,range(1,dataset.n;length=min(144,dataset.n)))
    n = 3length(sample)÷4
    rows, verify = sample[1:n], sample[n+1:end]
    fraction = n/dataset.n
    hold_fraction = length(verify)/dataset.n
    work = 7d*fraction
    work + 1 + hold_fraction <= remaining || return nothing, 0.0
    X = Float64.(transpose(dataset.X[:,rows]))
    y = Float64.(dataset.y[rows])
    ymin,ymax = extrema(y)
    ymax > ymin && all(isfinite,X) && all(isfinite,y) || return nothing, 0.0
    center, spread = mean(y), std(y;corrected=false)
    bounds = extrema.(eachcol(X))
    lows, highs = first.(bounds), last.(bounds)
    centers, scales = (lows+highs)/2, (highs-lows)/2
    scales[iszero.(scales)] .= 1
    X .= (X .- transpose(centers)) ./ transpose(scales)
    y .= (y .- center) ./ spread
    effects, leftover, strength = _conditional_effects(X,y)
    features = sortperm(strength;rev=true)
    filter!(i -> strength[i] > 0.001,features)
    length(features) > 4 && resize!(features,4)
    isempty(features) && return nothing,work
    raw = [ProjectionTerm(:id,i,0,0,0.,0.) for i in 1:d]
    lists = Vector{Vector{Tuple{Float64,Union{Nothing,AdditiveProjectionTerm}}}}()
    for i in features
        target = effects[:,i] + leftover
        limit = (remaining-work-1-hold_fraction)/fraction
        initial, calls = _additive_starts(X,target,i,ops,limit,deadline_ns)
        work += calls*fraction
        choices = Tuple{Float64,Union{Nothing,AdditiveProjectionTerm}}[]
        for (_, term) in initial
            limit = min(52., (remaining-work-1-hold_fraction)/fraction)
            limit >= 2 && time_ns() < deadline_ns || break
            fit, _, p, calls = _refine_additive(X,target,[raw[i],term],limit,deadline_ns)
            work += calls*fraction
            push!(choices,(fit,AdditiveProjectionTerm(term.op,i,term.quadratic,p[2])))
        end
        sort!(choices; by=first)
        seen = Set{Tuple{Symbol,Bool}}()
        filter!(choices) do (_,t)
            key = (t.op,t.quadratic)
            key in seen && return false
            push!(seen,key)
            return true
        end
        shortlist = first(choices,min(4,length(choices)))
        push!(shortlist,(strength[i]^2,nothing))
        push!(lists,shortlist)
    end
    combinations = sort!(vec(collect(Iterators.product(lists...))); by=group -> sum(first,group))
    tolerance = max(2e-9,32eps(T))
    accepted = 0
    best_size = typemax(Int)
    best = nothing
    near_count = 0
    for selections in first(combinations,min(20,length(combinations)))
        terms = Union{ProjectionTerm,AdditiveProjectionTerm}[raw...]
        append!(terms, (t for (_,t) in selections if t !== nothing))
        length(terms) > d || continue
        limit = min(74., (remaining-work-1-hold_fraction)/fraction)
        limit >= 2 && time_ns() < deadline_ns || break
        fit, w, p, calls = _refine_additive(X,y,terms,limit,deadline_ns)
        work += calls*fraction
        exact_fit = fit <= tolerance^2
        (exact_fit || (near !== nothing && near_count < 4 &&
                       fit <= PROJECTION_ALTERNATE_RELATIVE_MSE)) || continue
        tree = _additive_tree(dataset,options,ops,1:d,centers,scales,terms,p,w,center,spread)
        expr = create_expression(tree,options,dataset)
        size = compute_complexity(expr,options)
        size <= best_size || continue
        check_constraints(expr,dataset,options,options.maxsize,size) || continue
        if !exact_fit
            push!(near,(fit,size,tree))
            near_count += 1
            continue
        end
        predicted, complete = eval_tree_array(expr,dataset.X[:,verify],options)
        work += hold_fraction
        complete && maximum(abs,predicted .- dataset.y[verify]) <= tolerance*spread || continue
        seed, work = _score_initial_seed(dataset,options,tree,size,work)
        seed === nothing && continue
        if size < best_size || seed.loss < best.loss
            best, best_size = seed,size
        end
        accepted += 1
        accepted >= 3 && break
    end
    return best,work
end
