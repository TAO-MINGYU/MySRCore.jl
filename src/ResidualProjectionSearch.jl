using LinearAlgebra: I, Diagonal, diag

# Fit a short nonlinear branch h with an additive background and an optional
# amplitude depending on the complementary inputs: y = A(x) + B(x)*h.
struct ConditionalShortFit{Term}
    term::Term
    mode::Int  # 0: constants; 1: affine A; 2: affine A and B
    other::Vector{Int}
    p::Vector{Float64}
    loss::Float64
end

function _conditional_local_error(X,y,active)
    Z = X[:,active]
    n,d = size(Z)
    k = min(n-1, max(8, 3*d+4))
    distance = vec(sum(abs2,Z; dims=2))
    D = distance .+ transpose(distance) .- 2 .* (Z * Z')
    error = 0.0
    for i in 1:n
        D[i,i] = Inf
        near = partialsortperm(view(D,:,i), 1:k)
        delta = D[near,i]
        w = exp.(-2 .* delta ./ max(delta[end], 1e-12))
        M = hcat(ones(k), Z[near,:] .- transpose(Z[i,:]))
        W = transpose(M .* w)
        beta = (W*M + 1e-8*I) \ (W*y[near])
        error += abs2(beta[1]-y[i])
    end
    return error/n
end

function _conditional_variables(X,y,charge)
    active = collect(axes(X,2))
    length(active) == 1 && return active
    score(cols) = (charge(); _conditional_local_error(X,y,cols))
    loss = score(active)
    while length(active) > 1
        subsets = [filter(!=(i),active) for i in active]
        next_loss,i = findmin(score.(subsets))
        next_loss <= 1.04*loss || break
        active,loss = subsets[i],next_loss
    end
    return active
end

function _conditional_start(op,x,sign)
    low,high = extrema(x)
    slope = 2*sign/max(high-low, 1e-3)
    lower,upper = minmax(slope*low, slope*high)
    bias = op in (:sqrt,:log,:inv) ? 0.7-lower :
        op === :exp ? 0.0 : -0.5*(lower+upper)
    return slope,bias
end

function _conditional_starts(visit,P,d,ops)
    links = filter(op -> getproperty(ops,op) !== nothing, (:sin,:cos,:exp,:log,:sqrt,:inv))
    for i in axes(P,2), a in links, sign in (-1,1)
        x = view(P,:,i)
        k,b = _conditional_start(a,x,sign)
        u = _link_value.(a,k .* x .+ b)
        visit(RecursiveProjectionTerm(:single,a,:none,i), [k,b], u)
        for outer in links, direction in (-1,1)
            a === :inv && outer === :inv && continue
            l,c = _conditional_start(outer,u,direction)
            arg = l .* u .+ c
            visit(RecursiveProjectionTerm(:nested,a,outer,i), [k,b,l,c], _link_value.(outer,arg))
            i <= d && outer !== :inv || continue
            for j in 1:d
                i == j && continue
                z = arg .+ 0.8 .* view(P,:,j)
                adjust = outer in (:sqrt,:log) ? max(0.0,0.15-minimum(z)) : 0.0
                visit(RecursiveProjectionTerm(:nested,a,outer,i,j), [k,b,l,c+adjust,0.8],
                    _link_value.(outer,z .+ adjust))
            end
        end
    end
    for i in 1:d, j in i:d, a in links, b in links
        i == j && a > b && continue
        for sign in (-1,1), direction in (-1,1)
            k,c = _conditional_start(a,view(P,:,i),sign)
            l,e = _conditional_start(b,view(P,:,j),direction)
            term = RecursiveProjectionTerm(:product,a,b,i,j)
            p = [k,c,l,e]
            visit(term,p,first(_short_column(P,term,p)))
        end
    end
    for i in 1:d, j in (i+1):d, op in links, sign in (-1,1)
        z = view(P,:,i) .+ sign .* view(P,:,j)
        k,c = _conditional_start(op,z,1)
        visit(RecursiveProjectionTerm(:phase,op,:none,i,j), [k,c,sign*k], _link_value.(op,k .* z .+ c))
    end
end

function _conditional_design(X,h,other,mode)
    base = mode == 0 ? ones(length(h),1) : hcat(ones(length(h)), X[:,other])
    return mode == 2 ? hcat(base,base .* h) : hcat(base,h)
end

_valid_conditional(v) = all(x -> isfinite(x) && abs(x)<1e70, v)

function _conditional_shortlist(P,X,y,primitive,ops,charge)
    # Retain one data-dependent start per shape and readout, then retain
    # distinct operator pairs when several approximations fit equally well.
    fits = Dict{Tuple{Symbol,Int,Int,Int},ConditionalShortFit}()
    d = size(X,2)
    function visit(t,p,h)
        charge()
        _valid_conditional(h) || return
        other = [i for i in 1:d if i ∉ primitive[t.a] && (t.b == 0 || i ∉ primitive[t.b])]
        for mode in 0:(isempty(other) ? 0 : 2)
            mode == 0 || charge()
            M = _conditional_design(X,h,other,mode)
            w = qr(M,ColumnNorm()) \ y
            loss = sum(abs2,M*w-y)/length(y)
            key = (t.shape,t.a,t.b,mode)
            if isfinite(loss) && (!haskey(fits,key) || fits[key].loss > loss)
                fits[key] = ConditionalShortFit(t,mode,other,p,loss)
            end
        end
    end
    _conditional_starts(visit,P,d,ops)
    ranked = sort!(collect(values(fits)); by=f -> (f.loss,f.term.shape,f.term.a,f.term.b,f.mode))
    result = ConditionalShortFit[]
    seen = Dict{Tuple{Symbol,Bool},Int}()
    for (i,f) in enumerate(ranked)
        key = (f.term.shape,f.mode != 0)
        count = get(seen,key,0)
        if i <= 24 || count < 3
            push!(result,f)
            seen[key] = count+1
        end
        length(result) == 144 && break
    end
    return result
end

function _conditional_free(t,p)
    indices = collect(eachindex(p))
    # These coordinates reproduce a gain or shift already in the readout or
    # next link. Holding them fixed avoids a singular direction in the fit.
    t.op === :exp && filter!(!=(2),indices)
    (t.op in (:sqrt,:inv) || (t.op === :log && t.kind !== :product)) && filter!(!=(1),indices)
    if t.kind in (:nested,:product)
        t.outer === :exp && filter!(!=(4),indices)
        (t.outer in (:sqrt,:inv) || (t.outer === :log && t.kind !== :product)) && filter!(!=(3),indices)
    end
    return indices
end

function _conditional_refine(P,X,y,fit,steps,charge)
    t,other,mode = fit.term,fit.other,fit.mode
    p = copy(fit.p)
    free = _conditional_free(t,p)
    function profile(theta,derivatives)
        charge()
        h,partials = _short_column(P,t,theta; derivatives)
        _valid_conditional(h) || return nothing
        M = _conditional_design(X,h,other,mode)
        F = qr(M,ColumnNorm())
        w = F \ y
        r = M*w-y
        loss = sum(abs2,r)/length(y)
        derivatives || return (; loss,w)
        all(i -> _valid_conditional(partials[i]),free) || return nothing
        gain = mode == 2 ? M[:,1:(length(other)+1)] * w[(length(other)+2):end] : w[end]
        J = reduce(hcat,[gain .* partials[i] for i in free])
        J = reshape(J,length(y),:)
        J -= M * (F \ J)
        return (; loss,w,J,r)
    end
    damping = 1e-3
    best = profile(p,true)
    best === nothing && return nothing
    for _ in 1:steps
        best.loss < 1e-27 && break
        normal = best.J' * best.J
        δ = (normal + Diagonal(damping .* (diag(normal) .+ 1e-12))) \ (best.J' * best.r)
        q = copy(p)
        q[free] .-= δ
        candidate = all(v -> abs(v)<=64,q) ? profile(q,true) : nothing
        if candidate !== nothing && candidate.loss < best.loss
            p,best = q,candidate
            damping = max(damping*0.3,1e-12)
        else
            damping *= 5
            damping > 1e12 && break
        end
    end
    return ConditionalShortFit(t,mode,other,p,best.loss), best.w
end

function _conditional_tree(dataset::Dataset{T},options,ops,primitive,ids,scales,fit,w,ymid,yscale) where {T}
    node = constructorof(options.node_type)
    add(a,b) = a === nothing ? b : b === nothing ? a : node(; op=ops.add,l=a,r=b)
    mul(a,b) = node(; op=ops.multiply,l=a,r=b)
    tol = max(1e-11,4eps(T))
    function affine(offset,coefficients)
        out = abs(offset)<=tol*yscale ? nothing : node(;val=T(offset))
        for (j,c) in zip(fit.other,coefficients)
            abs(c)<=tol*yscale && continue
            v = node(T;feature=ids[j])
            coeff = T(c/scales[j])
            out = add(out,isone(coeff) ? v : mul(node(;val=coeff),v))
        end
        return out
    end
    L = fit.mode == 0 ? 1 : 1+length(fit.other)
    bg = affine(ymid+yscale*w[1],yscale*w[2:L])
    amp = affine(yscale*w[L+1],yscale*w[(L+2):end])
    amp === nothing && return bg
    h = _short_tree(dataset,options,ops,primitive,ids,scales,[fit.term],[fit.p],[0.,1.],0.,1.)
    return add(bg, amp.degree == 0 && amp.constant && isone(amp.val) ? h : mul(amp,h))
end

function _conditional_short_search(dataset::Dataset{T},options,ops,ids,scales,ymid,yscale,
    fitrows,checkrows,y,work,remaining; near=nothing, deadline_ns=Inf) where {T}
    time_ns() < deadline_ns || return nothing,work
    used = Ref(work)
    best = nothing
    best_size = typemax(Int)
    function charge(rows)
        increment = rows/dataset.n
        used[] + increment + 1 <= remaining && time_ns() < deadline_ns ||
            throw(LinkSeedBudgetExhausted())
        used[] += increment
    end
    try
        # Fit-only rows, including for feature selection and starting values.
        localrows = round.(Int,range(1,last(fitrows);length=min(220,last(fitrows))))
        X = transpose(dataset.X[ids,localrows]) ./ transpose(scales)
        Y = (dataset.y[localrows] .- ymid) ./ yscale
        active = _conditional_variables(X,Y,() -> charge(length(localrows)))
        ids,scales = ids[active],scales[active]
        X = Matrix(transpose(dataset.X[ids,fitrows])) ./ transpose(scales)
        d = size(X,2)
        primitive = [(i,0) for i in 1:d]
        append!(primitive,[(i,j) for i in 1:d for j in i:d])
        P = hcat(X,(X[:,i] .* X[:,j] for (i,j) in primitive[(d+1):end])...)
        sub = round.(Int,range(1,length(y);length=min(48,length(y))))
        X0,P0,y0 = X[sub,:],P[sub,:],y[sub]
        coarse() = charge(length(sub))
        fine() = charge(length(y))
        proposals = _conditional_shortlist(P0,X0,y0,primitive,ops,coarse)
        finalists = ConditionalShortFit[]
        for f in proposals
            r = _conditional_refine(P0,X0,y0,f,18,coarse)
            r === nothing || push!(finalists,first(r))
        end
        sort!(finalists; by=f -> f.loss)
        tolerance = max(2e-9,32eps(T))
        accepted = 0
        near_count = 0
        for entry in Iterators.take(finalists,18)
            result = _conditional_refine(P,X,y,entry,75,fine)
            result === nothing && continue
            f,w = result
            exact_fit = f.loss <= tolerance^2
            (exact_fit || (near !== nothing && near_count < 4 &&
                           f.loss <= PROJECTION_ALTERNATE_RELATIVE_MSE)) || continue
            root = _conditional_tree(dataset,options,ops,primitive,ids,scales,f,w,ymid,yscale)
            root === nothing && continue
            expression = create_expression(root,options,dataset)
            size = compute_complexity(expression,options)
            size <= best_size || continue
            check_constraints(expression,dataset,options,options.maxsize,size) || continue
            if !exact_fit
                push!(near,(f.loss,size,root))
                near_count += 1
                continue
            end
            charge(length(checkrows))
            v,ok = eval_tree_array(expression,dataset.X[:,checkrows],options)
            ok && maximum(abs,v .- dataset.y[checkrows]) <= tolerance*yscale || continue
            member,used[] = _score_initial_seed(dataset,options,root,size,used[])
            member === nothing && continue
            if size < best_size || member.loss < best.loss
                best,best_size = member,size
            end
            accepted += 1
            accepted >= 3 && break
        end
    catch e
        e isa LinkSeedBudgetExhausted || rethrow()
    end
    return best,used[]
end
