using LinearAlgebra: dot, UpperTriangular
using Statistics: std, var

# A short term is either a primitive column, or g(k*u + l*v + phase),
# optionally multiplied by one input. Primitive columns are inputs and products.
struct ProjectionTerm
    op::Symbol
    a::Int
    b::Int
    carrier::Int
    k::Float64
    l::Float64
end
_shape(t::ProjectionTerm) = (t.op, t.a, t.b, t.carrier)
function _initial_parameters(t::ProjectionTerm)
    t.op === :id && return Float64[]
    p = t.b == 0 ? [t.k] : [t.k, t.l]
    t.op === :exp || push!(p, 0.0)
    return p
end

function _short_terms(d, nprimitives, ops)
    terms = [ProjectionTerm(:id, j, 0, 0, 0, 0) for j in 1:nprimitives]
    for op in (:sin, :cos, :exp)
        getproperty(ops, op) === nothing && continue
        for a in 1:nprimitives, k in (op === :exp ? (-1.5, 1.5) : (0.75, 1.7, 3.0))
            push!(terms, ProjectionTerm(op, a, 0, 0, k, 0))
            a <= d || continue
            for carrier in 1:d
                push!(terms, ProjectionTerm(op, a, 0, carrier, k, 0))
            end
        end
        for a in 1:d, b in (a+1):d, sign in (-1.0, 1.0)
            push!(terms, ProjectionTerm(op, a, b, 0, 1.0, sign))
        end
    end
    return terms
end

function _short_column(P, t, p; derivatives=false)
    u = view(P, :, t.a)
    t.op === :id && return (t.carrier == 0 ? u : u .* view(P, :, t.carrier)), nothing
    z = p[1] .* u
    t.b == 0 || (z .+= p[2] .* view(P, :, t.b))
    t.op === :exp || (z .+= last(p))
    value = t.op === :sin ? sin.(z) : t.op === :cos ? cos.(z) : exp.(z)
    slope = derivatives ? (t.op === :sin ? cos.(z) : t.op === :cos ? -sin.(z) : copy(value)) : nothing
    if t.carrier != 0
        value .*= view(P, :, t.carrier)
        derivatives && (slope .*= view(P, :, t.carrier))
    end
    return value, slope
end

struct RecursiveProjectionTerm
    kind::Symbol
    op::Symbol
    outer::Symbol
    a::Int
    b::Int
    carrier::Int
    k::Float64
    shape::Symbol
end
function RecursiveProjectionTerm(kind, op, outer, a, b=0, carrier=0, k=1.0)
    return RecursiveProjectionTerm(kind, op, outer, a, b, carrier, k, Symbol(kind, :_, op, :_, outer))
end
_shape(t::RecursiveProjectionTerm) = (t.shape, t.a, t.b, t.carrier)
_domain_bias(op) = op in (:inv, :sqrt, :log) ? 1.6 : 0.0
function _initial_parameters(t::RecursiveProjectionTerm)
    p = [t.k, _domain_bias(t.op)]
    t.kind === :single && return p
    append!(p, (1.0, _domain_bias(t.outer)))
    t.kind === :nested && t.b != 0 && push!(p, 1.0)
    return p
end

function _deeper_short_terms(base, d, primitive, ops)
    terms = Union{ProjectionTerm,RecursiveProjectionTerm}[base...]
    links = filter(op -> getproperty(ops,op) !== nothing, (:sin,:cos,:exp,:log,:sqrt,:inv))
    for (i,(a,b)) in enumerate(primitive)
        if b != 0
            for c in b:d
                push!(terms, ProjectionTerm(:id,i,0,c,0,0))
            end
        end
        for op in links
            if op in (:log,:sqrt,:inv)
                for k in (-1.0, 1.0), c in 0:(i <= d ? d : 0)
                    push!(terms, RecursiveProjectionTerm(:single,op,:none,i,0,c,k))
                end
            end
            for outer in links
                op === :inv && outer === :inv && continue
                push!(terms, RecursiveProjectionTerm(:nested,op,outer,i))
                i <= d && outer in (:sin,:cos,:exp) || continue
                for j in 1:d
                    j == i || push!(terms, RecursiveProjectionTerm(:nested,op,outer,i,j))
                end
            end
        end
    end
    for a in 1:d, b in a:d, op in links, outer in links
        a == b && op > outer && continue
        push!(terms, RecursiveProjectionTerm(:product,op,outer,a,b))
    end
    for t in base
        t.b != 0 || continue
        for c in 1:d
            push!(terms, ProjectionTerm(t.op,t.a,t.b,c,t.k,t.l))
        end
    end
    return terms
end

_link_value(op, x) = !isfinite(x) ? NaN : op === :sin ? sin(x) : op === :cos ? cos(x) :
    op === :exp ? exp(x) : op === :log ? safe_log(x) : op === :sqrt ? safe_sqrt(x) : inv(x)
_link_slope(op, x, v) = !isfinite(x) ? NaN : op === :sin ? cos(x) : op === :cos ? -sin(x) :
    op === :exp ? v : op === :log ? inv(x) : op === :sqrt ? 0.5/v : -v*v
_valid_short_slope(::Nothing) = true
_valid_short_slope(v::AbstractVector) = all(isfinite, v)
_valid_short_slope(cols::Tuple) = all(_valid_short_slope, cols)

function _short_column(P, t::RecursiveProjectionTerm, p; derivatives=false)
    u = view(P,:,t.a)
    z = p[1] .* u .+ p[2]
    if t.kind === :phase
        x = view(P,:,t.b)
        z .+= p[3] .* x
        v = _link_value.(t.op,z)
        derivatives || return v, nothing
        g = _link_slope.(t.op,z,v)
        return v, (g .* u, g, g .* x)
    end
    v = _link_value.(t.op,z)
    g = derivatives ? _link_slope.(t.op,z,v) : nothing
    if t.kind === :single
        if t.carrier != 0
            v .*= view(P,:,t.carrier)
            derivatives && (g .*= view(P,:,t.carrier))
        end
        return v, derivatives ? (g .* u, g) : nothing
    elseif t.kind === :product
        x = view(P,:,t.b)
        h = p[3] .* x .+ p[4]
        w = _link_value.(t.outer,h)
        derivatives || return v .* w, nothing
        gv, gw = g .* w, v .* _link_slope.(t.outer,h,w)
        return v .* w, (gv .* u, gv, gw .* x, gw)
    end
    h = p[3] .* v .+ p[4]
    t.b == 0 || (h .+= p[5] .* view(P,:,t.b))
    w = _link_value.(t.outer,h)
    derivatives || return w, nothing
    gw = _link_slope.(t.outer,h,w)
    gv = p[3] .* gw .* g
    partials = (gv .* u, gv, gw .* v, gw)
    return w, t.b == 0 ? partials : (partials..., gw .* view(P,:,t.b))
end

function _short_gradient!(G, ::RecursiveProjectionTerm, P, partials, dr)
    for i in eachindex(G)
        G[i] = dot(dr,partials[i])
    end
end

function _recursive_node(t, p, ops, node, atom, var, times, plus, scale, scales, gain, tol, T)
    constant(v) = node(; val=T(v))
    bias(x,k) = abs(k) <= tol ? x : plus(x,constant(k))
    link(op,x) = op === :inv ? node(; op=ops.inv,l=constant(1),r=x) :
        node(; op=getproperty(ops,op),l=x)
    inner = bias(atom(t.a,p[1]),p[2])
    t.kind === :phase && (inner = plus(inner,atom(t.b,p[3])))
    v = link(t.op,inner)
    if t.kind === :product
        v = times(v,link(t.outer,bias(atom(t.b,p[3]),p[4])))
    elseif t.kind === :nested
        argument = bias(scale(p[3],v),p[4])
        t.b == 0 || (argument = plus(argument,atom(t.b,p[5])))
        v = link(t.outer,argument)
    elseif t.carrier != 0
        gain /= scales[t.carrier]
        v = times(var(t.carrier),v)
    end
    return scale(gain,v)
end

function _top_short_terms(scores, terms, cap)
    chosen = Int[]
    seen = Set{Tuple{Symbol,Int,Int,Int}}()
    for k in sortperm(scores; rev=true)
        shape = _shape(terms[k])
        shape in seen && continue
        push!(chosen, k)
        push!(seen, shape)
        length(chosen) == cap && break
    end
    return chosen
end

function _short_groups(P, target, terms)
    C = reduce(hcat, [first(_short_column(P, t, _initial_parameters(t))) for t in terms])
    # An active operator may be undefined on this input for its standard start.
    valid = findall(col -> all(v -> isfinite(v) && abs(v) < 1e100, col), eachcol(C))
    isempty(valid) && return Vector{Vector{Int}}()
    if length(valid) != length(terms)
        C = C[:,valid]
        terms = terms[valid]
    end
    C .-= mean(C; dims=1)
    C ./= max.(sqrt.(sum(abs2, C; dims=1)), 1e-12)
    y = target .- mean(target)
    singles = _top_short_terms(abs.(C' * y), terms, 14)
    frontier = [[i] for i in singles]
    selected = Vector{Vector{Int}}()
    for (size, cap) in enumerate((4, 6, 4))
        scores = Float64[]
        children = Dict{Vector{Int},Float64}()
        for group in frontier
            columns = C[:, group]
            residual = y - columns * (qr(columns, ColumnNorm()) \ y)
            error = sum(abs2, residual)
            push!(scores, error)
            size == 3 && continue
            # Rank a further term by its contribution after refitting the
            # current terms. A duplicate column has no independent component.
            Q = Matrix(qr(columns).Q)
            extra = max.(0.0, 1 .- vec(sum(abs2, Q' * C; dims=1)))
            gain = abs.(C' * residual) ./ sqrt.(max.(extra, 1e-12))
            gain[extra .<= 1e-8] .= 0
            for k in _top_short_terms(gain, terms, 3)
                (k in group || iszero(gain[k])) && continue
                children[sort([group; k])] = error - gain[k]^2
            end
        end
        seen = Set{Vector{Tuple{Symbol,Int,Int,Int}}}()
        for idx in sortperm(scores)
            group = frontier[idx]
            shape = sort!(_shape.(terms[group]))
            shape in seen && continue
            push!(seen, shape)
            push!(selected, group)
            length(seen) == cap && break
        end
        ordered = sort!(collect(keys(children)); by=g -> (children[g], g))
        frontier = first(ordered, min(15, length(ordered)))
    end
    return [valid[group] for group in selected]
end

function _short_gradient!(G, t::ProjectionTerm, P, slope, dr)
    t.op === :id && return
    dr = dr .* slope
    G[1] = dot(dr, view(P, :, t.a))
    t.b == 0 || (G[2] = dot(dr, view(P, :, t.b)))
    t.op === :exp || (G[end] = sum(dr))
end

function _short_parameters(profile, p0, calls, limit; deadline_ns=Inf)
    if !isempty(p0)
        best = copy(p0)
        best_loss = Inf
        function objective(F, G, p)
            calls[] + 2 <= limit && time_ns() < deadline_ns || throw(LinkSeedBudgetExhausted())
            if any(v -> !isfinite(v) || abs(v) > 16, p)
                G === nothing || fill!(G, 0.0)
                return F === nothing ? nothing : 1e16
            end
            loss, _ = profile(p, G)
            if loss < best_loss
                best_loss = loss
                copyto!(best, p)
            end
            return F === nothing ? nothing : loss
        end
        opt = Optim.Options(; iterations=50, f_calls_limit=72, g_abstol=2e-15)
        p = try
            Optim.minimizer(Optim.optimize(Optim.only_fg!(objective), p0, Optim.BFGS(), opt))
        catch error
            error isa LinkSeedBudgetExhausted || rethrow()
            best
        end
    else
        p = p0
    end
    return p
end

function _joint_short_fit(P, y, group, limit; deadline_ns=Inf)
    starts = _initial_parameters.(group)
    p0 = reduce(vcat, starts)
    lengths = length.(starts)
    stops = cumsum(lengths)
    slices = [(b-n+1):b for (b,n) in zip(stops,lengths)]
    calls = Ref(0)
    function profile(p, G)
        calls[] += 1
        columns = [_short_column(P, t, view(p, indices); derivatives=G !== nothing)
                   for (t, indices) in zip(group, slices)]
        if !all(col -> all(v -> isfinite(v) && abs(v) < 1e100, col[1]), columns) ||
            (G !== nothing && !all(col -> _valid_short_slope(col[2]), columns))
            G === nothing || fill!(G, 0.0)
            return 1e16, zeros(length(group)+1)
        end
        A = hcat(ones(length(y)), first.(columns)...)
        w = qr(A, ColumnNorm()) \ y
        r = A * w - y
        if G !== nothing
            for (j, t) in enumerate(group)
                dr = (2 * w[j+1] / length(y)) .* r
                _short_gradient!(view(G,slices[j]), t, P, columns[j][2], dr)
            end
        end
        return sum(abs2, r)/length(y), w
    end
    p = _short_parameters(profile, p0, calls, limit; deadline_ns)
    loss, w = profile(p, nothing)
    return loss, w, [p[i] for i in slices], calls[]
end

function _short_tree(dataset::Dataset{T}, options, ops, primitive, ids, scales, group,
    parameters, weights, ymid, yscale) where {T}
    node = constructorof(options.node_type)
    var(i) = node(T; feature=ids[i])
    times(a,b) = node(; op=ops.multiply, l=a, r=b)
    plus(a,b) = node(; op=ops.add, l=a, r=b)
    scale(c,t) = isone(T(c)) ? t : times(node(; val=T(c)), t)
    function atom(i, coefficient)
        j,k = primitive[i]
        value = coefficient / scales[j]
        k == 0 && return scale(value, var(j))
        return scale(value / scales[k], times(var(j), var(k)))
    end
    tolerance = max(1e-12, 8 * eps(T))
    offset = ymid + yscale * weights[1]
    tree = abs(offset) <= tolerance * yscale ? nothing : node(; val=T(offset))
    for (j, term) in enumerate(group)
        gain = weights[j+1] * yscale
        p = parameters[j]
        if term isa RecursiveProjectionTerm
            expr = _recursive_node(term, p, ops, node, atom, var, times, plus, scale,
                scales, gain, tolerance, T)
        elseif term.op === :id
            if term.carrier == 0
                expr = atom(term.a, gain)
            else
                expr = times(atom(term.a, gain / scales[term.carrier]), var(term.carrier))
            end
        else
            inner = atom(term.a, p[1])
            term.b == 0 || (inner = plus(inner, atom(term.b, p[2])))
            term.op === :exp || abs(last(p)) <= tolerance ||
                (inner = plus(inner, node(; val=T(last(p)))))
            expr = node(; op=getproperty(ops, term.op), l=inner)
            if term.carrier != 0
                gain /= scales[term.carrier]
                expr = times(var(term.carrier), expr)
            end
            expr = scale(gain, expr)
        end
        tree = tree === nothing ? expr : plus(tree, expr)
    end
    return tree
end

"""Nominate a sparse sum of independently generated, jointly fitted short terms."""
function short_term_projection_seed(dataset::Dataset{T}, options::AbstractOptions;
    remaining=something(options.max_evals, Inf), alternates=nothing, deadline_ns=Inf) where {T}
    time_ns() < deadline_ns || return nothing,0.0
    _ordinary_seed_problem(dataset, options) || return nothing, 0.0
    bin, una = options.operators.binops, options.operators.unaops
    ops = (; add=findfirst(==(+),bin), multiply=findfirst(==(*),bin),
        sin=findfirst(==(sin),una), cos=findfirst(==(cos),una), exp=findfirst(==(exp),una),
        log=findfirst(f -> f === safe_log || f === log, una),
        sqrt=findfirst(f -> f === safe_sqrt || f === sqrt, una), inv=findfirst(==(/),bin))
    any(isnothing, (ops.add, ops.multiply)) && return nothing, 0.0
    all(isnothing, (ops.sin, ops.cos, ops.exp, ops.log, ops.sqrt)) && return nothing, 0.0
    n = min(128, dataset.n)
    nfit = 3*n ÷ 4
    nfit >= 12 && dataset.nfeatures > 0 && remaining > 1 || return nothing, 0.0
    rows = round.(Int, range(1,dataset.n; length=n))
    fit_rows, check_rows = rows[1:nfit], rows[(nfit+1):end]
    X = Matrix{Float64}(transpose(dataset.X[:,fit_rows]))
    y = Float64.(dataset.y[fit_rows])
    ymid, yscale = mean(y), std(y; corrected=false)
    all(isfinite, X) && isfinite(yscale) && yscale > 0 || return nothing, 0.0
    y = (y .- ymid) ./ yscale
    scales = vec(maximum(abs,X; dims=1))
    scales[iszero.(scales)] .= 1
    X ./= transpose(scales)
    ids = collect(axes(X,2))
    if length(ids) > 6
        strength = max.(abs.(X' * y), abs.((X.^2)' * y))
        ids = sort(partialsortperm(strength, 1:6; rev=true))
        X, scales = X[:,ids], scales[ids]
    end
    d = length(ids)
    primitive = [(i,0) for i in 1:d]
    append!(primitive, [(i,j) for i in 1:d for j in i:d])
    terms = _short_terms(d, length(primitive), ops)
    fraction = nfit / dataset.n
    P = hcat(X, (X[:,i] .* X[:,j] for (i,j) in primitive[(d+1):end])...)
    work = 0.0
    alternate_limit = alternates === nothing ? 0 : min(3,options.populations-1)
    near_limit = alternate_limit > 0 ? PROJECTION_ALTERNATE_RELATIVE_MSE : PROJECTION_SEED_RELATIVE_MSE
    near = Tuple{Float64,Int,AbstractExpressionNode}[]
    for deep in (false, true)
        time_ns() < deadline_ns || break
        !deep && all(isnothing, (ops.sin, ops.cos, ops.exp)) && continue
        library = deep ? _deeper_short_terms(terms, d, primitive, ops) : terms
        library_work = length(library) * fraction
        work + library_work + 1 <= remaining || break
        work += library_work
        member, work = _try_short_library(P, y, library, dataset, options, ops, primitive,
            ids, scales, ymid, yscale, check_rows, work, fraction, remaining, near, near_limit;
            deadline_ns)
        member === nothing || return member, work
    end
    if ops.inv !== nothing && time_ns() < deadline_ns
        member, work = _short_quotient_seed(P, y, terms, dataset, options, ops, primitive,
            ids, scales, ymid, yscale, check_rows, work, fraction, remaining; deadline_ns)
        member === nothing || return member, work
    end
    if (ops.sqrt !== nothing || ops.log !== nothing) && time_ns() < deadline_ns
        member, work = _polynomial_link_seed(P, y, dataset, options, ops, primitive,
            ids, scales, ymid, yscale, check_rows, work, fraction, remaining; deadline_ns)
        member === nothing || return member, work
    end
    member, inverse_work = inverse_composition_seed(dataset, options; remaining=remaining-work, deadline_ns)
    work += inverse_work
    member === nothing || return member, work
    extra = alternate_limit > 0 ? similar(near,0) : nothing
    member, work = _conditional_short_search(dataset, options, ops, ids, scales, ymid, yscale,
        fit_rows, check_rows, y, work, remaining; near=extra, deadline_ns)
    member === nothing || return member, work
    member, additive_work = additive_projection_seed(dataset, options; remaining=remaining-work,
        near=extra, deadline_ns)
    work += additive_work
    member === nothing || return member, work
    member, quotient_work = sparse_mixed_quotient_seed(dataset, options; remaining=remaining-work, deadline_ns)
    work += quotient_work
    member === nothing || return member, work
    member, phase_work = multivariate_phase_seed(dataset, options, ops; remaining=remaining-work, deadline_ns)
    work += phase_work
    member === nothing || return member, work
    member, pair_work = residual_pair_seed(dataset, options; remaining=remaining-work, deadline_ns)
    work += pair_work
    member === nothing || return member, work
    member, response_work = denominator_projection_seed(dataset, options; remaining=remaining-work, deadline_ns)
    work += response_work
    member === nothing || return member, work
    member, inverse_work = inverse_composition_seed(dataset, options; remaining=remaining-work,
        deadline_ns, shared_background=true)
    work += inverse_work
    member === nothing || return member, work
    member, product_work = product_residual_seed(dataset, options; remaining=remaining-work, deadline_ns)
    work += product_work
    member === nothing || return member, work
    member, wave_work = wave_envelope_seed(dataset, options; remaining=remaining-work, deadline_ns)
    work += wave_work
    member === nothing || return member, work
    member, periodic_work = periodic_phase_seed(dataset, options; remaining=remaining-work, deadline_ns)
    work += periodic_work
    member === nothing || return member, work
    member, third_work = third_branch_seed(dataset, options; remaining=remaining-work, deadline_ns)
    work += third_work
    member === nothing || return member, work
    member, triple_work = triple_product_seed(dataset, options; remaining=remaining-work, deadline_ns)
    work += triple_work
    member === nothing || return member, work
    member, logsum_work = logsum_composition_seed(dataset, options; remaining=remaining-work, deadline_ns)
    work += logsum_work
    member === nothing || return member, work
    member, spectral_work = spectral_third_seed(dataset, options; remaining=remaining-work, deadline_ns)
    work += spectral_work
    member === nothing || return member, work
    member, deep_work = deep_composition_seed(dataset, options; remaining=remaining-work, deadline_ns)
    work += deep_work
    member === nothing || return member, work
    member, carrier_work = carrier_phase_seed(dataset, options; remaining=remaining-work, deadline_ns)
    work += carrier_work
    member === nothing || return member, work
    member, role_work = sparse_mixed_quotient_seed(dataset, options;
        remaining=remaining-work, deadline_ns, role_pairs=true)
    work += role_work
    member === nothing || return member, work
    member, phase_product_work = phase_product_seed(dataset, options; remaining=remaining-work, deadline_ns)
    work += phase_product_work
    member === nothing || return member, work
    # Defer approximate replays until the exact-search opportunities have run.
    sort!(near; by=candidate -> (candidate[1], candidate[2]))
    if extra !== nothing
        sort!(extra; by=candidate -> (candidate[1], candidate[2]))
        append!(near,extra)
    end
    primary = nothing
    seen = Set{Vector{Int}}()
    hold_scale = var(dataset.y[check_rows]; corrected=false)
    for (_, size, root) in near
        work + n / dataset.n + 1 <= remaining && time_ns() < deadline_ns || break
        shape = _expression_tokens(root, options, dataset.nfeatures)
        shape in seen && continue
        expr = create_expression(root, options, dataset)
        predicted, complete = eval_tree_array(expr, dataset.X[:,rows], options)
        work += n / dataset.n
        complete || continue
        residual = predicted .- dataset.y[rows]
        fit_mse = mean(abs2, view(residual, 1:nfit))
        hold_mse = mean(abs2, view(residual, (nfit+1):n))
        fit_mse <= near_limit * yscale^2 && hold_mse <= near_limit * hold_scale || continue
        strict_fit = fit_mse <= PROJECTION_SEED_RELATIVE_MSE * yscale^2 &&
            hold_mse <= PROJECTION_SEED_RELATIVE_MSE * hold_scale
        member, work = _score_initial_seed(dataset, options, root, size, work; max_relative_loss=near_limit)
        member === nothing && continue
        if primary === nothing && strict_fit &&
            member.loss <= PROJECTION_SEED_RELATIVE_MSE * dataset.baseline_loss
            primary = member
            alternate_limit == 0 && return primary,work
            push!(seen,shape)
        elseif alternate_limit > 0 && length(alternates) < alternate_limit
            push!(alternates,member)
            push!(seen,shape)
        end
        primary !== nothing && alternate_limit > 0 && length(alternates) == alternate_limit && break
    end
    return primary, work
end

const PROJECTION_SEED_RELATIVE_MSE = 0.05^2
const PROJECTION_ALTERNATE_RELATIVE_MSE = 0.12^2

function _try_short_library(P, y, terms, dataset::Dataset{T}, options, ops, primitive,
    ids, scales, ymid, yscale, check_rows, work, fraction, remaining, near, near_limit;
    deadline_ns=Inf) where {T}
    hold_fraction = length(check_rows) / dataset.n
    for group_indices in _short_groups(P, y, terms)
        limit = min(74., (remaining - work - 1 - hold_fraction) / fraction)
        limit >= 2 && time_ns() < deadline_ns || break
        group = terms[group_indices]
        loss, weights, p, calls = _joint_short_fit(P, y, group, limit; deadline_ns)
        work += calls * fraction
        tolerance = max(2e-9, 32 * eps(T))
        loss <= near_limit || continue
        root = _short_tree(dataset, options, ops, primitive, ids, scales, group, p, weights, ymid, yscale)
        expression = create_expression(root, options, dataset)
        size = compute_complexity(expression, options)
        check_constraints(expression, dataset, options, options.maxsize, size) || continue
        push!(near, (loss, size, root))
        loss <= tolerance^2 || continue
        predicted, complete = eval_tree_array(expression, dataset.X[:,check_rows], options)
        work += hold_fraction
        complete && maximum(abs, predicted .- dataset.y[check_rows]) <= tolerance * yscale || continue
        member, work = _score_initial_seed(dataset, options, root, size, work)
        member === nothing || return member, work
    end
    return nothing, work
end

# At fixed atom parameters, fit N - y*(D-1) = y. Use the true quotient for
# ranking and optimization, since small denominators can hide an implicit error.
function _atom_quotient(g, f, y)
    design = hcat(ones(length(y)), g, f, -y .* g)
    all(x -> isfinite(x) && abs(x) < 1e100, design) || return nothing
    fit = _full_rank_fit(design)
    fit === nothing && return nothing
    w = fit \ y
    denominator = 1 .+ w[4] .* g
    predicted = (w[1] .+ w[2] .* g .+ w[3] .* f) ./ denominator
    all(v -> isfinite(v) && abs(v) < 1e50, predicted) || return nothing
    return (; design, fit, w, denominator, predicted)
end

function _fit_atom_quotient(P, y, gterm, fterm, limit; deadline_ns=Inf)
    pg, pf = _initial_parameters(gterm), _initial_parameters(fterm)
    left = 1:length(pg)
    right = (length(pg)+1):(length(pg)+length(pf))
    calls = Ref(0)
    function profile(p, G)
        calls[] += 1
        g, gs = _short_column(P, gterm, view(p,left); derivatives=G !== nothing)
        f, fs = _short_column(P, fterm, view(p,right); derivatives=G !== nothing)
        result = _atom_quotient(g, f, y)
        if result === nothing || !_valid_short_slope(gs) || !_valid_short_slope(fs)
            G === nothing || fill!(G, 0)
            return 1e16, zeros(4)
        end
        (; design, fit, w, denominator, predicted) = result
        r = predicted - y
        if G !== nothing
            h = (2 / length(y)) .* r ./ denominator
            direct = [sum(h), dot(h,g), dot(h,f), -dot(h,predicted .* g)]
            # Differentiate the least-squares normal equations to include the
            # profile weights' response. Reuse the pivoted QR of the four columns.
            R = UpperTriangular(fit.R)
            q = similar(direct)
            q[fit.p] = R \ (R' \ direct[fit.p])
            adjoint_rows = design * q
            implicit = design * w - y
            dg = h .* (w[2] .- w[4] .* predicted) .-
                adjoint_rows .* (w[2] .- w[4] .* y) .- implicit .* (q[2] .- q[4] .* y)
            df = (h .- adjoint_rows) .* w[3] .- implicit .* q[3]
            _short_gradient!(view(G,left), gterm, P, gs, dg)
            _short_gradient!(view(G,right), fterm, P, fs, df)
            if !all(isfinite,G)
                fill!(G,0)
                return 1e16, zeros(4)
            end
        end
        return sum(abs2,r)/length(y), w
    end
    p = _short_parameters(profile, [pg;pf], calls, limit; deadline_ns)
    loss, w = profile(p, nothing)
    return loss, w, [p[left], p[right]], calls[]
end

function _short_quotient_seed(P, y, base_terms, dataset::Dataset{T}, options, ops, primitive,
    ids, scales, ymid, yscale, check_rows, work, fraction, remaining; deadline_ns=Inf) where {T}
    d = length(ids)
    atoms = Union{ProjectionTerm,RecursiveProjectionTerm}[
        t for t in base_terms if t.op === :id || (t.a <= d && t.b == 0 && t.carrier == 0)]
    for op in (:log,:sqrt)
        getproperty(ops,op) === nothing && continue
        for j in 1:d, k in (-1.0,1.0)
            push!(atoms, RecursiveProjectionTerm(:single,op,:none,j,0,0,k))
        end
    end
    work + length(atoms) * fraction + 1 <= remaining || return nothing, work
    B = reduce(hcat, [first(_short_column(P,t,_initial_parameters(t))) for t in atoms])
    work += length(atoms) * fraction
    valid = findall(col -> all(isfinite,col), eachcol(B))
    isempty(valid) && return nothing, work
    B, atoms = B[:,valid], atoms[valid]
    proposals = Tuple{Float64,Int,Int}[]
    for i in eachindex(atoms)
        time_ns() < deadline_ns || break
        g = view(B,:,i)
        baseline = _full_rank_fit(hcat(ones(length(y)),g,-y .* g))
        baseline === nothing && continue
        Q = Matrix(baseline.Q)
        residual = y - Q * (Q' * y)
        independent = B - Q * (Q' * B)
        norms = vec(sqrt.(sum(abs2,independent; dims=1)))
        gain = abs.(independent' * residual) ./ max.(norms,1e-12)
        gain[i] = 0
        for j in partialsortperm(gain, 1:min(3,length(atoms)); rev=true)
            gain[j] > 0 || continue
            work + fraction + 1 <= remaining || break
            result = _atom_quotient(g,view(B,:,j),y)
            work += fraction
            result === nothing && continue
            push!(proposals,(sum(abs2,result.predicted-y),i,j))
        end
    end
    seen = Set{Tuple{Tuple{Symbol,Int,Int,Int},Tuple{Symbol,Int,Int,Int}}}()
    hold_fraction = length(check_rows)/dataset.n
    for (_, gi, fi) in sort!(proposals)
        g, f = atoms[gi], atoms[fi]
        key = (_shape(g), _shape(f))
        key in seen && continue
        length(seen) >= 24 && break
        push!(seen,key)
        limit = min(74., (remaining-work-1-hold_fraction)/fraction)
        limit >= 2 && time_ns() < deadline_ns || break
        loss, w, params, calls = _fit_atom_quotient(P,y,g,f,limit; deadline_ns)
        work += calls*fraction
        tolerance = max(2e-9,32*eps(T))
        loss <= tolerance^2 || continue
        # Return to physical target units before emitting N and D. The outer
        # target center distributes over both the constant and g in D.
        c = w[2] + ymid/yscale*w[4]
        use_g = abs(c) > 1e-12 * max(1,abs(w[2]),abs(ymid/yscale*w[4]))
        ng, np, nw = use_g ? ([g,f], params, [w[1],c,w[3]]) :
            ([f], params[2:2], [w[1],w[3]])
        num = _short_tree(dataset,options,ops,primitive,ids,scales,ng,np,nw,ymid,yscale)
        den = _short_tree(dataset,options,ops,primitive,ids,scales,[g],params[1:1],[1.,w[4]],0.,1.)
        tree = constructorof(options.node_type)(; op=ops.inv,l=num,r=den)
        expression = create_expression(tree,options,dataset)
        size = compute_complexity(expression,options)
        check_constraints(expression,dataset,options,options.maxsize,size) || continue
        out, complete = eval_tree_array(expression,dataset.X[:,check_rows],options)
        work += hold_fraction
        complete && maximum(abs,out .- dataset.y[check_rows]) <= tolerance*yscale || continue
        member, work = _score_initial_seed(dataset,options,tree,size,work)
        member === nothing || return member,work
    end
    return nothing, work
end

include("ResidualProjectionSearch.jl")
