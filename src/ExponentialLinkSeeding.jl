# Both links are monotone in their argument. A quadratic argument permits
# one change of direction, including with a negative outer amplitude.
function _link_turns(x, y, tolerance)
    ordered = y[sortperm(x)]
    direction = 0
    turns = 0
    for i in 2:length(ordered)
        delta = ordered[i] - ordered[i - 1]
        abs(delta) <= tolerance && continue
        next = signbit(delta) ? -1 : 1
        turns += direction != 0 && direction != next
        direction = next
    end
    return turns
end

function _link_basis(phase, reciprocal)
    if reciprocal
        return map(phase) do z
            t = exp(-abs(z))
            z >= 0 ? t / (1 + t) : 1 / (1 + t)
        end
    end
    return exp.(phase .- maximum(phase))
end

# Solve offset and gain exactly at each trial polynomial. Their derivatives
# drop out because the least-squares residual is orthogonal to [1, basis].
function _link_profile(design, target, theta, reciprocal, gradient)
    phase = design * theta
    h = _link_basis(phase, reciprocal)
    centered = h .- mean(h)
    energy = sum(abs2, centered)
    if !isfinite(energy) || energy <= eps(Float64)^2
        gradient === nothing || fill!(gradient, 0.0)
        return Inf, 0.0, 0.0, 0.0
    end
    gain = sum(centered .* target) / energy
    offset = mean(target) - gain * mean(h)
    residual = offset .+ gain .* h .- target
    if gradient !== nothing
        slope = reciprocal ? -h .* (1 .- h) : h
        gradient .= (2 * gain / length(target)) .* (design' * (residual .* slope))
    end
    return sum(abs2, residual) / length(target), offset, gain, reciprocal ? 0.0 : maximum(phase)
end

struct LinkSeedBudgetExhausted <: Exception end

function _fit_link(x, y, degree, reciprocal, calls, call_budget)
    polynomial = degree == 1 ? hcat(ones(length(x)), x) : hcat(ones(length(x)), x, x.^2)
    initial_fit = _full_rank_fit(polynomial)
    initial_fit === nothing && return nothing
    design = reciprocal ? polynomial : polynomial[:, 2:end]
    low, high = extrema(y)
    span = high - low
    tolerance = Optim.Options(; iterations=75, f_calls_limit=125, g_abstol=2e-15)
    best = nothing
    # Initialize from padded data extrema. An exponential may have either
    # amplitude sign; the reciprocal link is symmetric under p -> -p.
    for side in (reciprocal ? (0.05, 0.5) : (-0.1, 0.1))
        calls[] + 2 <= call_budget || break
        transformed = if reciprocal
            log.((high .+ side * span .- y) ./ (y .- low .+ side * span))
        else
            offset = side < 0 ? low + side * span : high + side * span
            log.(abs.(y .- offset))
        end
        start = initial_fit \ transformed
        reciprocal || (start = start[2:end])
        all(isfinite, start) || continue
        function objective(F, G, theta)
            # Stop the line search without passing it a fabricated objective.
            # Keep one pass for recomputing any completed fit below.
            calls[] + 2 <= call_budget || throw(LinkSeedBudgetExhausted())
            calls[] += 1
            loss = first(_link_profile(design, y, theta, reciprocal, G))
            return F === nothing ? nothing : loss
        end
        fit = try
            Optim.optimize(Optim.only_fg!(objective), start, Optim.BFGS(), tolerance)
        catch error
            error isa LinkSeedBudgetExhausted || rethrow()
            break
        end
        theta = Optim.minimizer(fit)
        calls[] += 1
        loss, offset, gain, shift = _link_profile(design, y, theta, reciprocal, nothing)
        if isfinite(loss) && (best === nothing || loss < best.loss)
            best = (; loss, offset, gain, shift, theta=reciprocal ? theta : [0.0; theta])
            loss <= 1e-26 && break
        end
    end
    return best
end

function _link_seed_tree(dataset::Dataset{T}, options, feature, fit, reciprocal, operators,
    xmid, xscale, ymid, yscale) where {T}
    (; add, multiply, divide, exponential) = operators
    node = constructorof(options.node_type)
    variable() = node(T; feature)
    c = fit.theta
    q = length(c) == 3 ? c[3] / xscale^2 : 0.0
    m = c[2] / xscale - 2 * xmid * q
    k = c[1] - xmid * (m + xmid * q)
    amplitude = fit.gain * yscale
    if !reciprocal
        amplitude *= exp(k - fit.shift)
        k = 0.0
    end
    offset = fit.offset * yscale + ymid
    all(isfinite, T.((q, m, k, amplitude, offset))) || return nothing
    iszero(T(amplitude)) && return nothing
    attach(op, a, tree) = node(; op, l=node(; val=T(a)), r=tree)
    scale(a, tree) = isone(T(a)) ? tree : attach(multiply, a, tree)
    bias(a, tree) = iszero(T(a)) ? tree : attach(add, a, tree)
    inner = iszero(T(q)) ? node(; val=T(m)) : bias(m, scale(q, variable()))
    phase = bias(k, node(; op=multiply, l=inner, r=variable()))
    linked = node(; op=exponential, l=phase)
    signal = reciprocal ? attach(divide, amplitude, bias(1, linked)) : scale(amplitude, linked)
    return bias(offset, signal)
end

"""One exact-fit exponential or reciprocal-exponential seed, using training rows only."""
function exponential_link_seed(dataset::Dataset{T}, options::AbstractOptions;
    remaining=something(options.max_evals, Inf)) where {T}
    remaining > 1 || return nothing, 0.0
    _ordinary_seed_problem(dataset, options) || return nothing, 0.0
    ops = options.operators
    exponential = findfirst(==(exp), ops.unaops)
    add, multiply, divide = (findfirst(==(f), ops.binops) for f in (+, *, /))
    any(isnothing, (exponential, add, multiply)) && return nothing, 0.0
    operators = (; exponential, add, multiply, divide)
    n = min(dataset.n, 192)
    nfit = 3 * n ÷ 4
    nfit >= 5 || return nothing, 0.0
    rows = round.(Int, range(1, dataset.n; length=n))
    raw_y = Float64.(dataset.y[rows])
    target = view(raw_y, 1:nfit)
    low, high = extrema(target)
    ymid, yscale = low / 2 + high / 2, high / 2 - low / 2
    isfinite(yscale) && yscale > 0 || return nothing, 0.0
    y = (raw_y .- ymid) ./ yscale
    all(isfinite, y) || return nothing, 0.0
    tolerance = max(1e-9, 32 * eps(T))
    evaluations = 0.0
    for feature in 1:dataset.nfeatures
        raw_x = Float64.(dataset.X[feature, rows])
        low, high = extrema(view(raw_x, 1:nfit))
        xmid, xscale = low / 2 + high / 2, high / 2 - low / 2
        isfinite(xscale) && xscale > 0 || continue
        x = (raw_x .- xmid) ./ xscale
        all(isfinite, x) || continue
        train_x, train_y = view(x, 1:nfit), view(y, 1:nfit)
        turns = _link_turns(train_x, train_y, tolerance)
        turns > 1 && continue
        for degree in (1 + turns):2, reciprocal in (false, true)
            reciprocal && divide === nothing && continue
            calls = Ref(0)
            # Reserve the held-out training check and final native evaluation.
            call_budget = ((remaining - evaluations - 1) * dataset.n - (n - nfit)) / nfit
            call_budget >= 2 || return nothing, evaluations
            fit = _fit_link(train_x, train_y, degree, reciprocal, calls, call_budget)
            evaluations += calls[] * nfit / dataset.n
            (fit === nothing || fit.loss > tolerance^2) && continue
            hold = view(x, (nfit + 1):n)
            phase = evalpoly.(hold, Ref(Tuple(fit.theta)))
            basis = reciprocal ? _link_basis(phase, true) : exp.(phase .- fit.shift)
            error = maximum(abs, fit.offset .+ fit.gain .* basis .- view(y, (nfit + 1):n))
            evaluations += length(hold) / dataset.n
            error <= tolerance || continue
            tree = _link_seed_tree(dataset, options, feature, fit, reciprocal, operators,
                xmid, xscale, ymid, yscale)
            tree === nothing && continue
            expression = create_expression(tree, options, dataset)
            size = compute_complexity(expression, options)
            check_constraints(expression, dataset, options, options.maxsize, size) || continue
            member, evaluations = _score_initial_seed(dataset, options, tree, size, evaluations)
            member === nothing || return member, evaluations
        end
    end
    return nothing, evaluations
end
