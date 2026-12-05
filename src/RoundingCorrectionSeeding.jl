using ..CoreModule: BasicDataset, batch, dataset_fraction

function _rounding_base(inputs, target)
    best = nothing
    fewest = length(target) + 1
    for feature in axes(inputs, 1)
        changes = 0
        nearby = true
        @inbounds for row in eachindex(target)
            base = inputs[feature, row]
            observed = target[row]
            if !isfinite(base) || !isfinite(observed) || abs(observed - base) > 4 * eps(abs(base))
                nearby = false
                break
            end
            changes += observed != base
        end
        nearby || continue
        changes == 0 && return nothing
        if 12 <= changes <= length(target) ÷ 3 && changes < fewest
            best, fewest = feature, changes
        end
    end
    return best
end

function _rounding_threshold(scores, changed, change_count)
    order = sortperm(scores; rev=true)
    errors = change_count
    best = length(scores)
    thresholds = Float64[]
    @inbounds for index in 1:(length(order) - 1)
        row = order[index]
        score = scores[row]
        score > 0 || break
        errors += changed[row] ? -1 : 1
        next = scores[order[index + 1]]
        score > next && errors <= best || continue
        if errors < best
            empty!(thresholds)
            best = errors
        end
        push!(thresholds, (score + max(0.0, next)) / 2)
    end
    isempty(thresholds) && return best, 0.0
    return best, thresholds[length(thresholds) ÷ 2 + 1]
end

function _fit_rounding_correction(left, right, changed, op, orientation, direction)
    count_changed = count(changed)
    scores = similar(left)
    # Around 1 the upward spacing is twice the downward spacing. The first
    # rounded change begins halfway from 1 to the next value on that side.
    midpoint = direction < 0 ? eps(Float64) / 4 : eps(Float64) / 2
    function profile(frequency)
        scores .= orientation .* left .* op.(frequency .* right)
        errors, threshold = _rounding_threshold(scores, changed, count_changed)
        amplitude = threshold > 0 ? midpoint / threshold : Inf
        return errors, amplitude, frequency
    end
    _, _, center = minimum(profile(f) for f in range(0.25, 16; length=96))
    fitted = [profile(f) for f in range(max(0.01, center - 0.2), center + 0.2; length=81)]
    best = minimum(first, fitted)
    tied = filter(fit -> first(fit) == best, fitted)
    _, amplitude, frequency = tied[length(tied) ÷ 2 + 1]
    return best, direction * orientation * amplitude, frequency
end

function _rounding_tree(options, base, left, right, add, multiply, operator, amplitude, frequency)
    node = constructorof(options.node_type)
    argument = node(; op=multiply, l=node(; val=frequency), r=node(Float64; feature=right))
    wave = node(; op=operator, l=argument)
    term = node(; op=multiply, l=node(; val=amplitude), r=node(Float64; feature=left))
    correction = node(; op=multiply, l=term, r=wave)
    multiplier = node(; op=add, l=node(; val=1.0), r=correction)
    return node(; op=multiply, l=multiplier, r=node(Float64; feature=base))
end

rounding_correction_seed(::Dataset, ::AbstractOptions) = (nothing, 0.0)

"""Find a rounded multiplicative correction only when a feature nearly equals the label."""
function rounding_correction_seed(dataset::BasicDataset{Float64,Float64}, options::AbstractOptions)
    3 <= dataset.nfeatures <= 4 && 60 <= dataset.n <= 16384 || return nothing, 0.0
    _ordinary_seed_problem(dataset, options) || return nothing, 0.0
    binary = options.operators.binops
    add = findfirst(op -> op === (+), binary)
    multiply = findfirst(op -> op === (*), binary)
    (add === nothing || multiply === nothing) && return nothing, 0.0
    unary = options.operators.unaops
    operators = [(op, findfirst(fn -> fn === op, unary)) for op in (sin, cos)]
    all(pair -> pair[2] === nothing, operators) && return nothing, 0.0

    target = dataset.y
    base = _rounding_base(dataset.X, target)
    base === nothing && return nothing, 0.0
    other_features = filter(!=(base), collect(axes(dataset.X, 1)))
    scales = [maximum(abs, @view dataset.X[feature, :]) for feature in axes(dataset.X, 1)]
    all(scale -> isfinite(scale) && scale > 0, scales) || return nothing, 0.0
    normalized = dataset.X ./ scales
    base_values = @view dataset.X[base, :]
    residual = (target .- base_values) .* sign.(base_values)
    fit_rows = [row for row in eachindex(target) if mod(row, 5) != 2]
    held_rows = collect(2:5:dataset.n)

    evaluations = 0.0
    best_improvement = 0
    selected = nothing
    for direction in (-1, 1)
        changed = direction .* residual[fit_rows] .> 0
        count_changed = count(changed)
        count_changed >= 10 || continue
        for left in other_features, right in other_features, (op, operator) in operators
            left != right && operator !== nothing || continue
            left_values = normalized[left, fit_rows]
            right_values = normalized[right, fit_rows]
            for orientation in (-1, 1)
                errors, amplitude, frequency = _fit_rounding_correction(
                    left_values, right_values, changed, op, orientation, direction
                )
                evaluations += (96 + 81) * length(fit_rows) / dataset.n
                improvement = count_changed - errors
                isfinite(amplitude) && improvement >= 0.2 * count_changed && improvement > best_improvement || continue
                best_improvement = improvement
                selected = (; left, right, op, operator, orientation, direction, amplitude, frequency)
            end
        end
    end
    selected === nothing && return nothing, evaluations
    (; left, right, op, operator, orientation, direction, amplitude, frequency) = selected
    function construct(a, w)
        tree = _rounding_tree(options, base, left, right, add, multiply,
            operator, a / scales[left], w / scales[right])
        expression = create_expression(tree, options, dataset)
        complexity = compute_complexity(expression, options)
        return expression, complexity
    end
    trial, complexity = construct(amplitude, frequency)
    0 < complexity <= options.maxsize && check_constraints(trial, dataset, options, options.maxsize, complexity) ||
        return nothing, evaluations

    held = batch(dataset, held_rows)
    node = constructorof(options.node_type)
    direct = create_expression(node(Float64; feature=base), options, dataset)
    _, held_baseline_loss = eval_cost(held, direct, options)
    _, held_loss = eval_cost(held, trial, options; complexity)
    evaluations += 2 * dataset_fraction(held)
    held_baseline_loss > 0 && held_loss <= 0.8^2 * held_baseline_loss || return nothing, evaluations

    # Keep the support and sign discovered without the held-out labels. Refit
    # its continuous parameters on all training observations for the final seed.
    changed = direction .* residual .> 0
    _, amplitude, frequency = _fit_rounding_correction(
        normalized[left, :], normalized[right, :], changed, op, orientation, direction
    )
    evaluations += 96 + 81
    isfinite(amplitude) || return nothing, evaluations
    expression, complexity = construct(amplitude, frequency)
    0 < complexity <= options.maxsize && check_constraints(expression, dataset, options, options.maxsize, complexity) ||
        return nothing, evaluations
    _, held_loss = eval_cost(held, expression, options; complexity)
    evaluations += dataset_fraction(held)
    held_loss <= 0.8^2 * held_baseline_loss || return nothing, evaluations
    _, direct_loss = eval_cost(dataset, direct, options)
    cost, loss = eval_cost(dataset, expression, options; complexity)
    evaluations += 2
    isfinite(cost) && direct_loss > 0 && loss <= 0.8^2 * direct_loss || return nothing, evaluations
    member = PopMember(expression, cost, loss, options, complexity; deterministic=options.deterministic)
    return member, evaluations
end
