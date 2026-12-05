using Optim: Optim

function _oscillation_profile!(basis, phase, target, n, op, frequency)
    target_mean = 0.0
    basis_mean = 0.0
    @inbounds for index in 1:n
        basis[index] = op(frequency * phase[index])
        basis_mean += basis[index]
        target_mean += target[index]
    end
    basis_mean /= n
    target_mean /= n
    cross = 0.0
    energy = 0.0
    @inbounds for index in 1:n
        centered = basis[index] - basis_mean
        cross += centered * (target[index] - target_mean)
        energy += abs2(centered)
    end
    energy > 1e-28 || return Inf, 0.0, 0.0
    amplitude = cross / energy
    offset = target_mean - amplitude * basis_mean
    error = 0.0
    @inbounds for index in 1:n
        error += abs2(amplitude * basis[index] + offset - target[index])
    end
    return error / n, offset, amplitude
end

function _refine_oscillation(probe, n, frequency, radius)
    lower = max(-frequency, -radius)
    result = Optim.optimize(
        shift -> first(probe(frequency + shift, n)), lower, radius, Optim.Brent();
        abs_tol=eps(Float64), rel_tol=2 * eps(Float64), iterations=40, show_warnings=false,
    )
    return frequency + Optim.minimizer(result)
end

function _oscillation_tree(dataset::Dataset{T}, options, degree, operator, add, multiply,
    frequency, offset, amplitude, input_scale, target_scale) where {T}
    for _ in 1:degree
        frequency /= input_scale
    end
    abs(offset) <= max(1e-14, 32 * eps(T)) * abs(amplitude) && (offset = 0.0)
    coefficient = T(frequency)
    bias = T(offset * target_scale)
    gain = T(amplitude * target_scale)
    all(isfinite, (coefficient, bias, gain)) && !iszero(coefficient) && !iszero(gain) ||
        return nothing
    iszero(bias) || add !== nothing || return nothing

    node = constructorof(options.node_type)
    tree = node(T; feature=1)
    for _ in 2:degree
        tree = node(; op=multiply, l=tree, r=node(T; feature=1))
    end
    isone(coefficient) || (tree = node(; op=multiply, l=node(; val=coefficient), r=tree))
    tree = node(; op=operator, l=tree)
    isone(gain) || (tree = node(; op=multiply, l=node(; val=gain), r=tree))
    iszero(bias) || (tree = node(; op=add, l=node(; val=bias), r=tree))
    return tree
end

function _window_variance(target, n)
    window = @view target[1:n]
    return sum(abs2, window .- mean(window)) / n
end

"""Profile one-variable sine and cosine seeds on successively wider training windows."""
function oscillation_seed(dataset::Dataset{T}, options::AbstractOptions) where {T}
    dataset.nfeatures == 1 && dataset.n >= 32 || return nothing, 0.0
    _ordinary_seed_problem(dataset, options) || return nothing, 0.0
    unary = options.operators.unaops
    operators = [(op, findfirst(fn -> fn === op, unary)) for op in (sin, cos)]
    all(pair -> pair[2] === nothing, operators) && return nothing, 0.0
    binary = options.operators.binops
    add = findfirst(op -> op === (+), binary)
    multiply = findfirst(op -> op === (*), binary)
    multiply === nothing && return nothing, 0.0

    n = min(dataset.n, 2048)
    rows = round.(Int, range(1, dataset.n; length=n))
    inputs = Float64.(dataset.X[1, rows])
    target = Float64.(dataset.y[rows])
    input_scale, target_scale = maximum(abs, inputs), maximum(abs, target)
    isfinite(input_scale) && input_scale > 0 && isfinite(target_scale) && target_scale > 0 ||
        return nothing, 0.0
    order = sortperm(inputs; by=abs)
    inputs = inputs[order] ./ input_scale
    target = target[order] ./ target_scale
    variance = _window_variance(target, n)
    variance > 0 || return nothing, 0.0

    initial_size = clamp(n ÷ 32, 16, 32)
    while initial_size < min(128, n) && _window_variance(target, initial_size) < 1e-8 * variance
        initial_size = min(2 * initial_size, 128, n)
    end
    basis = Vector{Float64}(undef, n)
    evaluations = 0.0
    best_tree = nothing
    best_loss = 8 * eps(T) * variance
    best_size = 0
    for degree in 1:4
        phase = inputs .^ degree
        initial_low, initial_high = extrema(@view phase[1:initial_size])
        width = initial_high - initial_low
        width > 0 || continue
        step = π / (5 * width)
        # Bound both the number of resolved local periods and the largest phase.
        grid_size = min(640, floor(Int, 1e8 / step))
        grid_size >= 2 || continue
        full_low, full_high = extrema(phase)
        for (op, operator) in operators
            operator === nothing && continue
            function probe(frequency, size)
                evaluations += size / dataset.n
                return _oscillation_profile!(basis, phase, target, size, op, frequency)
            end
            errors = [first(probe(index * step, initial_size)) for index in 1:grid_size]
            minima = [index for index in 1:(grid_size - 1) if
                errors[index] <= errors[index + 1] && (index == 1 || errors[index] <= errors[index - 1])]
            sort!(minima; by=index -> errors[index])
            for index in Iterators.take(minima, 4)
                frequency = _refine_oscillation(probe, initial_size, index * step, step)
                size = initial_size
                error, offset, amplitude = probe(frequency, size)
                while size < n && error <= 0.2 * _window_variance(target, size)
                    size = min(2 * size, n)
                    low, high = extrema(@view phase[1:size])
                    frequency = _refine_oscillation(probe, size, frequency, π / (3 * (high - low)))
                    error, offset, amplitude = probe(frequency, size)
                end
                size == n && error < best_loss && frequency * (full_high - full_low) >= 2 * π || continue
                tree = _oscillation_tree(dataset, options, degree, operator, add, multiply,
                    frequency, offset, amplitude, input_scale, target_scale)
                tree === nothing && continue
                expression = create_expression(tree, options, dataset)
                complexity = compute_complexity(expression, options)
                0 < complexity <= options.maxsize &&
                    check_constraints(expression, dataset, options, options.maxsize, complexity) || continue
                best_tree, best_loss, best_size = tree, error, complexity
            end
        end
    end
    return _score_initial_seed(dataset, options, best_tree, best_size, evaluations)
end
