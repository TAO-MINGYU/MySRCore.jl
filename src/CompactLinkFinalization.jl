"""Propose concise, natively re-scored forms of already fitted analytic expressions."""
module CompactLinkFinalizationModule

using DynamicExpressions: Node, count_nodes, get_tree, with_contents
using ..CheckConstraintsModule: check_constraints
using ..ComplexityModule: compute_complexity
using ..CoreModule.OperatorsModule: safe_log, safe_sqrt
using ..HallOfFameModule: calculate_pareto_frontier, update_hall_of_fame!
using ..LossFunctionsModule: eval_cost
using ..PopulationSeedingModule: _ordinary_seed_problem
import ..StableAffineFinalizationModule as SA
import ..StableRationalFinalizationModule as SR

function polynomial(root::N, options) where {N}
    work = SR.PolynomialWork(N, SR.Budget(384, 16, 4096))
    form = SR.polynomial(root, options, work, true)
    scale = maximum(abs, values(form); init=zero(SR.Coefficient))
    filter!(term -> abs(last(term)) > scale / 10^13, form)
    for (monomial, value) in form
        unit = sign(value)
        abs(value-unit) <= 1//10^11 && (form[monomial] = unit)
    end
    return form, work
end

function collect_factor(form, work, options, ::Type{T}) where {T}
    best = SR.emit(form,options,work,T)
    N = typeof(best)
    add, multiply = SA.binary_index(options,:add), SA.binary_index(options,:multiply)
    for (index,atom) in enumerate(work.atoms)
        shared = filter(term -> index in term,collect(keys(form)))
        length(shared) >= 2 || continue
        group = SR.Polynomial()
        remainder = copy(form)
        for term in shared
            reduced = SR.monomial_difference(term,[index])
            group[reduced] = pop!(remainder,term)
        end
        outside = isempty(remainder) ? nothing : SR.emit(remainder,options,work,T)
        gain = maximum(abs,values(group))
        for scale in (one(gain),gain)
            weights = SR.Polynomial(term => coeff/scale for (term,coeff) in group)
            inner = SR.emit(weights,options,work,T)
            branch = N(;op=multiply,l=copy(atom),r=inner)
            if !isone(scale)
                branch = N(;op=multiply,l=N(;val=SA.rounded(T,scale)),r=branch)
            end
            result = outside === nothing ? branch : N(;op=add,l=copy(outside),r=branch)
            count_nodes(result) < count_nodes(best) && (best=result)
        end
    end
    return best
end

function reciprocal(root, options)
    if SA.kind(root,options) === :divide && root.l.degree == 0 && root.l.constant
        return root.l.val,root.r
    end
    if SA.kind(root,options) === :multiply
        for (scalar,other) in ((root.l,root.r),(root.r,root.l))
            scalar.degree == 0 && scalar.constant || continue
            result = reciprocal(other,options)
            result === nothing || return scalar.val*first(result),last(result)
        end
    end
    return nothing
end

function unit_denominator(root::N, options, ::Type{T}) where {N,T}
    form,work = polynomial(root.r,options)
    isempty(form) && return root
    leading = SR.leading(form,work)
    factor = form[leading]
    (isempty(leading) || isone(factor)) && return root
    for key in keys(form)
        form[key] /= factor
    end
    right = SR.emit(form,options,work,T)
    multiply = SA.binary_index(options,:multiply)
    left = N(;op=multiply,l=N(;val=SA.rounded(T,inv(factor))),r=root.l)
    leftform,leftwork = polynomial(left,options)
    return N(;op=root.op,l=SR.emit(leftform,options,leftwork,T),r=right)
end

function complete_square(form, work, options, ::Type{T}) where {T}
    terms = filter(!isempty, collect(keys(form)))
    squares = sort!([term[1] for term in terms if length(term)==2 && term[1]==term[2]])
    isempty(squares) && return nothing
    any(term -> length(term)==1,terms) || return nothing
    all(term -> (length(term)==1 && term[1] in squares) ||
                (length(term)==2 && term[1]==term[2]),terms) || return nothing
    constant = get(form, Int[], zero(SR.Coefficient))
    offset = constant
    N = eltype(work.atoms)
    add, multiply = SA.binary_index(options, :add), SA.binary_index(options, :multiply)
    result = nothing
    for index in squares
        variable = work.atoms[index]
        variable.degree == 0 && !variable.constant || return nothing
        a = form[[index,index]]
        b = get(form,[index],zero(SR.Coefficient))
        shift = b / (2a)
        shift_cost = a * shift^2
        abs(shift_cost) <= 64 * max(abs(a),abs(b),abs(constant)) || return nothing
        offset -= shift_cost
        shifted = iszero(shift) ? copy(variable) :
            N(; op=add, l=copy(variable), r=N(; val=SA.rounded(T, shift)))
        square = N(; op=multiply, l=shifted, r=copy(shifted))
        if !isone(a)
            square = N(; op=multiply, l=N(; val=SA.rounded(T, a)), r=square)
        end
        result = result === nothing ? square : N(; op=add, l=result, r=square)
    end
    abs(offset) <= 2eps(T)*abs(constant) && (offset=zero(SR.Coefficient))
    return iszero(offset) ? result : N(; op=add, l=result, r=N(; val=SA.rounded(T, offset)))
end

function phase_cost(x)
    digits = findfirst(i -> abs(round(x; digits=i) - x) <= 5e-11, 0:10)
    return something(digits, 12), abs(x)
end

function phase_candidate(value, shift, index)
    phase = rem2pi(value + shift, RoundNearest)
    half_turns = round(Int, phase / pi)
    phase -= half_turns * pi
    return (; phase, index, sign=isodd(half_turns) ? -1 : 1)
end

function link(root::N, options, normalize_scale, constant_scale, radical_scale, ::Type{T}) where {N,T}
    op = options.operators.unaops[root.op]
    op in (exp, sin, cos, log, sqrt, safe_log, safe_sqrt) || return root
    if (op === log || op === safe_log) && root.l.degree == 1 &&
        options.operators.unaops[root.l.op] === exp
        return root.l.l
    end
    if op === log || op === safe_log
        fraction = reciprocal(root.l,options)
        if fraction !== nothing && first(fraction) > 0
            numerator, denominator = fraction
            inner = link(N(; op=root.op,l=denominator),options,normalize_scale,constant_scale,radical_scale,T)
            minus = N(; op=SA.binary_index(options,:multiply),l=N(; val=-one(T)),r=inner)
            return isone(numerator) ? minus :
                N(; op=SA.binary_index(options,:add),l=N(; val=log(numerator)),r=minus)
        end
    end
    form, work = polynomial(root.l, options)
    add, multiply = SA.binary_index(options, :add), SA.binary_index(options, :multiply)
    affine(t, c) = iszero(c) ? t : N(; op=add, l=t, r=N(; val=T(c)))
    scaled(t, c) = isone(c) ? t : N(; op=multiply, l=N(; val=T(c)), r=t)
    if op in (exp, sin, cos)
        bias = SA.rounded(T, pop!(form, Int[], zero(SR.Coefficient)))
        direction = 1
        if op !== exp && !isempty(form)
            ordered = sort!(collect(keys(form)); lt=SR.monomial_less)
            if form[first(ordered)] < 0
                for key in ordered
                    form[key] = -form[key]
                end
                bias = -bias
                op === sin && (direction = -1)
            end
        end
        atom = SR.emit(form, options, work, T)
        op === exp && return scaled(N(; op=root.op, l=atom), exp(bias))
        alternate = findfirst(==(op === sin ? cos : sin), options.operators.unaops)
        current = phase_candidate(Float64(bias), 0.0, root.op)
        if alternate !== nothing
            other = phase_candidate(Float64(bias), op === sin ? -pi/2 : pi/2, alternate)
            phase_cost(other.phase) < phase_cost(current.phase) && (current = other)
        end
        phase = abs(current.phase) <= max(1e-12,32eps(T)) ? zero(T) : T(current.phase)
        return scaled(N(; op=current.index, l=affine(atom, phase)), direction * current.sign)
    end
    offset = get(form,Int[],zero(SR.Coefficient))
    factor = if constant_scale && (op===log || op===safe_log) && offset > 0
        offset
    elseif radical_scale && (op===sqrt || op===safe_sqrt)
        quadratic = [coefficient for (term,coefficient) in form
                     if length(term)==2 && first(term)==last(term) && coefficient>0]
        isempty(quadratic) ? one(SR.Coefficient) : minimum(quadratic)
    elseif normalize_scale
        maximum(abs(last(term)) for term in form if !isempty(first(term));init=zero(SR.Coefficient))
    else
        one(SR.Coefficient)
    end
    iszero(factor) && (factor = one(SR.Coefficient))
    for key in keys(form)
        form[key] /= factor
    end
    atom = complete_square(form, work, options, T)
    atom === nothing && (atom = SR.emit(form, options, work, T))
    outer = N(; op=root.op, l=atom)
    scale = SA.rounded(T, factor)
    if atom.degree==1 && options.operators.unaops[atom.op]===exp
        if op === log || op === safe_log
            return affine(atom.l,log(scale))
        end
        phase = scaled(atom.l,T(0.5))
        return scaled(N(;op=atom.op,l=phase),sqrt(scale))
    end
    return op === log || op === safe_log ? affine(outer, log(scale)) : scaled(outer, sqrt(scale))
end

function visit(root::N, options, normalize_scale, constant_scale, radical_scale, ::Type{T}) where {N,T}
    root.degree == 0 && return root
    left = visit(root.l, options, normalize_scale, constant_scale, radical_scale, T)
    if root.degree == 1
        rebuilt = N(; op=root.op, l=left)
        return try
            link(rebuilt, options, normalize_scale, constant_scale, radical_scale, T)
        catch error
            error isa Union{SA.UnsupportedAffineRepair,SR.UnsupportedRationalRepair} || rethrow()
            rebuilt
        end
    end
    right = visit(root.r, options, normalize_scale, constant_scale, radical_scale, T)
    kind = SA.kind(root,options)
    rebuilt = N(; op=root.op, l=left, r=right)
    if kind === :multiply
        for (other,possible_fraction) in ((left,right),(right,left))
            fraction = reciprocal(possible_fraction,options)
            fraction === nothing && continue
            scale,den = fraction
            numerator = isone(scale) ? other : N(; op=root.op,l=N(; val=scale),r=other)
            division = findfirst(==(/),options.operators.binops)
            rebuilt = N(; op=division,l=numerator,r=den)
            kind = :divide
            break
        end
    end
    normalize_scale && kind === :divide || return rebuilt
    return try
        unit_denominator(rebuilt,options,T)
    catch error
        error isa Union{SA.UnsupportedAffineRepair,SR.UnsupportedRationalRepair} || rethrow()
        rebuilt
    end
end

function compact_expression(expression, options, normalize_scale;
    constant_scale=false, collect_factors=false, radical_scale=false)
    root = get_tree(expression)
    T = eltype(root)
    revised = visit(root, options, normalize_scale, constant_scale, radical_scale, T)
    expanded = try
        form, work = polynomial(revised, options)
        collect_factors ? collect_factor(form,work,options,T) : SR.emit(form,options,work,T)
    catch error
        error isa Union{SA.UnsupportedAffineRepair,SR.UnsupportedRationalRepair} || rethrow()
        revised
    end
    if compute_complexity(with_contents(expression,expanded),options) <=
        compute_complexity(with_contents(expression,revised),options)
        revised = expanded
    end
    revised == root && return nothing
    return with_contents(expression, revised)
end

function scalar_description_length(expression)
    description = 0
    for node in get_tree(expression)
        if node.degree==0 && node.constant
            value = Float64(node.val)
            digits = findfirst(i -> abs(round(value;digits=i)-value) <=
                                   1e-10*max(1.,abs(value)),0:10)
            description += something(digits,12)
        end
    end
    return description
end

function publish_concise!(halls, datasets, options)
    options.should_simplify || return
    any(isnothing, (SA.binary_index(options, :add), SA.binary_index(options, :multiply))) && return
    for (hof, data) in zip(halls, datasets)
        _ordinary_seed_problem(data, options) || continue
        tolerance = max(1e-20, 256eps(eltype(data.X))^2) * data.baseline_loss
        for member in calculate_pareto_frontier(hof)
            member.loss <= 1e-6 * data.baseline_loss || continue
            size = compute_complexity(member, options)
            for (normalize_scale,constant_scale,collect_factors,radical_scale) in
                    ((false,false,false,false),(true,false,false,false),(true,true,false,false),
                     (true,true,true,false),(true,true,true,true))
                expression = compact_expression(member.tree, options, normalize_scale;
                    constant_scale,collect_factors,radical_scale)
                expression === nothing && continue
                candidate = copy(member)
                candidate.tree = expression
                complexity = compute_complexity(candidate, options)
                1 <= complexity <= size || continue
                check_constraints(expression, data, options, options.maxsize, complexity) || continue
                cost, loss = eval_cost(data, candidate, options; complexity)
                isfinite(cost) && loss <= member.loss + tolerance || continue
                candidate.cost, candidate.loss = cost, loss
                slot = hof.members[complexity]
                if hof.exists[complexity] && loss <= slot.loss+tolerance &&
                    scalar_description_length(candidate.tree) < scalar_description_length(slot.tree)
                    hof.members[complexity] = candidate
                else
                    update_hall_of_fame!(hof, candidate, data, options)
                end
            end
        end
    end
    return nothing
end

end
