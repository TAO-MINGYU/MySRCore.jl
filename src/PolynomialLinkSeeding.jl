# Express one normalized link around a sparse linear/quadratic phase.
function _polynomial_link_tree(c, op, bias, gain, dataset::Dataset{T}, options,
    ops, primitive, ids, scales) where {T}
    cutoff = max(1e-11,8*eps(T)) * maximum(abs,c)
    support = findall(i -> abs(c[i+1]) > cutoff, eachindex(primitive))
    0 < length(support) <= 7 || return nothing
    # A positive common phase factor is unidentifiable. Normalize a leading
    # physical coefficient to unit magnitude and absorb the factor into y.
    leading = argmax(j -> (primitive[j][2] != 0, -j), support)
    a,b = primitive[leading]
    unit = abs(c[leading+1]) / scales[a] / (b == 0 ? 1 : scales[b])
    isfinite(unit) && unit > 0 || return nothing
    coefficients = [c[1]; c[support .+ 1]] ./ unit
    group = [ProjectionTerm(:id,j,0,0,0,0) for j in support]
    phase = _short_tree(dataset,options,ops,primitive,ids,scales,group,
        fill(Float64[],length(group)),coefficients,0.,1.)
    if op === :log
        bias += gain * log(unit)
    else
        gain *= sqrt(unit)
    end
    isfinite(T(gain)) && isfinite(T(bias)) || return nothing
    node = constructorof(options.node_type)
    tree = node(;op=getproperty(ops,op), l=phase)
    isone(T(gain)) || (tree = node(;op=ops.multiply,l=node(;val=T(gain)),r=tree))
    abs(bias) <= max(1e-12,8*eps(T))*abs(gain) ||
        (tree = node(;op=ops.add,l=node(;val=T(bias)),r=tree))
    return tree
end

function _polynomial_link_seed(P, y, dataset::Dataset{T}, options, ops, primitive,
    ids, scales, ymid, yscale, check_rows, work, fraction, remaining; deadline_ns=Inf) where {T}
    basis = hcat(ones(length(y)),P)
    size(basis,2)+1 < length(y) || return nothing, work
    hold_fraction = length(check_rows) / dataset.n
    tol = max(2e-9,32*eps(T))
    function admit(c, op, offset, amplitude)
        work + hold_fraction + 1 <= remaining && time_ns() < deadline_ns || return nothing
        tree = _polynomial_link_tree(c,op,offset,amplitude,dataset,options,
            ops,primitive,ids,scales)
        tree === nothing && return nothing
        ex = create_expression(tree,options,dataset)
        complexity = compute_complexity(ex,options)
        check_constraints(ex,dataset,options,options.maxsize,complexity) || return nothing
        pred, complete = eval_tree_array(ex,dataset.X[:,check_rows],options)
        work += hold_fraction
        complete && maximum(abs,pred .- dataset.y[check_rows]) <= tol*yscale || return nothing
        member, work = _score_initial_seed(dataset,options,tree,complexity,work)
        return member
    end
    if ops.sqrt !== nothing && work + fraction + hold_fraction + 1 <= remaining
        # (y-h)^2 = Q(x). Fit y^2 on [B(x),y] to identify h and Q in one solve.
        inverse = _full_rank_fit(hcat(basis,y))
        work += fraction
        if inverse !== nothing
            fit = inverse \ (y.^2)
            h = last(fit)/2
            c = fit[1:end-1]
            c[1] += h*h
            values = basis*c
            if minimum(values) >= 0
                root = sqrt.(values)
                for sign in (-1,1)
                    maximum(abs,h .+ sign .* root .- y) <= tol || continue
                    member = admit(c,:sqrt,ymid+yscale*h,yscale*sign)
                    member === nothing || return member, work
                end
            end
        end
    end
    ops.log === nothing && return nothing, work
    work + fraction + hold_fraction + 1 <= remaining || return nothing, work
    inverse = _full_rank_fit(basis)
    inverse === nothing && return nothing, work
    # If y = log(Q)/k, expm1(k*y)/k is polynomial. Use this finite limit
    # near zero and evaluate each proposal on the original logarithmic scale.
    for direction in (-1,1)
        best_loss, best_k, best_c = Inf, 0.0, Float64[]
        function probe(s)
            work + fraction + hold_fraction + 1 <= remaining && time_ns() < deadline_ns || return Inf
            work += fraction
            k = direction*s
            transformed = expm1.(k .* y) ./ k
            all(isfinite,transformed) || return Inf
            c = inverse \ transformed
            phase = k .* (basis*c)
            minimum(phase) > -1 || return Inf
            loss = mean(abs2,log1p.(phase) ./ k .- y)
            if loss < best_loss
                best_loss, best_k, best_c = loss, k, c
            end
            return loss
        end
        grid = (0.04,0.12,0.35,1.,2.5,6.,12.)
        losses = map(probe,grid)
        i = argmin(losses)
        isfinite(losses[i]) || continue
        low, high = grid[max(1,i-1)],grid[min(length(grid),i+1)]
        Optim.optimize(probe,low,high,Optim.Brent(); iterations=56,
            abs_tol=eps(Float64),rel_tol=4eps(Float64),show_warnings=false)
        best_loss <= tol^2 || continue
        c = best_k .* best_c
        c[1] += 1
        member = admit(c,:log,ymid,yscale/best_k)
        member === nothing || return member, work
    end
    return nothing, work
end
