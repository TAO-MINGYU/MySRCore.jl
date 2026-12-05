# Arrays belong to one residual optimizer and never enter a model or checkpoint.
struct _ProjectionArrays
    design::Matrix{Float64}
    offset::Vector{Float64}
    target::Vector{Float64}
    scales::Vector{Float64}
    weights::Union{Nothing,Vector{Float64}}
end

mutable struct _ProjectionArrayCache
    arrays::Union{Nothing,_ProjectionArrays}
end
_ProjectionArrayCache() = _ProjectionArrayCache(nothing)

function _projection_arrays!(owner::_ProjectionArrayCache, dataset, columns::Int)
    arrays = owner.arrays
    weighted = dataset.weights !== nothing
    if arrays === nothing || size(arrays.design) != (dataset.n, columns) ||
        (arrays.weights !== nothing) != weighted
        arrays = _ProjectionArrays(Matrix{Float64}(undef, dataset.n, columns),
            Vector{Float64}(undef, dataset.n), Vector{Float64}(undef, dataset.n),
            Vector{Float64}(undef, columns),
            weighted ? Vector{Float64}(undef, dataset.n) : nothing)
        owner.arrays = arrays
    end
    return arrays
end

"""Fit the same affine basis while consuming borrowed predictions immediately.

The returned parameter vector owns its storage. Offset/design/target/scales and
weights are private scratch; each call replaces their contents before use. Even
unchanged training targets and weights are read at their original point in the
probe sequence, preserving native evaluation order and invalid-domain recovery.
"""
Base.@noinline function _project_linear_block_workspace(f, parameters, block, refs,
    dataset, member, options, room, owner::_ProjectionArrayCache, svd_cache)
    room(length(block) + 1) || return nothing
    proposal = copy(parameters)
    proposal[block] .= zero(eltype(proposal))
    function probe()
        _set_search_parameters!(member.tree, proposal, refs)
        _record_optimizer_call!(f.ledger, Val(:linear))
        values, valid = _eval_optimizer_probe(f, member.tree, dataset, options)
        valid && values !== nothing && all(isfinite, values) || return nothing
        return values
    end
    try
        values = probe()
        values === nothing && return nothing
        # Allocate only after a successful offset, just as the native path does.
        arrays = _projection_arrays!(owner, dataset, length(block))
        offset, design = arrays.offset, arrays.design
        offset .= Float64.(values)
        for (column, index) in enumerate(block)
            proposal[index] = one(eltype(proposal))
            values = probe()
            proposal[index] = zero(eltype(proposal))
            values === nothing && return nothing
            # Convert before subtracting: Float32 subtraction would change the fit.
            @views design[:, column] .= Float64.(values) .- offset
        end
        target = arrays.target
        target .= Float64.(dataset.y) .- offset
        if dataset.weights !== nothing
            weights = arrays.weights::Vector{Float64}
            weights .= sqrt.(Float64.(dataset.weights))
            design .*= weights
            target .*= weights
        end
        scales = arrays.scales
        for j in axes(design, 2)
            scales[j] = _coefficient_column_norm(view(design, :, j))
        end
        all(isfinite, scales) || return nothing
        _prune_redundant_affine_offsets!(
            design, scales, get_tree(member.tree), refs, block, options)
        for j in axes(design, 2)
            iszero(scales[j]) && (scales[j] = 1.0)
            @views design[:, j] ./= scales[j]
        end
        coefficients = try
            (_projection_svd(svd_cache, design) \ target) ./ scales
        catch err
            err isa Union{SingularException,LAPACKException} || rethrow()
            return nothing
        end
        proposal[block] .= coefficients
        return all(isfinite, proposal) ? proposal : nothing
    finally
        _set_search_parameters!(member.tree, parameters, refs)
    end
end
