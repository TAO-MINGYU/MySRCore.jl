# These are structural properties of the existing proven-affine parameter block.
# No objective/operator evaluation or magnitude-based parameter cutoff is added.
@inline function _affine_offset_has_variable(node::Node)
    node.degree == 0 && return !node.constant
    return _affine_offset_has_variable(node.l) ||
        (node.degree == 2 && _affine_offset_has_variable(node.r))
end

function _affine_offset_influence(node::Node, sought::Node, options)
    node === sought && return (true, true)
    node.degree == 0 && return (false, true)
    left, left_free = _affine_offset_influence(node.l, sought, options)
    if node.degree == 1
        op = options.operators.unaops[node.op]
        return (left, !left || ((op === neg || op === (-)) && left_free))
    end
    node.degree == 2 || return (left, false)
    right, right_free = _affine_offset_influence(node.r, sought, options)
    (left || right) || return (false, true)
    op = options.operators.binops[node.op]
    if op === (+) || op === plus || op === (-) || op === sub
        return (true, (!left || left_free) && (!right || right_free))
    elseif op === (*) || op === mult
        left && right && return (true, false)
        return (true, left ? left_free && !_affine_offset_has_variable(node.r) :
            right_free && !_affine_offset_has_variable(node.l))
    elseif op === (/)
        return (true, left && !right && left_free && !_affine_offset_has_variable(node.r))
    end
    return (true, false)
end

"""Remove only redundant, structurally input-independent affine directions.

Probing an offset through `(x+b)*a+c` creates tiny, row-dependent rounding
differences in two mathematically constant columns. A tiny singular direction
then fits those differences using enormous cancelling offsets. Keep the most
sensitive offset column, zero the redundant columns and their proposed values.
Variable-dependent columns, native objective verification and work accounting
retain their existing behavior. Norms include the caller's existing weights.
"""
function _prune_redundant_affine_offsets!(design, scales, root::Node, refs, block, options)
    length(block) >= 2 || return 0
    refs isa AbstractVector || return 0
    all(ref -> ref isa Base.RefValue && ref[] isa Node, refs) || return 0
    constant_columns = Int[]
    for (column, index) in enumerate(block)
        found, independent = _affine_offset_influence(root, refs[index][], options)
        found && independent && push!(constant_columns, column)
    end
    length(constant_columns) >= 2 || return 0
    keeper = constant_columns[argmax(scales[constant_columns])]
    for column in constant_columns
        column == keeper && continue
        @views design[:, column] .= 0.0
        scales[column] = 1.0
    end
    return length(constant_columns) - 1
end
