module ChildOptimizationModule

using Random: AbstractRNG, default_rng
using LossFunctions: L2DistLoss
using DynamicExpressions:
    Expression,
    Node,
    AbstractExpression,
    AbstractExpressionNode,
    ParametricNode,
    copy_node,
    get_tree,
    get_child,
    with_contents,
    count_scalar_constants,
    simplify_tree!,
    combine_operators,
    set_child!,
    set_node!

using ..CoreModule:
    AbstractOptions,
    Dataset,
    DATA_TYPE,
    LOSS_TYPE,
    dataset_fraction,
    get_indices,
    plus,
    sub,
    mult,
    neg
using ..CoreModule.ExponentPolicyModule: check_exponents
using ..CheckConstraintsModule: check_constraints
using ..ComplexityModule: compute_complexity
using ..ConstantOptimizationModule: bounded_optimizer_options, optimize_constants,
    OptimizerCallLedger, optimizer_evaluations
using ..DimensionalAnalysisModule:
    dimensional_scale_coefficient,
    unwrap_dimensional_scale,
    wrap_dimensional_scale
using ..LossFunctionsModule: eval_cost
using ..PopMemberModule: AbstractPopMember, PopMember, create_child, generate_reference
using ..SurrogateModule: RefinedChild, RefinementOnlyState
using ..UtilsModule: get_birth_order, pseudo_time

"""Return whether a node is a scalar constant leaf."""
@inline _is_constant(node::AbstractExpressionNode) = node.degree == 0 && node.constant

@inline function _is_zero_constant(node::AbstractExpressionNode)
    return _is_constant(node) && iszero(node.val)
end

@inline function _is_one_constant(node::AbstractExpressionNode)
    return _is_constant(node) && node.val == one(node.val)
end

@inline _is_plus(op) = op === (+) || op === plus
@inline _is_sub(op) = op === (-) || op === sub
@inline _is_mult(op) = op === (*) || op === mult
@inline _is_neg(op) = op === (-) || op === neg

@inline function _child_refinement_mode(options::AbstractOptions)
    try
        mode = getproperty(options, :child_refinement)
        return mode isa Symbol ? mode : :none
    catch
        return :none
    end
end

"""Apply a small set of exact, domain-safe neutral-element rewrites.

The rewrite deliberately excludes identities such as `x * 0` and `x ^ 0`.
Those identities are not safe for protected operators, NaNs, infinities, or
out-of-domain values.  The returned tree is a new subtree, so the caller can
compare it against the unmodified child and retain the original whenever the
finite-data objective does not improve.
"""
function _neutral_simplify(node::AbstractExpressionNode, operators)
    node.degree == 0 && return node
    for i in 1:node.degree
        set_child!(node, _neutral_simplify(get_child(node, i), operators), i)
    end

    if node.degree == 1
        op = operators.unaops[node.op]
        child = get_child(node, 1)
        if _is_neg(op) && child.degree == 1 && _is_neg(operators.unaops[child.op])
            return copy_node(get_child(child, 1))
        end
        return node
    end

    node.degree == 2 || return node
    op = operators.binops[node.op]
    left, right = get_child(node, 1), get_child(node, 2)
    if _is_plus(op)
        _is_zero_constant(right) && return copy_node(left)
        _is_zero_constant(left) && return copy_node(right)
    elseif _is_sub(op)
        _is_zero_constant(right) && return copy_node(left)
    elseif _is_mult(op)
        _is_one_constant(right) && return copy_node(left)
        _is_one_constant(left) && return copy_node(right)
    elseif op === (/)
        _is_one_constant(right) && return copy_node(left)
    end
    return node
end

function _simplified_tree(tree::AbstractExpression, options::AbstractOptions)
    coefficient = dimensional_scale_coefficient(tree, options)
    inner_expression = unwrap_dimensional_scale(tree, options)
    inner = copy_node(get_tree(inner_expression))
    inner = simplify_tree!(inner, options.operators)
    inner = combine_operators(inner, options.operators)
    inner = _neutral_simplify(inner, options.operators)
    wrapped = coefficient === nothing ?
        wrap_dimensional_scale(inner, options) :
        wrap_dimensional_scale(inner, options; coefficient=coefficient)
    simplified = with_contents(tree, wrapped)
    return check_exponents(simplified, options) ? simplified : copy(tree)
end

"""Return a copied child expression after exact algebraic simplification."""
simplify_child_tree(tree::AbstractExpression, options::AbstractOptions) =
    _simplified_tree(tree, options)

function _same_node(left::AbstractExpressionNode, right::AbstractExpressionNode)
    left.degree == right.degree || return false
    # Nodes initialize only the fields used by their degree and leaf kind.
    # Reading an inactive value/feature/operator field can make two identical
    # expressions compare differently depending on allocation history.
    if left.degree == 0
        left.constant == right.constant || return false
        left.constant && return isequal(left.val, right.val)
        if left isa ParametricNode || right isa ParametricNode
            left isa ParametricNode && right isa ParametricNode || return false
            left.is_parameter == right.is_parameter || return false
            left.is_parameter && return left.parameter == right.parameter
        end
        return left.feature == right.feature
    end
    left.op == right.op || return false
    for i in 1:left.degree
        _same_node(get_child(left, i), get_child(right, i)) || return false
    end
    return true
end

function _same_expression(left::AbstractExpression, right::AbstractExpression)
    try
        return _same_node(get_tree(left), get_tree(right))
    catch
        return false
    end
end

function _candidate_is_better(candidate, best)
    candidate.cost isa AbstractFloat && !isfinite(candidate.cost) && return false
    best.cost isa AbstractFloat && isnan(best.cost) && return true
    candidate.cost < best.cost && return true
    candidate.cost == best.cost || return false
    return getfield(candidate, :complexity) < getfield(best, :complexity)
end

"""Build one signed quarter-turn proposal with the correctly rounded affine frequency.

Reassociation can change native floating arithmetic; the whole proposal must
pass a fresh native loss/cost evaluation before use.
"""
function _phase_replacement(node::N, options, affine_module) where {T,N<:Node{T}}
    node.degree == 1 || return nothing
    op = options.operators.unaops[node.op]
    (op === sin || op === cos) || return nothing
    form = affine_module.affine(node.l, options, T)
    iszero(form.offset) && return nothing
    length(form.atoms) == 1 || return nothing
    atom = only(form.atoms)
    atom.degree == 0 && !atom.constant || return nothing
    frequency = affine_module.rounded(T, only(form.coefficients))
    iszero(frequency) && return nothing
    phase = affine_module.rounded(T, form.offset)
    quarter = Int(mod(round(phase / (T(pi) / T(2))), T(4)))
    wanted = iseven(quarter) ? op : (op === sin ? cos : sin)
    negative = op === sin ? quarter in (2, 3) : quarter in (1, 2)
    trig_index = findfirst(f -> f === wanted, options.operators.unaops)
    trig_index === nothing && return nothing
    multiply_index = affine_module.binary_index(options, :multiply)
    argument = copy_node(atom)
    if frequency != one(T)
        multiply_index === nothing && return nothing
        argument = N(; op=multiply_index, children=(N(; val=frequency), argument))
    end
    result = N(; op=trig_index, children=(argument,))
    if negative
        if multiply_index !== nothing
            result = N(; op=multiply_index, children=(N(; val=-one(T)), result))
        else
            negative_index = findfirst(_is_neg, options.operators.unaops)
            negative_index === nothing && return nothing
            result = N(; op=negative_index, children=(result,))
        end
    end
    return result
end

"""Try original preorder positions; evaluate only the first smaller legal proposal.

Each proposal starts from the same best tree. Exact simplification applies only
after the approximate phase deletion, and never supplies a reused loss. At most
one native evaluation is counted, even when it rejects or throws. No optimizer,
member allocation, lineage update or random draw is performed here.

Phase cleanup is limited to ordinary native L2 fits with a finite positive
initialized baseline and nonnegative loss/baseline <= eps(typeof(loss)). For an
indexed dataset the baseline belongs to its parent, while loss is subset-local.
"""
function _refine_trig_phase(dataset, best, options, curmaxsize, eval_context)
    L = typeof(best.loss)
    L <: Union{Float32,Float64} || return best, 0.0
    options.loss_function === nothing && options.loss_function_expression === nothing || return best, 0.0
    options.uncertainty_mode === :none && options.loss_preset in (:default, :l2) || return best, 0.0
    options.loss_preset === :l2 || options.elementwise_loss isa L2DistLoss || return best, 0.0
    baseline = dataset.baseline_loss
    dataset.use_baseline && isfinite(baseline) && baseline > zero(L) || return best, 0.0
    isfinite(best.loss) && best.loss >= zero(L) && best.loss / baseline <= eps(L) || return best, 0.0
    best.tree isa Expression || return best, 0.0
    root = get_tree(best.tree)
    root isa Node && eltype(root) <: Union{Float32,Float64} || return best, 0.0
    # ChildOptimization is included before StableAffineFinalization.
    affine_module = getfield(parentmodule(@__MODULE__), :StableAffineFinalizationModule)
    affine_module.bounded_unshared_tree(root) || return best, 0.0
    best_complexity = compute_complexity(best.tree, options)
    for (index, node) in enumerate(collect(root))
        proposed = try
            replacement = _phase_replacement(node, options, affine_module)
            replacement === nothing && continue
            copied = copy(best.tree)
            set_node!(collect(get_tree(copied))[index], replacement)
            simplified = _simplified_tree(copied, options)
            complexity = compute_complexity(simplified, options)
            complexity < best_complexity && complexity <= curmaxsize || continue
            check_constraints(simplified, dataset, options, curmaxsize, complexity) || continue
            (simplified, complexity)
        catch
            continue
        end
        tree, complexity = proposed
        work = dataset_fraction(dataset)
        cost, loss = try
            eval_cost(dataset, tree, options; complexity, eval_context)
        catch
            return best, work
        end
        if isfinite(cost) && isfinite(loss) && cost <= best.cost && loss <= best.loss
            setfield!(best, :tree, tree)
            setfield!(best, :cost, cost)
            setfield!(best, :loss, loss)
            setfield!(best, :complexity, complexity)
        end
        return best, work
    end
    return best, 0.0
end

function _optimize_child_member(
    dataset::Dataset,
    member::P,
    options::AbstractOptions,
    rng::AbstractRNG,
    eval_context,
    optimizer_context=nothing,
) where {T,L,N,P<:AbstractPopMember{T,L,N}}
    options.should_optimize_constants || return member, 0.0
    mode = _child_refinement_mode(options)
    mode === :none && return member, 0.0
    mode in (:safe, :thorough) || return member, 0.0
    dimensional_coefficient = dimensional_scale_coefficient(member.tree, options)
    if dimensional_coefficient !== nothing &&
       count_scalar_constants(unwrap_dimensional_scale(member.tree, options)) == 0
        return member, 0.0
    end
    original_tree = copy(member.tree)
    original_cost = member.cost
    original_loss = member.loss
    original_birth = getfield(member, :birth)
    original_complexity = getfield(member, :complexity)
    restore_original!() = begin
        setfield!(member, :tree, original_tree)
        setfield!(member, :cost, original_cost)
        setfield!(member, :loss, original_loss)
        setfield!(member, :birth, original_birth)
        setfield!(member, :complexity, original_complexity)
        member
    end
    # Keep the optimizer count visible to the fallback path.  Optimizer or
    # dimensional-restoration failures must not make completed evaluations
    # disappear from the search budget accounting.
    num_evals = 0.0
    call_ledger = OptimizerCallLedger()
    try
        optimized, num_evals = if mode === :safe
            bounded = bounded_optimizer_options(options; iterations=4, f_calls_limit=64)
            optimize_constants(
                dataset,
                member,
                options;
                rng=rng,
                optimizer_options_override=bounded,
                optimizer_nrestarts_override=0,
                optimizer_context,
                call_ledger=call_ledger,
            )
        else
            optimize_constants(dataset, member, options; rng=rng, call_ledger=call_ledger)
        end
        # Child refinement is part of evaluating one offspring, not a new
        # evolutionary generation.  The shared constant optimizer refreshes
        # `birth` when a fit improves the member; preserve the child lineage
        # timestamp here so age-aware survival remains deterministic and does
        # not reward an internal refinement step as an extra generation.
        setfield!(optimized, :birth, original_birth)
        dimensional_coefficient === nothing && return optimized, num_evals

        # Refit candidates may include the protected semi-theoretical outer
        # coefficient. Restore its lineage value and keep the fitted inner
        # constants only when the restored expression is still an improvement.
        restored_tree = wrap_dimensional_scale(
            unwrap_dimensional_scale(optimized.tree, options),
            options;
            coefficient=dimensional_coefficient,
        )
        restored_complexity = compute_complexity(restored_tree, options)
        num_evals += dataset_fraction(dataset)
        restored_cost, restored_loss = eval_cost(
            dataset,
            restored_tree,
            options;
            complexity=restored_complexity,
            eval_context=eval_context,
        )
        if isfinite(restored_cost) && restored_cost <= original_cost
            setfield!(optimized, :tree, restored_tree)
            setfield!(optimized, :cost, restored_cost)
            setfield!(optimized, :loss, restored_loss)
            setfield!(optimized, :complexity, restored_complexity)
            setfield!(optimized, :birth, original_birth)
            return optimized, num_evals
        end
        return restore_original!(), num_evals
    catch
        # A single invalid child must not abort an otherwise valid evolutionary
        # run.  The caller still has the evaluated, unoptimized member as a
        # safe fallback.
        return restore_original!(), max(num_evals, optimizer_evaluations(call_ledger, dataset))
    end
end

"""
    refine_child(dataset, parent, tree, cost, loss, options; ...)

Refine one newly generated child before the evolutionary acceptance decision.
The raw child is always retained as a fallback.  A bounded constant fit is
performed first, then a copy receives exact constant folding, operator
combination, and neutral-element rewrites.  A simplification is accepted only
when its fully reevaluated cost is no worse, so bloat is removed without
discarding a structure merely because a rewrite changed the finite-sample
semantics.

The current best may then receive a bounded trigonometric phase-deletion proposal
only after an ordinary native L2 fit reaches its initialized baseline-relative
loss threshold eps(typeof(loss)).
Original phase positions are tried independently in preorder, skipping illegal
or non-smaller structures without data evaluation. Only the first
structurally eligible proposal is evaluated, and is retained only with strictly
lower complexity and finite, non-increasing native loss and cost. This step does
not refit constants or alter the shared exact simplifier.

The returned evaluation count includes the simplified candidate evaluation and
all optimizer calls, plus at most one phase-proposal evaluation. The raw
candidate evaluation is owned by the caller.
"""
function refine_child(
    dataset::Dataset{T,L},
    parent::P,
    tree::N,
    cost::L,
    loss::L,
    options::AbstractOptions;
    complexity::Int=compute_complexity(tree, options),
    curmaxsize::Int=options.maxsize,
    parent_ref::Int=parent.ref,
    eval_context=nothing,
    surrogate_state=nothing,
    rng::AbstractRNG=default_rng(),
)::Tuple{P,Float64} where {
    T<:DATA_TYPE,
    L<:LOSS_TYPE,
    N<:AbstractExpression{T},
    P<:AbstractPopMember{T,L,N},
}
    cache = surrogate_state === nothing ? nothing : surrogate_state.refined_children
    cacheable = cache !== nothing && parent isa PopMember && tree isa Expression &&
        get_tree(tree) isa Node && T <: Union{Float32,Float64} && L <: Union{Float32,Float64} &&
        isfinite(cost) && isfinite(loss)
    key = cacheable ? (hash(tree), Float64(cost), Float64(loss), complexity, curmaxsize) : nothing
    clock = cacheable && options.deterministic ? pseudo_time[] : 0
    if cacheable
        saved = get(cache, key, nothing)
        if saved !== nothing && isequal(saved.input, tree)
            child_ref = generate_reference()
            child_birth = options.deterministic ? clock + saved.birth_offset : get_birth_order()
            if saved.created_second
                second_ref = generate_reference()
                second_birth = options.deterministic ? child_birth : get_birth_order()
                if saved.selected_second
                    child_ref, child_birth = second_ref, second_birth
                end
            end
            options.deterministic && (pseudo_time[] += saved.clock_steps)
            surrogate_state.refinement_cache_hits += 1
            work = if surrogate_state isa RefinementOnlyState
                surrogate_state.saved_evals += saved.work
                saved.work  # Preserve the native search's logical max_evals budget.
            else
                0.0
            end
            return PopMember(copy(saved.tree), saved.cost, saved.loss, child_birth,
                saved.complexity, child_ref, parent_ref), work
        end
    end
    created_second = false
    selected_second = false
    raw_member = create_child(
        parent,
        copy(tree),
        cost,
        loss,
        options;
        complexity=complexity,
        parent_ref=parent_ref,
    )::P
    _child_refinement_mode(options) === :none && return raw_member, 0.0

    optimizer_context = if surrogate_state !== nothing && !(surrogate_state isa RefinementOnlyState) && !surrogate_state.bypass &&
        surrogate_state.shareable && options.autodiff_backend === nothing && get_indices(dataset) === nothing
        eval_context
    else
        nothing
    end
    best_member, num_evals = _optimize_child_member(
        dataset, raw_member, options, rng, eval_context, optimizer_context
    )
    best_complexity = compute_complexity(best_member, options)

    if options.should_simplify
        simplified_tree = try
            _simplified_tree(tree, options)
        catch
            nothing
        end
        if simplified_tree !== nothing && !_same_expression(simplified_tree, tree)
            simplified_complexity = compute_complexity(simplified_tree, options)
            if simplified_complexity <= curmaxsize &&
               check_constraints(
                   simplified_tree,
                   dataset,
                   options,
                   curmaxsize,
                   simplified_complexity,
               )
                simplified_cost, simplified_loss = eval_cost(
                    dataset,
                    simplified_tree,
                    options;
                    complexity=simplified_complexity,
                    eval_context=eval_context,
                )
                num_evals += dataset_fraction(dataset)
                created_second = true
                simplified_member = create_child(
                    parent,
                    simplified_tree,
                    simplified_cost,
                    simplified_loss,
                    options;
                    complexity=simplified_complexity,
                    parent_ref=parent_ref,
                )::P
                simplified_member, optimizer_evals = _optimize_child_member(
                    dataset, simplified_member, options, rng, eval_context, optimizer_context
                )
                num_evals += optimizer_evals
                if _candidate_is_better(simplified_member, best_member)
                    selected_second = true
                    best_member = simplified_member
                    best_complexity = simplified_complexity
                end
            end
        end
    end

    if options.should_simplify
        best_member, phase_evals = _refine_trig_phase(
            dataset, best_member, options, curmaxsize, eval_context
        )
        num_evals += phase_evals
        best_complexity = compute_complexity(best_member.tree, options)
    end

    # `best_member` may have been returned by a custom optimizer with a stale
    # cached complexity.  The tree itself is authoritative for the final child.
    getfield(best_member, :complexity) == best_complexity ||
        setfield!(best_member, :complexity, best_complexity)
    if cacheable && isfinite(best_member.cost) && isfinite(best_member.loss)
        length(cache) >= surrogate_state.max_samples && empty!(cache)
        cache[key] = RefinedChild(copy(tree), copy(best_member.tree), best_member.cost,
            best_member.loss, best_complexity, created_second, selected_second,
            options.deterministic ? best_member.birth - clock : 0,
            options.deterministic ? pseudo_time[] - clock : 0, num_evals)
    end
    return best_member, num_evals
end

end
