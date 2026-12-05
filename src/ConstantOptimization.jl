# Modified from SymbolicRegression.jl 2.0.0-beta.8 for MySRCore.
module ConstantOptimizationModule

using Random: AbstractRNG, default_rng
using LineSearches: LineSearches
using Optim: Optim
using LinearAlgebra: svd, norm, SingularException, LAPACKException
using LossFunctions: L2DistLoss
using ADTypes: AbstractADType, AutoEnzyme
using DifferentiationInterface: value_and_gradient, prepare_gradient
using DynamicExpressions:
    AbstractExpression,
    Expression,
    get_scalar_constants,
    set_scalar_constants!,
    extract_gradient
using DispatchDoctor: @unstable
using ..CoreModule:
    AbstractOptions, Dataset, DATA_TYPE, LOSS_TYPE, specialized_options, dataset_fraction,
    get_full_dataset
using ..UtilsModule: get_birth_order, PerTaskCache, stable_get!
using ..LossFunctionsModule:
    create_eval_context, eval_loss, loss_to_cost, _eval_loss, OptimizerPresetScratch
using ..PopMemberModule: AbstractPopMember, PopMember
using ..CoreModule.ExponentPolicyModule:
    exponent_policy, exponent_constants, exponent_signature, check_exponents
using DynamicExpressions: get_tree
using DynamicExpressions: Node, eval_tree_array
using DynamicExpressions.EvaluateModule: reset_index!
using ..CoreModule.OptionsModule: LinearBFGSOptimizer, LeastSquaresBFGSOptimizer,
    FrontierLeastSquaresBFGSOptimizer
using ..CoreModule.OperatorsModule: plus, sub, mult, neg

"""Keep ordinary coefficient scaling bitwise unchanged, recover lost range.

Squaring finite entries can overflow or erase a nonzero column. The standard
library norm rescales those cases; existing callers retain zero/nonfinite policy.
"""
@inline function _coefficient_column_norm(column)
    scale = sqrt(sum(abs2, column))
    isfinite(scale) && !iszero(scale) && return scale
    return norm(column)
end

include("ProjectionSVD.jl")
include("ProjectionArrays.jl")
include("AffineOffsets.jl")

struct RestrictedParameterRefs{R,V,O}
    original::R
    values::V
    active::Vector{Int}
    # The exponent count is runtime state. Specializing the optimizer on a
    # tuple length recompiles the entire Optim call chain for every new count.
    signature::Tuple
    options::O
end

"""Call-local work, excluded from the differentiated EvaluatorContext.

Scalar calls count valid entries into the actual loss. AD value/gradient
requests are a separate budget proxy, not equal physical work. AD preparation
can itself perform objective work, so an AD-prepared ledger is incomplete.
"""
mutable struct OptimizerCallLedger
    objective_attempts::Int
    scalar_loss_calls::Int
    invalid_parameter_rejections::Int
    value_gradient_requests::Int
    optimizer_reported_f_calls::Int
    physical_work_complete::Bool
    linear_basis_tree_calls::Int
    residual_tree_calls::Int
    # Negative means the legacy unbounded ledger. A nonnegative value is an
    # absolute physical-call ceiling shared by every branch and restart.
    physical_call_limit::Int
end
OptimizerCallLedger() = OptimizerCallLedger(0, 0, 0, 0, 0, true, 0, 0, -1)
# Preserve the existing positional construction of this call-local ledger.
OptimizerCallLedger(a, b, c, d, e, f) = OptimizerCallLedger(a, b, c, d, e, f, 0, 0)
OptimizerCallLedger(a, b, c, d, e, f, g) = OptimizerCallLedger(a, b, c, d, e, f, g, 0)
OptimizerCallLedger(a, b, c, d, e, f, g, h) = OptimizerCallLedger(a, b, c, d, e, f, g, h, -1)

struct OptimizerWorkLimitReached <: Exception end

@inline function _optimizer_physical_work(ledger::OptimizerCallLedger)
    return ledger.scalar_loss_calls + ledger.value_gradient_requests +
        ledger.linear_basis_tree_calls + ledger.residual_tree_calls
end

"""Reserve one actual call before evaluation, including probes and fallbacks.

This guard changes no default budgets. The stable-boundary owner can install a
call-local limit and reserve its own loss re-scores within that same ceiling.
Rejected parameter vectors consume no physical call, and a denied reservation
does not enter the completed-work counters.
"""
@inline function _record_optimizer_call!(ledger::OptimizerCallLedger, ::Val{kind}) where {kind}
    if ledger.physical_call_limit >= 0 &&
       _optimizer_physical_work(ledger) >= ledger.physical_call_limit
        throw(OptimizerWorkLimitReached())
    end
    if kind === :scalar
        ledger.scalar_loss_calls += 1
    elseif kind === :linear
        ledger.linear_basis_tree_calls += 1
    elseif kind === :residual
        ledger.residual_tree_calls += 1
    elseif kind === :gradient
        ledger.value_gradient_requests += 1
    else
        throw(ArgumentError("unknown optimizer work kind: $kind"))
    end
    return nothing
end

function optimizer_call_statistics(ledger::OptimizerCallLedger)
    ordinary = (; schema_version=1, ledger.objective_attempts, ledger.scalar_loss_calls,
        ledger.invalid_parameter_rejections, ledger.value_gradient_requests,
        ledger.optimizer_reported_f_calls, ledger.physical_work_complete,
        normalized_budget_basis=:scalar_calls_plus_ad_request_proxy)
    if ledger.residual_tree_calls > 0
        return (; ordinary..., schema_version=3, ledger.linear_basis_tree_calls,
            ledger.residual_tree_calls,
            normalized_budget_basis=:scalar_calls_plus_linear_basis_trees_plus_residual_trees_plus_ad_request_proxy)
    end
    ledger.linear_basis_tree_calls == 0 && return ordinary
    return (; ordinary..., schema_version=2, ledger.linear_basis_tree_calls,
        normalized_budget_basis=:scalar_calls_plus_linear_basis_trees_plus_ad_request_proxy)
end

function optimizer_evaluations(ledger::OptimizerCallLedger, dataset::Dataset)
    return (ledger.scalar_loss_calls + ledger.value_gradient_requests +
        ledger.linear_basis_tree_calls + ledger.residual_tree_calls) * dataset_fraction(dataset)
end

# Returns (is_affine_in_all_constants, contains_a_constant). Operator identity,
# rather than sampled numerical agreement, proves the eligible grammar.
function _affine_constant_structure(node::Node, options)
    node.degree == 0 && return (true, node.constant)
    left, left_constants = _affine_constant_structure(node.l, options)
    left || return (false, true)
    if node.degree == 1
        op = options.operators.unaops[node.op]
        return (!left_constants || op === neg || op === (-), left_constants)
    end
    node.degree == 2 || return (false, true)
    right, right_constants = _affine_constant_structure(node.r, options)
    right || return (false, true)
    constants = left_constants || right_constants
    constants || return (true, false)
    op = options.operators.binops[node.op]
    affine = op === (+) || op === plus || op === (-) || op === sub ||
        ((op === (*) || op === mult) && !(left_constants && right_constants)) ||
        (op === (/) && !right_constants)
    return (affine, constants)
end

"""Training-only affine solve, returning `nothing` for an ordinary fallback.

Every probe is a real native tree evaluation and has its own budget counter.
The original native objective verifies the proposed constants before acceptance.
"""
function _try_linear_constants!(f, x0, refs, dataset, member, options, optimizer_options;
    update_birth::Bool=true)
    tree = member.tree
    tree isa Expression || return nothing
    root = get_tree(tree)
    root isa Node || return nothing
    eltype(x0) <: Union{Float32,Float64} || return nothing
    refs isa RestrictedParameterRefs && return nothing
    options.autodiff_backend === nothing || return nothing
    options.loss_function === nothing || return nothing
    options.loss_function_expression === nothing || return nothing
    options.uncertainty_mode === :none || return nothing
    options.loss_preset in (:default, :l2) || return nothing
    options.loss_preset === :l2 || options.elementwise_loss isa L2DistLoss || return nothing
    dataset.y === nothing && return nothing
    _affine_constant_structure(root, options)[1] || return nothing
    n, k = dataset.n, length(x0)
    # Bound the algorithm's private design workspace, never the job resources.
    n > 0 && k > 0 && n * (k + 1) <= 2^22 || return nothing
    optimizer_options.iterations > 0 || return nothing
    optimizer_options.callback === nothing || return nothing
    limit = optimizer_options.f_calls_limit
    limit <= 0 || k + 4 <= limit || return nothing
    original = copy(x0)
    before = optimizer_evaluations(f.ledger, dataset)
    accepted = false
    try
        baseline = f(original)
        isfinite(baseline) || return nothing
        # Zero is already globally optimal for the eligible nonnegative loss.
        iszero(baseline) && return (member, optimizer_evaluations(f.ledger, dataset) - before)
        parameters = zeros(eltype(x0), k)
        function probe!()
            _set_search_parameters!(tree, parameters, refs)
            _record_optimizer_call!(f.ledger, Val(:linear))
            prediction, complete = _eval_optimizer_probe(f, tree, dataset, options)
            complete && prediction !== nothing && all(isfinite, prediction) || return nothing
            return Float64.(prediction)
        end
        offset = probe!()
        offset === nothing && return nothing
        design = Matrix{Float64}(undef, n, k)
        for j in 1:k
            parameters[j] = one(eltype(parameters))
            values = probe!()
            parameters[j] = zero(eltype(parameters))
            values === nothing && return nothing
            @views design[:, j] .= values .- offset
        end
        target = Float64.(dataset.y) .- offset
        if dataset.weights !== nothing
            weights = Float64.(dataset.weights)
            all(w -> isfinite(w) && w >= 0, weights) && any(>(0), weights) || return nothing
            weights .= sqrt.(weights)
            design .*= weights
            target .*= weights
        end
        scales = [_coefficient_column_norm(view(design, :, j)) for j in 1:k]
        all(isfinite, scales) && _prune_redundant_affine_offsets!(
            design, scales, root, refs, eachindex(x0), options)
        for j in 1:k
            isfinite(scales[j]) || return nothing
            iszero(scales[j]) && (scales[j] = 1.0)
            @views design[:, j] ./= scales[j]
        end
        proposal = try
            (svd(design; full=false) \ target) ./ scales
        catch err
            err isa Union{SingularException,LAPACKException} || rethrow()
            return nothing
        end
        parameters .= proposal
        all(isfinite, parameters) || return nothing
        candidate_loss = f(parameters)
        isfinite(candidate_loss) && candidate_loss <= baseline || return nothing
        if candidate_loss < baseline
            final_loss = f(parameters; regularization=true)
            isfinite(final_loss) || return nothing
            member.loss = final_loss
            member.cost = loss_to_cost(member.loss, dataset.use_baseline,
                dataset.baseline_loss, member, options)
            update_birth && (member.birth = get_birth_order(; deterministic=options.deterministic))
            accepted = true
        end
        return (member, optimizer_evaluations(f.ledger, dataset) - before)
    finally
        accepted || _set_search_parameters!(tree, original, refs)
    end
end

Base.@noinline function _affine_constant_block(root::Node, refs, options)
    refs isa AbstractVector || return Int[]
    all(ref -> ref isa Base.RefValue && ref[] isa Node, refs) || return Int[]
    positions = IdDict{Any,Int}(ref[] => i for (i, ref) in enumerate(refs))
    length(positions) == length(refs) || return Int[]
    seen = IdDict{Any,Bool}()
    unshared = Ref(true)
    function visit(node)
        if node.degree == 0
            node.constant || return Int[]
            if haskey(seen, node) || !haskey(positions, node)
                unshared[] = false
                return Int[]
            end
            seen[node] = true
            return [positions[node]]
        end
        left = visit(node.l)
        if node.degree == 1
            op = options.operators.unaops[node.op]
            return op === neg || op === (-) ? left : Int[]
        end
        node.degree == 2 || return Int[]
        right = visit(node.r)
        op = options.operators.binops[node.op]
        if op === (+) || op === plus || op === (-) || op === sub
            return vcat(left, right)
        elseif op === (*) || op === mult
            # Combining both blocks would introduce parameter products.
            return length(left) >= length(right) ? left : right
        elseif op === (/)
            return left
        end
        return Int[]
    end
    block = visit(root)
    unshared[] && length(seen) == length(refs) || return Int[]
    return sort!(block)
end

"""Project a proven affine block while holding nonlinear parameters fixed.

Only training predictions and the native objective are used. The caller owns
the work limit and reserves final verification. Unsupported/shared parameters
and single-offset blocks leave the existing residual path alone.
"""
Base.@noinline function _project_linear_block(f, parameters, block, refs,
    dataset, member, options, room; svd_cache=nothing, workspace=nothing)
    workspace === nothing || return _project_linear_block_workspace(f, parameters, block, refs,
        dataset, member, options, room, workspace, svd_cache)
    room(length(block) + 1) || return nothing
    proposal = copy(parameters)
    proposal[block] .= zero(eltype(proposal))
    function probe()
        _set_search_parameters!(member.tree, proposal, refs)
        _record_optimizer_call!(f.ledger, Val(:linear))
        values, valid = _eval_optimizer_probe(f, member.tree, dataset, options)
        valid && values !== nothing && all(isfinite, values) || return nothing
        return Float64.(values)
    end
    try
        offset = probe()
        offset === nothing && return nothing
        design = Matrix{Float64}(undef, dataset.n, length(block))
        for (column, index) in enumerate(block)
            proposal[index] = one(eltype(proposal))
            values = probe()
            proposal[index] = zero(eltype(proposal))
            values === nothing && return nothing
            @views design[:, column] .= values .- offset
        end
        target = Float64.(dataset.y) .- offset
        if dataset.weights !== nothing
            weights = sqrt.(Float64.(dataset.weights))
            design .*= weights
            target .*= weights
        end
        scales = [_coefficient_column_norm(view(design, :, j)) for j in axes(design, 2)]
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

"""Relative, normalized directions from a previously computed profile Jacobian.

No new decomposition or tree evaluation is needed. Rectangular Jacobians yield
at most one direction per available right singular vector.
"""
Base.@noinline function _profile_exploration_directions(decomposition, scales, parameters, active)
    directions = Vector{Float64}[]
    vectors = decomposition.V
    for column in axes(vectors, 2)
        direction = vectors[:, column] ./ scales
        radius = maximum(abs(direction[j]) /
            max(1.0, abs(Float64(parameters[active[j]]))) for j in eachindex(active))
        isfinite(radius) && radius > 0 || continue
        direction ./= radius
        push!(directions, direction)
    end
    return directions
end

"""One bounded, deterministic direction sweep for a stalled nonlinear profile.

Each proposal refits the affine block and is selected by native training loss.
No random restart, validation target or expression-specific frequency is used.
"""
Base.@noinline function _explore_projected_parameters(f, parameters, block, active,
    refs, dataset, member, options, current_loss, room; directions=nothing, svd_cache=nothing, workspace=nothing)
    best = copy(parameters)
    best_loss = current_loss
    try
        if directions !== nothing
            anchor = copy(parameters)
            for direction in directions, sign in (-1.0, 1.0)
                room(length(block) + 2) || break
                proposal = copy(anchor)
                for (column, index) in enumerate(active)
                    proposal[index] = anchor[index] + sign * direction[column]
                end
                all(isfinite, proposal) || continue
                proposal = _project_linear_block(f, proposal, block, refs,
                    dataset, member, options, room; svd_cache, workspace)
                proposal === nothing && continue
                candidate_loss = f(proposal)
                if isfinite(candidate_loss) && candidate_loss < best_loss
                    best .= proposal
                    best_loss = candidate_loss
                end
            end
            return best, best_loss
        end
        for index in active
            # Later coordinates start from the best accepted training proposal.
            # The singleton case retains exactly the original proposal sequence.
            anchor = copy(best)
            step = max(1.0, abs(Float64(anchor[index])))
            for offset in (-2.0, -1.0, 1.0, 2.0)
                room(length(block) + 2) || break
                proposal = copy(anchor)
                proposal[index] = anchor[index] + offset * step
                all(isfinite, proposal) || continue
                proposal = _project_linear_block(f, proposal, block, refs,
                    dataset, member, options, room; svd_cache, workspace)
                proposal === nothing && continue
                candidate_loss = f(proposal)
                if isfinite(candidate_loss) && candidate_loss < best_loss
                    best .= proposal
                    best_loss = candidate_loss
                end
            end
        end
        return best, best_loss
    finally
        _set_search_parameters!(member.tree, best, refs)
    end
end

"""Bounded native-residual Gauss--Newton, with damped SVD and backtracking.

Differencing predictions avoids the small-gradient stopping floor obtained by
differencing squared aggregate losses. Every native residual probe is charged;
only a strictly improved, native-verified training objective can change a member.
"""
function _try_residual_constants!(f, x0, refs, dataset, member, options, optimizer_options;
    update_birth::Bool=true)
    tree = member.tree
    tree isa Expression && get_tree(tree) isa Node || return nothing
    eltype(x0) <: Union{Float32,Float64} || return nothing
    refs isa RestrictedParameterRefs && return nothing
    options.autodiff_backend === nothing || return nothing
    options.loss_function === nothing || return nothing
    options.loss_function_expression === nothing || return nothing
    options.uncertainty_mode === :none || return nothing
    options.loss_preset in (:default, :l2) || return nothing
    options.loss_preset === :l2 || options.elementwise_loss isa L2DistLoss || return nothing
    dataset.y === nothing && return nothing
    n, k = dataset.n, length(x0)
    n > 0 && k > 0 && n * (k + 1) <= 2^22 || return nothing
    optimizer_options.iterations > 0 || return nothing
    optimizer_options.callback === nothing || return nothing
    limit = optimizer_options.f_calls_limit
    limit <= 0 || 2k + 4 <= limit || return nothing
    target = Float64.(dataset.y)
    weights = dataset.weights === nothing ? nothing : Float64.(dataset.weights)
    if weights !== nothing
        all(w -> isfinite(w) && w >= 0, weights) && any(>(0), weights) || return nothing
        weights .= sqrt.(weights)
    end
    original = copy(x0)
    accepted = false
    before = optimizer_evaluations(f.ledger, dataset)
    raw_count() = f.ledger.scalar_loss_calls + f.ledger.residual_tree_calls +
        f.ledger.linear_basis_tree_calls
    initial_count = raw_count()
    # Keep the original solver schedule while counting only executed probes.
    # Saved derivative work belongs only to this private planning counter.
    cached_probe_calls = Ref(0)
    last_jacobian_probe_calls = 0
    # Reserve the last call for native regularized-loss verification.
    room(calls) = limit <= 0 || raw_count() - initial_count + cached_probe_calls[] + calls + 1 <= limit
    function residual(parameters)
        room(1) && all(isfinite, parameters) || return nothing
        _set_search_parameters!(tree, parameters, refs)
        _record_optimizer_call!(f.ledger, Val(:residual))
        values, complete = _eval_optimizer_probe(f, tree, dataset, options)
        complete && values !== nothing && all(isfinite, values) || return nothing
        result = Float64.(values) .- target
        weights === nothing || (result .*= weights)
        return all(isfinite, result) ? result : nothing
    end
    try
        baseline = f(original)
        isfinite(baseline) || return nothing
        iszero(baseline) && return (member, optimizer_evaluations(f.ledger, dataset) - before)
        parameters = copy(original)
        current_loss = baseline
        block = k >= 3 ? _affine_constant_block(get_tree(tree), refs, options) : Int[]
        projected = false
        # One owner for all same-shape initial, derivative and exploration
        # projections. A single assignment keeps captured cache types stable.
        projection_svd_cache = if 2 <= length(block) < k && room(length(block) + 2)
            _ProjectionSVDCache()
        else
            nothing
        end
        projection_workspace = projection_svd_cache === nothing ? nothing : _ProjectionArrayCache()
        if projection_svd_cache !== nothing
            proposal = _project_linear_block(f, parameters, block, refs,
                dataset, member, options, room; svd_cache=projection_svd_cache, workspace=projection_workspace)
            if proposal !== nothing
                candidate_loss = f(proposal)
                if isfinite(candidate_loss) && candidate_loss <= current_loss
                    parameters .= proposal
                    current_loss = candidate_loss
                    projected = true
                end
            end
        end
        active = projected ? setdiff(collect(1:k), block) : collect(1:k)
        q = length(active)
        # Every derivative of the profiled residual refits the same affine
        # block. Leaving the coefficients fixed here recreates G1's strongly
        # correlated full-parameter system.
        function profile_residual(parameters)
            fitted = projected ? _project_linear_block(f, parameters, block,
                refs, dataset, member, options, room; svd_cache=projection_svd_cache, workspace=projection_workspace) : parameters
            return fitted === nothing ? nothing : residual(fitted)
        end
        calls_per_residual = projected ? length(block) + 2 : 1
        current = residual(parameters)
        current === nothing && return nothing
        jacobian = Matrix{Float64}(undef, n, q)
        damping = 1e-8
        profile_start_loss = current_loss
        previous_loss = current_loss
        lagged_loss = current_loss
        profile_explored = false
        last_decomposition = nothing
        last_scales = nothing
        jacobian_parameters = copy(parameters)
        for iteration in 1:optimizer_options.iterations
            iszero(current_loss) && break
            # Small local steps can approach a degenerate basis without
            # crossing the intervening nonconvex basin. Preserve the validated
            # third-iteration check; multiple coordinates can also stall later.
            check_profile = q == 1 ? iteration == 3 : iteration >= 3 && !profile_explored
            reference_loss = q == 1 ? profile_start_loss : lagged_loss
            early_exploration = iteration == 3
            exploration_proposals = early_exploration ? 4q : 2q
            if check_profile && projected &&
                current_loss >= 0.9 * reference_loss &&
                room(exploration_proposals * calls_per_residual + 1) &&
                (early_exploration || last_decomposition !== nothing)
                directions = early_exploration ? nothing :
                    _profile_exploration_directions(last_decomposition, last_scales, parameters, active)
                parameters, current_loss = _explore_projected_parameters(f,
                    parameters, block, active, refs, dataset, member,
                    options, current_loss, room; directions, svd_cache=projection_svd_cache, workspace=projection_workspace)
                profile_explored = true
                current = residual(parameters)
                current === nothing && break
                iszero(current_loss) && break
            end
            lagged_loss, previous_loss = previous_loss, current_loss
            reuse_jacobian = last_decomposition !== nothing &&
                isequal(parameters, jacobian_parameters)
            room((2q + 1) * calls_per_residual) || break
            if reuse_jacobian
                cached_probe_calls[] += last_jacobian_probe_calls
            else
                before_jacobian_probe_calls = raw_count()
                valid = true
                for (column, j) in enumerate(active)
                    step = cbrt(eps(eltype(parameters))) * max(1.0, abs(Float64(parameters[j])))
                    positive, negative = copy(parameters), copy(parameters)
                    positive[j] += step
                    negative[j] -= step
                    above, below = profile_residual(positive), profile_residual(negative)
                    if above !== nothing && below !== nothing && positive[j] != negative[j]
                        @views jacobian[:, column] .= (above .- below) ./ (Float64(positive[j]) - Float64(negative[j]))
                    elseif above !== nothing && positive[j] != parameters[j]
                        @views jacobian[:, column] .= (above .- current) ./ (Float64(positive[j]) - Float64(parameters[j]))
                    elseif below !== nothing && parameters[j] != negative[j]
                        @views jacobian[:, column] .= (current .- below) ./ (Float64(parameters[j]) - Float64(negative[j]))
                    else
                        valid = false
                        break
                    end
                end
                valid && all(isfinite, jacobian) || break
                scales = [_coefficient_column_norm(view(jacobian, :, j)) for j in 1:q]
                all(isfinite, scales) && any(>(0), scales) || break
                for j in 1:q
                    iszero(scales[j]) && (scales[j] = 1.0)
                    @views jacobian[:, j] ./= scales[j]
                end
                decomposition = try
                    svd(jacobian; full=false)
                catch err
                    err isa Union{SingularException,LAPACKException} || rethrow()
                    break
                end
                last_decomposition, last_scales = decomposition, scales
                last_jacobian_probe_calls = raw_count() - before_jacobian_probe_calls
                jacobian_parameters .= parameters
            end
            decomposition = last_decomposition
            scales = last_scales
            singular_values = decomposition.S
            penalty = damping * max(sum(abs2, singular_values), eps(Float64))
            coefficients = (singular_values ./ (singular_values .^ 2 .+ penalty)) .* (decomposition.U' * current)
            direction = -(decomposition.V * coefficients) ./ scales
            all(isfinite, direction) || break
            if projected
                # Near a degenerate nonlinear basis the profiled derivative
                # can be tiny. Bound the relative nonlinear step instead of
                # taking an arbitrarily large, aliased/domain-invalid jump.
                radius = maximum(abs(direction[j]) /
                    max(1.0, abs(Float64(parameters[active[j]]))) for j in 1:q)
                radius > 1 && (direction ./= radius)
            end
            improved = false
            representable = false
            for scale in (1.0, 0.5, 0.25, 0.125)
                room(calls_per_residual) || break
                proposal = copy(parameters)
                for (column, j) in enumerate(active)
                    proposal[j] = parameters[j] + scale * direction[column]
                end
                all(isfinite, proposal) || continue
                proposal == parameters && continue
                if projected
                    proposal = _project_linear_block(f, proposal, block, refs,
                        dataset, member, options, room;
                        svd_cache=projection_svd_cache, workspace=projection_workspace)
                    proposal === nothing && continue
                end
                representable = true
                candidate_loss = f(proposal)
                if isfinite(candidate_loss) && candidate_loss < current_loss
                    parameters .= proposal
                    current_loss = candidate_loss
                    improved = true
                    break
                end
            end
            if improved
                iszero(current_loss) && break
                current = residual(parameters)
                current === nothing && break
                damping = max(damping * 0.1, eps(Float64))
            else
                representable || break
                damping *= 100
            end
        end
        if current_loss < baseline
            final_loss = f(parameters; regularization=true)
            isfinite(final_loss) || return nothing
            _set_search_parameters!(tree, parameters, refs)
            member.loss = final_loss
            member.cost = loss_to_cost(member.loss, dataset.use_baseline,
                dataset.baseline_loss, member, options)
            update_birth && (member.birth = get_birth_order(; deterministic=options.deterministic))
            accepted = true
        end
        return (member, optimizer_evaluations(f.ledger, dataset) - before)
    finally
        accepted || _set_search_parameters!(tree, original, refs)
    end
end

"""Select continuous parameters while keeping every constrained exponent fixed.

The ordinary tree path uses node identity. Structured/custom parameter hooks
retain their ordering and references; exponent-dependent slots are identified
using temporary parameter probes and an exact signature guard on every later
objective evaluation. Parameters are restored even when a probe fails.
"""
function get_search_parameters(ex, options)
    values, refs = get_optimizable_parameters(ex, options)
    exponent_policy(options) === nothing && return values, refs
    signature = exponent_signature(ex, options)
    isempty(signature) && return values, refs
    check_exponents(ex, options) || throw(ArgumentError("Cannot optimize an illegal exponent."))
    frozen = exponent_constants(get_tree(ex), options)
    active = Int[]
    if refs isa AbstractVector{<:Base.RefValue} && length(refs) == length(values)
        append!(active, (i for i in eachindex(refs) if !(refs[i][] in frozen)))
    else
        # Template parameters and custom hooks can affect exponents through a
        # combiner. Probe outside the discrete domain, without evaluating data.
        try
            for i in eachindex(values)
                independent = true
                for step in (0.125, -0.375)
                    probe = copy(values)
                    probe[i] += oftype(probe[i], step * (1 + abs(probe[i])))
                    try
                        set_optimizable_parameters!(ex, probe, refs)
                        independent &= isequal(exponent_signature(ex, options), signature)
                    catch err
                        err isa InterruptException && rethrow()
                        independent = false
                    end
                    independent || break
                end
                independent && push!(active, i)
            end
        finally
            set_optimizable_parameters!(ex, values, refs)
        end
    end
    restricted = RestrictedParameterRefs(refs, copy(values), active, signature, options)
    return values[active], restricted
end

_set_search_parameters!(ex, values, refs) = set_optimizable_parameters!(ex, values, refs)
function _set_search_parameters!(ex, values, refs::RestrictedParameterRefs)
    length(values) == length(refs.active) || throw(DimensionMismatch("Active parameter count changed."))
    full = copy(refs.values)
    full[refs.active] = values
    return set_optimizable_parameters!(ex, full, refs.original)
end

_extract_search_gradient(grad, ex, refs) = extract_optimizable_gradient(grad, ex, refs)
_extract_search_gradient(grad, ex, refs::RestrictedParameterRefs) =
    extract_optimizable_gradient(grad, ex, refs.original)[refs.active]

_valid_search_parameters(ex, refs) = true
_valid_search_parameters(ex, refs::RestrictedParameterRefs) =
    check_exponents(ex, refs.options) &&
    isequal(exponent_signature(ex, refs.options), refs.signature)

function can_optimize(::AbstractExpression{T}, options) where {T}
    return can_optimize(T, options)
end
function can_optimize(::Type{T}, _) where {T<:Number}
    return true
end

"""
    get_constants_for_optimization(ex) -> x0, refs

Flatten all parameters optimized by `optimize_constants` into a single vector `x0`,
along with any references needed by [`set_constants_for_optimization!`](@ref).

By default this forwards to `get_scalar_constants`.

New expression integrations should overload [`get_optimizable_parameters`](@ref)
instead. This method remains as a compatibility hook for existing integrations.
"""
get_constants_for_optimization(ex::AbstractExpression) = get_scalar_constants(ex)

"""
    set_constants_for_optimization!(ex, x, refs)

Set the optimizable parameters of `ex` from the flat vector `x`, using the `refs`
returned by [`get_constants_for_optimization`](@ref).

By default this forwards to `set_scalar_constants!`.

New expression integrations should overload [`set_optimizable_parameters!`](@ref)
instead. This method remains as a compatibility hook for existing integrations.
"""
function set_constants_for_optimization!(ex::AbstractExpression, x, refs)
    set_scalar_constants!(ex, x, refs)
end

"""
    extract_gradient_for_optimization(grad, ex)

Extract the gradient of all optimizable parameters of `ex` into the same flattened
order returned by [`get_constants_for_optimization`](@ref).

By default this forwards to `extract_gradient`.

New expression integrations should overload [`extract_optimizable_gradient`](@ref)
instead. This method remains as a compatibility hook for existing integrations.
"""
extract_gradient_for_optimization(grad, ex::AbstractExpression) = extract_gradient(grad, ex)

"""
    get_optimizable_parameters(ex, options) -> x0, refs

Flatten the parameters from `ex` that should be optimized under `options` into `x0`.
The returned `refs` object is passed unchanged to
[`set_optimizable_parameters!`](@ref) and
[`extract_optimizable_gradient`](@ref).

By default this forwards to [`get_constants_for_optimization`](@ref).

The returned `refs` is opaque and only valid for the expression state and `x0`
returned by the same call. Implementations must preserve parameter ordering across
this function, [`set_optimizable_parameters!`](@ref), and
[`extract_optimizable_gradient`](@ref).
"""
function get_optimizable_parameters(ex, options)
    return get_constants_for_optimization(ex)
end
function get_optimizable_parameters(ex::Expression, options)
    return get_scalar_constants(ex)
end

"""
    get_optimizable_parameters(context, ex, options) -> x0, refs

Flatten the parameters selected for `ex` by an owning `context`.

Structured expressions may route parameter selection through a context object such
as their combiner. By default the context does not alter constant selection.
"""
function get_optimizable_parameters(context, ex, options)
    return get_optimizable_parameters(ex, options)
end

"""
    set_optimizable_parameters!(ex, x, refs)

Set the optimizable parameters of `ex` from `x`, using the opaque `refs` object
returned by [`get_optimizable_parameters`](@ref).

By default this forwards to [`set_constants_for_optimization!`](@ref).

Implementations must consume parameters in exactly the order returned by
[`get_optimizable_parameters`](@ref).
"""
function set_optimizable_parameters!(ex, x, refs)
    return set_constants_for_optimization!(ex, x, refs)
end
function set_optimizable_parameters!(ex::Expression, x, refs)
    return set_scalar_constants!(ex, x, refs)
end

"""
    extract_optimizable_gradient(grad, ex, refs)

Extract the gradient of the selected parameters in the same order returned by
[`get_optimizable_parameters`](@ref). The `refs` object is the exact object returned
by that call, allowing custom integrations to preserve an active parameter subset.

By default this forwards to [`extract_gradient_for_optimization`](@ref).

Implementations must return one gradient entry for each parameter returned by
[`get_optimizable_parameters`](@ref), in the same order.
"""
function extract_optimizable_gradient(grad, ex, refs)
    return extract_gradient_for_optimization(grad, ex)
end
function extract_optimizable_gradient(grad, ex::Expression, refs)
    return extract_gradient(grad, ex)
end

"""One bounded native elite solve; never start an ordinary optimizer fallback.

The caller checks supported objectives/types. Exactly one numerical branch is
attempted, and neither member age nor the deterministic birth counter advances.
"""
function optimize_hof_constants(dataset, member, options, optimizer_options, ledger)
    # Match ordinary coefficient fitting: specialize once before repeated probes.
    return _optimize_hof_constants(
        dataset, member, specialized_options(options), optimizer_options, ledger)
end

function _optimize_hof_constants(
    dataset, member, options::O, optimizer_options, ledger
) where {O<:AbstractOptions}
    x0, refs = get_search_parameters(member.tree, options)
    isempty(x0) && return member
    context = EvaluatorContext(dataset, options, create_eval_context(dataset, options, 0))
    f = Evaluator(member.tree, refs, context, ledger,
        _optimizer_preset_scratch(member.tree, dataset, options))
    solve = _affine_constant_structure(get_tree(member.tree), options)[1] ?
        _try_linear_constants! : _try_residual_constants!
    solve(f, x0, refs, dataset, member, options, optimizer_options; update_birth=false)
    return member
end

function optimize_constants_boundary end

@unstable function optimize_constants(
    dataset::Dataset{T,L},
    member::P,
    options::AbstractOptions;
    rng::AbstractRNG=default_rng(),
    optimizer_options_override::Union{Nothing,Optim.Options}=nothing,
    optimizer_nrestarts_override::Union{Nothing,Integer}=nothing,
    call_ledger::Union{Nothing,OptimizerCallLedger}=nothing,
    optimizer_context=nothing,
)::Tuple{P,Float64} where {T<:DATA_TYPE,L<:LOSS_TYPE,N,P<:AbstractPopMember{T,L,N}}
    return optimize_constants_boundary(dataset,member,options;rng,
        optimizer_options_override,optimizer_nrestarts_override,call_ledger,optimizer_context)
end

# Keep the native algorithm available unchanged. Its stable-boundary owner is
# included after the numerical representation modules and delegates here.
@unstable function _optimize_constants_unstabilized(
    dataset::Dataset{T,L},
    member::P,
    options::AbstractOptions;
    rng::AbstractRNG=default_rng(),
    optimizer_options_override::Union{Nothing,Optim.Options}=nothing,
    optimizer_nrestarts_override::Union{Nothing,Integer}=nothing,
    call_ledger::Union{Nothing,OptimizerCallLedger}=nothing,
    optimizer_context=nothing,
    update_birth::Bool=true,
)::Tuple{P,Float64} where {T<:DATA_TYPE,L<:LOSS_TYPE,N,P<:AbstractPopMember{T,L,N}}
    can_optimize(member.tree, options) || return (member, 0.0)
    x0, refs = get_search_parameters(member.tree, options)
    nconst = length(x0)
    nconst == 0 && return (member, 0.0)
    if nconst == 1 && !(T <: Complex)
        algorithm = Optim.Newton(; linesearch=LineSearches.BackTracking())
        return _optimize_constants(
            dataset,
            member,
            x0,
            refs,
            specialized_options(options),
            algorithm,
            options.optimizer_options,
            rng;
            optimizer_options_override=optimizer_options_override,
            optimizer_nrestarts_override=optimizer_nrestarts_override,
            call_ledger=call_ledger,
            optimizer_context,
            update_birth,
        )
    end
    return _optimize_constants(
        dataset,
        member,
        x0,
        refs,
        specialized_options(options),
        # We use specialized options here due to Enzyme being
        # more particular about dynamic dispatch
        options.optimizer_algorithm,
        options.optimizer_options,
        rng;
        optimizer_options_override=optimizer_options_override,
        optimizer_nrestarts_override=optimizer_nrestarts_override,
        call_ledger=call_ledger,
        optimizer_context,
        update_birth,
    )
end

function _optimize_constants(
    dataset,
    member::P,
    x0,
    refs,
    options,
    algorithm,
    optimizer_options,
    rng;
    optimizer_options_override=nothing,
    optimizer_nrestarts_override=nothing,
    call_ledger=nothing,
    optimizer_context=nothing,
    update_birth::Bool=true,
)::Tuple{P,Float64} where {T,L,N,P<:AbstractPopMember{T,L,N}}
    tree = member.tree
    restricted = refs isa RestrictedParameterRefs
    eval_context = if optimizer_context !== nothing
        optimizer_context
    elseif options.autodiff_backend === nothing || restricted
        create_eval_context(dataset, options, 0)
    else
        nothing
    end
    ctx = EvaluatorContext(dataset, options, eval_context)
    f = Evaluator(tree, refs, ctx,
        call_ledger === nothing ? OptimizerCallLedger() : call_ledger,
        _optimizer_preset_scratch(tree, dataset, options))
    # Differentiate only the continuous parameter vector. A full-expression
    # AD pass would still differentiate fixed powers (log of a negative base).
    fg! = GradEvaluator(f, restricted ? nothing : options.autodiff_backend)
    return _optimize_constants_inner(
        f,
        fg!,
        x0,
        refs,
        dataset,
        member,
        options,
        algorithm,
        optimizer_options,
        rng;
        optimizer_options_override,
        optimizer_nrestarts_override,
        update_birth,
    )
end
function _optimize_constants(
    dataset,
    member::P,
    options,
    algorithm,
    optimizer_options,
    rng;
    optimizer_options_override=nothing,
    optimizer_nrestarts_override=nothing,
    call_ledger=nothing,
    update_birth::Bool=true,
)::Tuple{P,Float64} where {T,L,N,P<:AbstractPopMember{T,L,N}}
    x0, refs = get_search_parameters(member.tree, options)
    return _optimize_constants(
        dataset,
        member,
        x0,
        refs,
        options,
        algorithm,
        optimizer_options,
        rng;
        optimizer_options_override,
        optimizer_nrestarts_override,
        call_ledger,
        update_birth,
    )
end
function _optimize_constants_inner(
    f::F,
    fg!::G,
    x0,
    refs,
    dataset,
    member::P,
    options,
    algorithm,
    optimizer_options,
    rng;
    optimizer_options_override=nothing,
    optimizer_nrestarts_override=nothing,
    update_birth::Bool=true,
)::Tuple{P,Float64} where {F,G,T,L,N,P<:AbstractPopMember{T,L,N}}
    effective_optimizer_options = something(optimizer_options_override, optimizer_options)
    linear_work_before = optimizer_evaluations(f.ledger, dataset)
    if options.optimizer_algorithm isa Union{LinearBFGSOptimizer,LeastSquaresBFGSOptimizer,FrontierLeastSquaresBFGSOptimizer}
        fitted = _try_linear_constants!(
            f, x0, refs, dataset, member, options, effective_optimizer_options;update_birth
        )
        fitted === nothing || return fitted
    end
    if options.optimizer_algorithm isa Union{LeastSquaresBFGSOptimizer,FrontierLeastSquaresBFGSOptimizer}
        fitted = _try_residual_constants!(
            f, x0, refs, dataset, member, options, effective_optimizer_options;update_birth
        )
        fitted === nothing || return (fitted[1],
            optimizer_evaluations(f.ledger, dataset) - linear_work_before)
    end
    linear_work = optimizer_evaluations(f.ledger, dataset) - linear_work_before
    algorithm = algorithm isa Union{LinearBFGSOptimizer,LeastSquaresBFGSOptimizer,FrontierLeastSquaresBFGSOptimizer} ? algorithm.fallback : algorithm
    obj = if refs isa RestrictedParameterRefs || algorithm isa Optim.Newton || options.autodiff_backend === nothing
        f
    else
        Optim.only_fg!(fg!)
    end
    restart_count = something(
        optimizer_nrestarts_override, options.optimizer_nrestarts
    )
    evaluations_before = optimizer_evaluations(f.ledger, dataset)
    baseline = f(x0)
    result = Optim.optimize(obj, x0, algorithm, effective_optimizer_options)
    f.ledger.optimizer_reported_f_calls += result.f_calls
    # Try other initial conditions:
    for _ in 1:restart_count
        xt = let
            ET = eltype(x0)
            eps = randn(rng, ET, size(x0)...)
            @. ifelse(iszero(x0), eps, x0 * (ET(1) + ET(1 // 2) * eps))
        end
        tmpresult = Optim.optimize(obj, xt, algorithm, effective_optimizer_options)
        f.ledger.optimizer_reported_f_calls += tmpresult.f_calls

        if tmpresult.minimum < result.minimum
            result = tmpresult
        end
    end

    if result.minimum < baseline
        _set_search_parameters!(member.tree, result.minimizer, refs)
        member.loss = f(result.minimizer; regularization=true)
        member.cost = loss_to_cost(
            member.loss, dataset.use_baseline, dataset.baseline_loss, member, options
        )
        update_birth && (member.birth = get_birth_order(; deterministic=options.deterministic))
    else
        # Reset to original state
        _set_search_parameters!(member.tree, x0, refs)
    end

    return member, optimizer_evaluations(f.ledger, dataset) - evaluations_before + linear_work
end

"""
    bounded_optimizer_options(options; iterations=4, f_calls_limit=64)

Return a copy of the configured Optim options with a small, explicit budget.
Child refinement uses this helper so that fitting constants before the
evolutionary acceptance gate cannot consume the full end-of-iteration budget.
All other optimizer tolerances and callback settings are preserved.
"""
function bounded_optimizer_options(
    options::AbstractOptions; iterations::Integer=4, f_calls_limit::Integer=64
)
    iterations >= 1 || throw(ArgumentError("iterations must be positive."))
    f_calls_limit >= 1 || throw(ArgumentError("f_calls_limit must be positive."))
    base = options.optimizer_options
    field_names = fieldnames(typeof(base))
    field_values = ntuple(i -> getfield(base, field_names[i]), length(field_names))
    base_keywords = NamedTuple{field_names}(field_values)
    return Optim.Options(;
        merge(
            base_keywords,
            (iterations=Int(iterations), f_calls_limit=Int(f_calls_limit)),
        )...,
    )
end

struct EvaluatorContext{D<:Dataset,O<:AbstractOptions,E} <: Function
    dataset::D
    options::O
    eval_context::E
end
function (c::EvaluatorContext)(tree; regularization=false)
    return eval_loss(
        tree, c.dataset, c.options; regularization, eval_context=c.eval_context
    )
end

function _optimizer_preset_scratch(tree, dataset, options)
    options.autodiff_backend === nothing || return nothing
    options.loss_function === nothing || return nothing
    options.loss_function_expression === nothing || return nothing
    (options.loss_preset !== :default || options.uncertainty_mode !== :none) || return nothing
    return _optimizer_preset_scratch(tree, dataset)
end

_optimizer_preset_scratch(tree, dataset) = nothing
function _optimizer_preset_scratch(::Expression{T}, dataset) where {T<:Union{Float32,Float64}}
    # SubDataset exposes views of the same dense arrays, including indexed
    # batches. Matching weight types preserve the original broadcast result.
    full = get_full_dataset(dataset)
    full.X isa Matrix{T} && full.y isa Vector{T} || return nothing
    full.weights === nothing || full.weights isa Vector{T} || return nothing
    return OptimizerPresetScratch(
        Vector{T}(undef, dataset.n),
        full.weights === nothing ? nothing : Vector{T}(undef, dataset.n),
    )
end

struct Evaluator{N<:AbstractExpression,R,C<:EvaluatorContext,S} <: Function
    tree::N
    refs::R
    ctx::C
    ledger::OptimizerCallLedger
    preset_scratch::S
end
Evaluator(tree, refs, ctx, ledger=OptimizerCallLedger()) =
    Evaluator(tree, refs, ctx, ledger, nothing)

# Other callable integrations retain the historical independent evaluation.
_eval_optimizer_probe(_, tree, dataset, options) =
    eval_tree_array(tree, dataset.X, options)

"""Borrow the current evaluator's arena for one native coefficient probe.

The caller must copy or consume returned predictions before another probe or
objective resets the arena. Each optimizer owns its context; no buffers are
shared between members, workers or saved search states.
"""
function _eval_optimizer_probe(f::Evaluator, tree, dataset, options)
    eval_context = f.ctx.eval_context
    eval_context === nothing || reset_index!(eval_context.buffer)
    return eval_tree_array(tree, dataset.X, options; eval_context)
end

function (e::Evaluator)(x::AbstractVector; regularization=false)
    e.ledger.objective_attempts += 1
    _set_search_parameters!(e.tree, x, e.refs)
    if !_valid_search_parameters(e.tree, e.refs)
        e.ledger.invalid_parameter_rejections += 1
        return oftype(e.ctx.dataset.baseline_loss, Inf)
    end
    _record_optimizer_call!(e.ledger, Val(:scalar))
    return if e.preset_scratch === nothing
        e.ctx(e.tree; regularization)
    else
        _eval_loss(e.tree, e.ctx.dataset, e.ctx.options, regularization,
            e.ctx.eval_context, e.preset_scratch)
    end
end

struct GradEvaluator{E<:Evaluator,AD<:Union{Nothing,AbstractADType},PR,EX} <: Function
    e::E
    prep::PR
    backend::AD
    extra::EX
end
@unstable function GradEvaluator(e::Evaluator, backend)
    backend === nothing || (e.ledger.physical_work_complete = false)
    prep = isnothing(backend) ? nothing : _cached_prep(e.ctx, backend, e.tree)
    return GradEvaluator(e, prep, backend, nothing)
end

const CachedPrep = PerTaskCache{Dict{UInt,Any}}()

@unstable function _cached_prep(ctx, backend, example_tree)
    # We avoid hashing on the tree _value_ because it should not
    # affect the prep. We want to cache as much as possible!
    key = hash((ctx, backend, typeof(example_tree)))
    stable_get!(CachedPrep[], key) do
        prepare_gradient(ctx, backend, example_tree)
    end
end

function (g::GradEvaluator{<:Any,AD})(_, G, x::AbstractVector) where {AD}
    AD isa AutoEnzyme && error("Please load the `Enzyme.jl` package.")
    g.e.ledger.objective_attempts += 1
    _set_search_parameters!(g.e.tree, x, g.e.refs)
    maybe_prep = isnothing(g.prep) ? () : (g.prep,)
    _record_optimizer_call!(g.e.ledger, Val(:gradient))
    (val, grad) = value_and_gradient(g.e.ctx, maybe_prep..., g.backend, g.e.tree)
    if G !== nothing && grad !== nothing
        extracted_gradient = _extract_search_gradient(grad, g.e.tree, g.e.refs)
        length(extracted_gradient) == length(G) || throw(
            DimensionMismatch(
                "extracted $(length(extracted_gradient)) parameter gradients for " *
                "an optimization vector of length $(length(G))",
            ),
        )
        G .= extracted_gradient
    end
    return val
end

end
