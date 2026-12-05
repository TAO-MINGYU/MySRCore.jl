# Modified from SymbolicRegression.jl 2.0.0-beta.8 for MySRCore.
module PopulationModule
using ..CoreModule.OptionsStructModule: feature_scope_valid

using Random: AbstractRNG, default_rng
using StatsBase: StatsBase
using DispatchDoctor: @unstable
using DynamicExpressions: AbstractExpression, constructorof
using ..CoreModule:
    AbstractOptions,
    Options,
    Dataset,
    DATA_TYPE,
    LOSS_TYPE,
    init_member,
    create_expression,
    resolve_init_member,
    tournament_cost_multiplier,
    use_batching
using ..LossFunctionsModule: eval_cost, update_baseline_loss!
using ..ParentSelectionModule:
    epsilon_lexicase_parent,
    make_parent_selection_context,
    prepare_parent_selection!,
    _selection_log_penalty,
    _penalized_cost_key
using ..ParentSurrogateModule: parent_values!, verify_parent!, parent_surrogate_evals,
    parent_surrogate_enabled, current_scalar!, verify_scalar_parent!
using ..MutationFunctionsModule: gen_random_tree, generation_options
using ..DimensionGenerationModule: gen_random_tree_dimensional, three_factor_carrier, dimensional_carrier
using ..CoreModule.ExponentPolicyModule: exponent_policy, generate_exponents!
using ..CheckConstraintsModule: check_constraints
using ..PopMemberModule: AbstractPopMember, PopMember
import ..PopMemberModule: popmember_type
using ..UtilsModule: bottomk_fast, argmin_fast, PerTaskCache, strictmap
# A list of members of the population, with easy constructors,
#  which allow for random generation of new populations
struct Population{
    T<:DATA_TYPE,L<:LOSS_TYPE,N<:AbstractExpression{T},PM<:AbstractPopMember{T,L,N}
}
    members::Array{PM,1}
    n::Int
end
"""
    Population(pop::Array{<:AbstractPopMember, 1})

Create population from list of PopMembers.
"""
function Population(pop::Vector{<:AbstractPopMember})
    return Population(pop, size(pop, 1))
end

"""
    _init_tree(dataset, options, nlength, nfeatures, ::Type{T}, plugin_states)

Initialize a tree for a new population member. Asks every plugin via
[`resolve_init_member`](@ref); at most one may return a non-`nothing`
expression (two or more providers throw). If all plugins return `nothing`
(the common case — no plugin overrides `init_member`), falls back to
`gen_random_tree`.
"""
function _init_tree(
    dataset,
    options,
    nlength::Int,
    nfeatures::Int,
    ::Type{T},
    plugin_states::Tuple,
    rng::AbstractRNG=default_rng(),
    carrier_cache=Ref{Any}(nothing),
) where {T}
    proposal_options = generation_options(options)
    # Keep initial members under the same dimensional gate as evolved members.
    # This is deliberately separate from PopulationSeeding.jl: RNN-GPSR remains
    # an optional later-stage seeding feature and is not changed here.
    for _ in 1:64
        plugin_tree = resolve_init_member(plugin_states, options.plugins, dataset, options)
        tree = if plugin_tree === nothing
            typed_tree = gen_random_tree_dimensional(
                dataset, proposal_options, nlength, nfeatures, T, rng
            )
            @something(typed_tree, gen_random_tree(nlength, proposal_options, nfeatures, T, rng))
        else
            plugin_tree
        end
        scoped = hasproperty(options, :allowed_features) && options.allowed_features !== nothing
        if exponent_policy(options) !== nothing || scoped
            tree = create_expression(tree, options, dataset)
            plugin_tree === nothing && generate_exponents!(tree, options, rng)
        end
        check_constraints(tree, dataset, options, options.maxsize) && return tree
        isnothing(carrier_cache[]) || return copy(carrier_cache[])
    end
    # Strict dimensional search can make the usual size-3 random proposal
    # space sparse (for example, `x + c` is invalid when x has a nonzero dimension). Retry
    # from a leaf-sized proposal before failing. This preserves startup
    # performance while guaranteeing a valid simple seed whenever one exists.
    for _ in 1:64
        tree = @something(
            gen_random_tree_dimensional(dataset, proposal_options, 1, nfeatures, T, rng),
            gen_random_tree(1, proposal_options, nfeatures, T, rng),
        )
        scoped = hasproperty(options, :allowed_features) && options.allowed_features !== nothing
        if exponent_policy(options) !== nothing || scoped
            tree = create_expression(tree, options, dataset)
            generate_exponents!(tree, options, rng)
        end
        check_constraints(tree, dataset, options, options.maxsize) && return tree
    end
    carrier = three_factor_carrier(dataset, options, nfeatures, T, rng)
    if isnothing(carrier)
        carrier = dimensional_carrier(dataset, options, nfeatures, T, rng)
    end
    if !isnothing(carrier)
        carrier_cache[] = carrier
        return copy(carrier)
    end
    error(
        "Unable to generate an initial expression satisfying the configured " *
        "structural/dimensional constraints after bounded initialization attempts.",
    )
end

"""
    Population(dataset::Dataset{T,L};
               population_size, nlength::Int=3, options::AbstractOptions,
               nfeatures::Int, plugin_states::Tuple)

Create random population and evaluate them on the dataset.
"""
function Population(
    dataset::Dataset{T,L};
    options::AbstractOptions,
    population_size=nothing,
    nlength::Int=3,
    nfeatures::Int,
    npop=nothing,
    plugin_states::Tuple,
    rng::AbstractRNG=default_rng(),
) where {T,L}
    @assert (population_size !== nothing) ⊻ (npop !== nothing)
    population_size = something(population_size, npop)
    PM = options.popmember_type

    carrier_cache = Ref{Any}(nothing)
    # Create first member to get concrete type
    first_member = constructorof(PM)(
        dataset,
        _init_tree(dataset, options, nlength, nfeatures, T, plugin_states, rng, carrier_cache),
        options;
        parent=-1,
        deterministic=options.deterministic,
    )

    # Use the concrete type for the array
    members = typeof(first_member)[
        if i == 1
            first_member
        else
            constructorof(PM)(
                dataset,
            _init_tree(dataset, options, nlength, nfeatures, T, plugin_states, rng, carrier_cache),
                options;
                parent=-1,
                deterministic=options.deterministic,
            )
        end for i in 1:population_size
    ]

    return Population(members, population_size)
end

function _population_without_plugins(
    dataset::Dataset{T,L}; options::AbstractOptions, nlength::Int=3, nfeatures::Int
) where {T,L}
    PM = options.popmember_type
    tree = @something(
        gen_random_tree_dimensional(dataset, options, nlength, nfeatures, T, default_rng()),
        gen_random_tree(nlength, options, nfeatures, T),
    )
    member = constructorof(PM)(
        dataset,
        tree,
        options;
        parent=-1,
        deterministic=options.deterministic,
    )
    return Population([member])
end

"""
    Population(X::AbstractMatrix{T}, y::AbstractVector{T};
               population_size, nlength::Int=3,
               options::AbstractOptions, nfeatures::Int,
               loss_type::Type=Nothing, plugin_states::Tuple)

Create random population and score them on the dataset.
"""
@unstable function Population(
    X::AbstractMatrix{T},
    y::AbstractVector{T};
    population_size=nothing,
    nlength::Int=3,
    options::AbstractOptions,
    nfeatures::Int,
    loss_type::Type{L}=Nothing,
    npop=nothing,
    plugin_states::Tuple,
    rng::AbstractRNG=default_rng(),
) where {T<:DATA_TYPE,L}
    @assert (population_size !== nothing) ⊻ (npop !== nothing)
    population_size = if npop === nothing
        population_size
    else
        npop
    end
    dataset = Dataset(X, y, L)
    update_baseline_loss!(dataset, options)
    return Population(dataset; population_size, options, nfeatures, plugin_states, rng)
end

function Base.copy(pop::P)::P where {T,L,N,PM,P<:Population{T,L,N,PM}}
    copied_members = Vector{PM}(undef, pop.n)
    Threads.@threads for i in 1:(pop.n)
        copied_members[i] = copy(pop.members[i])
    end
    return Population(copied_members)
end

# Sample random members of the population, and make a new one
function sample_pop(
    pop::P, options::AbstractOptions; rng::AbstractRNG=default_rng()
)::P where {P<:Population}
    # RNN-GPSR may intentionally use a smaller lightweight population than the
    # formal search.  Keep tournament selection without replacement valid for
    # that bounded population while preserving the formal path (whose options
    # already require tournament_selection_n < population_size).
    sample_size = min(options.tournament_selection_n, pop.n)
    return Population(
        StatsBase.sample(rng, pop.members, sample_size; replace=false)
    )
end

# Sample the population, and get the best member from that sample
function best_of_sample(
    pop::Population{T,L,N},
    options::AbstractOptions;
    plugin_states::Tuple,
    dataset=nothing,
    selection_context=nothing,
    rng::AbstractRNG=default_rng(),
) where {T,L,N}
    if selection_context === nothing && dataset !== nothing && parent_surrogate_enabled(options)
        selection_context = make_parent_selection_context(dataset, options; rng)
    end
    if options.parent_selection === :epsilon_lexicase
        context = if selection_context === nothing && dataset !== nothing
            make_parent_selection_context(dataset, options; rng)
        else
            selection_context
        end
        if context !== nothing
            selected = epsilon_lexicase_parent(
                pop.members,
                context.dataset,
                options;
                plugin_states,
                context,
            )
            selected === nothing || return copy(selected)
        end
    end
    if selection_context !== nothing && selection_context.parent_surrogate !== nothing
        context = selection_context
        prepare_parent_selection!(context, pop.members, options)
        members = filter(m -> feature_scope_valid(m.tree, options), sample_pop(pop, options; rng).members)
        isempty(members) && (members = filter(m -> feature_scope_valid(m.tree, options), pop.members))
        isempty(members) && throw(ArgumentError("No parent satisfies the profile feature scope."))
        original_members = copy(members)
        state = context.parent_surrogate
        before = parent_surrogate_evals(state)
        try
            scalar_fallback = state.kind === :cases
            values = scalar_fallback ?
                [[first(current_scalar!(state, member, context.dataset, options))] for member in members] :
                [parent_values!(state, member, context.dataset, options, rng) for member in members]
            while !isempty(members)
                costs = [v === nothing ? Inf : first(v) for v in values]
                chosen = _best_of_sample(members, options; plugin_states, rng, costs)
                selected = scalar_fallback ?
                    verify_scalar_parent!(state, chosen, context.dataset, options) :
                    verify_parent!(state, chosen, context.dataset, options, rng, context.case_indices)
                selected === nothing || return selected
                index = findfirst(m -> m === chosen, members)
                deleteat!(members, index)
                deleteat!(values, index)
            end
            # Preserve ordinary evolution's ability to recover an invalid
            # population through a fresh mutation. Every fallback value is
            # real and paired with the same scoring call, even for a mutable
            # custom objective. Predictions never participate in this rank.
            scores = [current_scalar!(state, member, context.dataset, options) for member in original_members]
            costs = first.(scores)
            chosen = _best_of_sample(original_members, options; plugin_states, rng, costs)
            index = findfirst(member -> member === chosen, original_members)
            parent = copy(chosen)
            parent.cost, parent.loss = scores[index]
            state.nonfinite_fallbacks += 1
            state.last_fallback_reason = :no_finite_scalar_parent
            context.last_fallback_reason = :no_finite_scalar_parent
            return parent
        finally
            context.num_evals += parent_surrogate_evals(state) - before
        end
    end
    sample = sample_pop(pop, options; rng)
    return copy(_best_of_sample(sample.members, options; plugin_states, rng))
end
function _best_of_sample(
    members::Vector{P}, options::AbstractOptions;
    plugin_states::Tuple,
    rng::AbstractRNG=default_rng(),
    costs=nothing,
) where {T,L,N,P<:AbstractPopMember{T,L,N}}
    if hasproperty(options, :allowed_features) && options.allowed_features !== nothing
        members = filter(m -> feature_scope_valid(m.tree, options), members)
        isempty(members) && throw(ArgumentError("No parent satisfies the profile feature scope."))
    end
    p = options.tournament_selection_p
    n = length(members)  # == tournament_selection_n
    adjusted_costs = Vector{Tuple{Int,Float64}}(undef, n)
    for i in eachindex(members, adjusted_costs)
        member = members[i]
        penalty = _selection_log_penalty(member, options, plugin_states)
        adjusted_costs[i] = _penalized_cost_key(costs === nothing ? member.cost : costs[i], penalty)
    end

    chosen_idx = if p == 1.0
        argmin(adjusted_costs)
    else
        # First, decide what place we take (usually 1st place wins):
        tournament_winner = min(n, StatsBase.sample(rng, get_tournament_selection_weights(options)))
        # Then, find the member that won that place, given
        # their fitness:
        if tournament_winner == 1
            argmin(adjusted_costs)
        else
            partialsortperm(adjusted_costs, tournament_winner)
        end
    end
    return members[chosen_idx]
end
_get_cost(member::AbstractPopMember) = member.cost

const CACHED_WEIGHTS =
    let init_k = collect(0:5),
        init_prob_each = 0.5 * (1 - 0.5) .^ init_k,
        test_weights = StatsBase.Weights(init_prob_each, sum(init_prob_each))

        PerTaskCache{Dict{Tuple{Int,Float64},typeof(test_weights)}}()
    end

@unstable function get_tournament_selection_weights(@nospecialize(options::AbstractOptions))
    n = options.tournament_selection_n::Int
    p = options.tournament_selection_p::Float64
    # Computing the weights for the tournament becomes quite expensive,
    return get!(CACHED_WEIGHTS[], (n, p)) do
        k = collect(0:(n - 1))
        prob_each = p * ((1 - p) .^ k)

        return StatsBase.Weights(prob_each, sum(prob_each))
    end
end

function finalize_costs(
    dataset::Dataset{T,L}, pop::P, options::AbstractOptions
)::Tuple{P,Float64} where {T,L,P<:Population{T,L}}
    need_recalculate = use_batching(options, dataset)
    num_evals = 0.0
    if need_recalculate
        for member in 1:(pop.n)
            cost, loss = eval_cost(dataset, pop.members[member], options)
            pop.members[member].cost = cost
            pop.members[member].loss = loss
        end
        num_evals += pop.n
    end
    return (pop, num_evals)
end

# Return best 10 examples
function best_sub_pop(pop::P; topn::Int=10)::P where {P<:Population}
    best_idx = sortperm([pop.members[member].cost for member in 1:(pop.n)])
    # Ensure we don't try to access more elements than exist in the population
    actual_topn = min(topn, pop.n)
    return Population(pop.members[best_idx[1:actual_topn]])
end

# Type accessor for Population
popmember_type(::Type{<:Population{T,L,N,PM}}) where {T,L,N,PM} = PM

end
