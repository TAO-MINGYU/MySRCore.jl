"""Configured inverse-semantic replacement with population-local bounded libraries."""
module SemanticBackpropModule

using Random: rand, default_rng
using Statistics: median
using DynamicExpressions: AbstractExpression, AbstractExpressionNode, Expression, get_tree,
    with_contents, constructorof, parse_expression, eval_tree_array, preserve_sharing, get_child, set_child!, string_tree
using ..CoreModule: AbstractOptions, AbstractMutation, AbstractCrossover, SemanticBackpropMutation,
    BacksolveMutation, IslandProfile, Dataset, dataset_fraction
using ..CoreModule.CrossoversModule: SemanticSubtreeCrossover
using ..CoreModule.OptionsStructModule: ExponentOptions, FeatureScopeOptions,
    WarmStartIncompatibleError, feature_scope_valid
using ..ProfileSearchControlsModule: ProfileSearchOptions
using ..BacksolveModule: BasisLibrary, stlsq, combine_trees_weighted_sum
using ..CheckConstraintsModule: check_constraints
using ..DimensionalAnalysisModule: is_dimensional_scale_wrapper
using ..MutationFunctionsModule: _find_parent
using ..EvaluateInverseModule: eval_inverse_tree_array, is_bad_array
using ..CrossoverModule: CrossoverResult
using ..TracingModule: trace_mutation_type!
import ..CoreModule.OptionsStructModule: specialized_options, check_warm_start_compatibility
import ..CoreModule.ExponentPolicyModule: exponent_policy
import ..CoreModule.DatasetModule: max_features
import ..CoreModule.PopulationMigrationModule: apply_semantic_profile_controls
import ..MutationFunctionsModule: configured_semantic_rewrite
import ..CrossoverModule: crossover

struct SemanticConfig
    mutation_strategy::Symbol
    library::Vector{String}
    library_mode::Symbol
    library_builder::Union{Nothing,String}
    fitter::Union{Nothing,String}
    max_library_size::Int
    top_k::Int
    lambda_::Float64
    max_iter::Int
end
Base.:(==)(a::SemanticConfig,b::SemanticConfig) = all(getfield(a,k)==getfield(b,k) for k in fieldnames(SemanticConfig))
const CONFIG_DEFAULTS = (mutation_strategy=:constant, library=String[],library_mode=:extend,
    library_builder=nothing,fitter=nothing,max_library_size=500,top_k=10,lambda_=0.01,max_iter=10)
const CALLBACKS = Dict{String,Any}()
const CALLBACK_LOCK = ReentrantLock()

function callback(source::String)
    return lock(CALLBACK_LOCK) do
        get!(CALLBACKS,source) do
            expression=try Meta.parse(source) catch; throw(ArgumentError("Invalid semantic callback Julia source.")) end
            expression isa Expr && expression.head === :-> ||
                throw(ArgumentError("Semantic callbacks must be Julia anonymous function source, e.g. (target, library, context) -> nothing."))
            Core.eval(@__MODULE__,expression)
        end
    end
end
function config(fields, parent=SemanticConfig(values(CONFIG_DEFAULTS)...))
    normalized=Dict{Symbol,Any}()
    for (key,value) in fields
        key=Symbol(key)
        key in keys(CONFIG_DEFAULTS) || throw(ArgumentError("Unknown semantic_backprop field $key."))
        value===nothing && continue
        if key in (:mutation_strategy,:library_mode)
            value=Symbol(value)
            value in (key===:mutation_strategy ? (:constant,:library) : (:extend,:replace)) ||
                throw(ArgumentError("Invalid semantic_backprop.$key."))
        elseif key===:library
            value isa AbstractVector && all(v->v isa AbstractString && !isempty(strip(v)),value) ||
                throw(ArgumentError("semantic_backprop.library requires expression strings."))
            value=String.(value)
        elseif key in (:library_builder,:fitter)
            value isa AbstractString || throw(ArgumentError("semantic_backprop.$key requires Julia source."))
            value=String(value)
            if value=="builtin"
                value=nothing
            else
                callback(value)
            end
        elseif key in (:max_library_size,:top_k,:max_iter)
            value isa Integer && !(value isa Bool) && value >= (key===:top_k ? 0 : 1) ||
                throw(ArgumentError("Invalid semantic_backprop.$key integer."))
            value=Int(value)
        else
            value isa Real && !(value isa Bool) && isfinite(value) && value>=0 ||
                throw(ArgumentError("semantic_backprop.lambda_ must be finite and nonnegative."))
            value=Float64(value)
        end
        normalized[key]=value
    end
    return SemanticConfig((get(normalized,k,deepcopy(getfield(parent,k))) for k in fieldnames(SemanticConfig))...)
end
function weight(value)
    value isa Real && !(value isa Bool) && isfinite(value) && value>=0 ||
        throw(ArgumentError("Semantic weights must be finite and nonnegative."))
    return Float64(value)
end

struct SemanticOptions{O<:AbstractOptions,V} <: AbstractOptions
    base::O
    global_values::V
    profiles::Dict{Symbol,V}
    variable_names::Vector{String}
end
struct EffectiveSemanticOptions{O<:AbstractOptions,V} <: AbstractOptions
    base::O
    values::V
end
const SemanticView=Union{SemanticOptions,EffectiveSemanticOptions}
function Base.getproperty(o::SemanticOptions,key::Symbol)
    key in fieldnames(typeof(o)) && return getfield(o,key)
    key===:semantic_backprop_controls && return o
    hasproperty(o.global_values,key) && return getproperty(o.global_values,key)
    return getproperty(o.base,key)
end
function Base.getproperty(o::EffectiveSemanticOptions,key::Symbol)
    key in (:base,:values) && return getfield(o,key)
    key===:effective_semantic_controls && return true
    hasproperty(o.values,key) && return getproperty(o.values,key)
    return getproperty(o.base,key)
end
Base.propertynames(o::SemanticOptions;private=false)=
    (:base,:global_values,:profiles,:variable_names,:semantic_backprop_controls,keys(o.global_values)...,propertynames(o.base)...)
Base.propertynames(o::EffectiveSemanticOptions;private=false)=
    (:base,:values,:effective_semantic_controls,keys(o.values)...,propertynames(o.base)...)
Base.propertynames(o::SemanticView,private::Bool)=propertynames(o;private)
exponent_policy(o::SemanticView)=exponent_policy(o.base)
max_features(d::Dataset,o::SemanticView)=max_features(d,o.base)

function replace_weight(pairs,kind,value)
    return [first(pair) isa kind ? kind()=>value : pair for pair in pairs]
end
function resolved(options,cfg,mweight,cweight)
    mutations=Pair{AbstractMutation,Float64}[replace_weight(options.mutations,SemanticBackpropMutation,mweight)...]
    crossovers=Pair{AbstractCrossover,Float64}[replace_weight(options.crossovers,SemanticSubtreeCrossover,cweight)...]
    defaults=config(Dict())
    native_library=all(getfield(cfg,k)==getfield(defaults,k) for k in fieldnames(SemanticConfig) if k!==:mutation_strategy)
    return (;semantic_backprop=cfg,semantic_library_is_default=native_library,weight_semantic_backprop=mweight,
        weight_semantic_crossover=cweight,mutations,crossovers,
        semantic_original_mutation_count=options.semantic_original_mutation_count)
end
"""Attach global and per-profile semantic settings without changing legacy Options layouts."""
function with_semantic_backprop(options::AbstractOptions,fields=Dict();
    weight_semantic_backprop=0.0,weight_semantic_crossover=0.0,
    profile_controls=Dict(),variable_names=String[])
    global_config=config(fields);mw=weight(weight_semantic_backprop);cw=weight(weight_semantic_crossover)
    names=options.population_profiles===nothing ? Set{Symbol}() : Set(p.name for p in options.population_profiles)
    locals=Dict{Symbol,Tuple{SemanticConfig,Float64,Float64}}()
    for (name,values) in profile_controls
        name=Symbol(name);name in names || throw(ArgumentError("Unknown semantic profile $name."))
        all(k->Symbol(k) in (:semantic_backprop,:weight_semantic_backprop,:weight_semantic_crossover),keys(values)) ||
            throw(ArgumentError("Unknown semantic profile field."))
        inherited(k,default)=get(values,k,nothing)===nothing ? default : values[k]
        locals[name]=(config(inherited(:semantic_backprop,Dict()),global_config),
            weight(inherited(:weight_semantic_backprop,mw)),weight(inherited(:weight_semantic_crossover,cw)))
    end
    default=config(Dict())
    global_config==default && mw==cw==0.0 && all(v->v==(default,0.0,0.0),values(locals)) && return options
    mutations=copy(options.mutations);crossovers=copy(options.crossovers)
    if mw>0 || any(v->v[2]>0,values(locals))
        any(p->first(p) isa SemanticBackpropMutation,mutations) || push!(mutations,SemanticBackpropMutation()=>0.0)
    end
    if cw>0 || any(v->v[3]>0,values(locals))
        any(p->first(p) isa SemanticSubtreeCrossover,crossovers) || push!(crossovers,SemanticSubtreeCrossover()=>0.0)
    end
    base=(;mutations,crossovers,semantic_original_mutation_count=length(options.mutations))
    global_values=resolved(base,global_config,mw,cw)
    profiles=Dict{Symbol,typeof(global_values)}(name=>resolved(base,cfg,lmw,lcw) for (name,(cfg,lmw,lcw)) in locals)
    for name in names
        haskey(profiles,name) || (profiles[name]=deepcopy(global_values))
    end
    wrapper=SemanticOptions(options,global_values,profiles,String.(variable_names))
    # Parse user terms once before search so syntax/name errors do not surface
    # after several iterations. Values and dimensions are evaluated per event.
    for cfg in [global_config; [v.semantic_backprop for v in values(profiles)]]
        for term in cfg.library
            parse_expression(term;operators=options.operators,variable_names=wrapper.variable_names)
        end
    end
    return wrapper
end
function apply_semantic_profile_controls(options::AbstractOptions,profile::IslandProfile)
    container=options.semantic_backprop_controls
    values=container.profiles[profile.name]
    return EffectiveSemanticOptions(options,resolved(options,values.semantic_backprop,
        values.weight_semantic_backprop,values.weight_semantic_crossover))
end
specialized_options(o::SemanticOptions)=SemanticOptions(specialized_options(o.base),o.global_values,o.profiles,o.variable_names)
specialized_options(o::EffectiveSemanticOptions)=EffectiveSemanticOptions(specialized_options(o.base),o.values)
function check_warm_start_compatibility(old::SemanticOptions,new::SemanticOptions)
    old.global_values==new.global_values && old.profiles==new.profiles && old.variable_names==new.variable_names ||
        throw(WarmStartIncompatibleError([:semantic_backprop]))
    return check_warm_start_compatibility(old.base,new.base)
end
check_warm_start_compatibility(::SemanticOptions,::AbstractOptions)=throw(WarmStartIncompatibleError([:semantic_backprop]))
check_warm_start_compatibility(::AbstractOptions,::SemanticOptions)=throw(WarmStartIncompatibleError([:semantic_backprop]))
for T in (ExponentOptions,FeatureScopeOptions,ProfileSearchOptions)
    @eval check_warm_start_compatibility(::SemanticOptions,::$T)=throw(WarmStartIncompatibleError([:semantic_backprop]))
    @eval check_warm_start_compatibility(::$T,::SemanticOptions)=throw(WarmStartIncompatibleError([:semantic_backprop]))
end

function term_node(term,tree,options,names)
    node=term isa AbstractString ? get_tree(parse_expression(term;operators=options.operators,
        variable_names=names,node_type=typeof(tree))) : term isa AbstractExpression ? get_tree(term) : term
    node isa typeof(tree) || throw(ArgumentError("Semantic library/fitter returned an incompatible expression type."))
    return copy(node)
end
function legal_term(node,dataset,options)
    for part in node
        if part.degree==0
            part.constant || (1<=part.feature<=size(dataset.X,1)) || return false
        else
            degree=Int(part.degree)
            1<=degree<=length(options.nops) && 1<=part.op<=options.nops[degree] || return false
        end
    end
    return feature_scope_valid(node,options)
end
"""Build owned terms and values for this event, in the receiving population's scope."""
function prepare_library(tree,dataset,options,context;population=nothing,donor=nothing)
    cfg=options.semantic_backprop;names=options.semantic_backprop_controls.variable_names
    terms=typeof(tree)[];seen=Set{String}()
    function add(term)
        length(terms)>=cfg.max_library_size && return
        node=term_node(term,tree,options,names)
        legal_term(node,dataset,options) || return
        key=string_tree(node,options)
        key in seen && return
        push!(seen,key);push!(terms,node)
    end
    for term in cfg.library;add(term);end
    if cfg.library_builder!==nothing
        generated=Base.invokelatest(callback(cfg.library_builder),context)
        generated isa AbstractVector || throw(ArgumentError("Semantic library_builder must return a vector of expressions."))
        for term in generated;add(term);end
    end
    if cfg.library_mode===:extend
        add(constructorof(typeof(tree))(;val=one(eltype(dataset.y))))
        allowed=hasproperty(options,:allowed_features) && options.allowed_features!==nothing ?
            options.allowed_features : collect(axes(dataset.X,1))
        for i in allowed;add(constructorof(typeof(tree))(eltype(dataset.y);feature=i));end
        if donor!==nothing
            for node in get_tree(donor);add(node);end
        end
        if population!==nothing && cfg.top_k>0
            members=sort(population.members[1:population.n];by=m->m.loss)
            for member in Iterators.take(members,cfg.top_k),node in get_tree(member.tree)
                add(node)
            end
        end
    end
    valid=typeof(tree)[];columns=Vector{eltype(dataset.y)}[]
    for node in terms
        values,ok=eval_tree_array(node,dataset.X,options.operators)
        ok && all(isfinite,values) || continue
        push!(valid,node);push!(columns,values)
    end
    matrix=Matrix{eltype(dataset.y)}(undef,length(dataset.y),length(columns))
    for (i,column) in enumerate(columns);matrix[:,i]=column;end
    return BasisLibrary(valid,matrix)
end

function replacement_node(target,library,context,tree,options;nearest=false)
    cfg=options.semantic_backprop
    if cfg.fitter!==nothing
        result=Base.invokelatest(callback(cfg.fitter),copy(target),deepcopy(library),context)
        result===nothing && return nothing
        return term_node(result,tree,options,options.semantic_backprop_controls.variable_names)
    end
    isempty(library.terms) && return nothing
    if nearest
        legal=[i for i in eachindex(library.terms) if context.candidate_valid(library.terms[i])]
        isempty(legal) && return nothing
        errors=[sum(abs2,library.evaluated_terms[:,i].-target) for i in legal]
        return copy(library.terms[legal[argmin(errors)]])
    end
    coefficients,ok=stlsq(library.evaluated_terms,target;lambda=cfg.lambda_,max_iter=cfg.max_iter)
    ok || return nothing
    return combine_trees_weighted_sum(library.terms,coefficients,options)
end

function configured_semantic_rewrite(expression,dataset,options,rng;
    operation=:mutation,population=nothing,donor=nothing,curmaxsize=options.maxsize)
    # Arbitrary template combine functions and shared graphs have no supported
    # inverse contract. Their weights are conditioned out before sampling.
    expression isa Union{Expression,AbstractExpressionNode} || return copy(expression)
    tree=copy(get_tree(expression))
    tree isa AbstractExpressionNode{<:Any,2} && !preserve_sharing(tree) && tree.degree>0 || return copy(expression)
    # Keep the protected dimensional coefficient outside the replacement set.
    # Invert the complete expression so its scale is included in the target.
    coefficient = is_dimensional_scale_wrapper(tree, options) ? get_child(tree, 1) : nothing
    nodes=[node for node in tree if node!==tree && node!==coefficient]
    isempty(nodes) && return copy(expression)
    selected=rand(rng,nodes)
    target,ok=eval_inverse_tree_array(tree,dataset.X,options.operators,selected,dataset.y)
    ok && !isempty(target) && !is_bad_array(target) || return copy(expression)
    cfg=options.semantic_backprop
    selected_index=findfirst(node -> node===selected,collect(tree))
    function candidate_valid(candidate)
        trial=copy(tree);trial_selected=collect(trial)[selected_index]
        parent,index=_find_parent(trial,trial_selected)
        index>0 || return false
        set_child!(parent,copy(candidate),index)
        rebuilt=expression isa AbstractExpression ? with_contents(expression,trial) : trial
        return check_constraints(rebuilt,dataset,options,curmaxsize)
    end
    context=(;operation,dataset,options,rng,variable_names=copy(options.semantic_backprop_controls.variable_names),
        recipient=copy(expression),donor=donor===nothing ? nothing : copy(donor),curmaxsize,candidate_valid,
        population=population===nothing || (cfg.fitter===nothing && cfg.library_builder===nothing) ? nothing : deepcopy(population))
    candidate=if operation===:mutation && cfg.mutation_strategy===:constant && cfg.fitter===nothing
        representative=eltype(target)<:Real ? median(target) : sum(target)/length(target)
        constructorof(typeof(tree))(;val=representative)
    else
        library=prepare_library(tree,dataset,options,context;population,donor)
        replacement_node(target,library,context,tree,options;nearest=operation===:crossover)
    end
    if candidate===nothing && operation===:backsolve && cfg.fitter===nothing
        representative=eltype(target)<:Real ? median(target) : sum(target)/length(target)
        candidate=constructorof(typeof(tree))(;val=representative)
    end
    candidate===nothing && return copy(expression)
    legal_term(candidate,dataset,options) || return copy(expression)
    parent,index=_find_parent(tree,selected)
    index>0 || return copy(expression)
    set_child!(parent,copy(candidate),index)
    result=expression isa AbstractExpression ? with_contents(expression,tree) : tree
    check_constraints(result,dataset,options,curmaxsize) || return copy(expression)
    values,valid=eval_tree_array(result,dataset.X,options.operators)
    valid && all(isfinite,values) || return copy(expression)
    return result
end

function crossover(parent1,parent2,::SemanticSubtreeCrossover,options;
    dataset,curmaxsize,trace,rng=default_rng(),population_for_backsolve=nothing,kws...)
    child1=configured_semantic_rewrite(parent1.tree,dataset,options,rng;
        operation=:crossover,donor=parent2.tree,population=population_for_backsolve,curmaxsize)
    child2=configured_semantic_rewrite(parent2.tree,dataset,options,rng;
        operation=:crossover,donor=parent1.tree,population=population_for_backsolve,curmaxsize)
    trace_mutation_type!(trace,"semantic_crossover")
    return CrossoverResult{typeof(child1)}(;child1,child2)
end

end
