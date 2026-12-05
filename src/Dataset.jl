# Modified from SymbolicRegression.jl 2.0.0-beta.8 for MySRCore.
module DatasetModule

using Random: AbstractRNG, default_rng
using DynamicQuantities: Quantity

using ..UtilsModule: subscriptify, get_base_type
using ..ProgramConstantsModule: DATA_TYPE, LOSS_TYPE
using ...InterfaceDynamicQuantitiesModule: get_dimensions, get_symbolic_dimensions

"""
    Dataset{T<:DATA_TYPE,L<:LOSS_TYPE}

Abstract type for all dataset types in SymbolicRegression.jl.
"""
abstract type Dataset{T<:DATA_TYPE,L<:LOSS_TYPE} end

"""
    BasicDataset{T<:DATA_TYPE,L<:LOSS_TYPE} <: Dataset{T,L}

# Fields

- `X::AbstractMatrix{T}`: The input features, with shape `(nfeatures, n)`.
- `y::AbstractVector{T}`: The desired output values, with shape `(n,)`.
- `index::Int`: The index of the output feature corresponding to this
    dataset, if any.
- `n::Int`: The number of samples.
- `nfeatures::Int`: The number of features.
- `weights::Union{AbstractVector,Nothing}`: If the dataset is weighted,
    these specify the per-sample weight (with shape `(n,)`).
- `extra::NamedTuple`: Extra information to pass to a custom evaluation
    function. Since this is an arbitrary named tuple, you could pass
    any sort of dataset you wish to here.
- `avg_y`: The average value of `y` (weighted, if `weights` are passed).
- `use_baseline`: Whether to use a baseline loss. This will be set to `false`
    if the baseline loss is calculated to be `Inf`.
- `baseline_loss`: The loss of a constant function which predicts the average
    value of `y`. This is loss-dependent and should be updated with
    `update_baseline_loss!`.
- `variable_names::Array{String,1}`: The names of the features,
    with shape `(nfeatures,)`.
- `display_variable_names::Array{String,1}`: A version of `variable_names`
    but for printing to the terminal (e.g., with unicode versions).
- `y_variable_name::String`: The name of the output variable.
- `X_dimensions`: Dimension information of `X`. When used, this is a vector
    of `DynamicQuantities.Quantity{<:Any,<:Dimensions}` with shape `(nfeatures,)`.
- `y_dimensions`: Dimension information of `y`. When used, this is a single
    `DynamicQuantities.Quantity{<:Any,<:Dimensions}`.
- `X_sym_dimensions`: Dimension information of `X` for symbolic display.
    of `DynamicQuantities.Quantity{<:Any,<:SymbolicDimensions}` with shape `(nfeatures,)`.
- `y_sym_dimensions`: Dimension information of `y` for symbolic display.
    `DynamicQuantities.Quantity{<:Any,<:SymbolicDimensions}`.
"""
mutable struct BasicDataset{
    T<:DATA_TYPE,
    L<:LOSS_TYPE,
    AX<:AbstractMatrix{T},
    AY<:Union{AbstractVector,Nothing},
    AW<:Union{AbstractVector,Nothing},
    NT<:NamedTuple,
    XU<:Union{AbstractVector{<:Quantity},Nothing},
    YU<:Union{Quantity,Nothing},
    XUS<:Union{AbstractVector{<:Quantity},Nothing},
    YUS<:Union{Quantity,Nothing},
} <: Dataset{T,L}
    const X::AX
    const y::AY
    const index::Int
    const n::Int
    const nfeatures::Int
    const weights::AW
    const extra::NT
    const avg_y::Union{T,Nothing}
    use_baseline::Bool
    baseline_loss::L
    const variable_names::Array{String,1}
    const display_variable_names::Array{String,1}
    const y_variable_name::String
    const X_dimensions::XU
    const y_dimensions::YU
    const X_sym_dimensions::XUS
    const y_sym_dimensions::YUS
end

"""
    SubDataset{T<:DATA_TYPE,L<:LOSS_TYPE,D<:BasicDataset{T,L},I<:AbstractVector{Int}} <: Dataset{T,L}

A dataset type that represents a batch of data from a BasicDataset. Calls to `.X`, `.y`,
`.weights`, etc. will return the batched versions of these.
"""
struct SubDataset{T<:DATA_TYPE,L<:LOSS_TYPE,D<:BasicDataset{T,L},I<:AbstractVector{Int}} <:
       Dataset{T,L}
    _dataset::D
    _indices::I
end
@inline get_full_dataset(d::SubDataset) = getfield(d, :_dataset)
@inline get_indices(d::SubDataset) = getfield(d, :_indices)
@inline function Base.getproperty(d::SubDataset, prop::Symbol)
    if prop == :X
        return view(get_full_dataset(d).X, :, get_indices(d))
    elseif prop == :y
        y = get_full_dataset(d).y
        return isnothing(y) ? y : view(y, get_indices(d))
    elseif prop == :weights
        weights = get_full_dataset(d).weights
        return isnothing(weights) ? weights : view(weights, get_indices(d))
    elseif prop == :n
        return length(get_indices(d))
    else
        # Forward all other properties
        return getproperty(get_full_dataset(d), prop)
    end
end
@inline Base.propertynames(d::SubDataset) = propertynames(get_full_dataset(d))

dataset_fraction(d::SubDataset) = d.n / get_full_dataset(d).n

"""
    Dataset(X::AbstractMatrix{T},
            y::Union{AbstractVector{T},Nothing}=nothing,
            loss_type::Type=Nothing;
            weights::Union{AbstractVector, Nothing}=nothing,
            variable_names::Union{Array{String, 1}, Nothing}=nothing,
            y_variable_name::Union{String,Nothing}=nothing,
            extra::NamedTuple=NamedTuple(),
            X_dimensions::Union{AbstractVector, Nothing}=nothing,
            y_dimensions=nothing,
    ) where {T<:DATA_TYPE}

Construct a dataset to pass between internal functions. Returns a BasicDataset.
"""
function Dataset(
    X::AbstractMatrix{T},
    y::Union{AbstractVector,Nothing}=nothing,
    loss_type::Type{L}=Nothing;
    index::Int=1,
    weights::Union{AbstractVector,Nothing}=nothing,
    variable_names::Union{Array{String,1},Nothing}=nothing,
    display_variable_names=variable_names,
    y_variable_name::Union{String,Nothing}=nothing,
    extra::NamedTuple=NamedTuple(),
    X_dimensions::Union{AbstractVector,Nothing}=nothing,
    y_dimensions=nothing,
    # Deprecated:
    kws...,
) where {T<:DATA_TYPE,L}
    Base.require_one_based_indexing(X)
    y !== nothing && Base.require_one_based_indexing(y)
    if !isempty(kws) && !haskey(kws, :loss_type)
        names = join(string.(keys(kws)), ", ")
        throw(ArgumentError(
            "Unknown Dataset keyword argument(s): $(names). Use X_dimensions/y_dimensions; " *
            "the legacy unit and soft dimensional-constraint keywords have been removed.",
        ))
    elseif length(kws) > 1
        names = join(string.(filter(!=(:loss_type), keys(kws))), ", ")
        throw(ArgumentError(
            "Unknown Dataset keyword argument(s): $(names). Use X_dimensions/y_dimensions; " *
            "the legacy unit and soft dimensional-constraint keywords have been removed.",
        ))
    end
    # Deprecation warning:
    if haskey(kws, :loss_type)
        Base.depwarn(
            "The `loss_type` keyword argument is deprecated. Pass as an argument instead.",
            :Dataset,
        )
        return Dataset(
            X,
            y,
            kws[:loss_type];
            index,
            weights,
            variable_names,
            display_variable_names,
            y_variable_name,
            extra,
            X_dimensions,
            y_dimensions,
        )
    end

    n = size(X, 2)
    nfeatures = size(X, 1)
    n > 0 || throw(ArgumentError("Dataset requires at least one sample."))
    if y !== nothing && length(y) != n
        throw(
            DimensionMismatch(
                "Number of samples in `X` (size(X, 2) = $n) does not match the length of `y` ($(length(y))). `X` should have shape (nfeatures, nsamples).",
            ),
        )
    end
    if weights !== nothing
        length(weights) == n ||
            throw(DimensionMismatch("weights must have one entry per sample."))
        all(isfinite, weights) && all(>=(0), weights) ||
            throw(ArgumentError("weights must be finite and non-negative."))
        sum(weights) > 0 || throw(ArgumentError("weights must have a positive sum."))
    end
    variable_names = @something(variable_names, ["x$(i)" for i in 1:nfeatures])
    display_variable_names = @something(
        display_variable_names, ["x$(subscriptify(i))" for i in 1:nfeatures]
    )
    y_variable_name = @something(y_variable_name, ("y" ∉ variable_names) ? "y" : "target")
    avg_y = if y === nothing || !(eltype(y) isa Number)
        nothing
    else
        if weights !== nothing
            sum(y .* weights) / sum(weights)
        else
            sum(y) / n
        end
    end
    out_loss_type = if L === Nothing
        T <: Complex ? get_base_type(T) : T
    else
        L
    end

    use_baseline = true
    baseline = one(out_loss_type)
    y_dimensions_value = get_dimensions(T, y_dimensions)
    y_sym_dimensions = get_symbolic_dimensions(T, y_dimensions)

    # Keep omitted input dimensions omitted. Constrained formula types must
    # receive explicit X_dimensions from the caller; silently replacing them
    # with dimensionless placeholders would weaken that contract.
    X_dimensions_value = get_dimensions(T, X_dimensions)
    X_sym_dimensions = get_symbolic_dimensions(T, X_dimensions)

    error_on_mismatched_size(nfeatures, X_dimensions_value)

    return BasicDataset{
        T,
        out_loss_type,
        typeof(X),
        typeof(y),
        typeof(weights),
        typeof(extra),
        typeof(X_dimensions_value),
        typeof(y_dimensions_value),
        typeof(X_sym_dimensions),
        typeof(y_sym_dimensions),
    }(
        X,
        y,
        index,
        n,
        nfeatures,
        weights,
        extra,
        avg_y,
        use_baseline,
        baseline,
        variable_names,
        display_variable_names,
        y_variable_name,
        X_dimensions_value,
        y_dimensions_value,
        X_sym_dimensions,
        y_sym_dimensions,
    )
end

is_weighted(dataset::Dataset) = dataset.weights !== nothing

# COV_EXCL_START
get_full_dataset(d::BasicDataset) = d
get_indices(::BasicDataset) = nothing
dataset_fraction(d::BasicDataset) = 1.0
# COV_EXCL_END

function error_on_mismatched_size(_, ::Nothing)
    return nothing
end
function error_on_mismatched_size(nfeatures, X_dimensions::AbstractVector)
    if nfeatures != length(X_dimensions)
        error(
            "Number of features ($(nfeatures)) does not match number of dimensions ($(length(X_dimensions)))",
        )
    end
    return nothing
end

function has_dimensions(dataset::Dataset)
    return dataset.X_dimensions !== nothing || dataset.y_dimensions !== nothing
end

# Used for Enzyme
function Base.fill!(d::Dataset, val)
    _fill!(d.X, val)
    _fill!(d.y, val)
    _fill!(d.weights, val)
    _fill!(d.extra, val)
    return d
end
_fill!(x::AbstractArray, val) = fill!(x, val)
_fill!(x::NamedTuple, val) = foreach(v -> _fill!(v, val), values(x))
_fill!(::Nothing, val) = nothing
_fill!(x, val) = x

function max_features(dataset::Dataset, _)
    return dataset.nfeatures
end

"""
    batch([rng::AbstractRNG,] dataset::BasicDataset, batch_size::Int) -> SubDataset
    batch(dataset::BasicDataset, indices::AbstractVector{Int}) -> SubDataset

Create a batched dataset by randomly sampling from the original dataset.

# Arguments
- `rng::AbstractRNG`: Random number generator to use for sampling
- `dataset::BasicDataset`: The dataset to sample from
- `batch_size::Int`: The size of the batch to create
"""
function batch(dataset::BasicDataset{T,L}, indices::AbstractVector{Int}) where {T,L}
    return SubDataset{T,L,typeof(dataset),typeof(indices)}(dataset, indices)
end
function batch(rng::AbstractRNG, dataset::BasicDataset{T,L}, batch_size::Int) where {T,L}
    return batch(dataset, rand(rng, 1:(dataset.n), batch_size))
end
function batch(dataset::BasicDataset, batch_size::Int)
    return batch(default_rng(), dataset, batch_size)
end

end
