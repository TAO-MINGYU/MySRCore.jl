# Modified from SymbolicRegression.jl 2.0.0-beta.8 for MySRCore.
module CrossoversModule

"""
    AbstractCrossover

A crossover kind is a struct (often `Base.@kwdef` for per-crossover config)
subtyping `AbstractCrossover`. The engine dispatches the per-event
[`crossover`](@ref) method on the crossover's type; weight sampling keys off
the type.

To add a new crossover kind, define a struct + a `crossover` method:

```julia
struct MyCrossover <: AbstractCrossover end

function SymbolicRegression.crossover(
    member1, member2, ::MyCrossover, options; kws...
)
    child1, child2 = ...  # combine the parents' trees
    return SymbolicRegression.CrossoverResult{typeof(child1)}(; child1, child2)
end
```

Then include it in `Options(; crossovers = [MyCrossover() => 0.1])`. An
explicit crossover replaces a default of the same type; new crossover types
are added. Pass `default_crossovers=()` to disable every automatic default.

!!! warning "Experimental"
"""
abstract type AbstractCrossover end

"""Swap a random subtree of one parent with a random subtree of the other."""
struct SubtreeCrossover <: AbstractCrossover end

# Preserve the provenance of the implicit default after option resolution.
struct BroodSubtreeCrossover <: AbstractCrossover end

"""
    SizeMatchedCrossover(; size_tolerance=0.25)

Swap subtrees selected to have similar node counts. The first parent keeps the
existing uniform node selection; the donor is sampled uniformly from nodes
within the relative tolerance when possible, otherwise from the nearest-size
nodes. This crossover is opt-in and is not part of `default_crossovers()`.
"""
struct SizeMatchedCrossover <: AbstractCrossover
    size_tolerance::Float64

    function SizeMatchedCrossover(; size_tolerance::Real=0.25)
        tolerance = Float64(size_tolerance)
        isfinite(tolerance) && tolerance >= 0 ||
            throw(ArgumentError("size_tolerance must be finite and nonnegative"))
        return new(tolerance)
    end
end

"""Inverse-semantic donor/library selection; opt-in through semantic settings."""
struct SemanticSubtreeCrossover <: AbstractCrossover end

const BUILTIN_CROSSOVER_TYPES = (
    SubtreeCrossover, BroodSubtreeCrossover, SizeMatchedCrossover, SemanticSubtreeCrossover
)

"""
    default_crossovers() -> Vector{Pair{AbstractCrossover,Float64}}

Default weighted crossover list.
"""
function default_crossovers()
    return Pair{AbstractCrossover,Float64}[SubtreeCrossover() => 1.0]
end

end  # module CrossoversModule
