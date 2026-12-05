# Call-local thin-SVD storage for repeated partial-affine projections.
# The real DGESDD call follows Julia LinearAlgebra/src/lapack.jl (MIT,
# Julia contributors), including its BlasInt ABI and character-length argument.
using LinearAlgebra: SVD, BlasInt, libblastrampoline
using LinearAlgebra.BLAS: @blasfunc
using LinearAlgebra.LAPACK: chklapackerror

struct _ProjectionSVDWorkspace
    matrix::Matrix{Float64}
    left::Matrix{Float64}
    values::Vector{Float64}
    right_transpose::Matrix{Float64}
    work::Vector{Float64}
    integer_work::Vector{BlasInt}
    info::Base.RefValue{BlasInt}
end

mutable struct _ProjectionSVDCache
    workspace::Union{Nothing,_ProjectionSVDWorkspace}
end
_ProjectionSVDCache() = _ProjectionSVDCache(nothing)

function _run_projection_dgesdd!(workspace::_ProjectionSVDWorkspace, work_length::BlasInt)
    m, n = size(workspace.matrix)
    ccall((@blasfunc(dgesdd_), libblastrampoline), Cvoid,
        (Ref{UInt8}, Ref{BlasInt}, Ref{BlasInt}, Ptr{Float64},
         Ref{BlasInt}, Ptr{Float64}, Ptr{Float64}, Ref{BlasInt},
         Ptr{Float64}, Ref{BlasInt}, Ptr{Float64}, Ref{BlasInt},
         Ptr{BlasInt}, Ptr{BlasInt}, Clong),
        'S', m, n, workspace.matrix, max(1, stride(workspace.matrix, 2)),
        workspace.values, workspace.left, max(1, stride(workspace.left, 2)),
        workspace.right_transpose, max(1, stride(workspace.right_transpose, 2)),
        workspace.work, work_length, workspace.integer_work, workspace.info, 1)
    chklapackerror(workspace.info[])
    return nothing
end

function _ProjectionSVDWorkspace(matrix::Matrix{Float64})
    m, n = size(matrix)
    k = min(m, n)
    k >= 2 || throw(ArgumentError("projection SVD workspace requires both dimensions >= 2"))
    workspace = _ProjectionSVDWorkspace(copy(matrix), Matrix{Float64}(undef, m, k),
        Vector{Float64}(undef, k), Matrix{Float64}(undef, k, n),
        Vector{Float64}(undef, 1), Vector{BlasInt}(undef, 8k), Ref{BlasInt}(0))
    _run_projection_dgesdd!(workspace, BlasInt(-1))
    resize!(workspace.work, BlasInt(real(workspace.work[1])))
    return workspace
end

_projection_svd(::Nothing, matrix::AbstractMatrix) = svd(matrix; full=false)
_projection_svd(::_ProjectionSVDCache, matrix::AbstractMatrix) = svd(matrix; full=false)

"""Return borrowed native thin-SVD factors; consume before this owner's next call.

The cache belongs to one residual optimizer, never an expression or checkpoint.
Only its repeated dense Float64 projection matrices reuse storage. Other input
types and degenerate shapes retain the ordinary standard-library path.
"""
function _projection_svd(cache::_ProjectionSVDCache, matrix::Matrix{Float64})
    min(size(matrix)...) >= 2 || return svd(matrix; full=false)
    workspace = cache.workspace
    if workspace === nothing || size(workspace.matrix) != size(matrix)
        workspace = _ProjectionSVDWorkspace(matrix)
        cache.workspace = workspace
    end
    copyto!(workspace.matrix, matrix)
    _run_projection_dgesdd!(workspace, BlasInt(length(workspace.work)))
    return SVD(workspace.left, workspace.values, workspace.right_transpose)
end
