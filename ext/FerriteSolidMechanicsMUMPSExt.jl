# Package extension providing `distributed_solve` via the MUMPS.jl distributed sparse
# direct solver. Activated by loading MUMPS via `import MUMPS`.
#
# A fresh Mumps instance is created per call: reusing a handle across Newton iterations
# corrupts the second solve, and the rebuild cost is negligible next to the factorization.
# `finalize(m)` calls `Base.finalize`, which triggers MUMPS' destructor.
module FerriteSolidMechanicsMUMPSExt

using FerriteSolidMechanics: FerriteSolidMechanics
using LinearAlgebra: mul!, norm
using MPI
import MUMPS

# Extra room for MUMPS' internal workarray, as ICNTL(14) percentages. Too little fails
# the factorization with INFO(1) = -9, so 20 (the MUMPS default) escalates on retry.
const _ICNTL14_SCHEDULE = (20, 60, 150, 400)

function FerriteSolidMechanics.distributed_solve(K, residual, comm; verify_rtol::Real=1.0e-8,
                                            workspace_pct::Union{Integer,Nothing}=nothing)
    comm == MPI.COMM_NULL && throw(ArgumentError("distributed_solve: comm must not be MPI.COMM_NULL"))
    is_root = MPI.Comm_rank(comm) == 0
    n = _validate_and_bcast_size(K, residual, comm, is_root)
    fcomm = comm == MPI.COMM_WORLD ? MUMPS.DEFAULT_FORTRAN_COMMUNICATOR : MPI.API.MPI_Comm_c2f(comm.val)

    # An explicit percentage is a cap the caller chose, so it is used without retrying.
    workspace_pct === nothing ||
        return _solve_once(K, residual, n, comm, fcomm, is_root, workspace_pct, verify_rtol)
    for workspace_pct in _ICNTL14_SCHEDULE[1:end-1]
        try
            return _solve_once(K, residual, n, comm, fcomm, is_root, workspace_pct, verify_rtol)
        catch err
            # Only -9 is worth more room. Every rank raised it from the same reduced code,
            # so they all retry together and the next call stays collective.
            (err isa FerriteSolidMechanics.DistributedSolveError && err.infog1 == -9) || rethrow()
        end
    end
    return _solve_once(K, residual, n, comm, fcomm, is_root, last(_ICNTL14_SCHEDULE), verify_rtol)
end

function _validate_and_bcast_size(K, residual, comm, is_root::Bool)
    err_msg = ""
    n = 0
    if is_root
        if K === nothing
            err_msg = "distributed_solve: K must not be nothing on rank 0 of comm"
        elseif residual === nothing
            err_msg = "distributed_solve: residual must not be nothing on rank 0 of comm"
        elseif size(K, 1) != size(K, 2)
            err_msg = "distributed_solve: K must be square, got size $(size(K))"
        elseif size(K, 1) != length(residual)
            err_msg = "distributed_solve: size(K) = $(size(K)) does not match length(residual) = $(length(residual))"
        elseif isempty(residual)
            err_msg = "distributed_solve: system must be non-empty"
        else
            n = length(residual)
        end
    end
    if MPI.Comm_size(comm) > 1
        err_msg, n = MPI.bcast((err_msg, n), 0, comm)
    end
    isempty(err_msg) || throw(ArgumentError(err_msg))
    return n
end

function _solve_once(K, residual, n::Int, comm, fcomm, is_root::Bool, workspace_pct, verify_rtol)
    icntl = MUMPS.default_icntl[:]
    icntl[3] = 0   # no global-info stream
    icntl[4] = 1   # errors only, no diagnostics
    icntl[14] = workspace_pct
    icntl[18] = 0  # centralized matrix input on rank 0 of comm
    m = MUMPS.Mumps{Float64}(MUMPS.mumps_unsymmetric, icntl, MUMPS.default_cntl64[:]; comm=fcomm)
    du = Vector{Float64}(undef, n)
    # `finally` because the status checks throw: an instance left for the GC is finalized
    # after MPI_Finalize, and MUMPS' destructor then aborts the run. Collective either way.
    try
        is_root && MUMPS.associate_matrix!(m, K; unsafe=true) # findnz allocates fresh COO arrays without mutating K
        MUMPS.factorize!(m)
        _check_status(m, :factorize, comm)
        is_root && MUMPS.associate_rhs!(m, collect(Float64, residual); unsafe=true) # single copy: MUMPS overwrites rhs in place
        MUMPS.solve!(m)
        _check_status(m, :solve, comm)
        is_root && (du .= MUMPS.get_solution(m))
    finally
        finalize(m)
    end
    MPI.Comm_size(comm) > 1 && MPI.Bcast!(du, 0, comm)
    verify_rtol > 0 && _check_backward_error(K, du, residual, verify_rtol, comm, is_root)
    return du
end

# Both arrays: INFOG (global) reports a singular factorization, but a workspace failure
# reaches only the failing rank's INFO. Reduced, so one rank's failure stops all of them.
function _check_status(m, phase::Symbol, comm)
    code = 0
    for field in (:infog, :info)
        arr = hasproperty(m, field) ? getproperty(m, field) : nothing
        (arr === nothing || isempty(arr)) && continue
        code = min(code, Int(first(arr)))
    end
    # -1 only says "some other rank failed"; prefer a rank's own diagnostic code.
    worst = MPI.Comm_size(comm) > 1 ? MPI.Allreduce(code, MPI.MIN, comm) : code
    worst < 0 && throw(FerriteSolidMechanics.DistributedSolveError(phase, worst))
    return nothing
end

# A direct solve is backward stable, so `K * du` must reproduce `residual`. One matvec on
# rank 0 of `comm`, and the only check that does not depend on MUMPS reporting its own failure.
function _check_backward_error(K, du, residual, rtol, comm, is_root::Bool)
    failed = false
    rel = 0.0
    if is_root
        scale = norm(residual)
        if scale != 0
            w = similar(du)
            mul!(w, K, du)
            w .-= residual
            rel = norm(w) / scale
        end
        failed = !(isfinite(rel) && rel <= rtol)
    end
    if MPI.Comm_size(comm) > 1
        failed, rel = MPI.bcast((failed, rel), 0, comm)
    end
    failed && throw(FerriteSolidMechanics.DistributedSolveError(:verify, 0, rel))
    return nothing
end

end
