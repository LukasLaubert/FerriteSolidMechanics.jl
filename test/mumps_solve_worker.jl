# Worker for test_mumps_solve.jl; spawned under mpiexec, not run by the suite.
# Solves a small replicated 3D system with `distributed_solve` and checks the
# residual on every rank; serializes the update for the parent to compare across
# rank counts. `import MUMPS` activates the FerriteSolidMechanicsMUMPSExt extension.

using MPI
MPI.Init()

import MUMPS
using Ferrite
using FerriteSolidMechanics
using LinearAlgebra
using SparseArrays
using Serialization

const COMM = MPI.COMM_WORLD
const RANK = MPI.Comm_rank(COMM)
const NRANKS = MPI.Comm_size(COMM)
const OUTFILE = ARGS[1]

fail(msg) = (RANK == 0 && println("FAIL ", msg); MPI.Finalize(); exit(1))

# Left face clamped and right face pushed, so K is nonsingular after constraints.
grid = generate_grid(Hexahedron, (5, 5, 5))
dh = DofHandler(grid)
add!(dh, :u, Lagrange{RefHexahedron,1}()^3)
close!(dh)
ch = ConstraintHandler(dh)
add!(ch, Dirichlet(:u, getfacetset(grid, "left"), (x, t) -> [0.0, 0.0, 0.0], [1, 2, 3]))
add!(ch, Dirichlet(:u, getfacetset(grid, "right"), (x, t) -> [0.01], [1]))
close!(ch)

fem = create_assembler(NeoHooke(100.0, 0.3), dh, ch; quadrature_order=2)
u = zeros(ndofs(dh))
apply!(u, ch)
K, r = stiffness_matrix(fem, u; dt=0.0)
apply_zero!(K, r, ch)

du = distributed_solve(K, r, COMM)

# K and r are replicated, so every rank can check that du solves the system.
resid = norm(K * du - r) / max(norm(r), 1.0)
maxresid = MPI.Allreduce(resid, max, COMM)
maxresid < 1.0e-8 || fail("distributed_solve residual too large: $maxresid")

# A singular K must throw rather than return garbage. Which of the two guards fires
# (status codes or backward error) is not asserted, only that one of them does.
Ksing = copy(K)
Ksing[:, 1] .= 0.0
Ksing[1, :] .= 0.0
dropzeros!(Ksing)
singular_threw = try
    distributed_solve(Ksing, r, COMM)
    false
catch err
    err isa DistributedSolveError || fail("singular K threw $(typeof(err)), not DistributedSolveError")
    true
end
singular_threw || fail("singular K returned a du instead of throwing")

# Every rank must agree, or a survivor would hang the next collective.
MPI.Allreduce(singular_threw, &, COMM) || fail("ranks disagreed on the singular-K failure")

# verify_rtol=0 opts out of the backward-error check on a healthy solve.
du_noverify = distributed_solve(K, r, COMM; verify_rtol=0)
norm(du_noverify - du) == 0.0 || fail("verify_rtol=0 changed the solution")

# Starving the workarray reproduces the cluster's INFO(1) = -9. MUMPS may cope at this
# size, so the assertion is the retry contract: the default schedule must solve regardless.
starved_threw = try
    distributed_solve(K, r, COMM; workspace_pct=1)
    false
catch err
    err isa DistributedSolveError || fail("starved workspace threw $(typeof(err))")
    true
end
RANK == 0 && println("@@info,name=workspace_starved,threw=$starved_threw")
norm(distributed_solve(K, r, COMM) - du) == 0.0 || fail("workspace retry did not recover")

# A throwing solve must free its instance, or the GC finalizes it after MPI_Finalize and
# MUMPS aborts the process. No @test sees that, so the worker's exit code is the assertion.
for _ in 1:3
    try
        distributed_solve(Ksing, r, COMM)
    catch err
        err isa DistributedSolveError || fail("singular K threw $(typeof(err))")
    end
end
norm(distributed_solve(K, r, COMM) - du) == 0.0 || fail("a failed solve disturbed the next one")

# Rank-0-only K and residual (`nothing` on non-root ranks) matches replicated solve.
K_root = RANK == 0 ? K : nothing
r_root = RANK == 0 ? r : nothing
du_root = distributed_solve(K_root, r_root, COMM)
norm(du_root - du) < 1.0e-12 || fail("rank-0-only K/residual solve differed from replicated solve")

# Singular K on rank 0 with `nothing` on workers throws DistributedSolveError synchronously.
Ksing_root = RANK == 0 ? Ksing : nothing
singular_root_threw = try
    distributed_solve(Ksing_root, r_root, COMM)
    false
catch err
    err isa DistributedSolveError || fail("singular root K threw $(typeof(err)), not DistributedSolveError")
    true
end
singular_root_threw || fail("singular root K returned instead of throwing")
MPI.Allreduce(singular_root_threw, &, COMM) || fail("ranks disagreed on singular root K failure")

# Invalid root input throws ArgumentError collectively on all ranks without hanging workers.
bad_root_threw = try
    distributed_solve(nothing, r_root, COMM)
    false
catch err
    err isa ArgumentError || fail("nothing root K threw $(typeof(err)), not ArgumentError")
    true
end
bad_root_threw || fail("nothing root K returned instead of throwing")
MPI.Allreduce(bad_root_threw, &, COMM) || fail("ranks disagreed on invalid root K failure")

# MPI.COMM_NULL is rejected explicitly.
null_comm_threw = try
    distributed_solve(K, r, MPI.COMM_NULL)
    false
catch err
    err isa ArgumentError || fail("COMM_NULL threw $(typeof(err)), not ArgumentError")
    true
end
null_comm_threw || fail("COMM_NULL returned instead of throwing")

# Active sub-communicators work cleanly while excluded ranks do not participate (including when
# sub-comm rank 0 is not COMM_WORLD rank 0).
if NRANKS >= 2
    color = RANK < (NRANKS ÷ 2) ? 0 : 1
    subcomm = MPI.Comm_split(COMM, color, RANK)
    try
        sub_rank = MPI.Comm_rank(subcomm)
        if color == 0
            du_sub0 = distributed_solve(sub_rank == 0 ? K : nothing, sub_rank == 0 ? r : nothing, subcomm)
            norm(du_sub0 - du) / norm(du) < 1.0e-8 || fail("subcomm color 0 disagreed with world solve")
        end
        MPI.Barrier(COMM)
        if color == 1
            du_sub1 = distributed_solve(sub_rank == 0 ? K : nothing, sub_rank == 0 ? r : nothing, subcomm)
            norm(du_sub1 - du) / norm(du) < 1.0e-8 || fail("subcomm color 1 disagreed with world solve")
        end
        MPI.Barrier(COMM)
    finally
        MPI.free(subcomm)
    end
end

if RANK == 0
    serialize(OUTFILE, Dict("nranks" => NRANKS, "du" => du, "maxresid" => maxresid))
end
MPI.Finalize()
