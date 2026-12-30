using Test
using Ferrite
using FerriteSolidMechanics
using LinearAlgebra
using Tensors

struct LinearMissingStressMaterial <: AbstractMaterial end
struct LinearNoStateStressMaterial <: AbstractMaterial end

FerriteSolidMechanics.is_linear(::Union{LinearMissingStressMaterial,LinearNoStateStressMaterial}) = true
FerriteSolidMechanics.create_state(::Union{LinearMissingStressMaterial,LinearNoStateStressMaterial}) = NoState()

function FerriteSolidMechanics._assemble_element!(ke, re, state, ::Union{LinearMissingStressMaterial,LinearNoStateStressMaterial}, cv, av, u, dt)
    fill!(ke, 0.0)
    return nothing
end

function FerriteSolidMechanics._compute_stress_qp(::LinearNoStateStressMaterial, cv, av, qp, u_local, state::NoState, dt=0.0)
    return one(deformation_gradient(cv, qp, u_local))
end

@testset "stateful stress postprocessing does not advance history" begin
    grid = generate_grid(Hexahedron, (1, 1, 1))
    dh = DofHandler(grid)
    add!(dh, :u, Lagrange{RefHexahedron,1}()^3)
    close!(dh)

    ch = ConstraintHandler(dh)
    add!(ch, Dirichlet(:u, getfacetset(grid, "left"), (x, t) -> [0.0], [1]))
    add!(ch, Dirichlet(:u, getfacetset(grid, "bottom"), (x, t) -> [0.0], [2]))
    add!(ch, Dirichlet(:u, getfacetset(grid, "front"), (x, t) -> [0.0], [3]))
    add!(ch, Dirichlet(:u, getfacetset(grid, "right"), (x, t) -> [0.02 * t], [1]))
    close!(ch)

    mat = VEPD_Detrez2010(
        2000.0, 0.3, 10.0, 5.0, 0.1,
        1.0, 1.0, 1.0, 10.0,
        [100.0, 50.0], [0.1, 1.0],
    )
    fem = create_assembler(mat, dh, ch; quadrature_order=2)
    u = zeros(ndofs(dh))
    update!(ch, 1.0)
    apply!(u, ch)

    stiffness_matrix(fem, u; dt=1.0)
    update_states!(fem)

    stresses_dt = copy(compute_stresses(fem, u; dt=1.0))
    stresses_zero = copy(compute_stresses(fem, u; dt=0.0))

    @test stresses_dt ≈ stresses_zero atol=1e-10 rtol=1e-10
    @test norm(stresses_dt[1, 1]) > 0.0
end

@testset "stateless stress redispatch is explicit" begin
    grid = generate_grid(Hexahedron, (1, 1, 1))
    dh = DofHandler(grid)
    add!(dh, :u, Lagrange{RefHexahedron,1}()^3)
    close!(dh)
    ch = ConstraintHandler(dh)
    close!(ch)

    u = zeros(ndofs(dh))

    fem = create_assembler(LinearNoStateStressMaterial(), dh, ch)
    stresses = compute_stresses(fem, u)
    @test stresses[1, 1] == one(Tensor{2,3})

    # A material with neither a _compute_stress_qp method nor the
    # material_response/kinematics pair must fail loudly (the generic stress
    # fallback asks for kinematics and raises an informative ArgumentError).
    fem_missing = create_assembler(LinearMissingStressMaterial(), dh, ch)
    @test_throws ArgumentError compute_stresses(fem_missing, u)

end

@testset "mixed-grid stress output keeps grid cell positions" begin
    grid = Grid(
        Ferrite.AbstractCell[
            Quadrilateral((1, 2, 5, 4)),
            Triangle((2, 3, 5)),
            Triangle((3, 6, 5)),
        ],
        [Node(Vec(0.0, 0.0)), Node(Vec(1.0, 0.0)), Node(Vec(2.0, 0.0)),
         Node(Vec(0.0, 1.0)), Node(Vec(1.0, 1.0)), Node(Vec(2.0, 1.0))],
    )
    dh = DofHandler(grid)
    add!(SubDofHandler(dh, Set([1])), :u, Lagrange{RefQuadrilateral,1}()^2)
    add!(SubDofHandler(dh, Set([2, 3])), :u, Lagrange{RefTriangle,1}()^2)
    close!(dh)

    ch = ConstraintHandler(dh)
    close!(ch)

    fem = create_assembler(Hooke2D(100.0, 0.3), dh, ch; quadrature_order=2)
    u = collect(range(0.0, 0.01; length=ndofs(dh)))
    stresses = compute_stresses(fem, u)

    @test size(stresses) == (4, 3)
    @test norm(stresses[1, 1]) > 0.0
    @test norm(stresses[1, 2]) > 0.0
    @test stresses[4, 2] == zero(eltype(stresses))
    @test stresses[4, 3] == zero(eltype(stresses))
end

@testset "VEVP_MOAMMM postprocessing contract" begin
    # Regression test for the bare-Mustafa postprocessing contract:
    # finite stresses, dt-independent output, and deterministic repeated calls.
    grid = generate_grid(Hexahedron, (1, 1, 1))
    dh = DofHandler(grid)
    add!(dh, :u, Lagrange{RefHexahedron,1}()^3)
    close!(dh)

    ch = ConstraintHandler(dh)
    add!(ch, Dirichlet(:u, getfacetset(grid, "left"),   (x, t) -> [0.0], [1]))
    add!(ch, Dirichlet(:u, getfacetset(grid, "bottom"), (x, t) -> [0.0], [2]))
    add!(ch, Dirichlet(:u, getfacetset(grid, "front"),  (x, t) -> [0.0], [3]))
    # 0.2 strain at t=1 -> drives the state plastic for these parameters
    add!(ch, Dirichlet(:u, getfacetset(grid, "right"),  (x, t) -> [0.2 * t], [1]))
    close!(ch)

    mat = VEVP_MOAMMM(
        6, 80.0, 40.0, 0.25, 0.3, 2.0, 1.0,
        40.0, 10.0, 5.0, 1.0, 45.0, 10.0, 5.0, 1.0,
        1.0, 0.1, 0.01,
        [40.0, 40.0, 40.0, 40.0, 40.0, 40.0, 40.0, 40.0],
        [1e-4, 1e-3, 1e-2, 1e-1, 1.0, 1e1, 1e2, 1e3],
        [15.0, 15.0, 15.0, 15.0, 15.0, 15.0, 15.0, 15.0],
        [1e-4, 1e-3, 1e-2, 1e-1, 1.0, 1e1, 1e2, 1e3],
    )
    fem = create_assembler(mat, dh, ch; quadrature_order=2)
    u = zeros(ndofs(dh))
    update!(ch, 1.0)
    apply!(u, ch)

    # Drive into the plastic regime
    stiffness_matrix(fem, u; dt=1.0)
    update_states!(fem)

    stresses_dt   = copy(compute_stresses(fem, u; dt=1.0))
    stresses_zero = copy(compute_stresses(fem, u; dt=0.0))

    # stresses_dt/zero are arrays of Tensor{2,3,Float64,9}; isfinite isn't
    # defined on Tensor, so iterate the inner components.
    @test all(s -> all(isfinite, s), stresses_dt)
    @test all(s -> all(isfinite, s), stresses_zero)
    @test stresses_dt ≈ stresses_zero atol=1e-10 rtol=1e-10
    @test norm(stresses_dt[1, 1]) > 0.0

    # Determinism: two back-to-back calls without an intervening assembly
    # must give the same result (the postprocessing reads the committed state).
    stresses_again = copy(compute_stresses(fem, u; dt=0.0))
    @test stresses_again ≈ stresses_zero atol=1e-12 rtol=1e-12
end

@testset "VEVP_MOAMMM constructor validation" begin
    # Non-positive eta or p_exp would silently produce Inf in the corrector's
    # (eta_over_dt * G)^p_exp term. The constructor must reject these.
    # Positional layout matches the working call above:
    # (order, KK_inf, GG_inf, alpha, nu_p, eta, p_exp,
    #  sigmac0, hc1, hc2, hcexp, sigmat0, ht1, ht2, htexp,
    #  hb0, hb1, hb2, KK, k, GG, g)  -- 22 entries total
    common = (
        6, 80.0, 40.0, 0.25, 0.3,      # 1-5:   order, KK_inf, GG_inf, alpha, nu_p
        2.0, 1.0,                       # 6-7:   eta, p_exp
        40.0, 10.0, 5.0, 1.0, 45.0, 10.0, 5.0, 1.0,   # 8-15:  sigmac0, hc1, hc2, hcexp, sigmat0, ht1, ht2, htexp
        1.0, 0.1, 0.01,                 # 16-18: hb0, hb1, hb2
        [40.0, 40.0, 40.0, 40.0, 40.0, 40.0, 40.0, 40.0],   # 19: KK
        [1e-4, 1e-3, 1e-2, 1e-1, 1.0, 1e1, 1e2, 1e3],        # 20: k
        [15.0, 15.0, 15.0, 15.0, 15.0, 15.0, 15.0, 15.0],    # 21: GG
        [1e-4, 1e-3, 1e-2, 1e-1, 1.0, 1e1, 1e2, 1e3],        # 22: g
    )
    # eta = 0 is rejected
    @test_throws ArgumentError VEVP_MOAMMM(common[1:5]..., 0.0, common[7:22]...)
    # eta < 0 is rejected
    @test_throws ArgumentError VEVP_MOAMMM(common[1:5]..., -1.0, common[7:22]...)
    # p_exp = 0 is rejected
    @test_throws ArgumentError VEVP_MOAMMM(common[1:6]..., 0.0, common[8:22]...)
    # p_exp < 0 is rejected
    @test_throws ArgumentError VEVP_MOAMMM(common[1:6]..., -1.0, common[8:22]...)
end

@testset "single-QP stress matches compute_stresses" begin
    grid = generate_grid(Hexahedron, (1, 1, 1))
    dh = DofHandler(grid)
    add!(dh, :u, Lagrange{RefHexahedron,1}()^3)
    close!(dh)

    ch = ConstraintHandler(dh)
    add!(ch, Dirichlet(:u, getfacetset(grid, "left"), (x, t) -> [0.0], [1]))
    add!(ch, Dirichlet(:u, getfacetset(grid, "bottom"), (x, t) -> [0.0], [2]))
    add!(ch, Dirichlet(:u, getfacetset(grid, "front"), (x, t) -> [0.0], [3]))
    add!(ch, Dirichlet(:u, getfacetset(grid, "right"), (x, t) -> [0.02 * t], [1]))
    close!(ch)

    mat = VEPD_Detrez2010(
        2000.0, 0.3, 10.0, 5.0, 0.1,
        1.0, 1.0, 1.0, 10.0,
        [100.0, 50.0], [0.1, 1.0],
    )
    fem = create_assembler(mat, dh, ch; quadrature_order=2)
    u = zeros(ndofs(dh))
    update!(ch, 1.0)
    apply!(u, ch)

    stiffness_matrix(fem, u; dt=1.0)
    update_states!(fem)

    # Downstream-style loop: reinitialized values, per-cell dofs, stored states
    cv = CellValues(QuadratureRule{RefHexahedron}(2), Lagrange{RefHexahedron,1}()^3)
    ref = copy(compute_stresses(fem, u; dt=1.0))
    @test size(ref, 1) == getnquadpoints(cv)
    for cid in 1:getncells(grid)
        reinit!(cv, getcoordinates(grid, cid))
        u_local = u[celldofs(dh, cid)]
        for qp in 1:getnquadpoints(cv)
            @test compute_qp_stress(mat, cv, qp, u_local, fem.states[cid][qp]; dt=1.0) ≈ ref[qp, cid]
        end
    end

    # Default dt matches the explicit postprocessing call above
    reinit!(cv, getcoordinates(grid, 1))
    u1 = u[celldofs(dh, 1)]
    @test compute_qp_stress(mat, cv, 1, u1, fem.states[1][1]) ≈ ref[1, 1] atol=1e-10 rtol=1e-10

    # A material with neither a _compute_stress_qp method nor the
    # material_response/kinematics pair fails loudly, as in compute_stresses
    @test_throws ArgumentError compute_qp_stress(LinearMissingStressMaterial(), cv, 1, u1, NoState())
end

function _reconstruct_cell_residual(cv, u_local, stresses, states, kin)
    re = zeros(length(u_local))
    for qp in 1:getnquadpoints(cv)
        dΩ = getdetJdV(cv, qp)
        σ = stresses[qp, 1]
        if kin isa FiniteStrain
            F = deformation_gradient(cv, qp, u_local)
            F33 = states[qp] isa FerriteSolidMechanics.PlaneStressStateWrapper ? states[qp].out33_current : 1.0
            P = (det(F) * F33) * σ ⋅ inv(F)'
            for i in 1:getnbasefunctions(cv)
                re[i] += (shape_gradient(cv, qp, i) ⊡ P) * dΩ
            end
        else
            σs = symmetric(σ)
            for i in 1:getnbasefunctions(cv)
                re[i] += (shape_symmetric_gradient(cv, qp, i) ⊡ σs) * dΩ
            end
        end
    end
    return re
end

function _run_single_cell_tension(mat; dim::Int=3, nsteps::Int=5, dt::Float64=0.01, u_end::Float64=0.30)
    if dim == 3
        grid = generate_grid(Hexahedron, (1, 1, 1))
        dh = DofHandler(grid); add!(dh, :u, Lagrange{RefHexahedron,1}()^3); close!(dh)
        ch = ConstraintHandler(dh)
        add!(ch, Dirichlet(:u, getfacetset(grid, "left"),   (x, t) -> [0.0], [1]))
        add!(ch, Dirichlet(:u, getfacetset(grid, "bottom"), (x, t) -> [0.0], [2]))
        add!(ch, Dirichlet(:u, getfacetset(grid, "back"),   (x, t) -> [0.0], [3]))
        add!(ch, Dirichlet(:u, getfacetset(grid, "right"),  (x, t) -> [u_end * t], [1]))
        close!(ch)
        cv = CellValues(QuadratureRule{RefHexahedron}(2), Lagrange{RefHexahedron,1}()^3)
    else
        grid = generate_grid(Quadrilateral, (1, 1))
        dh = DofHandler(grid); add!(dh, :u, Lagrange{RefQuadrilateral,1}()^2); close!(dh)
        ch = ConstraintHandler(dh)
        add!(ch, Dirichlet(:u, getfacetset(grid, "left"),   (x, t) -> [0.0], [1]))
        add!(ch, Dirichlet(:u, getfacetset(grid, "bottom"), (x, t) -> [0.0], [2]))
        add!(ch, Dirichlet(:u, getfacetset(grid, "right"),  (x, t) -> [u_end * t], [1]))
        close!(ch)
        cv = CellValues(QuadratureRule{RefQuadrilateral}(2), Lagrange{RefQuadrilateral,1}()^2)
    end
    fem = create_assembler(mat, dh, ch; quadrature_order=2)
    u = zeros(ndofs(dh))
    r_last = zeros(ndofs(dh))
    for k in 1:nsteps
        update!(ch, k / nsteps)
        apply!(u, ch)
        for _ in 1:30
            K, r = stiffness_matrix(fem, u; dt=dt)
            r_last .= r
            apply_zero!(K, r, ch)
            norm(r) < 1e-10 * max(norm(r_last), 1.0) && break
            u .-= K \ r
        end
        k < nsteps && update_states!(fem)
    end
    reinit!(cv, getcoordinates(grid, 1))
    dofs = celldofs(dh, 1)
    return fem, cv, u, u[dofs], r_last[dofs]
end

@testset "VEVP_MOAMMM preserves Perzyna overstress in postprocessing and freezes flow at dt=0" begin
    moammm_args = (
        6, 80.0, 40.0, 1.0, 0.3, 2.0, 0.5,
        15.0, 5.0, 5.0, 1.0, 15.0, 5.0, 5.0, 1.0,
        1.0, 0.1, 0.01,
        [40.0, 40.0, 40.0], [1e-3, 1e-1, 10.0],
        [15.0, 15.0, 15.0], [1e-3, 1e-1, 10.0],
    )
    mat = VEVP_MOAMMM(moammm_args...)
    dt = 0.01

    # Material-point check: substantial Perzyna viscous overstress in plastic flow
    state = create_state(mat)
    F_step = Tensor{2,3}((1.30, 0.0, 0.0, 0.0, 0.88, 0.0, 0.0, 0.0, 0.88))
    P_resp, _, upd = material_response(mat, F_step, state, dt)
    set_trial!(state, upd)
    @test state.current_gma > 0.0
    σ_resp = (P_resp ⋅ F_step') / det(F_step)

    prev_Fvp_before = state.previous_Fvp
    σ_trial_0  = material_stress(mat, F_step, state, 0.0)
    σ_trial_dt = material_stress(mat, F_step, state, dt)
    @test state.previous_Fvp == prev_Fvp_before
    @test σ_trial_0 ≈ σ_resp rtol=1e-12
    @test σ_trial_dt ≈ σ_resp rtol=1e-12

    update_state!(state)
    @test material_stress(mat, F_step, state, 0.0) ≈ σ_resp rtol=1e-12
    @test material_stress(mat, F_step, state, dt) ≈ σ_resp rtol=1e-12

    # Zero dt freezes viscoplastic flow and matches the dt -> 0+ limit
    σ_dt0, upd_dt0 = FerriteSolidMechanics.solve_local_vevp_moammm(F_step, 0.0, mat, state)
    σ_dt_tiny, _ = FerriteSolidMechanics.solve_local_vevp_moammm(F_step, 1e-10, mat, state)
    @test upd_dt0.Fvp == state.previous_Fvp
    @test upd_dt0.gma == state.previous_gma
    @test upd_dt0.b == state.previous_b
    @test σ_dt0 ≈ σ_resp rtol=1e-12
    @test σ_dt0 ≈ σ_dt_tiny rtol=1e-6

    # FE residual consistency in 3D, PlaneStrain, and PlaneStress
    for (m, dim) in ((mat, 3), (PlaneStrain(mat), 2), (PlaneStress(mat), 2))
        fem, cv, u, u_loc, r_ref = _run_single_cell_tension(m; dim=dim, dt=dt)
        kin = kinematics(m)
        s_t0 = copy(compute_stresses(fem, u; dt=0.0))
        s_td = copy(compute_stresses(fem, u; dt=dt))
        @test _reconstruct_cell_residual(cv, u_loc, s_t0, fem.states[1], kin) ≈ r_ref rtol=1e-10
        @test _reconstruct_cell_residual(cv, u_loc, s_td, fem.states[1], kin) ≈ r_ref rtol=1e-10
        update_states!(fem)
        s_c0 = copy(compute_stresses(fem, u; dt=0.0))
        s_cd = copy(compute_stresses(fem, u; dt=dt))
        @test _reconstruct_cell_residual(cv, u_loc, s_c0, fem.states[1], kin) ≈ r_ref rtol=1e-10
        @test _reconstruct_cell_residual(cv, u_loc, s_cd, fem.states[1], kin) ≈ r_ref rtol=1e-10
    end
end

@testset "experimental stateful models stress postprocessing" begin
    moammm_args = (
        6, 80.0, 40.0, 1.0, 0.3, 2.0, 0.5,
        15.0, 5.0, 5.0, 1.0, 15.0, 5.0, 5.0, 1.0,
        1.0, 0.1, 0.01,
        [40.0, 40.0, 40.0], [1e-3, 1e-1, 10.0],
        [15.0, 15.0, 15.0], [1e-3, 1e-1, 10.0],
    )
    vepd_kw = (; E=2000.0, ν=0.3, R0=10.0, Q=5.0, b=0.1, α=0.5, β=1.0, n_ab=4.5, μ_ab=10.0, G=[100.0, 50.0], τ=[0.005, 0.05])
    dt = 0.01

    varsn = FerriteSolidMechanics.Experimental.VEVP_MOAMMM_VarsN(moammm_args...)
    for (m, dim) in ((varsn, 3), (PlaneStrain(varsn), 2), (PlaneStress(varsn), 2))
        fem, cv, u, u_loc, r_ref = _run_single_cell_tension(m; dim=dim, dt=dt)
        kin = kinematics(m)
        s_t0 = copy(compute_stresses(fem, u; dt=0.0))
        s_td = copy(compute_stresses(fem, u; dt=dt))
        @test _reconstruct_cell_residual(cv, u_loc, s_t0, fem.states[1], kin) ≈ r_ref rtol=1e-10
        @test _reconstruct_cell_residual(cv, u_loc, s_td, fem.states[1], kin) ≈ r_ref rtol=1e-10
        update_states!(fem)
        s_c0 = copy(compute_stresses(fem, u; dt=0.0))
        s_cd = copy(compute_stresses(fem, u; dt=dt))
        @test _reconstruct_cell_residual(cv, u_loc, s_c0, fem.states[1], kin) ≈ r_ref rtol=1e-10
        @test _reconstruct_cell_residual(cv, u_loc, s_cd, fem.states[1], kin) ≈ r_ref rtol=1e-10
    end

    for Tmat in (
        FerriteSolidMechanics.Experimental.VEPD_Detrez2010_ClosedCVEndStep,
        FerriteSolidMechanics.Experimental.VEPD_Detrez2010_ExactVisco,
        FerriteSolidMechanics.Experimental.VEPD_Detrez2010_Implicit,
        FerriteSolidMechanics.Experimental.VEPD_Detrez2010_Optimized,
    )
        m = Tmat(; vepd_kw...)
        fem, cv, u, u_loc, r_ref = _run_single_cell_tension(m; dim=3, dt=dt, u_end=0.20)
        kin = kinematics(m)
        s_t0 = copy(compute_stresses(fem, u; dt=0.0))
        s_td = copy(compute_stresses(fem, u; dt=dt))
        @test _reconstruct_cell_residual(cv, u_loc, s_t0, fem.states[1], kin) ≈ r_ref rtol=1e-10
        @test _reconstruct_cell_residual(cv, u_loc, s_td, fem.states[1], kin) ≈ r_ref rtol=1e-10
        update_states!(fem)
        s_c0 = copy(compute_stresses(fem, u; dt=0.0))
        s_cd = copy(compute_stresses(fem, u; dt=dt))
        @test _reconstruct_cell_residual(cv, u_loc, s_c0, fem.states[1], kin) ≈ r_ref rtol=1e-10
        @test _reconstruct_cell_residual(cv, u_loc, s_cd, fem.states[1], kin) ≈ r_ref rtol=1e-10
    end

    zhao_simp = FerriteSolidMechanics.Experimental.VEVP_Zhao2021_AD_Simplified(
        1.0, 100.0, 3, 0.05, 0.2, 1.4, 0.0, 1.0e-3, 1.0e-3, 1.0, 1.0, 0.0, 0.0, 1.0,
    )
    fem_z, _, u_z, _, _ = _run_single_cell_tension(zhao_simp; dim=3, dt=dt, u_end=0.20)
    z_t0 = copy(compute_stresses(fem_z, u_z; dt=0.0))
    z_td = copy(compute_stresses(fem_z, u_z; dt=dt))
    update_states!(fem_z)
    z_c0 = copy(compute_stresses(fem_z, u_z; dt=0.0))
    z_cd = copy(compute_stresses(fem_z, u_z; dt=dt))
    @test z_t0 ≈ z_td atol=1e-12 rtol=1e-12
    @test z_t0 ≈ z_c0 atol=1e-12 rtol=1e-12
    @test z_c0 ≈ z_cd atol=1e-12 rtol=1e-12
end
