using Test
using Ferrite
using LinearAlgebra
using FerriteSolidMechanics
using Tensors

struct NonConvergingPlaneStressMaterial <: AbstractMaterial end

# The wrappers read the wrapped model's kinematics to select their reduction path,
# so a wrapper-only stub declares it as well
FerriteSolidMechanics.kinematics(::NonConvergingPlaneStressMaterial) = FiniteStrain()

# Hook-only stubs: they carry no material_response, so they must claim the hook path
FerriteSolidMechanics.tangent_source(::NonConvergingPlaneStressMaterial) = compute_PK1_3D

function FerriteSolidMechanics.compute_PK1_3D(::NonConvergingPlaneStressMaterial, F::Tensor{2,3,T}, dt, state) where T
    return Tensor{2,3,T}((zero(T), zero(T), zero(T),
                         zero(T), zero(T), zero(T),
                         zero(T), zero(T), one(T)))
end

FerriteSolidMechanics.update_state_from_3D!(state, ::NonConvergingPlaneStressMaterial, F, dt) = nothing

struct SlowPlaneStressMaterial <: AbstractMaterial end

FerriteSolidMechanics.kinematics(::SlowPlaneStressMaterial) = FiniteStrain()

FerriteSolidMechanics.tangent_source(::SlowPlaneStressMaterial) = compute_PK1_3D

function FerriteSolidMechanics.compute_PK1_3D(::SlowPlaneStressMaterial, F::Tensor{2,3,T}, dt, state) where T
    return Tensor{2,3,T}((zero(T), zero(T), zero(T),
                         zero(T), zero(T), zero(T),
                         zero(T), zero(T), F[3, 3] - T(2)))
end

FerriteSolidMechanics.update_state_from_3D!(state, ::SlowPlaneStressMaterial, F, dt) = nothing

const WRAPPER_ZHAO_ARGS = (1.0, 100.0, 2, 0.1, 0.1, 1.0, 0.5, 1.0, 10.0, 1.0, 1.0, 1.0, 10.0, 1.0)

# Declares kinematics and material_response only: no compute_PK1_3D, no
# update_state_from_3D!, and not an AbstractHyperelastic, so it reaches the fallbacks
struct HookFreeNeoHooke <: AbstractMaterial
    inner::NeoHooke
end

FerriteSolidMechanics.kinematics(::HookFreeNeoHooke) = FiniteStrain()

FerriteSolidMechanics.material_response(m::HookFreeNeoHooke, F::Tensor{2,3}, state, dt, cache=nothing) =
    material_response(m.inner, F, state, dt, cache)

# Stands in for a user model that specializes the wrapper itself
struct WrapperSpecializedModel <: AbstractMaterial
    scale::Float64
end

FerriteSolidMechanics.kinematics(::WrapperSpecializedModel) = FiniteStrain()

FerriteSolidMechanics.material_response(ps::PlaneStrain{WrapperSpecializedModel}, F2D::Tensor{2,2}, state, dt, cache=nothing) =
    (ps.model.scale * F2D, ps.model.scale * one(Tensor{4,2}), state)

FerriteSolidMechanics.material_response(ps::PlaneStress{WrapperSpecializedModel}, F2D::Tensor{2,2}, state, dt, cache=nothing) =
    (ps.closure.tol * F2D, Float64(ps.closure.maxiter) * one(Tensor{4,2}), state)

function _single_element_response(mat, dim; u_max=1e-5, plane_stress=false)
    grid = dim == 2 ? generate_grid(Quadrilateral, (1, 1)) : generate_grid(Hexahedron, (1, 1, 1))
    dh = DofHandler(grid)
    add!(dh, :u, dim == 2 ? Lagrange{RefQuadrilateral,1}()^2 : Lagrange{RefHexahedron,1}()^3)
    close!(dh)

    ch = ConstraintHandler(dh)
    if dim == 2
        add!(ch, Dirichlet(:u, getfacetset(grid, "left"), (x, t) -> [0.0], [1]))
        add!(ch, Dirichlet(:u, getfacetset(grid, "bottom"), (x, t) -> [0.0], [2]))
        add!(ch, Dirichlet(:u, getfacetset(grid, "right"), (x, t) -> [u_max * t], [1]))
    else
        add!(ch, Dirichlet(:u, getfacetset(grid, "left"), (x, t) -> [0.0], [1]))
        add!(ch, Dirichlet(:u, getfacetset(grid, "bottom"), (x, t) -> [0.0], [2]))
        add!(ch, Dirichlet(:u, getfacetset(grid, "right"), (x, t) -> [u_max * t], [1]))
        !plane_stress && add!(ch, Dirichlet(:u, getfacetset(grid, "front"), (x, t) -> [0.0], [3]))
        !plane_stress && add!(ch, Dirichlet(:u, getfacetset(grid, "back"), (x, t) -> [0.0], [3]))
    end
    close!(ch)

    fem = create_assembler(mat, dh, ch)
    u = zeros(ndofs(dh))
    update!(ch, 1.0)
    apply!(u, ch)
    for iter in 1:15
        K, r = stiffness_matrix(fem, u; dt=1.0)
        apply_zero!(K, r, ch)
        if norm(r) < 1e-10
            break
        end
        u .-= K \ r
    end
    update_states!(fem)
    return compute_stresses(fem, u; dt=1.0)[1, 1]
end

@testset "Dimensionality wrappers" begin
    E, nu = 200000.0, 0.3
    hooke = Hooke(E, nu)
    F = Tensor{2,3}((1.01, 0.02, 0.0,
                     0.01, 0.99, 0.0,
                     0.0, 0.0, 1.02))
    σ = hooke.C ⊡ symmetric(F - one(F))
    @test compute_PK1_3D(hooke, F, 0.0, NoState()) ≈ det(F) * σ ⋅ inv(F)'

    native_strain = _single_element_response(Hooke2D(E, nu; plane_stress=false), 2; u_max=1e-5)
    wrapped_strain = _single_element_response(PlaneStrain(Hooke(E, nu)), 2; u_max=1e-5)
    @test native_strain[1, 1] ≈ wrapped_strain[1, 1] rtol=1e-10

    native_stress = _single_element_response(Hooke2D(E, nu; plane_stress=true), 2; u_max=1e-5)
    wrapped_stress = _single_element_response(PlaneStress(Hooke(E, nu)), 2; u_max=1e-5)
    @test native_stress[1, 1] ≈ wrapped_stress[1, 1] rtol=1e-10

    neo_stress = _single_element_response(PlaneStress(NeoHooke(100.0, 0.3)), 2; u_max=0.01)
    @test isfinite(neo_stress[1, 1])
    @test neo_stress[1, 1] > 0.0

    arruda_stress = _single_element_response(PlaneStress(ArrudaBoyce(2.0, 60.0, 20.0)), 2; u_max=0.02)
    @test all(isfinite, arruda_stress)
    @test arruda_stress[1, 1] > 0.0

    arruda_strain = _single_element_response(PlaneStrain(ArrudaBoyce(2.0, 60.0, 20.0)), 2; u_max=0.02)
    @test all(isfinite, arruda_strain)
    @test arruda_strain[1, 1] > 0.0

    mooney_stress = _single_element_response(PlaneStress(MooneyRivlin(1.2, 0.4, 50.0)), 2; u_max=0.02)
    @test all(isfinite, mooney_stress)
    @test mooney_stress[1, 1] > 0.0

    mooney_strain = _single_element_response(PlaneStrain(MooneyRivlin(1.2, 0.4, 50.0)), 2; u_max=0.02)
    @test all(isfinite, mooney_strain)
    @test mooney_strain[1, 1] > 0.0

    grid = generate_grid(Quadrilateral, (1, 1))
    dh = DofHandler(grid)
    add!(dh, :u, Lagrange{RefQuadrilateral,1}()^2)
    close!(dh)
    ch = ConstraintHandler(dh)
    close!(ch)
    fem = create_assembler(PlaneStress(NonConvergingPlaneStressMaterial()), dh, ch)
    u = zeros(ndofs(dh))
    @test_throws PlaneStressConvergenceError stiffness_matrix(fem, u; dt=1.0)

    result = try_stiffness_matrix(fem, u; dt=1.0)
    @test result.converged == false
    @test result.K === nothing
    @test result.r === nothing
    @test result.error isa PlaneStressConvergenceError
    @test result.error.reason == :small_newton_derivative

    @test_throws ArgumentError PlaneStress(Hooke(1.0, 0.3); tol=0.0)
    @test_throws ArgumentError PlaneStress(Hooke(1.0, 0.3); maxiter=0)

    fem_limited = create_assembler(PlaneStress(SlowPlaneStressMaterial(); maxiter=1), dh, ch)
    limited = try_stiffness_matrix(fem_limited, u; dt=1.0)
    @test limited.converged == false
    @test limited.error isa PlaneStressConvergenceError
    @test limited.error.reason == :local_newton_nonconvergence
    @test limited.error.iterations == 1

    fem_zhao_ad_plane_strain = create_assembler(PlaneStrain(VEVP_Zhao2021_AD(WRAPPER_ZHAO_ARGS...)), dh, ch; quadrature_order=1)
    zhao_u = [1.0e-4 * cos(i) for i in 1:ndofs(dh)]
    K_zhao, r_zhao = stiffness_matrix(fem_zhao_ad_plane_strain, zhao_u; dt=0.1)
    @test all(isfinite, K_zhao.nzval)
    @test all(isfinite, r_zhao)
    update_states!(fem_zhao_ad_plane_strain)
    zhao_stresses = compute_stresses(fem_zhao_ad_plane_strain, zhao_u; dt=0.1)
    @test all(s -> all(isfinite, s), zhao_stresses)

    zhao_at = VEVP_Zhao2021_AT(WRAPPER_ZHAO_ARGS...)
    fem_zhao_at = create_assembler(PlaneStrain(zhao_at), dh, ch; quadrature_order=1)
    K_zhao_at, r_zhao_at = stiffness_matrix(fem_zhao_at, zhao_u; dt=0.1)
    @test all(isfinite, K_zhao_at.nzval)
    @test all(isfinite, r_zhao_at)
    update_states!(fem_zhao_at)
    zhao_at_stresses = compute_stresses(fem_zhao_at, zhao_u; dt=0.1)
    @test all(s -> all(isfinite, s), zhao_at_stresses)

    fem_zhao_at_plane_stress = create_assembler(PlaneStress(zhao_at), dh, ch)
    @test_throws ArgumentError stiffness_matrix(fem_zhao_at_plane_stress, u; dt=1.0)
end

@testset "wrapped J2Plasticity stays AD-transparent in the elastic branch" begin
    # Only the elastic branch carries history through unpromoted, so only it can
    # mix Float64 history with the Dual stress the wrappers' AD pass creates
    grid = generate_grid(Quadrilateral, (1, 1))
    dh = DofHandler(grid)
    add!(dh, :u, Lagrange{RefQuadrilateral,1}()^2)
    close!(dh)
    ch = ConstraintHandler(dh)
    close!(ch)

    u = [1.0e-3 * sin(i) for i in 1:ndofs(dh)]
    elastic_j2 = J2Plasticity(100.0, 0.3, 1.0, 10.0)   # σ₀=1.0 ⇒ elastic here
    plastic_j2 = J2Plasticity(100.0, 0.3, 1.0e-4, 10.0) # σ₀=1e-4 ⇒ plastic here

    for wrapper in (PlaneStrain, PlaneStress)
        for mat in (elastic_j2, plastic_j2)
            fem = create_assembler(wrapper(mat), dh, ch; quadrature_order=1)
            K, r = stiffness_matrix(fem, u; dt=1.0)
            @test all(isfinite, K.nzval)
            @test all(isfinite, r)
        end
    end
end

# A 2D problem with a genuinely non-diagonal deformation. Under a diagonal stretch the
# geometrically linear and the total-Lagrangian forms coincide, so a shear component is
# what makes the two formulations distinguishable at all.
function _sheared_plane_problem(; nx=4, ny=3)
    grid = generate_grid(Quadrilateral, (nx, ny), Vec(0.0, 0.0), Vec(4.0, 2.0))
    dh = DofHandler(grid)
    add!(dh, :u, Lagrange{RefQuadrilateral,1}()^2)
    close!(dh)
    ch = ConstraintHandler(dh)
    add!(ch, Dirichlet(:u, getfacetset(grid, "left"), (x, t) -> [0.0, 0.0], [1, 2]))
    add!(ch, Dirichlet(:u, getfacetset(grid, "right"), (x, t) -> [2.0e-3 * t, 8.0e-3 * t], [1, 2]))
    close!(ch)
    update!(ch, 1.0)
    u = zeros(ndofs(dh))
    apply!(u, ch)
    return dh, ch, u
end

@testset "wrappers preserve the wrapped model's kinematics and linearity" begin
    E, ν = 210.0e3, 0.3
    # VEVP_Zhao2021_AT assembles its own element and is reachable only through a wrapper,
    # so its kinematics declaration is load-bearing rather than decorative
    for (mp, kin, linear) in ((Hooke(E, ν), SmallStrain, true),
                              (J2Plasticity(E, ν, 200.0, 1.0e4), SmallStrain, false),
                              (NeoHooke(100.0, 0.3), FiniteStrain, false),
                              (Ogden([1.2, 0.4], [2.0, -1.3], 50.0), FiniteStrain, false),
                              (VEVP_Zhao2021_AT(WRAPPER_ZHAO_ARGS...), FiniteStrain, false))
        @test kinematics(PlaneStrain(mp)) isa kin
        @test kinematics(PlaneStress(mp)) isa kin
        @test is_linear(PlaneStrain(mp)) == linear
        # PlaneStress condenses to a constant tangent only when the constraint is affine
        @test is_linear(PlaneStress(mp)) == (linear && kin === SmallStrain)
    end

    # A linear wrapper must reach the preassembled path, not merely claim it
    dh, ch, _ = _sheared_plane_problem()
    for mat in (PlaneStrain(Hooke(E, ν)), PlaneStress(Hooke(E, ν)))
        fem = create_assembler(mat, dh, ch)
        @test length(fem.linear_cells) == getncells(dh.grid)
        @test isempty(fem.nonlinear_cells)
    end
    @test isempty(create_assembler(PlaneStrain(NeoHooke(100.0, 0.3)), dh, ch).linear_cells)

    # PlaneStress wraps the state under both kinematics; PlaneStrain never does
    @test create_state(PlaneStress(Hooke(E, ν))) isa FerriteSolidMechanics.PlaneStressStateWrapper
    @test create_state(PlaneStress(NeoHooke(100.0, 0.3))) isa FerriteSolidMechanics.PlaneStressStateWrapper
    @test create_state(PlaneStress(Hooke(E, ν))).out33_current == 0.0
    @test create_state(PlaneStress(NeoHooke(100.0, 0.3))).out33_current == 1.0
    @test create_state(PlaneStrain(Hooke(E, ν))) isa NoState
end

@testset "wrapped linear elasticity reproduces the analytical 2D materials" begin
    E, ν = 210.0e3, 0.3
    dh, ch, u = _sheared_plane_problem()

    # K and r are the only observables that can tell the two formulations apart: the Cauchy
    # stress from compute_stresses is identical under both, so it provably cannot detect this.
    for (wrapped, native, tol) in ((PlaneStrain(Hooke(E, ν)), Hooke2D(E, ν; plane_stress=false), 0.0),
                                   (PlaneStress(Hooke(E, ν)), Hooke2D(E, ν; plane_stress=true), 1.0e-12))
        fem_w = create_assembler(wrapped, dh, ch)
        fem_n = create_assembler(native, dh, ch)
        Kw, rw = stiffness_matrix(fem_w, u; dt=0.0)
        Kw = copy(Kw); rw = copy(rw)
        Kn, rn = stiffness_matrix(fem_n, u; dt=0.0)
        # tol=0 for plane strain; plane stress differs only by condensed-vs-Voigt rounding
        @test maximum(abs, Kw.nzval .- Kn.nzval) <= tol * maximum(abs, Kn.nzval)
        @test maximum(abs, rw .- rn) <= tol * max(maximum(abs, rn), eps())
    end
end

@testset "wrappers satisfy the analytical plane strain and plane stress conditions" begin
    E, ν = 210.0e3, 0.3
    hooke = Hooke(E, ν)
    j2_elastic = J2Plasticity(E, ν, 1.0e9, 1.0e4)    # yield stress out of reach
    j2_plastic = J2Plasticity(E, ν, 50.0, 1.0e4)     # yields at these strains
    strains = (SymmetricTensor{2,2}((1.0e-4, 0.3e-4, -0.6e-4)),
               SymmetricTensor{2,2}((5.0e-3, 1.2e-3, -2.0e-3)))

    @testset "plane strain, small-strain" begin
        for mp in (hooke, j2_elastic, j2_plastic), ε2D in strains
            ε3D = FerriteSolidMechanics.embed_eps_2D_to_3D(ε2D)
            @test ε3D[3, 3] == 0.0 && ε3D[1, 3] == 0.0 && ε3D[2, 3] == 0.0

            # No condensation on this path: the in-plane tangent is D3D restricted, exactly
            _, D3D, _ = material_response(mp, ε3D, create_state(mp), 1.0)
            _, D2D, _ = material_response(PlaneStrain(mp), ε2D, create_state(mp), 1.0)
            @test all(D2D[i, j, k, l] == D3D[i, j, k, l] for i in 1:2, j in 1:2, k in 1:2, l in 1:2)
        end
        # σ₃₃ = ν(σ₁₁+σ₂₂) is an isotropic linear elastic identity, so only the elastic
        # branches are asserted; the plastic one legitimately violates it
        for mp in (hooke, j2_elastic), ε2D in strains
            σ3D, _, _ = material_response(mp, FerriteSolidMechanics.embed_eps_2D_to_3D(ε2D), create_state(mp), 1.0)
            @test σ3D[3, 3] ≈ ν * (σ3D[1, 1] + σ3D[2, 2]) atol = 1.0e-9 * max(norm(σ3D), 1.0)
        end
    end

    @testset "plane stress, small-strain" begin
        # σ₃₃ itself is the property under test and the 2D return drops it, so this reads
        # the 3D response the closure converged on
        resolve(mp, ε2D) = FerriteSolidMechanics._resolve_eps_3D(
            PlaneStress(mp).closure, mp, ε2D, create_state(mp), 1.0, nothing)
        for mp in (hooke, j2_elastic, j2_plastic), ε2D in strains
            σ3D, _, _ = resolve(mp, ε2D)
            @test abs(σ3D[3, 3]) <= 1.0e-8 * max(norm(σ3D), 1.0)
        end
        # the solve must land on the textbook ε₃₃ = -ν/(1-ν)(ε₁₁+ε₂₂) where that applies
        for mp in (hooke, j2_elastic), ε2D in strains
            ε33 = -ν / (1 - ν) * (ε2D[1, 1] + ε2D[2, 2])
            σ_analytic, _, _ = material_response(mp, FerriteSolidMechanics.embed_eps_2D_to_3D(ε2D, ε33), create_state(mp), 1.0)
            @test abs(σ_analytic[3, 3]) <= 1.0e-8 * max(norm(σ_analytic), 1.0)
            σ_solved, _, _ = resolve(mp, ε2D)
            @test σ_solved ≈ σ_analytic
            # the public 2D return is the in-plane part of that same 3D state
            σ2D, _, _ = material_response(PlaneStress(mp), ε2D, create_state(mp), 1.0)
            @test σ2D ≈ SymmetricTensor{2,2}((σ_analytic[1, 1], σ_analytic[2, 1], σ_analytic[2, 2]))
        end
    end

    # Hyperelastic, damage and viscoelastic-viscoplastic models all take the finite-strain
    # path, where the out-of-plane component is solved rather than prescribed
    @testset "finite strain paths" begin
        cases = ((NeoHooke(100.0, 0.3), 5.0e-2),
                 (ArrudaBoyce(2.0, 60.0, 20.0), 5.0e-2),
                 (VEPD_Detrez2010(200.0, 0.3, 10.0, 5.0, 0.1, 1.0, 1.0, 1.0, 10.0, [10.0, 5.0], [0.5, 2.0]), 1.0e-2),
                 (VEVP_Zhao2021_AD(WRAPPER_ZHAO_ARGS...), 1.0e-2))
        for (mp, s) in cases
            F2D = one(Tensor{2,2}) + s * Tensor{2,2}((1.0, 0.6, -0.4, 0.8))
            # plane strain: F̄₃₃ = 1 with no out-of-plane shear ⇒ E₃₃ vanishes exactly
            F3D = FerriteSolidMechanics.embed_F_2D_to_3D(F2D, 1.0)
            @test symmetric(0.5 * (F3D' ⋅ F3D - one(F3D)))[3, 3] == 0.0

            state = create_state(PlaneStress(mp))
            material_response(PlaneStress(mp), F2D, state, 1.0)
            F3D_ps = FerriteSolidMechanics.embed_F_2D_to_3D(F2D, state.out33_current)
            P3D = Tensor{2,3}(compute_PK1_3D(mp, F3D_ps, 1.0, state.inner))
            σ3D = (P3D ⋅ F3D_ps') / det(F3D_ps)
            @test abs(σ3D[3, 3]) <= 1.0e-8 * max(norm(σ3D), 1.0)
        end
    end

    # A wrong MajorSymmetric claim would silently corrupt ke, so pin the property itself
    @testset "reduced tangents keep the declared major symmetry" begin
        for mp in (hooke, j2_plastic), W in (PlaneStrain, PlaneStress)
            @test tangent_symmetry(W(mp)) === tangent_symmetry(mp)
            _, D, _ = material_response(W(mp), strains[2], create_state(mp), 1.0)
            @test D ≈ permutedims(D, (3, 4, 1, 2))
        end
    end
end

@testset "wrapping an already-reduced material is rejected at construction" begin
    hooke = Hooke(210.0e3, 0.3)
    @test_throws ArgumentError PlaneStrain(PlaneStrain(hooke))
    @test_throws ArgumentError PlaneStrain(PlaneStress(hooke))
    @test_throws ArgumentError PlaneStress(PlaneStrain(hooke))
    @test_throws ArgumentError PlaneStress(PlaneStress(hooke))
    @test_throws ArgumentError PlaneStress(PlaneStrain(hooke); tol=1.0e-8)
end

@testset "a finite-strain model wraps without the 3D hooks" begin
    ref = NeoHooke(100.0, 0.3)
    hook_free = HookFreeNeoHooke(ref)
    F2D = one(Tensor{2,2}) + 2.0e-2 * Tensor{2,2}((1.0, 0.6, -0.4, 0.8))

    # both hooks must resolve to the generic fallback, not to a method of this model
    @test which(compute_PK1_3D, Tuple{HookFreeNeoHooke,Tensor{2,3,Float64},Float64,NoState}) ===
          which(compute_PK1_3D, Tuple{AbstractMaterial,Tensor{2,3,Float64},Float64,NoState})
    @test which(update_state_from_3D!, Tuple{NoState,HookFreeNeoHooke,Tensor{2,3,Float64},Float64}) ===
          which(update_state_from_3D!, Tuple{NoState,AbstractMaterial,Tensor{2,3,Float64},Float64})

    # the fallback must reproduce the hooked path, not merely run
    for W in (PlaneStrain, PlaneStress)
        P_ref, dP_ref, _ = material_response(W(ref), F2D, create_state(W(ref)), 1.0)
        P_new, dP_new, _ = material_response(W(hook_free), F2D, create_state(W(hook_free)), 1.0)
        @test P_new ≈ P_ref rtol = 1.0e-10
        @test dP_new ≈ dP_ref rtol = 1.0e-8
    end

    # and it must satisfy the plane stress condition it was solved for
    state = create_state(PlaneStress(hook_free))
    material_response(PlaneStress(hook_free), F2D, state, 1.0)
    F3D = FerriteSolidMechanics.embed_F_2D_to_3D(F2D, state.out33_current)
    P3D = Tensor{2,3}(compute_PK1_3D(hook_free, F3D, 1.0, state.inner))
    σ3D = (P3D ⋅ F3D') / det(F3D)
    @test abs(σ3D[3, 3]) <= 1.0e-8 * max(norm(σ3D), 1.0)
end

@testset "a hook-free model reduces by consuming its own 3D tangent" begin
    ref = NeoHooke(100.0, 0.3)
    hook_free = HookFreeNeoHooke(ref)
    F2D = one(Tensor{2,2}) + 2.0e-2 * Tensor{2,2}((1.0, 0.6, -0.4, 0.8))

    # the default is what routes a hook-free model away from the AD path
    @test tangent_source(hook_free) === material_response
    @test which(tangent_source, Tuple{HookFreeNeoHooke}) === which(tangent_source, Tuple{AbstractMaterial})

    # and it must reach the tangent-reducing method, not the AD one
    @test which(FerriteSolidMechanics._reduce_plane_strain,
                Tuple{typeof(material_response),HookFreeNeoHooke,Tensor{2,2,Float64},NoState,Float64,Nothing}) !==
          which(FerriteSolidMechanics._reduce_plane_strain,
                Tuple{typeof(compute_PK1_3D),NeoHooke,Tensor{2,2,Float64},NoState,Float64,Nothing})

    for W in (PlaneStrain, PlaneStress)
        P_ref, dP_ref, _ = material_response(W(ref), F2D, create_state(W(ref)), 1.0)
        P_new, dP_new, _ = material_response(W(hook_free), F2D, create_state(W(hook_free)), 1.0)
        @test P_new ≈ P_ref rtol = 1.0e-12
        @test dP_new ≈ dP_ref rtol = 1.0e-12
    end
end

# AD through eigen(C) divides by (λa - λb), so the AD paths return NaN here while the
# analytic tangent Ogden reports through material_response stays finite
@testset "Ogden stays finite at repeated principal stretches" begin
    mp = Ogden([1.2, 0.4], [2.0, -1.3], 50.0)
    for F2D in (one(Tensor{2,2}), 1.10 * one(Tensor{2,2}), 0.95 * one(Tensor{2,2}))
        for W in (PlaneStrain, PlaneStress)
            w = W(mp)
            P, dP, _ = material_response(w, F2D, create_state(w), 1.0)
            @test all(isfinite, P.data)
            @test all(isfinite, dP.data)
        end
        # the equibiaxial plane stress solve must actually satisfy P̄₃₃ = 0
        state = create_state(PlaneStress(mp))
        material_response(PlaneStress(mp), F2D, state, 1.0)
        F3D = FerriteSolidMechanics.embed_F_2D_to_3D(F2D, state.out33_current)
        P3D = Tensor{2,3}(compute_PK1_3D(mp, F3D, 1.0, NoState()))
        @test abs(P3D[3, 3]) <= 1.0e-8 * max(norm(P3D), 1.0)
    end
end

@testset "a model may specialize the wrapper through the aliases" begin
    F2D = one(Tensor{2,2}) + 1.0e-2 * Tensor{2,2}((1.0, 0.6, -0.4, 0.8))

    # the specialization must be selected, and must reach both .model and .closure
    mp = WrapperSpecializedModel(3.0)
    P, D, _ = material_response(PlaneStrain(mp), F2D, NoState(), 1.0)
    @test P == 3.0 * F2D
    @test D == 3.0 * one(Tensor{4,2})
    P, D, _ = material_response(PlaneStress(mp; tol=1.0e-7, maxiter=9), F2D, NoState(), 1.0)
    @test P == 1.0e-7 * F2D
    @test D == 9.0 * one(Tensor{4,2})

    # Ogden owns no wrapper method any more: it goes through the same generic entry
    # point as every other model, and picks its path with the strategy trait instead
    state_type = FerriteSolidMechanics.PlaneStressStateWrapper{NoState}
    @test which(material_response, Tuple{PlaneStrain{Ogden{2}},Tensor{2,2,Float64},NoState,Float64,Nothing}) ===
          which(material_response, Tuple{PlaneStrain{NeoHooke},Tensor{2,2,Float64},NoState,Float64,Nothing})
    @test which(material_response, Tuple{PlaneStress{Ogden{2}},Tensor{2,2,Float64},state_type,Float64,Nothing}) ===
          which(material_response, Tuple{PlaneStress{NeoHooke},Tensor{2,2,Float64},state_type,Float64,Nothing})
    @test tangent_source(Ogden([1.2, 0.4], [2.0, -1.3], 50.0)) === material_response
    @test tangent_source(NeoHooke(100.0, 0.3)) === compute_PK1_3D

    # PlaneStrain{VEVP_Zhao2021_AT} keeps its own element routine
    zhao_at = VEVP_Zhao2021_AT(WRAPPER_ZHAO_ARGS...)
    @test which(_assemble_element!, Tuple{Matrix{Float64},Vector{Float64},Vector{<:AbstractMaterialState},
                                          PlaneStrain{VEVP_Zhao2021_AT},Any,Any,Vector{Float64},Float64}) !==
          which(_assemble_element!, Tuple{Matrix{Float64},Vector{Float64},Vector{<:AbstractMaterialState},
                                          PlaneStrain{NeoHooke},Any,Any,Vector{Float64},Float64})
    @test kinematics(PlaneStrain(zhao_at)) isa FiniteStrain
end

# Synthetic finite-strain model whose undamped step from F33=1 under large tension overshoots F33 <= 0
# P33(F33) = log(F33) + 2.0 (root at exp(-2.0) ≈ 0.1353; at F33=1, dP33=1, step = -2.0 -> F33_next = -1.0 <= 0)
struct LogBarrierPlaneStressMaterial <: AbstractMaterial end
FerriteSolidMechanics.kinematics(::LogBarrierPlaneStressMaterial) = FiniteStrain()
function FerriteSolidMechanics.material_response(::LogBarrierPlaneStressMaterial, F::Tensor{2,3,T}, state, dt, cache=nothing) where {T}
    F33 = F[3, 3]
    F33 > 0 || throw(DomainError(F33, "F33 must stay positive"))
    P = Tensor{2,3,T}((i, j) -> (i == 3 && j == 3) ? (log(F33) + T(2)) : (i == j ? F[i, j] - one(T) : zero(T)))
    dP = Tensor{4,3,T}((i, j, k, l) -> (i == 3 && j == 3 && k == 3 && l == 3) ? inv(F33) : ((i == k && j == l) ? one(T) : zero(T)))
    return P, dP, state
end

# Synthetic model with no positive root: P33 = F33 + 5.0 (step from F33=1 overshoots to -4.0)
struct NoPositiveRootPlaneStressMaterial <: AbstractMaterial end
FerriteSolidMechanics.kinematics(::NoPositiveRootPlaneStressMaterial) = FiniteStrain()
function FerriteSolidMechanics.material_response(::NoPositiveRootPlaneStressMaterial, F::Tensor{2,3,T}, state, dt, cache=nothing) where {T}
    P = Tensor{2,3,T}((i, j) -> (i == 3 && j == 3) ? (F[3, 3] + T(5)) : zero(T))
    dP = one(Tensor{4,3,T})
    return P, dP, state
end

# Non-finite residual models
struct NaNFiniteStrainMaterial <: AbstractMaterial end
FerriteSolidMechanics.kinematics(::NaNFiniteStrainMaterial) = FiniteStrain()
FerriteSolidMechanics.material_response(::NaNFiniteStrainMaterial, F::Tensor{2,3,T}, state, dt, cache=nothing) where {T} =
    (Tensor{2,3,T}((i, j) -> T(NaN)), one(Tensor{4,3,T}), state)

struct NaNSmallStrainMaterial <: AbstractMaterial end
FerriteSolidMechanics.kinematics(::NaNSmallStrainMaterial) = SmallStrain()
FerriteSolidMechanics.material_response(::NaNSmallStrainMaterial, ε::SymmetricTensor{2,3,T}, state, dt, cache=nothing) where {T} =
    (SymmetricTensor{2,3,T}((i, j) -> T(NaN)), one(SymmetricTensor{4,3,T}), state)

# Form-1 in-place trial-mutating material to verify compute_stresses never overwrites trial state
mutable struct Form1TrialState <: AbstractMaterialState
    current::Float64
    previous::Float64
end
struct Form1MutatingMaterial <: AbstractMaterial end
FerriteSolidMechanics.kinematics(::Form1MutatingMaterial) = SmallStrain()
FerriteSolidMechanics.create_state(::Form1MutatingMaterial) = Form1TrialState(0.0, 0.0)
FerriteSolidMechanics.update_state!(s::Form1TrialState) = (s.previous = s.current; nothing)
FerriteSolidMechanics.revert_state!(s::Form1TrialState) = (s.current = s.previous; nothing)
function FerriteSolidMechanics.material_response(::Form1MutatingMaterial, ε::SymmetricTensor{2,3}, state::Form1TrialState, dt, cache=nothing)
    state.current = state.previous + dt + tr(ε)
    return 100.0 * ε, 100.0 * one(SymmetricTensor{4,3}), state
end

@testset "PlaneStress robustness, NoState, and stress postprocessing fixes" begin
    @test_throws ArgumentError PlaneStress(Hooke(1.0, 0.3); tol=Inf)
    @test_throws ArgumentError PlaneStress(Hooke(1.0, 0.3); tol=NaN)
    @test_throws ArgumentError FerriteSolidMechanics.ZeroOutOfPlaneStress(Inf, 10)
    @test_throws ArgumentError FerriteSolidMechanics.ZeroOutOfPlaneStress(1e-8, 0)

    # Damped F33 step avoids DomainError and recovers / converges
    F2D = one(Tensor{2,2}) + 0.05 * Tensor{2,2}((1.0, 0.2, -0.1, 0.3))
    ps_log = PlaneStress(LogBarrierPlaneStressMaterial(); maxiter=40)
    st_log = create_state(ps_log)
    P_log, dP_log, _ = material_response(ps_log, F2D, st_log, 0.0)
    @test st_log.out33_current ≈ exp(-2.0) atol=1e-10
    @test all(isfinite, P_log.data) && all(isfinite, dP_log.data)

    # No positive root throws PlaneStressConvergenceError (recoverable via try_stiffness_matrix)
    grid = generate_grid(Quadrilateral, (1, 1))
    dh = DofHandler(grid); add!(dh, :u, Lagrange{RefQuadrilateral,1}()^2); close!(dh)
    ch = ConstraintHandler(dh); close!(ch)
    u = zeros(ndofs(dh))

    res_noroots = try_stiffness_matrix(create_assembler(PlaneStress(NoPositiveRootPlaneStressMaterial(); maxiter=10), dh, ch), u)
    @test !res_noroots.converged && res_noroots.error isa PlaneStressConvergenceError

    res_nan_fs = try_stiffness_matrix(create_assembler(PlaneStress(NaNFiniteStrainMaterial()), dh, ch), u)
    @test !res_nan_fs.converged && res_nan_fs.error isa PlaneStressConvergenceError
    @test res_nan_fs.error.reason === :nonfinite_residual && res_nan_fs.error.iterations == 1

    res_nan_ss = try_stiffness_matrix(create_assembler(PlaneStress(NaNSmallStrainMaterial()), dh, ch), u)
    @test !res_nan_ss.converged && res_nan_ss.error isa PlaneStressConvergenceError
    @test res_nan_ss.error.reason === :nonfinite_residual && res_nan_ss.error.iterations == 1

    # Finite-strain PlaneStress works directly with NoState()
    nh = NeoHooke(100.0, 0.3)
    P_ns, dP_ns, ret_ns = material_response(PlaneStress(nh), F2D, NoState(), 0.0)
    @test ret_ns === NoState()
    st_ref = create_state(PlaneStress(nh))
    P_ref, dP_ref, _ = material_response(PlaneStress(nh), F2D, st_ref, 0.0)
    @test P_ns ≈ P_ref && dP_ns ≈ dP_ref

    # Cold compute_qp_stress & post-revert compute_stresses solve F33 for σ33 = 0 (not plane strain!)
    cv = CellValues(QuadratureRule{RefQuadrilateral}(2), Lagrange{RefQuadrilateral,1}()^2)
    reinit!(cv, getcoordinates(grid, 1))
    u_stretch = [0.0, 0.0, 0.2, 0.0, 0.2, 0.0, 0.0, 0.0]
    σ_cold = compute_qp_stress(PlaneStress(nh), cv, 1, u_stretch, create_state(PlaneStress(nh)))
    σ_nostate = compute_qp_stress(PlaneStress(nh), cv, 1, u_stretch, NoState())
    σ_ps_ref = compute_qp_stress(PlaneStrain(nh), cv, 1, u_stretch, NoState())
    fem_ps = create_assembler(PlaneStress(nh), dh, ch; quadrature_order=2)
    σ_fem_cold = compute_stresses(fem_ps, u_stretch)[1, 1]
    @test σ_cold ≈ σ_nostate
    @test σ_cold ≈ σ_fem_cold
    @test !(σ_cold ≈ σ_ps_ref) # plane stress differs from plane strain!

    # Direct material_stress on AbstractHyperelastic and Reduced wrappers works without Hessian
    F3 = one(Tensor{2,3}) + 0.05 * Tensor{2,3}((1.0, 0.2, 0.0, 0.1, 0.4, 0.0, 0.0, 0.0, -0.2))
    @test material_stress(nh, F3, NoState(), 0.0) ≈ (F3 ⋅ FerriteSolidMechanics._second_piola(tdot(F3), nh) ⋅ F3') / det(F3)
    σ_ms_pstrain = material_stress(PlaneStrain(nh), F2D, NoState(), 0.0)
    σ_ms_pstress = material_stress(PlaneStress(nh), F2D, NoState(), 0.0)
    @test all(isfinite, σ_ms_pstrain.data) && all(isfinite, σ_ms_pstress.data) && !(σ_ms_pstrain ≈ σ_ms_pstress)

    # Stateful PlaneStress/PlaneStrain stress output is dt-independent (no re-evolution of viscous state)
    for mp in (
        VEPD_Detrez2010(200.0, 0.3, 10.0, 5.0, 0.1, 1.0, 1.0, 1.0, 10.0, [10.0, 5.0], [0.5, 2.0]),
        VEVP_MOAMMM(6, 80.0, 40.0, 0.25, 0.3, 2.0, 1.0, 40.0, 10.0, 5.0, 1.0, 45.0, 10.0, 5.0, 1.0, 1.0, 0.1, 0.01,
                    fill(40.0, 8), [1e-4,1e-3,1e-2,1e-1,1.0,1e1,1e2,1e3], fill(15.0, 8), [1e-4,1e-3,1e-2,1e-1,1.0,1e1,1e2,1e3]),
    )
        for W in (PlaneStrain, PlaneStress)
            fem_w = create_assembler(W(mp), dh, ch; quadrature_order=1)
            stiffness_matrix(fem_w, u_stretch; dt=1.0)
            update_states!(fem_w)
            s0 = copy(compute_stresses(fem_w, u_stretch; dt=0.0))
            s1 = copy(compute_stresses(fem_w, u_stretch; dt=1.0))
            @test s1 ≈ s0 atol=1e-10 rtol=1e-10
        end
    end

    # Form-1 in-place trial mutation: compute_stresses before update_states! must not corrupt trial state
    for mat in (PlaneStrain(Form1MutatingMaterial()), PlaneStress(Form1MutatingMaterial()))
        fem_f1 = create_assembler(mat, dh, ch; quadrature_order=1)
        u_f1 = fill(0.01, ndofs(dh))
        stiffness_matrix(fem_f1, u_f1; dt=2.5)
        trial_before = mat isa PlaneStress ? fem_f1.states[1][1].inner.current : fem_f1.states[1][1].current
        compute_stresses(fem_f1, u_f1)
        trial_after = mat isa PlaneStress ? fem_f1.states[1][1].inner.current : fem_f1.states[1][1].current
        @test trial_after == trial_before
    end

    grid3 = generate_grid(Hexahedron, (1, 1, 1))
    dh3 = DofHandler(grid3); add!(dh3, :u, Lagrange{RefHexahedron,1}()^3); close!(dh3)
    ch3 = ConstraintHandler(dh3); close!(ch3)
    fem_f1_3d = create_assembler(Form1MutatingMaterial(), dh3, ch3; quadrature_order=1)
    u_f1_3d = fill(0.01, ndofs(dh3))
    stiffness_matrix(fem_f1_3d, u_f1_3d; dt=2.5)
    trial_3d_before = fem_f1_3d.states[1][1].current
    compute_stresses(fem_f1_3d, u_f1_3d)
    @test fem_f1_3d.states[1][1].current == trial_3d_before
end
