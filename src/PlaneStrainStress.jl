# Core logic for the generic 3D -> 2D dimension reduction and its two out-of-plane closures

"""
    PlaneStressConvergenceError

Recoverable failure raised by [`PlaneStress`](@ref) when the local out-of-plane Newton solve or tangent condensation cannot produce a valid plane stress state.
Catch this directly, or call [`try_stiffness_matrix`](@ref) to receive it as `result.error`.
"""
struct PlaneStressConvergenceError <: LocalAssemblyFailure
    reason::Symbol
    value
    residual
    iterations::Int
end

function PlaneStressConvergenceError(reason::Symbol, value; residual=NaN, iterations=0)
    return PlaneStressConvergenceError(reason, value, residual, Int(iterations))
end

function Base.showerror(io::IO, err::PlaneStressConvergenceError)
    print(io, "PlaneStress local solve failed (", err.reason, ")")
    print(io, ": value=", err.value)
    print(io, ", residual=", err.residual)
    print(io, ", iterations=", err.iterations)
end

# --- 1. Helper utilities for dimension conversion ---

# Embed 2D deformation gradient into 3D (column-major storage in Tensors.jl)
function embed_F_2D_to_3D(F2D::Tensor{2,2,T}, F33::S=one(T)) where {T,S<:Number}
    T2 = promote_type(T, S)
    return Tensor{2,3,T2}((
        T2(F2D[1, 1]), T2(F2D[2, 1]), zero(T2),
        T2(F2D[1, 2]), T2(F2D[2, 2]), zero(T2),
        zero(T2), zero(T2), T2(F33)
    ))
end

# Extract in-plane 2D PK1 from 3D PK1
function extract_P_2D(P3D::AbstractTensor{2,3,T}) where T
    return Tensor{2,2,T}((P3D[1, 1], P3D[2, 1], P3D[1, 2], P3D[2, 2]))
end

# SymmetricTensor{2,3} stores the lower triangle column-major: (11, 21, 31, 22, 32, 33)
function embed_eps_2D_to_3D(ε2D::SymmetricTensor{2,2,T}, ε33::S=zero(T)) where {T,S<:Number}
    T2 = promote_type(T, S)
    return SymmetricTensor{2,3,T2}((
        T2(ε2D[1, 1]), T2(ε2D[2, 1]), zero(T2),
        T2(ε2D[2, 2]), zero(T2), T2(ε33)
    ))
end

extract_sigma_2D(σ3D::SymmetricTensor{2,3,T}) where {T} = SymmetricTensor{2,2,T}((σ3D[1, 1], σ3D[2, 1], σ3D[2, 2]))

# --- 2. The reduction wrapper and its closures ---

"""
    Prescribed()

Out-of-plane closure that fixes the out-of-plane kinematic component instead of solving for it: `ε₃₃ = 0` for a [`SmallStrain`](@ref) model, `F̄₃₃ = 1` for a [`FiniteStrain`](@ref) one.
It is the closure behind [`PlaneStrain`](@ref).
"""
struct Prescribed end

"""
    ZeroOutOfPlaneStress(tol, maxiter)

Out-of-plane closure that solves the out-of-plane kinematic component from `σ₃₃ = 0` (small-strain) or `P̄₃₃ = 0` (finite-strain) by a local scalar Newton iteration.
It is the closure behind [`PlaneStress`](@ref); construct it through that wrapper, which validates `tol` and `maxiter`.
"""
struct ZeroOutOfPlaneStress
    tol::Float64
    maxiter::Int

    function ZeroOutOfPlaneStress(tol::Real, maxiter::Integer)
        isfinite(tol) && tol > 0 || throw(ArgumentError("PlaneStress tolerance must be positive and finite, got $tol"))
        maxiter > 0 || throw(ArgumentError("PlaneStress maxiter must be positive, got $maxiter"))
        return new(Float64(tol), Int(maxiter))
    end
end

"""
    Reduced(closure, model)

Drive a 3D material model through a 2D analysis by embedding the 2D strain measure in 3D, closing the out-of-plane component according to `closure`, and reducing the 3D stress and tangent back to 2D.

The strain measure follows [`kinematics`](@ref) of the wrapped model, and the closure decides what happens out of plane.
The two bundled closures have exported aliases and constructors, which is how the wrapper is normally written:

| alias                | closure                                     | out-of-plane condition |
|:---------------------|:--------------------------------------------|:-----------------------|
| [`PlaneStrain`](@ref) | [`Prescribed`](@ref)                        | `ε₃₃ = 0` / `F̄₃₃ = 1` |
| [`PlaneStress`](@ref) | [`ZeroOutOfPlaneStress`](@ref)              | `σ₃₃ = 0` / `P̄₃₃ = 0` |

`PlaneStrain{M}` and `PlaneStress{M}` are type aliases of `Reduced{C,M}` with the closure fixed, so they remain ordinary types for dispatch: a model may specialize on `PlaneStrain{MyModel}`.

[`is_linear`](@ref), [`kinematics`](@ref), [`tangent_symmetry`](@ref) and [`allocate_material_cache`](@ref) are forwarded from the wrapped model.
Wrapping an already-reduced material is rejected at construction.
"""
struct Reduced{C,M<:AbstractMaterial} <: AbstractMaterial
    closure::C
    model::M

    function Reduced(closure::C, model::M) where {C,M<:AbstractMaterial}
        model isa Reduced && throw(ArgumentError("$(typeof(model)) is already reduced to 2D: the dimensionality wrappers reduce a 3D material to 2D, so their argument must be a 3D model. Wrap the underlying 3D model directly."))
        return new{C,M}(closure, model)
    end
end

"""
    PlaneStrain(model)

Wrap a 3D material model for a 2D plane strain analysis, imposing `ε₃₃ = ε₁₃ = ε₂₃ = 0`.
Alias for [`Reduced`](@ref) with the [`Prescribed`](@ref) closure.

The wrapper embeds the 2D strain measure with `F̄₃₃ = 1` or `ε̄₃₃ = 0` depending on [`kinematics`](@ref), and restricts the 3D tangent to its in-plane part.
[`is_linear`](@ref) is forwarded, so  e.g. `PlaneStrain(Hooke(E, ν))` is preassembled into the static linear stiffness and reproduces [`Hooke2D`](@ref) bitwise.
"""
const PlaneStrain{M} = Reduced{Prescribed,M}

"""
    PlaneStress(model; tol=1e-10, maxiter=20)

Wrap a 3D material model for a 2D plane stress analysis, imposing `σ₃₃ = 0`.
Alias for [`Reduced`](@ref) with the [`ZeroOutOfPlaneStress`](@ref) closure.

A scalar Newton iteration solves the out-of-plane unknown locally at each quadrature point: `F̄₃₃` from `P̄₃₃ = 0` for a [`FiniteStrain`](@ref) model, `ε̄₃₃` from `σ̄₃₃ = 0` for a [`SmallStrain`](@ref) one.
The in-plane tangent follows by static condensation of that constraint.

For a linear small-strain model the constraint is affine, so the solve converges in one step and the condensed tangent is constant.
[`is_linear`](@ref) is forwarded in that case and `PlaneStress(Hooke(E, ν))` is preassembled, matching `Hooke2D(E, ν; plane_stress=true)`.
Condensing only `ε₃₃` or `F̄₃₃` (with zero out-of-plane shear) enforces zero out-of-plane shear stress only for materials symmetric about the `x₁–x₂` plane, such as isotropic or aligned orthotropic models.

### Keyword arguments

- `tol` – Residual tolerance on the out-of-plane stress, relative to the stress scale `max(norm(stress), 1)`
- `maxiter` – Maximum number of local Newton iterations
"""
const PlaneStress{M} = Reduced{ZeroOutOfPlaneStress,M}

PlaneStrain(model::AbstractMaterial) = Reduced(Prescribed(), model)

PlaneStress(model::AbstractMaterial; tol::Real=1e-10, maxiter::Integer=20) =
    Reduced(ZeroOutOfPlaneStress(tol, maxiter), model)

kinematics(r::Reduced) = kinematics(r.model)
# Safe to forward: the subtracted term D[ij,33]*D[33,kl]/D[33,33] is itself symmetric
# under (ij)<->(kl), so static condensation preserves major symmetry.
tangent_symmetry(r::Reduced) = tangent_symmetry(r.model)
allocate_material_cache(r::Reduced) = allocate_material_cache(r.model)

# A finite-strain plane stress cell can never be preassembled: its condensed tangent
# depends on F. Every other combination inherits the wrapped model's linearity.
is_linear(r::Reduced) = _closure_is_linear(r.closure, kinematics(r.model), r.model)
@inline _closure_is_linear(::ZeroOutOfPlaneStress, ::FiniteStrain, model) = false
@inline _closure_is_linear(closure, kin, model) = is_linear(model)

"""
    PlaneStressStateWrapper

State wrapper for a [`PlaneStress`](@ref) analysis.
It holds the wrapped material state together with the current and previous out-of-plane component, `F̄₃₃` for a [`FiniteStrain`](@ref) model and `ε̄₃₃` for a [`SmallStrain`](@ref) one.
The finite-strain local solve warm-starts from the previous value; the small-strain path records the current value so that stress output need not repeat the solve from scratch.
"""
mutable struct PlaneStressStateWrapper{S} <: AbstractMaterialState
    inner::S
    out33_current::Float64
    out33_previous::Float64
end

create_state(r::Reduced) = _closure_state(r.closure, kinematics(r.model), r.model)
@inline _closure_state(::ZeroOutOfPlaneStress, kin, model) =
    PlaneStressStateWrapper(create_state(model), _out33_init(kin), _out33_init(kin))
@inline _closure_state(closure, kin, model) = create_state(model)
@inline _out33_init(::FiniteStrain) = 1.0
@inline _out33_init(::SmallStrain) = 0.0

function update_state!(state::PlaneStressStateWrapper{S}) where S
    updated_inner = update_state!(state.inner)
    if updated_inner isa S
        state.inner = updated_inner
    end
    state.out33_previous = state.out33_current
    return nothing
end

function revert_state!(state::PlaneStressStateWrapper{S}) where S
    reverted_inner = revert_state!(state.inner)
    if reverted_inner isa S
        state.inner = reverted_inner
    end
    state.out33_current = state.out33_previous
    return nothing
end

function copy_state!(dest::PlaneStressStateWrapper{S}, src::PlaneStressStateWrapper{S}) where S
    copied_inner = copy_state!(dest.inner, src.inner)
    if copied_inner isa S
        dest.inner = copied_inner
    end
    dest.out33_current = src.out33_current
    dest.out33_previous = src.out33_previous
    return dest
end

# Store whichever form the wrapped model returned as its trial (see the material_response docstring)
@inline function _store_inner!(state::PlaneStressStateWrapper, new_inner)
    new_inner === state.inner && return nothing
    new_inner isa typeof(state.inner) ? (state.inner = new_inner) : set_trial!(state.inner, new_inner)
    return nothing
end

# --- 3. Small-strain reduction ---

"""
    _resolve_eps_3D(closure, model, ε2D, state, dt, cache) -> (σ3D, D3D, new_state, ε33)

Close the out-of-plane strain of a [`SmallStrain`](@ref) model and return its 3D response there.
[`Prescribed`](@ref) embeds `ε̄₃₃ = 0` directly; [`ZeroOutOfPlaneStress`](@ref) solves `σ₃₃(ε̄₃₃) = 0` by Newton iteration on the model's own `D[3,3,3,3]`, returning the converged `ε̄₃₃` as its fourth value and accepting an initial guess for it.
"""
function _resolve_eps_3D(::Prescribed, model, ε2D::SymmetricTensor{2,2,T}, state, dt, cache) where {T}
    σ3D, D3D, new_state = material_response(model, embed_eps_2D_to_3D(ε2D), state, dt, cache)
    return σ3D, D3D, new_state, zero(T)
end

function _resolve_eps_3D(closure::ZeroOutOfPlaneStress, model, ε2D::SymmetricTensor{2,2,T}, state, dt, cache, ε33_init=zero(T)) where {T}
    ε33 = T(ε33_init)
    isfinite(ε33) || throw(PlaneStressConvergenceError(:nonfinite_strain, ε33; iterations=0))
    local σ3D, D3D, new_state
    converged = false
    last_res = T(NaN)
    R = real(float(T))
    for iter in 1:closure.maxiter
        σ3D, D3D, new_state = material_response(model, embed_eps_2D_to_3D(ε2D, ε33), state, dt, cache)
        res = σ3D[3, 3]
        norm_σ = norm(σ3D)
        last_res = res
        if !isfinite(res) || !isfinite(norm_σ)
            throw(PlaneStressConvergenceError(:nonfinite_residual, ε33; residual=res, iterations=iter))
        end
        if abs(res) <= closure.tol * max(norm_σ, one(T))
            converged = true
            break
        end
        dσ33_dε33 = D3D[3, 3, 3, 3]
        norm_D = norm(D3D)
        if !isfinite(dσ33_dε33) || !isfinite(norm_D) || abs(dσ33_dε33) <= sqrt(eps(R)) * max(norm_D, one(R))
            throw(PlaneStressConvergenceError(:small_newton_derivative, dσ33_dε33; residual=res, iterations=iter))
        end
        step = res / dσ33_dε33
        isfinite(step) || throw(PlaneStressConvergenceError(:nonfinite_step, ε33; residual=res, iterations=iter))
        ε33 -= step
    end
    converged || throw(PlaneStressConvergenceError(:local_newton_nonconvergence, ε33; residual=last_res, iterations=closure.maxiter))
    return σ3D, D3D, new_state, ε33
end

# The 2D tangent takes its tensor type from the 3D input: symmetric stays symmetric
@inline _tangent_2D(::SymmetricTensor{4,3}, f::F) where {F} = SymmetricTensor{4,2}(f)
@inline _tangent_2D(::Tensor{4,3}, f::F) where {F} = Tensor{4,2}(f)

# The out-of-plane kinematic component is constrained rather than free, so the in-plane
# tangent is a plain restriction; it stays exact for a nonlinear algorithmic tangent.
restrict_tangent_2D(D::AbstractTensor{4,3}) = _tangent_2D(D, (i, j, k, l) -> D[i, j, k, l])

# Static condensation of the out-of-plane stress constraint σ₃₃ = 0 / P̄₃₃ = 0:
# D2D[i,j,k,l] = D[i,j,k,l] - D[i,j,3,3]*D[3,3,k,l] / D[3,3,3,3]
function condense_tangent_2D(D::AbstractTensor{4,3,T}) where {T}
    D3333 = D[3, 3, 3, 3]
    norm_D = norm(D)
    # Relative check: an absolute floor misses D3333 when it is tiny compared to norm(D)
    R = real(float(T))
    if !isfinite(D3333) || !isfinite(norm_D) || abs(D3333) <= sqrt(eps(R)) * max(norm_D, one(R))
        throw(PlaneStressConvergenceError(:singular_condensation, D3333))
    end
    return _tangent_2D(D, (i, j, k, l) -> D[i, j, k, l] - D[i, j, 3, 3] * D[3, 3, k, l] / D3333)
end

_reduce_D_2D(::Prescribed, D) = restrict_tangent_2D(D)
_reduce_D_2D(::ZeroOutOfPlaneStress, D) = condense_tangent_2D(D)

function material_response(r::Reduced, ε2D::SymmetricTensor{2,2}, state, dt, cache=nothing)
    σ3D, D3D, new_state, _ = _resolve_eps_3D(r.closure, r.model, ε2D, state, dt, cache)
    return extract_sigma_2D(σ3D), _reduce_D_2D(r.closure, D3D), new_state
end

# The solve still starts from ε̄₃₃ = 0, so the result stays independent of the Newton
# history; only the converged value is recorded, for stress output to warm-start from.
function material_response(r::PlaneStress{<:AbstractMaterial}, ε2D::SymmetricTensor{2,2}, state::PlaneStressStateWrapper, dt, cache=nothing)
    σ3D, D3D, new_inner, ε33 = _resolve_eps_3D(r.closure, r.model, ε2D, state.inner, dt, cache)
    state.out33_current = ε33
    _store_inner!(state, new_inner)
    return extract_sigma_2D(σ3D), condense_tangent_2D(D3D), state
end

# --- 4. Finite-strain reduction ---

material_response(r::PlaneStrain, F2D::Tensor{2,2}, state, dt, cache=nothing) =
    _reduce_plane_strain(tangent_source(r.model), r.model, F2D, state, dt, cache)

# F̄₃₃ is prescribed rather than free, so the in-plane tangent is a plain restriction of
# the model's own ∂P/∂F; no condensation term arises and no AD runs in the wrapper.
function _reduce_plane_strain(::typeof(material_response), model, F2D::Tensor{2,2}, state, dt, cache)
    P3D, dP3D, new_state = material_response(model, embed_F_2D_to_3D(F2D, 1.0), state, dt, cache)
    return extract_P_2D(Tensor{2,3}(P3D)), restrict_tangent_2D(dP3D), new_state
end

# Two calls on purpose: `gradient(..., :all)` is no faster and shifts results ~1e-13
function _reduce_plane_strain(::typeof(compute_PK1_3D), model, F2D::Tensor{2,2}, state, dt, cache)
    # Exact consistent tangent via AD through the 2D->3D embedding
    F3D = embed_F_2D_to_3D(F2D, 1.0)
    P2D = extract_P_2D(Tensor{2,3}(compute_PK1_3D(model, F3D, dt, state)))
    dP2D_dF2D = Tensors.gradient(F2D_ -> extract_P_2D(Tensor{2,3}(compute_PK1_3D(model, embed_F_2D_to_3D(F2D_, 1.0), dt, state))), F2D)

    # Update internal 3D state variables at converged F
    updated_state = update_state_from_3D!(state, model, F3D, dt)
    return P2D, dP2D_dF2D, (updated_state isa AbstractMaterialState ? updated_state : state)
end

material_response(r::PlaneStress, F2D::Tensor{2,2}, state::PlaneStressStateWrapper, dt, cache=nothing) =
    _reduce_plane_stress(tangent_source(r.model), r.closure, r.model, F2D, state, dt, cache)

function material_response(r::PlaneStress, F2D::Tensor{2,2}, state, dt, cache=nothing)
    wrapper = PlaneStressStateWrapper(state, 1.0, 1.0)
    P2D, dP2D, _ = _reduce_plane_stress(tangent_source(r.model), r.closure, r.model, F2D, wrapper, dt, cache)
    return P2D, dP2D, wrapper.inner
end

struct _PlaneStressTag end

function _condense_plane_stress_5dual(model, F2D::Tensor{2,2,T}, F33::T, dt, inner) where {T<:Real}
    o, z0 = one(T), zero(T)
    D = Tensors.Dual{_PlaneStressTag,T,5}
    f11 = Tensors.Dual{_PlaneStressTag}(F2D[1, 1], o, z0, z0, z0, z0)
    f21 = Tensors.Dual{_PlaneStressTag}(F2D[2, 1], z0, o, z0, z0, z0)
    f12 = Tensors.Dual{_PlaneStressTag}(F2D[1, 2], z0, z0, o, z0, z0)
    f22 = Tensors.Dual{_PlaneStressTag}(F2D[2, 2], z0, z0, z0, o, z0)
    f33 = Tensors.Dual{_PlaneStressTag}(F33, z0, z0, z0, z0, o)
    z = zero(f11)
    F3D_d = Tensor{2,3,D}((f11, f21, z, f12, f22, z, z, z, f33))
    P3D_d = Tensor{2,3}(compute_PK1_3D(model, F3D_d, dt, inner))
    p11, p21, p12, p22, p33 = P3D_d[1, 1], P3D_d[2, 1], P3D_d[1, 2], P3D_d[2, 2], P3D_d[3, 3]
    D3333 = Tensors.partials(p33, 5)
    norm_sq = zero(T)
    for p in (p11, p21, p12, p22, p33)
        for k in 1:5
            v = Tensors.partials(p, k)
            norm_sq += v * v
        end
    end
    R = real(float(T))
    norm_D = sqrt(norm_sq)
    if !isfinite(D3333) || !isfinite(norm_D) || abs(D3333) <= sqrt(eps(R)) * max(norm_D, one(R))
        throw(PlaneStressConvergenceError(:singular_condensation, D3333))
    end
    pidx(k, l) = k + 2 * (l - 1)
    P_ij(i, j) = i == 1 ? (j == 1 ? p11 : p12) : (j == 1 ? p21 : p22)
    return Tensor{4,2,T}((i, j, k, l) -> begin
        p = P_ij(i, j)
        idx = pidx(k, l)
        Tensors.partials(p, idx) - Tensors.partials(p, 5) * Tensors.partials(p33, idx) / D3333
    end)
end

@inline function _damped_positive_step(F33::Real, res::Real, dP33_dF33::Real, iter::Int)
    step = res / dP33_dF33
    isfinite(step) || throw(PlaneStressConvergenceError(:nonfinite_step, F33; residual=res, iterations=iter))
    F33_next = F33 - step
    # Keep F33 > 0 to avoid DomainError in log(J) models
    if !(F33_next > 0.0)
        F33_next = 0.5 * F33
    end
    (isfinite(F33_next) && F33_next > 0.0) ||
        throw(PlaneStressConvergenceError(:nonpositive_stretch, F33_next; residual=res, iterations=iter))
    return F33_next
end

# ∂P̄₃₃/∂F̄₃₃ is an entry of the tangent material_response already returned, so the local
# solve needs no AD either, and the condensation reuses the same tangent.
function _reduce_plane_stress(::typeof(material_response), closure, model, F2D::Tensor{2,2}, state::PlaneStressStateWrapper, dt, cache)
    F33 = state.out33_previous  # warm start from previous converged value
    (isfinite(F33) && F33 > 0.0) || throw(PlaneStressConvergenceError(:nonpositive_stretch, F33; iterations=0))
    converged = false
    last_res = NaN
    F3D = embed_F_2D_to_3D(F2D, F33)
    local P3D, dP3D, new_inner
    for iter in 1:closure.maxiter
        P3D, dP3D, new_inner = material_response(model, F3D, state.inner, dt, cache)
        res = P3D[3, 3]
        norm_P = norm(P3D)
        last_res = res
        (!isfinite(res) || !isfinite(norm_P)) &&
            throw(PlaneStressConvergenceError(:nonfinite_residual, F33; residual=res, iterations=iter))
        if abs(res) <= closure.tol * max(norm_P, 1.0)
            converged = true
            break
        end
        dP33_dF33 = dP3D[3, 3, 3, 3]
        norm_dP = norm(dP3D)
        if !isfinite(dP33_dF33) || !isfinite(norm_dP) || abs(dP33_dF33) <= sqrt(eps(Float64)) * max(norm_dP, 1.0)
            throw(PlaneStressConvergenceError(:small_newton_derivative, dP33_dF33; residual=res, iterations=iter))
        end
        F33 = _damped_positive_step(F33, res, dP33_dF33, iter)
        F3D = embed_F_2D_to_3D(F2D, F33)
    end
    converged || throw(PlaneStressConvergenceError(:local_newton_nonconvergence, F33; residual=last_res, iterations=closure.maxiter))
    state.out33_current = F33
    _store_inner!(state, new_inner)
    return extract_P_2D(Tensor{2,3}(P3D)), condense_tangent_2D(dP3D), state
end

function _reduce_plane_stress(::typeof(compute_PK1_3D), closure, model, F2D::Tensor{2,2}, state::PlaneStressStateWrapper, dt, cache)
    F33 = state.out33_previous  # warm start from previous converged value
    (isfinite(F33) && F33 > 0.0) || throw(PlaneStressConvergenceError(:nonpositive_stretch, F33; iterations=0))
    converged = false
    last_res = NaN
    F3D = embed_F_2D_to_3D(F2D, F33)
    P3D = zero(F3D)
    for iter in 1:closure.maxiter
        P3D = Tensor{2,3}(compute_PK1_3D(model, F3D, dt, state.inner))
        res = P3D[3, 3]
        norm_P = norm(P3D)
        last_res = res
        (!isfinite(res) || !isfinite(norm_P)) &&
            throw(PlaneStressConvergenceError(:nonfinite_residual, F33; residual=res, iterations=iter))
        # Relative to the stress scale, so tol means the same for a soft and a stiff material
        if abs(res) <= closure.tol * max(norm_P, 1.0)
            converged = true
            break
        end

        dP33_dF33 = Tensors.gradient(F33_ -> begin
                F3D_ = embed_F_2D_to_3D(F2D, F33_)
                Tensor{2,3}(compute_PK1_3D(model, F3D_, dt, state.inner))[3, 3]
            end, F33)
        if !isfinite(dP33_dF33) || abs(dP33_dF33) <= sqrt(eps(Float64)) * max(norm_P, 1.0)
            throw(PlaneStressConvergenceError(:small_newton_derivative, dP33_dF33; residual=res, iterations=iter))
        end
        F33 = _damped_positive_step(F33, res, dP33_dF33, iter)
        F3D = embed_F_2D_to_3D(F2D, F33)
    end
    converged || throw(PlaneStressConvergenceError(:local_newton_nonconvergence, F33; residual=last_res, iterations=closure.maxiter))
    state.out33_current = F33

    # Condensed tangent at the converged F33 (5 active components)
    P2D = extract_P_2D(P3D)
    dP2D_dF2D = _condense_plane_stress_5dual(model, F2D, F33, dt, state.inner)

    # Update internal 3D state variables at the converged F33
    updated_inner = update_state_from_3D!(state.inner, model, F3D, dt)
    if updated_inner isa typeof(state.inner)
        state.inner = updated_inner
    end

    return P2D, dP2D_dF2D, state
end

# --- 5. Stress output ---

@inline _embed_out33(::FiniteStrain, F2D, out33) = embed_F_2D_to_3D(F2D, out33)
@inline _embed_out33(::SmallStrain, ε2D, out33) = embed_eps_2D_to_3D(ε2D, out33)

# Solve σ₃₃(out33) = 0 via material_stress without mutating state.
function _resolve_out33_stress(kin::AbstractKinematics, closure::ZeroOutOfPlaneStress, model, strain2D, inner, dt, cache, out33_init::Real)
    positive = kin isa FiniteStrain
    x = if positive
        (isfinite(out33_init) && out33_init > 0.0) ? Float64(out33_init) : 1.0
    else
        isfinite(out33_init) ? Float64(out33_init) : 0.0
    end

    σ3D = material_stress(model, _embed_out33(kin, strain2D, x), inner, dt, cache)
    res = σ3D[3, 3]
    norm_σ = norm(σ3D)
    (!isfinite(res) || !isfinite(norm_σ)) &&
        throw(PlaneStressConvergenceError(:nonfinite_residual, x; residual=res, iterations=0))
    if abs(res) <= closure.tol * max(norm_σ, 1.0)
        return σ3D
    end

    has_prev = false
    x_prev = x
    res_prev = res
    rtol_eps = sqrt(eps(Float64))
    for iter in 1:closure.maxiter
        dg = NaN
        if has_prev && abs(x - x_prev) > rtol_eps * max(abs(x), 1.0)
            dg = (res - res_prev) / (x - x_prev)
        end
        if !isfinite(dg) || abs(dg) <= rtol_eps * max(norm_σ, 1.0)
            h = rtol_eps * max(abs(x), 1.0)
            σ_h = material_stress(model, _embed_out33(kin, strain2D, x + h), inner, dt, cache)
            dg = (σ_h[3, 3] - res) / h
        end
        if !isfinite(dg) || abs(dg) <= rtol_eps * max(norm_σ, 1.0)
            throw(PlaneStressConvergenceError(:small_newton_derivative, dg; residual=res, iterations=iter))
        end
        x_next = if positive
            _damped_positive_step(x, res, dg, iter)
        else
            step = res / dg
            isfinite(step) || throw(PlaneStressConvergenceError(:nonfinite_step, x; residual=res, iterations=iter))
            xn = x - step
            isfinite(xn) || throw(PlaneStressConvergenceError(:nonfinite_step, x; residual=res, iterations=iter))
            xn
        end

        x_prev = x
        res_prev = res
        has_prev = true
        x = x_next

        σ3D = material_stress(model, _embed_out33(kin, strain2D, x), inner, dt, cache)
        res = σ3D[3, 3]
        norm_σ = norm(σ3D)
        (!isfinite(res) || !isfinite(norm_σ)) &&
            throw(PlaneStressConvergenceError(:nonfinite_residual, x; residual=res, iterations=iter))
        if abs(res) <= closure.tol * max(norm_σ, 1.0)
            return σ3D
        end
    end
    throw(PlaneStressConvergenceError(:local_newton_nonconvergence, x; residual=res, iterations=closure.maxiter))
end

material_stress(r::PlaneStrain, ε2D::SymmetricTensor{2,2}, state, dt, cache=nothing) =
    extract_sigma_2D(material_stress(r.model, embed_eps_2D_to_3D(ε2D), state, dt, cache))

material_stress(r::PlaneStrain, F2D::Tensor{2,2}, state, dt, cache=nothing) =
    extract_P_2D(material_stress(r.model, embed_F_2D_to_3D(F2D, 1.0), state, dt, cache))

material_stress(r::PlaneStress, ε2D::SymmetricTensor{2,2}, state::PlaneStressStateWrapper, dt, cache=nothing) =
    extract_sigma_2D(_resolve_out33_stress(SmallStrain(), r.closure, r.model, ε2D, state.inner, dt, cache, state.out33_current))

material_stress(r::PlaneStress, ε2D::SymmetricTensor{2,2}, state, dt, cache=nothing) =
    extract_sigma_2D(_resolve_out33_stress(SmallStrain(), r.closure, r.model, ε2D, state, dt, cache, 0.0))

material_stress(r::PlaneStress, F2D::Tensor{2,2}, state::PlaneStressStateWrapper, dt, cache=nothing) =
    extract_P_2D(_resolve_out33_stress(FiniteStrain(), r.closure, r.model, F2D, state.inner, dt, cache, state.out33_current))

material_stress(r::PlaneStress, F2D::Tensor{2,2}, state, dt, cache=nothing) =
    extract_P_2D(_resolve_out33_stress(FiniteStrain(), r.closure, r.model, F2D, state, dt, cache, 1.0))
