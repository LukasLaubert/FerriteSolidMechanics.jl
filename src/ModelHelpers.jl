@inline function lame_parameters(E, nu)
    mu = 0.5 * E / (1 + nu)
    lambda = E * nu / ((1 + nu) * (1 - 2nu))
    return mu, lambda
end

@inline function assemble_pk1_tangent!(ke, re, P, dP_dF, cellvalues, qp, alpha_dOmega)
    n_basefuncs = getnbasefunctions(cellvalues)

    if re !== nothing && ke !== nothing
        @inbounds for i in 1:n_basefuncs
            grad_i = shape_gradient(cellvalues, qp, i)
            re[i] += (grad_i ⊡ P) * alpha_dOmega
            grad_i_dP_dF = grad_i ⊡ dP_dF
            for j in 1:n_basefuncs
                ke[i, j] += (grad_i_dP_dF ⊡ shape_gradient(cellvalues, qp, j)) * alpha_dOmega
            end
        end
    elseif re !== nothing
        @inbounds for i in 1:n_basefuncs
            re[i] += (shape_gradient(cellvalues, qp, i) ⊡ P) * alpha_dOmega
        end
    elseif ke !== nothing
        @inbounds for i in 1:n_basefuncs
            grad_i_dP_dF = shape_gradient(cellvalues, qp, i) ⊡ dP_dF
            for j in 1:n_basefuncs
                ke[i, j] += (grad_i_dP_dF ⊡ shape_gradient(cellvalues, qp, j)) * alpha_dOmega
            end
        end
    end

    return nothing
end

function _finite_strain_pk1_tangent end
function _second_piola end

@inline function _pk1_from_second_piola(F::Tensor{2,dim,T}, mp) where {dim,T}
    C = tdot(F)
    S = _second_piola(C, mp)
    return F ⋅ S
end

@inline function _pk1_tangent_from_second_piola(F::Tensor{2,dim,T}, mp) where {dim,T}
    C = tdot(F)
    S, dS_dC = constitutive_driver(C, mp)
    return _pk1_tangent_from_second_piola(F, S, dS_dC)
end

@inline function _pk1_tangent_from_second_piola(F::Tensor{2,dim,T}, S, dS_dC) where {dim,T}
    I = one(S)
    P = F ⋅ S
    dP_dF = otimesu(I, S) + 2 * otimesu(F, I) ⊡ dS_dC ⊡ otimesu(F', I)
    return P, dP_dF
end

# Tangent integration is selected by tangent_symmetry(mp): MajorSymmetric fills the
# lower triangle and mirrors it, Unsymmetric integrates every entry. The residual
# never touches D, so it shares one method.
@inline function _assemble_small_strain_qp!(::MajorSymmetric, ke::AbstractMatrix, re::AbstractVector, sigma, D, cellvalues, qp, alpha_dOmega, n_basefuncs::Int)
    @inbounds for i in 1:n_basefuncs
        delta_epsilon = shape_symmetric_gradient(cellvalues, qp, i)
        re[i] += (delta_epsilon ⊡ sigma) * alpha_dOmega
        delta_epsilon_D = delta_epsilon ⊡ D
        for j in 1:i
            ke[i, j] += (delta_epsilon_D ⊡ shape_symmetric_gradient(cellvalues, qp, j)) * alpha_dOmega
        end
    end
    return nothing
end

@inline function _assemble_small_strain_qp!(::Unsymmetric, ke::AbstractMatrix, re::AbstractVector, sigma, D, cellvalues, qp, alpha_dOmega, n_basefuncs::Int)
    @inbounds for i in 1:n_basefuncs
        delta_epsilon = shape_symmetric_gradient(cellvalues, qp, i)
        re[i] += (delta_epsilon ⊡ sigma) * alpha_dOmega
        delta_epsilon_D = delta_epsilon ⊡ D
        for j in 1:n_basefuncs
            ke[i, j] += (delta_epsilon_D ⊡ shape_symmetric_gradient(cellvalues, qp, j)) * alpha_dOmega
        end
    end
    return nothing
end

@inline function _assemble_small_strain_qp!(::AbstractTangentSymmetry, ::Nothing, re::AbstractVector, sigma, D, cellvalues, qp, alpha_dOmega, n_basefuncs::Int)
    @inbounds for i in 1:n_basefuncs
        delta_epsilon = shape_symmetric_gradient(cellvalues, qp, i)
        re[i] += (delta_epsilon ⊡ sigma) * alpha_dOmega
    end
    return nothing
end

@inline function _assemble_small_strain_qp!(::MajorSymmetric, ke::AbstractMatrix, ::Nothing, sigma, D, cellvalues, qp, alpha_dOmega, n_basefuncs::Int)
    @inbounds for i in 1:n_basefuncs
        delta_epsilon_D = shape_symmetric_gradient(cellvalues, qp, i) ⊡ D
        for j in 1:i
            ke[i, j] += (delta_epsilon_D ⊡ shape_symmetric_gradient(cellvalues, qp, j)) * alpha_dOmega
        end
    end
    return nothing
end

@inline function _assemble_small_strain_qp!(::Unsymmetric, ke::AbstractMatrix, ::Nothing, sigma, D, cellvalues, qp, alpha_dOmega, n_basefuncs::Int)
    @inbounds for i in 1:n_basefuncs
        delta_epsilon_D = shape_symmetric_gradient(cellvalues, qp, i) ⊡ D
        for j in 1:n_basefuncs
            ke[i, j] += (delta_epsilon_D ⊡ shape_symmetric_gradient(cellvalues, qp, j)) * alpha_dOmega
        end
    end
    return nothing
end

@inline function assemble_small_strain_tangent!(sym::MajorSymmetric, ke::AbstractMatrix, re, sigma, D, cellvalues, qp, alpha_dOmega, n_basefuncs::Int)
    _assemble_small_strain_qp!(sym, ke, re, sigma, D, cellvalues, qp, alpha_dOmega, n_basefuncs)
    _mirror_lower_triangle!(ke, n_basefuncs)
    return nothing
end

@inline function assemble_small_strain_tangent!(sym::AbstractTangentSymmetry, ke, re, sigma, D, cellvalues, qp, alpha_dOmega, n_basefuncs::Int)
    return _assemble_small_strain_qp!(sym, ke, re, sigma, D, cellvalues, qp, alpha_dOmega, n_basefuncs)
end

@inline function _mirror_lower_triangle!(ke, n_basefuncs::Int)
    @inbounds for i in 1:n_basefuncs, j in (i + 1):n_basefuncs
        ke[i, j] = ke[j, i]
    end
    return nothing
end

@inline function _compute_stress_qp(mp::AbstractMaterial, cellvalues, alphavalues, qp, u_local, state::Nothing, dt=0.0)
    return _compute_stress_qp(mp, cellvalues, alphavalues, qp, u_local, NoState(), dt)
end

#################################
# AbstractHyperelastic defaults #
#################################

kinematics(::AbstractHyperelastic) = FiniteStrain()

# AD defaults from the strain energy density Ψ(C, mp), following Ferrite.jl's
# hyperelasticity tutorial; models override with analytic expressions where available.
function constitutive_driver(C, mp::AbstractHyperelastic)
    ∂²Ψ∂C², ∂Ψ∂C = Tensors.hessian(y -> Ψ(y, mp), C, :all)
    return 2∂Ψ∂C, 2∂²Ψ∂C²
end

@inline _second_piola(C, mp::AbstractHyperelastic) = 2 * Tensors.gradient(y -> Ψ(y, mp), C)

@inline _finite_strain_pk1_tangent(F::Tensor{2,3}, mp::AbstractHyperelastic, dt) = _pk1_tangent_from_second_piola(F, mp)

function material_response(mp::AbstractHyperelastic, F::Tensor{2,3}, state, dt, cache=nothing)
    P, dP_dF = _finite_strain_pk1_tangent(F, mp, dt)
    return P, dP_dF, state
end

function material_stress(mp::AbstractHyperelastic, F::Tensor{2,3}, state, dt, cache=nothing)
    C = tdot(F)
    S = _second_piola(C, mp)
    return (F ⋅ S ⋅ F') / det(F)
end

# 2D wrapper interface shared by all hyperelastic materials
compute_PK1_3D(mp::AbstractHyperelastic, F::Tensor{2,3}, dt, state) = _pk1_from_second_piola(F, mp)
tangent_source(::AbstractHyperelastic) = compute_PK1_3D
update_state_from_3D!(state, mp::AbstractHyperelastic, F, dt) = nothing

############################################################
# Generic element routine (fallback for material_response) #
############################################################

# Per-QP state access: the assembler passes a Vector of QP states for
# nonlinear cells and a bare NoState() during linear preassembly. The witness
# pins the concrete state type so the per-QP loop dispatches statically (the
# assembler stores states as Vector{AbstractMaterialState}).
@inline _state_witness(states::AbstractVector) = isempty(states) ? NoState() : @inbounds(states[1])
@inline _state_witness(state) = state
@inline _qp_state(states::AbstractVector, qp::Int, ::Type{W}) where {W} = @inbounds states[qp]::W
@inline _qp_state(state, qp::Int, ::Type{W}) where {W} = state

# Store the trial result of material_response according to its form (see the
# material_response docstring): state itself -> nothing to do; replacement
# AbstractMaterialState -> replace the QP slot; snapshot -> set_trial!.
@inline function _store_trial!(states, state, new, qp::Int)
    new === state && return nothing
    if new isa AbstractMaterialState
        states isa AbstractVector && (@inbounds states[qp] = new)
    else
        set_trial!(state, new)
    end
    return nothing
end

function _assemble_element!(ke, re, states, mp::AbstractMaterial, cellvalues, alphavalues, u, dt)
    return _generic_element!(kinematics(mp), ke, re, states, _state_witness(states), mp, cellvalues, alphavalues, u, dt)
end

const _GENERIC_ASSEMBLE_ELEMENT_METHOD = which(_assemble_element!, Tuple{Any,Any,Any,AbstractMaterial,Any,Any,Any,Any})

function _generic_element!(::SmallStrain, ke, re, states, witness::W, mp, cv, av, u, dt, cache=allocate_material_cache(mp)) where {W}
    n_basefuncs = getnbasefunctions(cv)
    sym = tangent_symmetry(mp)
    for qp in 1:getnquadpoints(cv)
        α_dΩ = alpha_value(av, qp) * getdetJdV(cv, qp)
        state = _qp_state(states, qp, W)
        ε = (u === nothing) ? zero(shape_symmetric_gradient(cv, qp, 1)) : function_symmetric_gradient(cv, qp, u)
        σ, D, new = material_response(mp, ε, state, dt, cache)
        _store_trial!(states, state, new, qp)
        _assemble_small_strain_qp!(sym, ke, re, σ, D, cv, qp, α_dΩ, n_basefuncs)
    end
    sym isa MajorSymmetric && ke !== nothing && _mirror_lower_triangle!(ke, n_basefuncs)
    return nothing
end

function _generic_element!(::FiniteStrain, ke, re, states, witness::W, mp, cv, av, u, dt, cache=allocate_material_cache(mp)) where {W}
    for qp in 1:getnquadpoints(cv)
        α_dΩ = alpha_value(av, qp) * getdetJdV(cv, qp)
        state = _qp_state(states, qp, W)
        F = (u === nothing) ? one(shape_gradient(cv, qp, 1)) : deformation_gradient(cv, qp, u)
        P, dP_dF, new = material_response(mp, F, state, dt, cache)
        _store_trial!(states, state, new, qp)
        assemble_pk1_tangent!(ke, re, P, dP_dF, cv, qp, α_dΩ)
    end
    return nothing
end

# Default material_stress copies mutable states so material_response cannot mutate trial state.
# Models with expensive tangents or in-place trial writes should override material_stress.
@inline _nonmutating_state(state) = ismutable(state) ? deepcopy(state) : state

material_stress(mp::AbstractMaterial, strain, state, dt, cache=nothing) =
    _material_stress(kinematics(mp), mp, strain, state, dt, cache)
_material_stress(::SmallStrain, mp, ε, state, dt, cache) =
    material_response(mp, ε, _nonmutating_state(state), dt, cache)[1]
_material_stress(::FiniteStrain, mp, F, state, dt, cache) =
    _material_stress_finite_strain(tangent_source(mp), mp, F, state, dt, cache)

function _material_stress_finite_strain(::typeof(material_response), mp, F, state, dt, cache)
    P = material_response(mp, F, _nonmutating_state(state), dt, cache)[1]
    return (P ⋅ F') / det(F)
end

function _material_stress_finite_strain(::typeof(compute_PK1_3D), mp, F, state, dt, cache)
    P = Tensor{2,3}(compute_PK1_3D(mp, F, dt, _nonmutating_state(state)))
    return (P ⋅ F') / det(F)
end

# Last-resort stress fallback: extract the QP strain measure and hand it to
# material_stress. Models can get a cheap stress path by overriding
# material_stress rather than this cellvalues-level method.
function _compute_stress_qp(mp::AbstractMaterial, cellvalues, alphavalues, qp, u_local, state, dt=0.0)
    return _generic_stress_qp(kinematics(mp), mp, cellvalues, alphavalues, qp, u_local, state, dt)
end

const _GENERIC_COMPUTE_STRESS_QP_METHOD = which(_compute_stress_qp, Tuple{AbstractMaterial,Any,Any,Any,Any,Any,Any})

function _generic_stress_qp(::SmallStrain, mp, cv, av, qp, u_local, state, dt, cache=allocate_material_cache(mp))
    ε = function_symmetric_gradient(cv, qp, u_local)
    return material_stress(mp, ε, state, dt, cache)
end

function _generic_stress_qp(::FiniteStrain, mp, cv, av, qp, u_local, state, dt, cache=allocate_material_cache(mp))
    F = deformation_gradient(cv, qp, u_local)
    return material_stress(mp, F, state, dt, cache)
end

@inline function _assemble_dispatch_is_generic(mat::AbstractMaterial, cv, av)
    return which(_assemble_element!, Tuple{Matrix{Float64},Vector{Float64},Vector{AbstractMaterialState},typeof(mat),typeof(cv),typeof(av),Vector{Float64},Float64}) === _GENERIC_ASSEMBLE_ELEMENT_METHOD
end

@inline function _stress_dispatch_is_generic(mat::AbstractMaterial, cv, av, sample_state)
    return which(_compute_stress_qp, Tuple{typeof(mat),typeof(cv),typeof(av),Int,Vector{Float64},typeof(sample_state),Float64}) === _GENERIC_COMPUTE_STRESS_QP_METHOD
end

"""
    compute_qp_stress(mat, cellvalues, qp, u_local, state; dt=0.0, alphavalues=nothing)

Cauchy stress at quadrature point `qp` for the cell displacement `u_local`.

Single-point form of [`compute_stresses`](@ref): the strain measure comes from `cellvalues` at `qp`, the material evaluates `state` as-is without advancing history or committing state, and the result is scaled by `alpha_value(alphavalues, qp)` (`1.0` for the default `nothing`).

`cellvalues` must be reinitialized to the owning cell and `u_local` must hold that cell's degrees of freedom. `dt` is forwarded to the material routine for API consistency; leave the default for postprocessing.
"""
function compute_qp_stress(mat::AbstractMaterial, cellvalues, qp::Int, u_local, state; dt=0.0, alphavalues=nothing)
    return alpha_value(alphavalues, qp) * _compute_stress_qp(mat, cellvalues, alphavalues, qp, u_local, state, Float64(dt))
end

###################################################################
# Generic PlaneStrain/PlaneStress hooks (fallback via kinematics) #
###################################################################

# Reached when a material has no hand-written method
# both drive material_response with the strain measure the material declares
@inline _strain_from_3D(::SmallStrain, F) = symmetric(F - one(F))
@inline _strain_from_3D(::FiniteStrain, F) = F

compute_PK1_3D(mp::AbstractMaterial, F::Tensor{2,3}, dt, state) = _compute_PK1_3D(kinematics(mp), mp, F, dt, state)

function _compute_PK1_3D(::SmallStrain, mp, F::Tensor{2,3}, dt, state)
    σ, _, _ = material_response(mp, _strain_from_3D(SmallStrain(), F), state, dt, allocate_material_cache(mp))
    return det(F) * σ ⋅ inv(F)'
end

_compute_PK1_3D(::FiniteStrain, mp, F::Tensor{2,3}, dt, state) = material_response(mp, F, state, dt, allocate_material_cache(mp))[1]

update_state_from_3D!(state, mp::AbstractMaterial, F, dt) = _update_state_from_3D!(kinematics(mp), state, mp, F, dt)

# Stateless materials have no trial to store – skip the material_response call.
_update_state_from_3D!(::AbstractKinematics, state::NoState, mp, F, dt) = nothing

function _update_state_from_3D!(kin::AbstractKinematics, state, mp, F, dt)
    _, _, new = material_response(mp, _strain_from_3D(kin, F), state, dt, allocate_material_cache(mp))
    new === state && return nothing
    new isa AbstractMaterialState && return new
    set_trial!(state, new)
    return nothing
end