# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.2.3] - 2026-12-30

### Fixed

- `VEVP_MOAMMM` and `Experimental.VEVP_MOAMMM_VarsN` now freeze Perzyna viscoplastic flow when `dt <= 0` instead of collapsing onto the rate-independent yield surface, and evaluate `material_stress` directly from the current state without mutating history or dropping viscous overstress in 3D, `PlaneStrain`, and `PlaneStress`.
- `VEVP_MOAMMM` and `Experimental.VEVP_MOAMMM_VarsN` now solve the local plastic multiplier with a bracketed Newton and bisection solver using implicit differentiation for AD tangents, fixing convergence failures under combined compression and shear, and guard `sqrt(0)` in the trial deviatoric norm so purely isotropic states return finite tangents.
- Experimental `VEPD_Detrez2010` variants and `VEVP_Zhao2021_AD_Simplified` now evaluate `material_stress` from the current state without evolving history, and `create_state` no longer aliases `current_Cv` and `previous_Cv`.

## [0.2.2] - 2026-12-16

### Fixed

- `distributed_solve` now forwards `comm` (via `MPI.API.MPI_Comm_c2f`) to `MUMPS.Mumps` instead of defaulting to `MPI.COMM_WORLD`, fixing a deadlock when solving on a sub-communicator, and rejects `MPI.COMM_NULL` with an `ArgumentError`.

### Changed

- `distributed_solve` now associates `K` and `residual` and evaluates its `verify_rtol` backward-error check on rank 0 of `comm` only (`ICNTL(18) = 0`), broadcasting the verification result across `comm` and avoiding a redundant `deepcopy(K)`. Non-root ranks may pass `nothing` for `K` and/or `residual` while existing replicated callers remain supported. Bumped `[compat]` to `MPI = "0.20.19"` and `MUMPS = "1.4.2"`.

## [0.2.1] - 2026-12-02

### Added

- `compute_qp_stress(mat, cv, qp, u_local, state; dt=0.0, alphavalues=nothing)` evaluates the single quadrature point stress path of `compute_stresses` without an assembler.

### Fixed

- `copy_state!` now handles immutable `AbstractArray` subtypes (`Tensor`, `UnitRange`, views), `const` fields on mutable structs, abstract or `Union` fields whose values differ in type, mutable elements inside `Tuple`s (without aliasing), `AbstractDict`s, `#undef` fields, and offset array indices.
- Finite-strain `PlaneStress` now damps local Newton steps that would drive `F̄₃₃ <= 0` and checks for non-finite residuals, derivatives, and steps. Models with `log(J)` terms now raise a recoverable `PlaneStressConvergenceError` under extreme tension instead of an unrecoverable `DomainError` or an inverted `F̄₃₃ < 0` branch.
- `ZeroOutOfPlaneStress` validates `tol` and `maxiter` in its constructor, and `material_response` for finite-strain `PlaneStress` now accepts bare inner states such as `NoState()`.
- `compute_stresses` and `compute_qp_stress` for wrapped `PlaneStrain` and `PlaneStress` materials now evaluate `material_stress` directly and solve `σ̄₃₃ = 0` for finite-strain `PlaneStress` warm-started from `out33_current`. Previously, finite-strain `PlaneStress` reused stale `out33_current` values, and both finite-strain wrappers called `compute_PK1_3D` with `dt`, which re-evolved viscous states when `dt > 0`.
- The default `material_stress` fallback now evaluates `material_response` on a copy of mutable states, so calling `compute_stresses` before `update_states!` cannot overwrite converged trial states.
- `distributed_solve` now synchronizes its `verify_rtol` backward-error check across `comm`, preventing an MPI deadlock when a borderline residual fails on only a subset of ranks.
- `LoadHandler` now probes facet loads at the first facet's first quadrature point with its outward normal `getnormal` instead of passing a vertex coordinate as `n`. `close!` now builds all new load entries before committing them, leaving the handler unchanged if a load fails validation.
- `LoadHandler` now validates `thickness`, `quadrature_order`, and user-passed facet, node, and cell collections (deduplicating and bounds-checking indices). `NodalForce` rejects non-nodal interpolations and inconsistent node-to-DOF mappings.
- `TimeStepController` now marks its configuration fields (`dt_min`, `dt_max`, `shrink`, `grow`, `max_rejections`) as `const`, guards step-size underflow (`:dt_underflow`) and overflow to `Inf`, and reports consistent `rejections` counts across all exhaustion errors.
- `recommended_blas_threads`, `estimated_replicated_memory_gb`, and `recommended_solve_settings` now validate their inputs. The docstrings now document that `recommended_blas_threads` is MPI-collective on 3D grids when `ranks_per_node` is omitted, and match the implementation's `cld` rank counts.
- `FromMaterialModelsBase` now fails immediately in `create_state` and `create_assembler` when `MaterialModelsBase` is not loaded, copies mutable inner states safely on `update_state!` and `revert_state!`, and provides a `material_stress` method.
- `GenericMaterialAssembler` now validates displacement vector lengths, `thickness`, `quadrature_order`, empty `SubDofHandler`s, and cellset names, copies `quadrature_order::Vector{Int}`, accepts any `AbstractDict{<:AbstractString,<:AbstractMaterial}`, normalizes `dt` to `Float64`, synchronizes linear preassembly errors across MPI ranks, and recognizes `CapturedException` in `try_stiffness_matrix`.

### Changed

- `GenericMaterialAssembler` now assembles directly into its per-cell buffers using task-local displacement and coordinate scratch arrays (`getcoordinates!`), reuses one `allocate_material_cache` per `(workspace, material)`, validates `reinit!(av, cellid)` once at construction, and uses per-cell function barriers in `compute_stresses`, `update_states!`, and `revert_states!`.
- Small-strain generic element assembly mirrors the symmetric stiffness lower triangle once per element after the quadrature loop.
- `AbstractHyperelastic`, `J2Plasticity`, `PlaneStrain`, and `PlaneStress` now implement `material_stress` directly, avoiding tangent computation during stress postprocessing.
- Finite-strain `PlaneStress` with `tangent_source == compute_PK1_3D` now differentiates only the 5 active deformation-gradient components `(F₁₁, F₂₁, F₁₂, F₂₂, F₃₃)` instead of all 9.

## [0.2.0] - 2026-08-28

### Changed

- **Breaking.** `PlaneStrain` and `PlaneStress` now follow the strain measure of the model they wrap instead of hard-coding `FiniteStrain` kinematics and `is_linear == false`. A wrapped `SmallStrain` model is driven by `ε`, as it would be in a 3D analysis of the same model, and stays geometrically linear; results differ from the previous total Lagrangian path at order `‖∇u‖`. Affects `Hooke`, `J2Plasticity` and `FromMaterialModelsBase(...; kinematics=SmallStrain())`.
- **Breaking.** Finite-strain material models are reduced through [`material_response`](@ref) by default instead of by differentiating `compute_PK1_3D`. An external model with a hand-written `compute_PK1_3D` hook keeps it by declaring `tangent_source(::MyModel) = compute_PK1_3D`; bundled models are unaffected.
- **Breaking.** A model wrapped by `PlaneStrain`/`PlaneStress` must declare `kinematics`, which selects the reduction path.
- **Breaking.** The `PlaneStressStateWrapper` fields `F33_current`/`F33_previous` are renamed to `out33_current`/`out33_previous`.
- Linear `PlaneStrain`/`PlaneStress` materials are preassembled once instead of being re-evaluated per Newton iteration. `PlaneStrain(Hooke(E, ν))` now reproduces `Hooke2D(E, ν)` exactly, and `PlaneStress(Hooke(E, ν))` reproduces `Hooke2D(E, ν; plane_stress=true)` to rounding.
- `PlaneStrain(Ogden(...))` and `PlaneStress(Ogden(...))` lost their own wrapper methods and use the generic reduction; results are unchanged.
- Documentation: The wrappers guide and the developer guide's wrapper hooks section document the new reduction paths.

### Added

- `Reduced(closure, model)` is the single dimension reduction mechanism behind `PlaneStrain{M}` and `PlaneStress{M}`, which remain ordinary types for dispatch.
- `compute_PK1_3D` and `update_state_from_3D!` are optional for every material model: a finite-strain model implementing `kinematics` and `material_response` is wrappable as it stands, including via `FromMaterialModelsBase(...; kinematics=FiniteStrain())`.
- `tangent_source(material)` selects whether a finite-strain reduction takes stress and tangent from `material_response` (default) or `compute_PK1_3D` to differentiate a hand-written hook instead.
- `PlaneStress` of a `SmallStrain` model solves `σ̄₃₃ = 0` without automatic differentiation, starting from `ε̄₃₃ = 0` and recording the converged value for `compute_stresses` to warm-start from.
- Wrapping an already-reduced material raises an `ArgumentError` at construction.

### Fixed

- Documentation, wrappers guide: the extension points `compute_PK1_3D` and `update_state_from_3D!` are optional hooks for all models (used only when `tangent_source == compute_PK1_3D`; `SmallStrain` path never uses them) – default reduction is via `material_response`.
- Documentation, Ogden page: removed the nonexisting `tangent` keyword.

## [0.1.0] - 2026-08-09

### Added

- Material catalogue: `Hooke` and `Hooke2D` (linear elastic), `NeoHooke`, `ArrudaBoyce`, `MooneyRivlin` and `Ogden` (hyperelastic), `J2Plasticity`, `VEPD_Detrez2010` (viscoelastic-plastic with damage), `VEVP_Zhao2021_AD` and `VEVP_Zhao2021_AT` (automatic differentiation and analytic tangent), and `VEVP_MOAMMM` (viscoelastic-viscoplastic with tension-compression asymmetric isotropic and kinematic hardening).
- `GenericMaterialAssembler`, built by `create_assembler` from a single material model or a dict mapping cellset names to material models, for 2D and 3D grids with mixed element types. `stiffness_matrix` evaluates elements across Julia threads and reduces the global tangent and internal force across the ranks of `MPI.COMM_WORLD`. Cells whose material reports `is_linear` are assembled once and reused. Further entry points are `compute_forces`, `compute_stresses`, `update_states!` and `revert_states!`, which separate trial writes during assembly from the commit after a converged Newton step.
- Quadrature point constitutive interface: `material_response` returns stress, tangent and new state for a strain measure selected by `kinematics` (`SmallStrain` or `FiniteStrain`). History is managed by `create_state`, `update_state!`, `revert_state!` and `copy_state!`, with `NoState` for stateless models. A subtype of `AbstractHyperelastic` needs only the strain energy density `Ψ(C, material)`. `_assemble_element!` overrides the interface at element level, and `_compute_stress_qp` at quadrature point level for postprocessing.
- `PlaneStrain` and `PlaneStress` wrappers, which run a 3D material in a 2D analysis. `PlaneStress` solves for the out-of-plane stretch at every quadrature point.
- `TimeStepController` with `accept_step!` and `reject_step!` for adaptive step sizes. `try_stiffness_matrix` reports a `LocalAssemblyFailure` raised inside a local material update as a failed step instead of throwing, and synchronizes that failure across MPI ranks.
- `distributed_solve`, which splits one factorization of the global system across MPI ranks. Provided by the MUMPS package extension and available on Unix.
- `LoadHandler` with the load types `BodyForce`, `Traction`, `Pressure` and `NodalForce`. `external_forces!` assembles the external force vector for a given load factor or time.
- `FromMaterialModelsBase`, which runs a material written for MaterialModelsBase.jl or MechanicalMaterialModels.jl through the same assembly path as a bundled model. Provided by the MaterialModelsBase package extension.

[Unreleased]: https://github.com/LukasLaubert/FerriteSolidMechanics.jl/compare/v0.2.3...HEAD
[0.2.3]: https://github.com/LukasLaubert/FerriteSolidMechanics.jl/compare/v0.2.2...v0.2.3
[0.2.2]: https://github.com/LukasLaubert/FerriteSolidMechanics.jl/compare/v0.2.1...v0.2.2
[0.2.1]: https://github.com/LukasLaubert/FerriteSolidMechanics.jl/compare/v0.2.0...v0.2.1
[0.2.0]: https://github.com/LukasLaubert/FerriteSolidMechanics.jl/compare/v0.1.0...v0.2.0
[0.1.0]: https://github.com/LukasLaubert/FerriteSolidMechanics.jl/releases/tag/v0.1.0