# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.2.1] - 2026-11-09

### Added

- `compute_qp_stress(mat, cv, qp, u_local, state; dt=0.0, alphavalues=nothing)` evaluates the single quadrature point stress path of `compute_stresses` without an assembler.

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

[Unreleased]: https://github.com/LukasLaubert/FerriteSolidMechanics.jl/compare/v0.2.1...HEAD
[0.2.1]: https://github.com/LukasLaubert/FerriteSolidMechanics.jl/compare/v0.2.0...v0.2.1
[0.2.0]: https://github.com/LukasLaubert/FerriteSolidMechanics.jl/compare/v0.1.0...v0.2.0
[0.1.0]: https://github.com/LukasLaubert/FerriteSolidMechanics.jl/releases/tag/v0.1.0