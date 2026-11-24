# Runtime solver configuration types, mirroring the enums of `diffsol-c` and
# `pydiffsol`.  The Rust facade validates the string spelling, so the mapping
# from a Julia value to a Rust value lives here in one place.

"""
    ScalarType

Floating-point type used inside the solver: `F32` or `F64`.  Solutions are
always returned as `Float64` arrays; an `F32` solver simply carries `Float32`
state internally.
"""
@enum ScalarType F64 F32

"""
    MatrixType

Matrix backend used by `diffsol`: `NalgebraDense`, `FaerDense` or `FaerSparse`.
"""
@enum MatrixType NalgebraDense FaerDense FaerSparse

"""
    LinearSolverType

Linear solver used by implicit methods: `Default` (the solver's own choice),
`Lu` or `Klu` (KLU requires a build with the `suitesparse` feature).
"""
@enum LinearSolverType Default Lu Klu

"""
    OdeSolverType

ODE solver method: `Bdf`, `Esdirk34`, `TrBdf2` or `Tsit45`.
"""
@enum OdeSolverType Bdf Esdirk34 TrBdf2 Tsit45

"""
    JitBackendType

DiffSL JIT backend: `Cranelift` or `Llvm`.  Only the backends compiled into
`deps/diffsol_jl` can be selected; see [`default_jit_backend`](@ref).
"""
@enum JitBackendType Cranelift Llvm

# -- Julia value -> Rust string ------------------------------------------------

_scalar_name(value::ScalarType) = value === F64 ? "f64" : "f32"

_matrix_name(value::MatrixType) = value === NalgebraDense ? "nalgebra_dense" :
                                 value === FaerDense ? "faer_dense" : "faer_sparse"

_linear_solver_name(value::LinearSolverType) = value === Default ? "default" :
                                               value === Lu ? "lu" : "klu"

_ode_solver_name(value::OdeSolverType) = value === Bdf ? "bdf" :
                                         value === Esdirk34 ? "esdirk34" :
                                         value === TrBdf2 ? "tr_bdf2" : "tsit45"

_jit_backend_name(value::JitBackendType) = value === Cranelift ? "cranelift" : "llvm"

# -- Rust string -> Julia value ------------------------------------------------

_scalar_from_name(name::AbstractString) = name == "f32" ? F32 : F64

_matrix_from_name(name::AbstractString) =
    name == "faer_dense" ? FaerDense : name == "faer_sparse" ? FaerSparse : NalgebraDense

_linear_solver_from_name(name::AbstractString) =
    name == "lu" ? Lu : name == "klu" ? Klu : Default

_ode_solver_from_name(name::AbstractString) =
    name == "esdirk34" ? Esdirk34 :
    name == "tr_bdf2" ? TrBdf2 : name == "tsit45" ? Tsit45 : Bdf

_jit_backend_from_name(name::AbstractString) = name == "llvm" ? Llvm : Cranelift
