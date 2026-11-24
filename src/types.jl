# Runtime solver configuration types, mirroring the enums of `diffsol-c` and
# `pydiffsol`. The scalar type is the `Ode{T}` type parameter (a Julia type);
# the remaining choices are enums here. The Rust facade validates the string
# spelling, so the mapping from a Julia value to a Rust value lives in one
# place.

# The solver's floating-point type is a Julia type parameter, not an enum:
# `Ode{Float64}` and `Ode{Float32}` (and the matching `Solution{T}`). diffsol-c
# supports exactly those two scalar types.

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

_scalar_name(::Type{Float64}) = "f64"
_scalar_name(::Type{Float32}) = "f32"

_matrix_name(value::MatrixType) = value === NalgebraDense ? "nalgebra_dense" :
                                 value === FaerDense ? "faer_dense" : "faer_sparse"

_linear_solver_name(value::LinearSolverType) = value === Default ? "default" :
                                               value === Lu ? "lu" : "klu"

_ode_solver_name(value::OdeSolverType) = value === Bdf ? "bdf" :
                                         value === Esdirk34 ? "esdirk34" :
                                         value === TrBdf2 ? "tr_bdf2" : "tsit45"

_jit_backend_name(value::JitBackendType) = value === Cranelift ? "cranelift" : "llvm"

# -- Rust string -> Julia value ------------------------------------------------

_scalar_from_name(name::AbstractString) = name == "f32" ? Float32 : Float64

_matrix_from_name(name::AbstractString) =
    name == "faer_dense" ? FaerDense : name == "faer_sparse" ? FaerSparse : NalgebraDense

_linear_solver_from_name(name::AbstractString) =
    name == "lu" ? Lu : name == "klu" ? Klu : Default

_ode_solver_from_name(name::AbstractString) =
    name == "esdirk34" ? Esdirk34 :
    name == "tr_bdf2" ? TrBdf2 : name == "tsit45" ? Tsit45 : Bdf

_jit_backend_from_name(name::AbstractString) = name == "llvm" ? Llvm : Cranelift
