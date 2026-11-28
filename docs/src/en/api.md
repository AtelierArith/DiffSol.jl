# API Reference

This page documents every public type, function, and property in `DiffSol.jl`.
Each section includes a runnable **MWE** assuming `using DiffSol` and the
following logistic model:

```julia
using DiffSol

const LOGISTIC = """
in { r = 1.0 }
k { 1.0 }
u { 0.1 }
F { r * u * (1.0 - u / k) }
"""
```

## Core Types

### `Ode`

```@docs
DiffSol.Ode
```

```julia
ode = DiffSol.Ode(LOGISTIC)

ode.nstates      # 1
ode.nparams      # 1
ode.nout         # 1
ode.scalar_type  # Float64
ode.jit_backend  # DiffSol.JitBackendType (typically DiffSol.Cranelift)
```

Constructor keyword arguments are `jit_backend`, `scalar_type`, `matrix_type`,
`linear_solver`, and `ode_solver`. `jit_backend`, `scalar_type`, and
`matrix_type` cannot be changed after construction.

#### Read-Only Properties

| Property | Type | Meaning |
| --- | --- | --- |
| `code` | `String` | DiffSL source |
| `matrix_type` | `MatrixType` | Matrix backend |
| `scalar_type` | `Type` | `Float64` or `Float32` |
| `jit_backend` | `JitBackendType` | JIT backend |
| `nstates` | `Int` | Number of states |
| `nparams` | `Int` | Number of parameters |
| `nout` | `Int` | Number of outputs (`nstates` if no `out`) |
| `options` | `SolverOptions` | Nonlinear solver options |
| `ic_options` | `ICOptions` | Initial-condition solver options |

#### Mutable Properties

| Property | Type | Default |
| --- | --- | --- |
| `rtol` | `Float64` | `1e-6` |
| `atol` | `Float64` | `1e-6` |
| `t0` | `Float64` | `0.0` |
| `h0` | `Float64` | `1.0` |
| `integrate_out` | `Bool` | `false` |
| `ode_solver` | `OdeSolverType` | `DiffSol.Bdf` |
| `linear_solver` | `LinearSolverType` | `DiffSol.Default` |
| `sens_rtol`, `sens_atol` | `Union{Nothing, Float64}` | `nothing` |
| `out_rtol`, `out_atol` | `Union{Nothing, Float64}` | `nothing` |
| `param_rtol`, `param_atol` | `Union{Nothing, Float64}` | `nothing` |

```julia
ode.rtol = 1e-8
ode.atol = 1e-9
ode.h0 = 0.01
ode.ode_solver = DiffSol.Esdirk34
ode.linear_solver = DiffSol.Lu

ode.sens_rtol = 1e-4
ode.sens_rtol = nothing   # clear override
```

Accessing unknown properties or writing read-only properties throws
`ArgumentError`.

### `Solution`

```@docs
DiffSol.Solution
```

```julia
solution = solve(ode, [2.0], 0.4)

ys, ts = solution.ys, solution.ts
size(ys)          # (1, nts)
ts[1], ts[end]    # (0.0, 0.4)
solution.nts      # length(ts)
solution.nsens    # 0 (no sensitivities for plain solve)
```

The row count of `ys` is `nout` (which equals `nstates` when no `out` block is
present). Each property access copies data out of Rust, so bind `ys` and `ts`
to local variables if used multiple times.

## Solving

### `solve`

```@docs
solve
```

```julia
ode = DiffSol.Ode(LOGISTIC)

solution = solve(ode, [2.0], 0.4)       # r = 2, up to t = 0.4
solution.ys[1, end]                     # ≈ 0.19825686919708235
solution.ts[end]                        # 0.4
```

Pass `Float64[]` for parameter-free models.

### `solve_dense`

```@docs
DiffSol.solve_dense
```

```julia
t_eval = 0.0:0.1:0.4
dense = DiffSol.solve_dense(ode, [2.0], t_eval)

dense.ts ≈ collect(t_eval)   # true
size(dense.ys)               # (1, 5)
```

### Forward Sensitivities

The sensitivity and adjoint examples below use a logistic model with an `out_i`
block:

```julia
const SENS_CODE = """
in_i { r = 1 }
u_i { y = 0.1 }
dudt_i { dydt = 0 }
F_i { (r * y) * (1 - y) }
out_i { y }
"""

sens_ode = DiffSol.Ode(SENS_CODE)
```

```@docs
DiffSol.solve_fwd_sens
```

```julia
if DiffSol.sensitivities_supported()
    t_eval = 0.0:0.1:0.5
    sens_solution = DiffSol.solve_fwd_sens(sens_ode, [2.0], t_eval)

    sens_solution.nsens          # 1 (number of parameters)
    size(sens_solution.sens[1])  # (nout, nts)
end
```

Throws [`DiffSolError`](@ref) in Cranelift-only builds.

### Continuous Adjoint

```@docs
DiffSol.solve_continuous_adjoint
```

```julia
if DiffSol.sensitivities_supported()
    integral, gradient = DiffSol.solve_continuous_adjoint(sens_ode, [2.0], 1.0)

    length(integral)   # nout
    size(gradient)     # (nparams, nout)
end
```

### Discrete Adjoint

```@docs
DiffSol.solve_adjoint_fwd
DiffSol.solve_adjoint_bkwd
```

```julia
if DiffSol.sensitivities_supported()
    forward = DiffSol.solve_adjoint_fwd(sens_ode, [2.0], 0.0:0.1:0.5)
    forward.has_adjoint_checkpoint   # true

    dgdu = zeros(forward.nstates, forward.nts)
    dgdu[:, end] .= 1.0

    gradient = DiffSol.solve_adjoint_bkwd(sens_ode, forward, dgdu)
    length(gradient)                 # nparams
end
```

`dgdu` must have size `nout × nts` (otherwise `DimensionMismatch`). Passing a
`Solution` not produced by `solve_adjoint_fwd` throws [`DiffSolError`](@ref).

## Equation Evaluation

```@docs
DiffSol.y0
DiffSol.rhs
DiffSol.rhs_jac_mul
DiffSol.has_stop
```

```julia
ode = DiffSol.Ode(LOGISTIC)
params = [1.0]

DiffSol.y0(ode, params)                               # [0.1]
DiffSol.rhs(ode, params, 0.0, [0.25])                 # [0.1875]
DiffSol.rhs_jac_mul(ode, params, 0.0, [0.25], [3.0])  # [1.5]
DiffSol.has_stop(ode)                                 # false
```

`rhs_jac_mul` computes $Jv$ without explicitly forming the Jacobian $J$.

## Options

### `SolverOptions`

```@docs
DiffSol.SolverOptions
```

```julia
ode = DiffSol.Ode(LOGISTIC)

ode.options.max_nonlinear_solver_iterations = 20
ode.options.min_timestep = 1e-12

ode.options.max_nonlinear_solver_iterations   # 20
```

### `ICOptions`

```@docs
DiffSol.ICOptions
```

```julia
ode.ic_options.max_newton_iterations = 8
ode.ic_options.use_linesearch          # Bool
```

`ode.options` and `ode.ic_options` are handles referencing the same underlying
`Ode` settings.

## Configuration Enums

```@docs
DiffSol.MatrixType
DiffSol.LinearSolverType
DiffSol.OdeSolverType
DiffSol.JitBackendType
```

### `MatrixType`

| Value | Meaning |
| --- | --- |
| `DiffSol.NalgebraDense` | `nalgebra` dense matrix (default) |
| `DiffSol.FaerDense` | `faer` dense matrix |
| `DiffSol.FaerSparse` | `faer` sparse matrix |

### `LinearSolverType`

| Value | Meaning |
| --- | --- |
| `DiffSol.Default` | Default solver for the matrix type (typically LU) |
| `DiffSol.Lu` | LU factorization |
| `DiffSol.Klu` | KLU sparse direct solver (requires `suitesparse` feature) |

### `OdeSolverType`

| Value | Meaning |
| --- | --- |
| `DiffSol.Bdf` | Variable-order BDF (stiff problems & DAEs, default) |
| `DiffSol.Esdirk34` | ESDIRK 3/4 (moderately stiff problems) |
| `DiffSol.TrBdf2` | TR-BDF2 (moderately stiff problems) |
| `DiffSol.Tsit45` | Tsitouras 4/5 explicit Runge-Kutta (non-stiff problems) |

### `JitBackendType`

| Value | Meaning |
| --- | --- |
| `DiffSol.Cranelift` | Pure-Rust JIT backend (default) |
| `DiffSol.Llvm` | LLVM JIT backend (required for sensitivities, adjoints, serialization) |

```julia
ode = DiffSol.Ode(LOGISTIC;
    matrix_type = DiffSol.FaerDense,
    linear_solver = DiffSol.Lu,
    ode_solver = DiffSol.Esdirk34,
)

ode.matrix_type    # DiffSol.FaerDense
ode.linear_solver  # DiffSol.Lu
ode.ode_solver     # DiffSol.Esdirk34
```

## Copying and Serialization

`copy` returns a second handle sharing the same Rust solver (matching
`pydiffsol`'s `copy.copy`). `deepcopy` creates an independent copy via
serialization and requires an LLVM build.

```@docs
Base.copy(::DiffSol.Ode)
Base.deepcopy_internal(::DiffSol.Ode, ::IdDict)
```

```julia
shallow = copy(ode)
shallow.rtol = 1e-5
ode.rtol    # 1e-5 (shared solver)

if DiffSol.serialization_supported()
    independent = deepcopy(ode)
    independent.rtol = 1e-3
    ode.rtol    # still 1e-5

    state = DiffSol.to_json(ode)
    restored = DiffSol.from_json(state)
    restored.code == ode.code   # true
end
```

```@docs
DiffSol.to_json
DiffSol.from_json
```

In Cranelift-only builds, `deepcopy`, `to_json`, and `from_json` throw
[`DiffSolError`](@ref).

## Errors

```@docs
DiffSolError
```

```julia
try
    DiffSol.Ode("not difsl")
catch err
    err isa DiffSolError   # true
end

ode = DiffSol.Ode(LOGISTIC)

try
    solve(ode, Float64[], 0.4)   # missing parameter
catch err
    err isa DiffSolError         # true
end
```

## Version and Capability Queries

```@docs
DiffSol.versioninfo
DiffSol.diffsol_c_version
DiffSol.diffsol_version
DiffSol.diffsl_version
DiffSol.default_jit_backend
DiffSol.is_klu_available
DiffSol.is_sens_available
DiffSol.sensitivities_supported
DiffSol.serialization_supported
```

```julia
DiffSol.versioninfo()
DiffSol.diffsol_version()
DiffSol.default_jit_backend()

DiffSol.is_klu_available()
DiffSol.sensitivities_supported()
DiffSol.serialization_supported()
```

`is_sens_available()` reports platform support, whereas
`sensitivities_supported()` also accounts for the active JIT backend.
