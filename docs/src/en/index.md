# DiffSol.jl (English)

**DiffSol.jl** provides Julia bindings to
[diffsol](https://github.com/martinjrobins/diffsol), a high-performance Rust
library for solving ordinary differential equations (ODEs) and semi-explicit
differential algebraic equations (DAEs). Equations are written in
[DiffSL](https://martinjrobins.github.io/diffsl/), a small domain-specific
language that uses automatic differentiation for Jacobians and JIT compilation
(Cranelift or LLVM) to generate native machine code at runtime. The API closely
follows [pydiffsol](https://pydiffsol.readthedocs.io/en/latest/) so that
Python and Julia users can move seamlessly between the two.

The target problem has the form

```math
M \frac{dy}{dt} = f(t, y, p)
```

where $M$ is a (possibly singular, optional) mass matrix, $y$ is the state
vector, $t$ is time, and $p$ is the parameter vector. When $M$ is omitted it
defaults to the identity matrix. Semi-explicit DAEs are written directly via
DiffSL's `M_i` block for $M \dot{y}$.

## 30-Second MWE

Integrate the logistic equation

```math
\frac{du}{dt} = r u \left(1 - \frac{u}{k}\right), \qquad u(0)=0.1
```

with $r = 2$ up to $t = 0.4$:

```julia
using DiffSol

ode = DiffSol.Ode("""
in { r = 1.0 }
k { 1.0 }
u { 0.1 }
F { r * u * (1.0 - u / k) }
""")

solution = solve(ode, [2.0], 0.4)   # parameters [r], solve up to t = 0.4
solution.ys                          # 1 × nts matrix
solution.ts                          # vector of output times
```

```julia-repl
julia> size(solution.ys)
(1, 33)

julia> solution.ys[1, end]
0.19825686919708235
```

The length of `solution.ts` is chosen adaptively by the solver to satisfy the
error tolerances. To evaluate the solution at specific output times, use
[`DiffSol.solve_dense`](@ref).

## Key Features

- ODE and semi-explicit DAE specification in DiffSL (mass matrices,
  `stop`/`reset` discrete events, and `out` output equations)
- Four ODE/DAE solvers: BDF, ESDIRK34, TR-BDF2, and TSIT45
- Dense and sparse matrix backends via `nalgebra` and `faer`
- LU and KLU (with SuiteSparse enabled) linear solvers
- `Float64` and `Float32` scalar types
- Forward sensitivities, continuous adjoint, and discrete adjoint (LLVM build)
- JSON serialization and deserialization of problems (LLVM build)
- Near 1-to-1 API parity with `pydiffsol`

## Documentation Structure

- [Installation](installation.md): build setup and optional features (LLVM, KLU)
- [Tutorial](tutorial.md): step-by-step introduction from a minimal example
- [Usage](usage.md): DiffSL basics, configuration, tolerances, initialization, solving, and serialization
- [Modelling & Examples](examples.md): first-order ODEs, higher-order ODEs, discrete events, hybrid ODEs, DAEs, and PDEs (ported from [Modelling with Diffsol](https://martinjrobins.github.io/diffsol/) and [pydiffsol](https://pydiffsol.readthedocs.io/en/latest/))
- [Sensitivity Analysis & Fitting](sensitivity.md): forward sensitivities, continuous & discrete adjoints, parameter fitting, and Neural ODEs
- [Performance & Benchmarks](performance.md): stiff vs non-stiff, events & multistep solvers, CPU parallel ensembles, and benchmarks
- [API Reference](api.md): types, functions, properties, docstrings, and MWEs
- [Comparison with pydiffsol](pydiffsol.md): API mapping and differences from Python

## Version Information

```julia-repl
julia> DiffSol.versioninfo()
DiffSol.jl 0.1.0
  facade crate:    0.1.0
  diffsol-c:       0.5.2
  diffsol:         0.16.2
  diffsl:          0.12.6
  JIT backend:     cranelift
  KLU available:   false
  sensitivities:   false
  serialization:   false
```

Actual values depend on the resolved dependencies. `using DiffSol` exports only
`Ode`, `Solution`, `solve`, and `DiffSolError`; everything else is accessed
with the `DiffSol.` prefix (e.g., `DiffSol.Bdf`, `DiffSol.solve_dense`).
