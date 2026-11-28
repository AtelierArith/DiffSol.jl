# Comparison with pydiffsol

`DiffSol.jl` ports the design of
[pydiffsol](https://pydiffsol.readthedocs.io/en/latest/) (the official Python
bindings for `diffsol`) directly to Julia. This page maps the Python API to its
Julia counterpart and highlights the key differences.

## Side-by-Side Example

`pydiffsol`:

```python
import pydiffsol as ds
import numpy as np

ode = ds.Ode(
    """
    in { r = 1.0 }
    k { 1.0 }
    u { 0.1 }
    F { r * u * (1.0 - u / k) }
    """,
    matrix_type=ds.nalgebra_dense,
)

params = np.array([2.0])
solution = ode.solve(params, 0.4)
print(solution.ys, solution.ts)

ode.ode_solver = ds.esdirk34
solution = ode.solve(params, 0.4)
```

`DiffSol.jl`:

```julia
using DiffSol

ode = DiffSol.Ode("""
in { r = 1.0 }
k { 1.0 }
u { 0.1 }
F { r * u * (1.0 - u / k) }
"""; matrix_type = DiffSol.NalgebraDense)

params = [2.0]
solution = solve(ode, params, 0.4)
println(solution.ys, solution.ts)

ode.ode_solver = DiffSol.Esdirk34
solution = solve(ode, params, 0.4)
```

## API Mapping

| pydiffsol | DiffSol.jl |
| --- | --- |
| `ds.Ode(code, ...)` | `DiffSol.Ode(code; ...)` |
| `ode.nstates`, `ode.nparams`, `ode.nout` | Same properties |
| `ode.code`, `ode.matrix_type`, `ode.scalar_type`, `ode.jit_backend` | Same properties |
| `ode.rtol = ...`, `ode.atol = ...` | Same properties |
| `ode.t0`, `ode.h0`, `ode.integrate_out` | Same properties |
| `ode.ode_solver`, `ode.linear_solver` | Same properties |
| `ode.sens_rtol`, `ode.sens_atol`, etc. | Same properties (`nothing` when unset) |
| `ode.options` / `ode.ic_options` | `ode.options` / `ode.ic_options` |
| `ode.solve(params, t)` | `solve(ode, params, t)` |
| `ode.solve_dense(params, t_eval)` | `DiffSol.solve_dense(ode, params, t_eval)` |
| `ode.solve_fwd_sens(params, t_eval)` | `DiffSol.solve_fwd_sens(ode, params, t_eval)` |
| `ode.solve_continuous_adjoint(...)` | `DiffSol.solve_continuous_adjoint(ode, ...)` |
| `ode.solve_adjoint_fwd(...)` | `DiffSol.solve_adjoint_fwd(ode, ...)` |
| `ode.solve_adjoint_bkwd(...)` | `DiffSol.solve_adjoint_bkwd(ode, ...)` |
| `ode.y0(params)` | `DiffSol.y0(ode, params)` |
| `ode.rhs(params, t, y)` | `DiffSol.rhs(ode, params, t, y)` |
| `ode.rhs_jac_mul(params, t, y, v)` | `DiffSol.rhs_jac_mul(ode, params, t, y, v)` |
| `ode.has_stop()` | `DiffSol.has_stop(ode)` |
| `solution.ys`, `solution.ts`, `solution.sens` | Same properties |
| `copy.copy(ode)` | `copy(ode)` |
| `copy.deepcopy(ode)` | `deepcopy(ode)` |
| pickle / serde | `DiffSol.to_json` / `DiffSol.from_json` |
| `ds.version()` | `DiffSol.versioninfo()` (prints versions & build features) |
| `ds.diffsol_version()`, `ds.diffsl_version()`, `ds.diffsol_c_version()` | Same names (qualified with `DiffSol.`) |
| `ds.default_enabled_jit_backend()` | `DiffSol.default_jit_backend()` |
| `ds.is_klu_available()` | `DiffSol.is_klu_available()` |
| `ds.is_sens_available()` | `DiffSol.is_sens_available()` |

## Key Differences

### Scalar Type as a Julia Type Parameter

Instead of an enum like `scalar_type=ds.f64`, `DiffSol.jl` takes a Julia type:

```julia
code = """
in { r = 1.0 }
k { 1.0 }
u { 0.1 }
F { r * u * (1.0 - u / k) }
"""

ode64 = DiffSol.Ode(code; scalar_type = Float64)   # Ode{Float64}
ode32 = DiffSol.Ode(code; scalar_type = Float32)   # Ode{Float32}

ode32 isa DiffSol.Ode{Float32}
solution32 = solve(ode32, [2.0], 0.4)
solution32 isa Solution{Float32}
```

The returned arrays are `Matrix{Float32}` and `Vector{Float32}`.

### Unset Optional Tolerances Are `nothing`

Optional tolerances (`sens_rtol`, `out_atol`, etc.) return `nothing` when unset;
assigning `nothing` clears an override:

```julia
ode.sens_rtol = 1e-4
ode.sens_rtol = nothing
```

### Arrays Are Copied on Property Access

Like `pydiffsol`'s NumPy properties, reading `solution.ys` or `solution.ts`
copies data from Rust into a new Julia array. Bind them once into local
variables if accessed multiple times:

```julia
ys, ts = solution.ys, solution.ts
```

### `copy` Shares State; `deepcopy` Is Independent

`copy(ode)` returns another handle to the same Rust solver (sharing mutable
settings). `deepcopy(ode)` serializes and reconstructs an independent solver
and requires an LLVM build.

### LLVM-Only Features

Sensitivities, adjoints, and serialization require an LLVM build. Check
`DiffSol.sensitivities_supported()` and `DiffSol.serialization_supported()`,
and see [Installation](installation.md) for instructions on enabling LLVM.

### Minimal Exports

`using DiffSol` exports only `Ode`, `Solution`, `solve`, and `DiffSolError`.
Enum values such as `DiffSol.NalgebraDense` and `DiffSol.Esdirk34` are accessed
with the `DiffSol.` prefix.

## Unsupported Features

Because `diffsol-c` does not expose them, the following `diffsol` Rust features
are not available in `DiffSol.jl`:

- Externally pre-compiled DiffSL modules (`new_external` / `new_external_dynamic`)
- C FFI layer (Julia calls the Rust facade directly, like `pydiffsol`)
- Streaming `step` / `interpolate` API
- Rust `OdeBuilder` closures
- Custom matrix and vector types
- SUNDIALS IDA
- Custom nonlinear and linear solvers

Mass matrices, `stop`/`reset` events, and `out` equations are all supported via
DiffSL. See [Usage](usage.md) and [Modelling & Examples](examples.md).

## References

- [pydiffsol documentation](https://pydiffsol.readthedocs.io/en/latest/)
- [diffsol repository](https://github.com/martinjrobins/diffsol)
- [DiffSL documentation](https://martinjrobins.github.io/diffsl/)
- [Modelling with Diffsol](https://martinjrobins.github.io/diffsol/)
