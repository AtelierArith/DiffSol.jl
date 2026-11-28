# DiffSol.jl

Julia bindings for [diffsol](https://github.com/martinjrobins/diffsol), a Rust
library for ordinary differential equations (ODEs) and semi-explicit
differential-algebraic equations (DAEs).

Equations are written in [DiffSL](https://martinjrobins.github.io/diffsl/), a
small DSL that uses automatic differentiation for the Jacobian and JIT
compilation for speed. The API follows
[pydiffsol](https://github.com/martinjrobins/diffsol/tree/main/pydiffsol), the
Python bindings shipped with diffsol, so the two are easy to use side by side.

## Documentation

The Japanese documentation sources live in `docs/` and are built with
[Documenter.jl](https://documenter.juliadocs.org/):

```sh
julia --project=docs -e 'using Pkg; Pkg.instantiate()'
julia --project=docs docs/make.jl
```

It contains a tutorial, a usage guide, runnable examples and an API reference
with minimal working examples. The generated site is written to `docs/build/`.

```julia
using DiffSol

ode = DiffSol.Ode("""
in { r = 1.0 }
k { 1.0 }
u { 0.1 }
F { r * u * (1.0 - u / k) }
""")

solution = solve(ode, [2.0], 0.4)   # parameters = [r], integrate to t = 0.4
solution.ys                          # 1 × nts matrix
solution.ts                          # nts vector
```

## Architecture

```text
DiffSol.jl                       Julia API (this package)
    |
RustCall.jl                      generated bindings for `#[julia]` items
    |
deps/diffsol_jl                  small Rust facade over `diffsol-c`
    |
diffsol-c + diffsol + diffsl     the solver, runtime-typed and JIT-compiled
```

Only primitives, `&[f64]` slices and opaque handles cross the boundary. The
facade owns every Rust value and the Julia API does not depend on
`diffsol-c`'s internal types. Nullable solver settings use RustCall 0.10.3's
`Option<T>` argument ABI in the facade (`set_sens_rtol(Option<f64>)`), so there
are no set/clear pairs.

## Requirements and installation

- Julia 1.12 or later.
- A Rust toolchain. [RustToolChain.jl](https://github.com/AtelierArith/RustToolChain.jl)
  uses the `rustc`/`cargo` on `PATH` when there is one and otherwise installs an
  isolated toolchain through Julia's artifacts.

From a checkout:

```julia
using Pkg
Pkg.develop(path = "path/to/DiffSol.jl")
Pkg.instantiate()
Pkg.build("RustCall")   # builds RustCall's extractor and helper cdylib
```

`Project.toml` requires **RustCall.jl 0.10.3 or later** from the General
registry, so the first `instantiate` downloads it; `Pkg.build("RustCall")` is
needed once per depot (RustCall's own build step, not this package's). The Rust
facade is compiled when the package is precompiled; the first build compiles
`diffsol-c` and takes a few minutes. The default JIT backend is **Cranelift**,
which is pure Rust and needs no system LLVM installation.

## The `Ode` object

```julia
ode = DiffSol.Ode(code;
    jit_backend = nothing,             # nothing (the build's default), DiffSol.Cranelift or DiffSol.Llvm
    scalar_type = Float64,             # Float64 or Float32 (a Julia type)
    matrix_type = DiffSol.NalgebraDense, # DiffSol.NalgebraDense, DiffSol.FaerDense or DiffSol.FaerSparse
    linear_solver = DiffSol.Default,   # DiffSol.Default, DiffSol.Lu or DiffSol.Klu
    ode_solver = DiffSol.Bdf,          # DiffSol.Bdf, DiffSol.Esdirk34, DiffSol.TrBdf2 or DiffSol.Tsit45
)
```

`Default` is intentionally not exported (it would shadow common names); write
`DiffSol.Default`.

### Read-only properties

| Property | Type | Meaning |
| -------- | ---- | ------- |
| `code` | `String` | the DiffSL source |
| `matrix_type` | `MatrixType` | matrix backend |
| `scalar_type` | `Type` | the solver's scalar type: `Float64` or `Float32` |
| `jit_backend` | `JitBackendType` | backend the problem was compiled with |
| `nstates` | `Int` | number of state variables |
| `nparams` | `Int` | number of parameters the model expects |
| `nout` | `Int` | number of outputs (states when the model has no `out` tensor) |
| `options` | `SolverOptions` | nonlinear-solver options handle |
| `ic_options` | `ICOptions` | initial-condition solver options handle |

### Mutable properties

| Property | Type | Default |
| -------- | ---- | ------- |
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

The enum type names in these tables (`MatrixType`, `LinearSolverType`,
`OdeSolverType`) live in `DiffSol`; they are not exported.

Assigning `nothing` to an optional tolerance clears the override:

```julia
ode.rtol = 1e-8
ode.ode_solver = DiffSol.Tsit45
ode.sens_rtol = 1e-4
ode.sens_rtol = nothing
```

### Options handles

`ode.options` and `ode.ic_options` are handles to options owned by the same
solver: writing through one is visible through `ode` and through later handles.
Each access returns a new handle around the same state.

`ode.options`:

| Field | Type |
| ----- | ---- |
| `max_nonlinear_solver_iterations` | `Int` |
| `max_error_test_failures` | `Int` |
| `update_jacobian_after_steps` | `Int` |
| `update_rhs_jacobian_after_steps` | `Int` |
| `threshold_to_update_jacobian` | `Float64` |
| `threshold_to_update_rhs_jacobian` | `Float64` |
| `min_timestep` | `Float64` |

`ode.ic_options`:

| Field | Type |
| ----- | ---- |
| `use_linesearch` | `Bool` |
| `max_linesearch_iterations` | `Int` |
| `max_newton_iterations` | `Int` |
| `max_linear_solver_setups` | `Int` |
| `step_reduction_factor` | `Float64` |
| `armijo_constant` | `Float64` |

```julia
ode.options.max_nonlinear_solver_iterations = 20
ode.ic_options.max_newton_iterations = 8
```

## Solving

| Call | Result |
| ---- | ------ |
| `solve(ode, params, final_time)` | output times chosen by the solver |
| `DiffSol.solve_dense(ode, params, t_eval)` | values at every time in `t_eval` |
| `DiffSol.solve_fwd_sens(ode, params, t_eval)` | solution with `sens` (LLVM builds) |
| `DiffSol.solve_continuous_adjoint(ode, params, final_time)` | `(integral, gradient)` (LLVM builds) |
| `DiffSol.solve_adjoint_fwd(ode, params, t_eval)` | forward discrete-adjoint pass with a checkpoint (LLVM builds) |
| `DiffSol.solve_adjoint_bkwd(ode, solution, dgdu)` | parameter gradient (LLVM builds) |

`params` is the parameter vector the DiffSL model expects (`Float64[]` when it
has none). Any `AbstractVector{<:Real}` or `Tuple` of reals is accepted and
converted to `Vector{Float64}`.

Only `Ode`, `Solution`, `solve` and `DiffSolError` are exported. Every other
name is qualified — `DiffSol.solve_dense`, `DiffSol.y0`, `DiffSol.Bdf`,
`DiffSol.versioninfo()` — so `using DiffSol` cannot collide with a name in your
module.

The solver's floating-point type is a **Julia type parameter**, not an enum:
`DiffSol.Ode(code; scalar_type = Float32)` returns an `Ode{Float32}`, and its
solutions are `Solution{Float32}` with `Matrix{Float32}`/`Vector{Float32}`
values. `Float64` is the default.

### The `Solution` object

| Property | Type | Meaning |
| -------- | ---- | ------- |
| `ys` | `nout × nts Matrix{T}` | output values (states when the model has no `out` block) |
| `ts` | `Vector{T}` | output times |
| `sens` | `Vector{Matrix{T}}` | forward sensitivities, one per parameter (empty unless `DiffSol.solve_fwd_sens`) |
| `nstates`, `nts`, `nsens` | `Int` | rows in `ys`, time points, sensitivity count |
| `has_adjoint_checkpoint` | `Bool` | whether the solution came from `solve_adjoint_fwd` |

Each property access copies the array out of Rust, as `pydiffsol`'s NumPy
properties do. Keep the value in a local variable when it is used more than
once:

```julia
ys, ts = solution.ys, solution.ts
```

### Equation evaluation

```julia
DiffSol.y0(ode, params)                   # initial state
DiffSol.rhs(ode, params, t, y)            # f(t, y, params)
DiffSol.rhs_jac_mul(ode, params, t, y, v) # J(t, y, params) * v
DiffSol.has_stop(ode)                     # does the model define a stop event?
```

## Copying and serialization

```julia
copy(ode)                          # another handle to the same solver: state is shared
deepcopy(ode)                      # independent copy (requires DiffSol.serialization_supported())
state = DiffSol.to_json(ode)       # DiffSL bytecode plus configuration
restored = DiffSol.from_json(state)
```

`copy` matches `pydiffsol`'s `copy.copy`: the Rust wrapper is reference
counted, so configuration changes through either handle are visible through
both. `deepcopy`, `DiffSol.to_json` and `DiffSol.from_json` need an LLVM build; on Cranelift
they raise a `DiffSolError` because DiffSL cannot serialize a Cranelift
module.

## JIT backends and optional features

### Cranelift (default)

Pure Rust, no system LLVM. It solves the forward problem and is what CI uses on
machines without LLVM. It does **not** implement the autodiff that DiffSL uses
for sensitivity and adjoint equations, and it cannot serialize the JIT module.

### LLVM (sensitivities, adjoints, serialization)

Edit the `@rust_crate` call in `src/bindings.jl`:

```julia
@rust_crate joinpath(@__DIR__, "..", "deps", "diffsol_jl") submodule = "Native" \
    features = ["llvm21"] default_features = false
```

and have LLVM 21 available (`llvm-config` on `PATH`, e.g.
`brew install llvm@21`). Any of `llvm15` … `llvm21` works. With an LLVM build
`DiffSol.sensitivities_supported()` and `DiffSol.serialization_supported()`
return `true`.

Cranelift-only builds check those flags and raise a `DiffSolError` instead of
letting the JIT panic.

### KLU (sparse direct solver)

The facade has a `suitesparse` feature. Add it to the same `@rust_crate` call
(`features = ["suitesparse"]`) after installing SuiteSparse, and select it per
problem with `linear_solver = DiffSol.Klu`. `DiffSol.is_klu_available()` reports
whether the build includes it.

## Errors

All failures from the Rust side are `DiffSolError`:

```julia
try
    DiffSol.Ode("not difsl")
catch err
    err isa DiffSolError          # DiffSL compilation error
end
```

Unknown property names and writes to read-only properties are
`ArgumentError`s; invalid DiffSL, wrong parameter counts, buffer-size
mismatches and unsupported LLVM-only operations are `DiffSolError`s.

## Coverage

The Julia API covers the whole `pydiffsol` surface:

| `pydiffsol` | `DiffSol.jl` |
| ----------- | ------------ |
| `Ode(...)`, all metadata getters | `DiffSol.Ode(...)`, properties |
| tolerances, solver and linear-solver setters | properties (`ode.rtol = ...`, ...) |
| `ode.options` / `ode.ic_options` (7 + 6 settings) | `ode.options` / `ode.ic_options` |
| `y0`, `rhs`, `rhs_jac_mul` | same functions |
| `solve`, `solve_dense`, `solve_fwd_sens`, continuous/discrete adjoint | same functions |
| `Solution.ys`, `.ts`, `.sens` | `solution.ys`, `.ts`, `.sens` |
| `copy.copy` / `copy.deepcopy` | `copy` / `deepcopy` |
| pickle via serde | `to_json` / `from_json` |
| `version`, `diffsol_version`, `diffsl_version`, `diffsol_c_version`, `default_enabled_jit_backend` | `versioninfo`, `diffsol_version`, `diffsl_version`, `diffsol_c_version`, `default_jit_backend`, `sensitivities_supported`, `serialization_supported` |

Not exposed, because `diffsol-c` does not expose them either: precompiled
external DiffSL modules (`new_external` / `new_external_dynamic`), the C FFI
layer (Julia calls the Rust API directly, as `pydiffsol` does), the streaming
`step`/`interpolate` API, `OdeBuilder` closures, custom matrix/vector types,
SUNDIALS IDA and user-supplied nonlinear/linear solvers. DiffSL mass matrices,
stop/reset events and output equations are supported through the DSL.

Known differences from `pydiffsol`:

- the scalar type is a Julia type parameter (`Ode{Float64}`, `Ode{Float32}`)
  rather than a `ScalarType` enum, and a solution's arrays carry that element
  type;
- optional scalar tolerances read as `nothing` when unset;
- `copy`/`deepcopy` and (de)serialization are Julia functions rather than
  Python's pickle protocol.

## Version information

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

`DiffSol.versioninfo()` prints the Julia package version, underlying Rust crate
versions (resolved from the facade's `Cargo.lock` at build time), active JIT
backend, and enabled optional features.

## Examples

- `examples/logistic.jl` — one-state growth with an exact-solution check.
- `examples/population_dynamics.jl` — two-state predator-prey system.

```sh
julia --project=. examples/logistic.jl
```

## Development

```sh
# Julia package
julia --project=. -e 'using Pkg; Pkg.instantiate()'
julia --project=. test/runtests.jl        # or: julia --project=. -e 'using Pkg; Pkg.test()'

# Rust facade
cd deps/diffsol_jl
cargo test
cargo fmt --check
cargo clippy --all-targets -- -D warnings
```

### Layout

```
Project.toml                     Julia package (RustCall 0.10.3 from the registry)
src/DiffSol.jl                   module, exports
src/bindings.jl                  @rust_crate + DiffSolError and conversions
src/types.jl                     MatrixType / OdeSolverType / ... (@enum)
src/ode.jl                       Ode, properties, solve entry points, queries
src/solution.jl                  Solution handle
src/options.jl                   SolverOptions / ICOptions
deps/diffsol_jl                  Rust facade over diffsol-c (`#[julia]` items)
test/                            Julia tests
examples/                        runnable examples
```

### Adding a solve entry point

1. Add the wrapper in `deps/diffsol_jl/src/lib.rs` (`#[julia]`, with
   `#[rustcall_owned_return(...)]` when returning an owned facade type).
2. Rebuild the crate (`cargo build`) and expose it in `src/ode.jl`.
3. Add a docstring and a test that compares against a known solution.

The boundary is intentionally limited to primitives, `&[f64]` slices and
opaque handles; arrays are returned through `&mut [f64]` copies. Use
`RustCall.boundary_report("deps/diffsol_jl")` to check that the facade has no
undefined FFI positions.

## License

MIT, following diffsol and diffsol-c.
