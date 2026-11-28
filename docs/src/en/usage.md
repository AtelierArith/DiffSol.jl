# Usage

This guide covers practical usage of `DiffSol.jl`. It assumes you have read
[Installation](installation.md) and [Tutorial](tutorial.md).

## Exported Names

`using DiffSol` exports only four names:

```julia
using DiffSol

# Exported
Ode
Solution
solve
DiffSolError

# Qualified with DiffSol.
DiffSol.solve_dense
DiffSol.Bdf
DiffSol.NalgebraDense
DiffSol.y0
DiffSol.versioninfo()
```

This keeps common identifiers such as `Default` or `Bdf` from colliding with
names in user modules.

## DiffSL Model Basics

A DiffSL model consists of named blocks. The most common blocks are:

```text
in_i { r = 1, k = 1, y0 = 0.1 }   # input parameters with defaults
u { y0 }                          # scalar initial condition
F { r * u * (1.0 - u / k) }       # scalar right-hand side

u_i { y1 = 1, y2 = 1 }            # vector state
F_i { ..., ... }                  # vector right-hand side

out_i { y1, y1 + y2 }             # outputs (observables)
stop_i { ... }                    # root-finding stop events
reset_i { ... }                   # state reset after an event
```

- The order in `in` / `in_i` defines the order of the parameter vector passed
  to `solve`. Defaults are overridden at solve time.
- `u` / `u_i` defines the initial state and may reference `in` parameters.
- `F` / `F_i` defines the right-hand side $f(t, y, p)$, where `t` is time and
  states are referenced by their names in `u` / `u_i`.
- When `out` / `out_i` is specified, the rows of `solution.ys` contain the
  outputs (`ode.nout`) instead of the states (`ode.nstates`).
- For DAEs with a mass matrix, declare derivatives in `dudt_i` and write
  $M \dot{y}$ in `M_i`. See the electrical circuit and Robertson examples in
  [Modelling & Examples](examples.md).

For the complete language grammar, see the
[DiffSL documentation](https://martinjrobins.github.io/diffsl/).

The snippets below use the logistic equation:

```julia
const LOGISTIC = """
in { r = 1.0 }
k { 1.0 }
u { 0.1 }
F { r * u * (1.0 - u / k) }
"""

ode = DiffSol.Ode(LOGISTIC)
```

## Constructing and Configuring `Ode`

[`DiffSol.Ode`](@ref) takes the DiffSL source string and optional keyword
arguments:

```julia
ode = DiffSol.Ode(LOGISTIC;
    jit_backend = nothing,               # nothing, DiffSol.Cranelift, DiffSol.Llvm
    scalar_type = Float64,               # Float64 or Float32 (Julia type)
    matrix_type = DiffSol.NalgebraDense, # NalgebraDense, FaerDense, FaerSparse
    linear_solver = DiffSol.Default,     # Default, Lu, Klu
    ode_solver = DiffSol.Bdf,            # Bdf, Esdirk34, TrBdf2, Tsit45
)
```

`jit_backend = nothing` selects the build's default JIT backend.

### Read-Only Properties

| Property | Type | Meaning |
| --- | --- | --- |
| `code` | `String` | DiffSL source string |
| `matrix_type` | `MatrixType` | Matrix backend |
| `scalar_type` | `Type` | `Float64` or `Float32` |
| `jit_backend` | `JitBackendType` | JIT backend used to compile the model |
| `nstates` | `Int` | Number of state variables |
| `nparams` | `Int` | Expected number of parameters |
| `nout` | `Int` | Number of outputs (`nstates` if no `out` block) |
| `options` | `SolverOptions` | Nonlinear solver options handle |
| `ic_options` | `ICOptions` | Initial-condition solver options handle |

### Mutable Properties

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
ode.h0 = 1e-2
ode.ode_solver = DiffSol.Tsit45
ode.linear_solver = DiffSol.Lu

# Assign nothing to clear optional tolerance overrides
ode.sens_rtol = 1e-4
ode.sens_rtol = nothing
```

Accessing an unknown property or assigning to a read-only property throws an
`ArgumentError`.

### Tolerances and Adaptive Step-Size Control

`diffsol` solvers adapt the step size $h$ to keep the Local Truncation Error
(LTE) $\delta_i$ within a weighted mean-squared error norm defined by `rtol`
and `atol` (both default to `1e-6`):

```math
|\delta| = \frac{1}{n} \sum_{i=1}^{n}
\left(\frac{\delta_i}{|y_i| \cdot \text{rtol} + \text{atol}}\right)^2 \le 1
```

- **`rtol` and `atol`:** `rtol` controls relative accuracy when $|y_i|$ is
  large, while `atol` dominates near zero. For stiff problems with widely
  varying scales (such as the [Robertson problem](examples.md)), choosing a
  sufficiently small `atol` is essential.
- **Output error control:** Set `ode.integrate_out = true` together with
  `ode.out_rtol` and `ode.out_atol` to include integrated outputs in step-size
  control. Assign `nothing` to turn output error control off.
- **Forward sensitivity error control:** By default, forward sensitivities do
  not affect step-size selection. Set `ode.sens_rtol` and `ode.sens_atol` to
  include all $n_p$ sensitivity systems in the error norm.
- **Adjoint parameter gradient error control:** Set `ode.param_rtol` and
  `ode.param_atol` to include parameter gradient quadratures in backwards-pass
  error control.
- **Local vs global error:** LTE bounds single-step error rather than global
  accumulated error; tighten `rtol` and `atol` if higher global accuracy is
  needed.

### Initialisation and Solver Options

For semi-explicit DAEs with a singular mass matrix, implicit solvers (`Bdf`,
`Esdirk34`, `TrBdf2`) automatically run a Newton solve at $t_0$ to find
consistent initial conditions satisfying the algebraic constraints (`Tsit45` is
explicit and does not support mass matrices). This solve is controlled by
`ode.ic_options`.

`ode.options` and `ode.ic_options` are handles to the underlying `Ode`
configuration; mutations through either handle immediately affect `ode`.

Fields of `ode.options`:

| Field | Type | Description |
| --- | --- | --- |
| `max_nonlinear_solver_iterations` | `Int` | Maximum Newton iterations per nonlinear solve (default 10) |
| `max_error_test_failures` | `Int` | Maximum rejected error-test attempts per step (default 40) |
| `update_jacobian_after_steps` | `Int` | Maximum steps between linear-solver setups (default 20) |
| `update_rhs_jacobian_after_steps` | `Int` | Maximum steps between RHS Jacobian evaluations (default 50) |
| `threshold_to_update_jacobian` | `Float64` | Step-size ratio threshold triggering a Jacobian refactorization |
| `threshold_to_update_rhs_jacobian` | `Float64` | Step-size ratio threshold triggering an RHS Jacobian re-evaluation |
| `min_timestep` | `Float64` | Minimum allowed step size (default machine epsilon) |

Fields of `ode.ic_options` (for consistent DAE initialization):

| Field | Type | Description |
| --- | --- | --- |
| `use_linesearch` | `Bool` | Enable backtracking line search (default `true`) |
| `max_linesearch_iterations` | `Int` | Maximum line-search iterations (default 10) |
| `max_newton_iterations` | `Int` | Maximum Newton iterations (default 10) |
| `max_linear_solver_setups` | `Int` | Maximum linear-solver setups (default 4) |
| `step_reduction_factor` | `Float64` | Backtracking step reduction factor (default `0.5`) |
| `armijo_constant` | `Float64` | Armijo line-search constant (default `1e-4`) |

```julia
ode.options.max_nonlinear_solver_iterations = 20
ode.options.min_timestep = 1e-12
ode.ic_options.max_newton_iterations = 8
```

## Solving Functions

| Call | Return Value | Notes |
| --- | --- | --- |
| [`solve`](@ref)`(ode, params, final_time)` | `Solution` | Solver chooses output times adaptively |
| [`DiffSol.solve_dense`](@ref)`(ode, params, t_eval)` | `Solution` | Evaluates at every time in `t_eval` |
| [`DiffSol.solve_fwd_sens`](@ref)`(ode, params, t_eval)` | `Solution` | Forward sensitivities (LLVM) |
| [`DiffSol.solve_continuous_adjoint`](@ref)`(ode, params, final_time)` | `(integral, gradient)` | Continuous adjoint (LLVM) |
| [`DiffSol.solve_adjoint_fwd`](@ref)`(ode, params, t_eval)` | `Solution` | Discrete adjoint forward pass (LLVM) |
| [`DiffSol.solve_adjoint_bkwd`](@ref)`(ode, solution, dgdu)` | Gradient vector | Discrete adjoint backward pass (LLVM) |

`params` accepts any `AbstractVector{<:Real}` or `Tuple` (converted to
`Vector{Float64}` internally). For models with no parameters, pass `Float64[]`:

```julia
solution = solve(ode, [2.0], 0.4)
solution = solve(ode, (2.0,), 0.4)     # Tuple also accepted
solution = solve(ode, Float64[], 1.0)  # parameter-free model
```

### `Solution` Properties

| Property | Type | Meaning |
| --- | --- | --- |
| `ys` | `nout × nts Matrix{T}` | Outputs (or states if no `out` block) |
| `ts` | `Vector{T}` | Output times |
| `sens` | `Vector{Matrix{T}}` | Forward sensitivities per parameter (`solve_fwd_sens` only) |
| `nstates` | `Int` | Number of rows in `ys` (`nout`, or `nstates` without `out`) |
| `nts` | `Int` | Number of output times |
| `nsens` | `Int` | Number of sensitivity matrices |
| `has_adjoint_checkpoint` | `Bool` | Whether this `Solution` came from `solve_adjoint_fwd` |

```julia
ys, ts = solution.ys, solution.ts   # copy once into local variables
ys[1, end]
ts[end]
```

**Note:** Just like `pydiffsol`'s NumPy properties, each property access copies
data out of Rust into a fresh Julia array. Bind `ys` and `ts` to local
variables if you access them more than once; mutating the returned arrays does
not modify the `Solution`.

### Dense Output

```julia
t_eval = 0.0:0.1:0.4
dense = DiffSol.solve_dense(ode, [2.0], t_eval)

dense.ts               # collect(t_eval)
dense.ys[1, :]         # values at each requested time
```

### Direct Equation Evaluation

```julia
DiffSol.y0(ode, params)                    # initial state
DiffSol.rhs(ode, params, t, y)             # f(t, y, p)
DiffSol.rhs_jac_mul(ode, params, t, y, v)  # J(t, y, p) * v
DiffSol.has_stop(ode)                      # whether model defines stop events
```

## Scalar Types

The scalar type is a Julia type parameter. Passing `scalar_type = Float32`
returns `Ode{Float32}` and `Solution{Float32}`:

```julia
ode32 = DiffSol.Ode(LOGISTIC; scalar_type = Float32)

ode32 isa DiffSol.Ode{Float32}
solution32 = solve(ode32, [2.0], 0.4)
eltype(solution32.ys)   # Float32
eltype(solution32.ts)   # Float32
```

Passing any type other than `Float64` or `Float32` throws an `ArgumentError`.

## Sensitivity Analysis and Adjoints

Forward sensitivities and adjoints rely on DiffSL automatic differentiation and
require an **LLVM build**. In a Cranelift-only build they throw
[`DiffSolError`](@ref). Check availability with
`DiffSol.sensitivities_supported()`:

```julia
if DiffSol.sensitivities_supported()
    sens_ode = DiffSol.Ode("""
    in_i { r = 1 }
    u_i { y = 0.1 }
    dudt_i { dydt = 0 }
    F_i { (r * y) * (1 - y) }
    out_i { y }
    """)

    t_eval = 0.0:0.1:0.5

    # Forward sensitivities: sens[i] is an nout × nts matrix for parameter i
    sens_solution = DiffSol.solve_fwd_sens(sens_ode, [2.0], t_eval)
    sens_solution.nsens          # number of parameters
    size(sens_solution.sens[1])  # (nout, nts)

    # Continuous adjoint: ∫ out dt and its gradient w.r.t. parameters
    integral, gradient = DiffSol.solve_continuous_adjoint(sens_ode, [2.0], 1.0)
    length(integral)             # nout
    size(gradient)               # (nparams, nout)

    # Discrete adjoint: forward pass with checkpoints, then backward pass
    forward = DiffSol.solve_adjoint_fwd(sens_ode, [2.0], t_eval)
    forward.has_adjoint_checkpoint

    dgdu = zeros(forward.nstates, forward.nts)  # nout × nts
    dgdu[:, end] .= 1.0
    gradient = DiffSol.solve_adjoint_bkwd(sens_ode, forward, dgdu)
    length(gradient)             # nparams
end
```

`dgdu` is the gradient of a scalar objective with respect to the outputs at
each time point (`nout × nts`). A mismatched size throws `DimensionMismatch`,
and passing a `Solution` without adjoint checkpoints throws
[`DiffSolError`](@ref).

## Events (`stop` / `reset`)

DiffSL's `stop`/`stop_i` blocks specify root-finding stop conditions and
`reset`/`reset_i` blocks specify state updates when an event triggers. Both
`solve` and `solve_dense` handle events and continue integrating after each
reset. Use `DiffSol.has_stop(ode)` to check whether a model defines events:

```julia
ode = DiffSol.Ode("""
in_i { g = 9.81, h = 10.0, e = 0.8 }
u_i { x = h, v = 0.0 }
F_i { v, -g }
stop { x }
reset_i { 1e-12, -e * v }
"""; ode_solver = DiffSol.Tsit45, linear_solver = DiffSol.Lu)

DiffSol.has_stop(ode)   # true

solution = DiffSol.solve_dense(ode, [9.81, 10.0, 0.8], 0.0:0.01:10.0)
```

For multi-event dosing schedules using `stop_i` and `reset_i`, see
[Modelling & Examples](examples.md).

## Plotting Solutions

`DiffSol.jl` defines plotting recipes for [`Solution`](@ref) via `RecipesBase.jl`
(for `Plots.jl`) and a weak-dependency package extension for `Makie.jl`
(`CairoMakie`, `GLMakie`, `WGLMakie`, etc.). Neither plotting package is loaded
unless you import it yourself.

### Plots.jl

```julia
using DiffSol
using Plots

sol = solve(ode, [1.0], 10.0)

plot(sol)                      # all components vs time t
plot(sol; idxs = 1)            # single component vs time
plot(sol; idxs = [1, 3])       # selected components vs time
plot(sol; idxs = (1, 2))       # 2D phase portrait (y1 vs y2)
plot(sol; idxs = (0, 2))       # component 2 vs time (0 refers to t)
plot(sol; idxs = (1, 2, 3))    # 3D phase portrait
```

For example, plotting a Lotka-Volterra solution both over time and in the phase
plane:

```@example usage_plot_en
using DiffSol
using Plots

lv = DiffSol.Ode("""
a { 2.0/3.0 } b { 4.0/3.0 } c { 1.0 } d { 1.0 }
u_i { y1 = 1.0, y2 = 1.0 }
F_i { a * y1 - b * y1 * y2, c * y1 * y2 - d * y2 }
""")
sol = solve(lv, Float64[], 40.0)

p1 = plot(sol; label = ["prey" "predator"], title = "Time series")
p2 = plot(sol; idxs = (1, 2), xlabel = "prey", ylabel = "predator", title = "Phase portrait")
plot(p1, p2; layout = (1, 2), size = (800, 320))
```

### Makie.jl

```julia
using DiffSol
using CairoMakie   # or GLMakie / WGLMakie

sol = solve(ode, [1.0], 10.0)

plot(sol)                      # Series plot of all components vs time
plot(sol; idxs = [1, 3])       # selected components
plot(sol; idxs = (1, 2))       # 2D phase portrait
lines(sol; idxs = 1)           # single component as a Lines plot
lines(sol; idxs = (1, 2, 3))   # 3D phase portrait
```

## Copying and Serialization

```julia
copy(ode)                          # shallow handle sharing Rust state
deepcopy(ode)                      # independent copy (LLVM build)
state = DiffSol.to_json(ode)       # DiffSL bytecode + solver settings
restored = DiffSol.from_json(state)
```

`copy` mirrors `pydiffsol`'s `copy.copy`: it returns another reference-counted
handle to the same Rust solver, so property changes are shared:

```julia
shallow = copy(ode)
shallow.rtol = 1e-5
ode.rtol            # 1e-5 (shared solver)
```

`deepcopy`, `DiffSol.to_json`, and `DiffSol.from_json` require an LLVM build;
in Cranelift builds they throw [`DiffSolError`](@ref):

```julia
if DiffSol.serialization_supported()
    restored = DiffSol.from_json(DiffSol.to_json(ode))
    restored.code == ode.code
end
```

## Errors

All failures originating from Rust throw [`DiffSolError`](@ref) (DiffSL compile
errors, parameter count mismatches, buffer mismatches, unsupported LLVM-only
features). Invalid property access or assignment on the Julia side throws
`ArgumentError`.

```julia
try
    DiffSol.Ode("this is not difsl")
catch err
    err isa DiffSolError   # true
end

try
    solve(ode, [1.0], 0.4) # wrong number of parameters
catch err
    err isa DiffSolError
end
```

## Version and Capability Queries

```julia
DiffSol.versioninfo()              # print package, crates, JIT & feature summary
DiffSol.diffsol_c_version()        # diffsol-c version
DiffSol.diffsol_version()          # diffsol version
DiffSol.diffsl_version()           # diffsl version

DiffSol.default_jit_backend()      # "cranelift", "llvm", or ""
DiffSol.is_klu_available()         # whether suitesparse feature is enabled
DiffSol.is_sens_available()        # whether platform supports sensitivities
DiffSol.sensitivities_supported()  # whether sensitivities/adjoints work in this build
DiffSol.serialization_supported()  # whether to_json/from_json work in this build
```

`is_sens_available()` checks platform capability, while
`sensitivities_supported()` also checks whether the active JIT backend supports
automatic differentiation.
