# Tutorial

This tutorial walks through a single-state logistic growth model from writing
DiffSL code and constructing [`DiffSol.Ode`](@ref) to calling [`solve`](@ref),
extracting results, comparing against the exact solution, and changing solver
settings.

## The Equation

The logistic equation is

```math
\frac{du}{dt} = r u \left(1 - \frac{u}{k}\right), \qquad u(0)=y_0
```

where $r$ is the growth rate, $k$ is the carrying capacity, and $y_0$ is the
initial value. Its analytical solution is

```math
u(t) = \frac{k y_0}{y_0 + (k-y_0)e^{-rt}}
```

which we can use to verify the numerical accuracy.

## 1. Write the Model in DiffSL

In DiffSL, parameters, states, and the right-hand side are declared in blocks:

```julia
code = """
in_i { r = 1, k = 1, y0 = 0.1 }
u { y0 }
F { r * u * (1.0 - u / k) }
"""
```

- `in_i { ... }` declares input parameters with default values that are
  overridden by the parameter vector passed at solve time.
- `u { y0 }` declares the initial condition for a scalar state. For multi-state
  systems, use `u_i { y1 = ..., y2 = ... }`.
- `F { ... }` defines the right-hand side $f(t, u, p)$. For multi-state systems,
  use `F_i { ..., ... }`.

The scalar forms (`in`/`u`/`F`) and vector forms (`in_i`/`u_i`/`F_i`) are
equivalent for 1D systems:

```julia
# Scalar form
"""
in { r = 1.0 }
u { 0.1 }
F { r * u * (1.0 - u) }
"""

# Vector form
"""
in_i { r = 1.0 }
u_i { u = 0.1 }
F_i { r * u * (1.0 - u) }
"""
```

## 2. Construct an `Ode`

Passing the DiffSL source string to [`DiffSol.Ode`](@ref) JIT-compiles the
model and returns an `Ode{Float64}`:

```julia
using DiffSol

ode = DiffSol.Ode(code)
```

```julia-repl
julia> ode
DiffSol.Ode(1 states, 3 params, 1 outputs; Bdf/NalgebraDense/Float64, Cranelift JIT)
```

Inspect the model dimensions via `ode.nstates`, `ode.nparams`, and `ode.nout`:

```julia-repl
julia> ode.nstates, ode.nparams, ode.nout
(1, 3, 1)
```

When no `out` block is present, `nout` equals `nstates`. See [Usage](usage.md)
for custom output equations.

## 3. Solve the ODE

Pass the parameter vector (in the order declared in `in_i`) and final time to
[`solve`](@ref). Here we use $r = 2$, $k = 1$, and $y_0 = 0.1$:

```julia
params = [2.0, 1.0, 0.1]   # r, k, y0
solution = solve(ode, params, 2.0)
```

[`Solution`](@ref) exposes `ys` and `ts`:

```julia
ys = solution.ys   # 1 × nts
ts = solution.ts   # nts
```

```julia-repl
julia> size(ys)
(1, 52)

julia> ts[1], ts[end]
(0.0, 2.0)
```

The length of `ts` is chosen adaptively by the solver. To evaluate at explicit
times, use [`DiffSol.solve_dense`](@ref).

## 4. Compare with the Exact Solution

```julia
exact(t) = params[2] * params[3] /
           (params[3] + (params[2] - params[3]) * exp(-params[1] * t))

error = maximum(abs.(ys[1, :] .- exact.(ts)))
```

```julia-repl
julia> error
1.4029771535639668e-5
```

Both default relative and absolute tolerances are `1e-6`. Tighten them via
`ode.rtol` and `ode.atol`:

```julia
ode.rtol = 1e-8
ode.atol = 1e-8

solution = solve(ode, params, 2.0)
maximum(abs.(solution.ys[1, :] .- exact.(solution.ts)))
```

```julia-repl
julia> maximum(abs.(solution.ys[1, :] .- exact.(solution.ts)))
2.8140926000563837e-7
```

With `Plots.jl`, you can plot [`Solution`](@ref) directly and overlay the
analytical solution:

```@example tutorial_en
using DiffSol
using Plots

code = """
in_i { r = 1, k = 1, y0 = 0.1 }
u { y0 }
F { r * u * (1.0 - u / k) }
"""
ode = DiffSol.Ode(code)
params = [2.0, 1.0, 0.1]
solution = solve(ode, params, 2.0)

exact(t) = params[2] * params[3] /
           (params[3] + (params[2] - params[3]) * exp(-params[1] * t))

plot(solution; label = "DiffSol", lw = 2, ylabel = "u(t)", title = "Logistic Growth")
plot!(0.0:0.05:2.0, exact; label = "Exact", ls = :dash, lw = 2)
```

## 5. Evaluate at Specific Output Times

[`DiffSol.solve_dense`](@ref) returns the solution at every time in `t_eval`:

```julia
t_eval = 0.0:0.25:2.0
dense = DiffSol.solve_dense(ode, params, t_eval)

dense.ts
dense.ys[1, :]
```

```julia-repl
julia> dense.ts
9-element Vector{Float64}:
 0.0
 0.25
 0.5
 0.75
 1.0
 1.25
 1.5
 1.75
 2.0

julia> dense.ys[1, :]
9-element Vector{Float64}:
 0.1
 0.15482808768255646
 0.23196926606461502
 0.3324299027669032
 0.4508596677562023
 0.5751303233659673
 0.6905745307120059
 0.7863033395115796
 0.8584841692210802
```

`t_eval` accepts any `AbstractVector{<:Real}` or `Tuple` and is converted to
`Vector{Float64}` internally.

## 6. Change the Solver and Options

Mutable solver settings are updated via properties. For example, to switch from
BDF to the implicit ESDIRK34 solver:

```julia
ode.ode_solver = DiffSol.Esdirk34
solution = solve(ode, params, 2.0)
```

Available ODE solvers are `DiffSol.Bdf` (default), `DiffSol.Esdirk34`,
`DiffSol.TrBdf2`, and `DiffSol.Tsit45`. Linear solver and nonlinear/IC options
can also be adjusted:

```julia
ode.matrix_type       # read-only (fixed at construction)
ode.linear_solver = DiffSol.Lu
ode.options.max_nonlinear_solver_iterations = 20
ode.ic_options.max_newton_iterations = 8
```

`matrix_type`, `scalar_type`, and `jit_backend` are fixed at construction time.
See [Usage](usage.md) and [API Reference](api.md) for all properties.

## 7. Evaluate the Equations Directly

You can evaluate the initial state, right-hand side, and Jacobian-vector
product without running a full time integration:

```julia
DiffSol.y0(ode, params)                    # [0.1]
DiffSol.rhs(ode, params, 0.0, [0.25])      # [0.375]
DiffSol.rhs_jac_mul(ode, params, 0.0, [0.25], [3.0])
```

```julia-repl
julia> DiffSol.y0(ode, params)
1-element Vector{Float64}:
 0.1

julia> DiffSol.rhs(ode, params, 0.0, [0.25])
1-element Vector{Float64}:
 0.375

julia> DiffSol.rhs_jac_mul(ode, params, 0.0, [0.25], [3.0])
1-element Vector{Float64}:
 3.0
```

`rhs_jac_mul` computes $J v$ matrix-free without explicitly forming $J$.

## 8. Plotting (Optional)

`Plots.jl` is not a dependency of `DiffSol.jl`; install it separately if you
wish to plot trajectories:

```julia
using Plots

plot(solution.ts, solution.ys[1, :];
     xlabel = "t", ylabel = "u", label = "u(t)")
```

## Next Steps

- Explore multi-state ODEs, discrete events, DAEs, and PDEs in
  [Modelling & Examples](examples.md).
- Learn about forward sensitivities and adjoints in [Usage](usage.md) (requires
  an LLVM build).
- Browse every type and function in [API Reference](api.md).
