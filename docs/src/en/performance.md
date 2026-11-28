# Performance & Benchmarks

This page ports the **Performance** and **Benchmarks** chapters from the
[diffsol book](https://martinjrobins.github.io/diffsol/performance/performance.html)
to `DiffSol.jl`.

---

## 1. Stiff vs Non-Stiff Problems

ODE problems are broadly classified as **non-stiff** or **stiff**. Typical
hallmarks of stiffness include:

- Widely separated timescales (fast decaying modes alongside slow modes, e.g.,
  decay rates $1$ and $10^6$).
- A Jacobian $J(t, y) = \frac{\partial f}{\partial y}$ with eigenvalues having
  large negative real parts.
- Explicit solvers being forced to take tiny stability-limited steps even when
  the solution itself looks smooth.

Rapid oscillation alone does not mean stiffness: $\frac{dy}{dt} = \cos(1000t)$
needs small steps for accuracy but is non-stiff. By contrast,

```math
\frac{dy}{dt} = -1000\bigl(y - \cos t\bigr) - \sin t, \qquad y(0) = 0
```

has exact solution $y(t) = \cos t - e^{-1000t}$; after the initial transient,
the solution tracks $\cos t$ smoothly, yet explicit methods remain constrained
to step sizes $h \lesssim 0.003$ for stability.

### Comparing `Tsit45` and `Bdf` on Non-Stiff vs Stiff Problems

```julia
using DiffSol

# 1. Non-stiff logistic growth: y' = 2y(1 - y/10), y(0) = 0.5
ode_logistic = DiffSol.Ode("""
u { 0.5 }
F { 2.0 * u * (1.0 - u / 10.0) }
"""; matrix_type = DiffSol.NalgebraDense, linear_solver = DiffSol.Lu)

# 2. Stiff rapid relaxation: y' = -1000(y - cos(t)) - sin(t), y(0) = 0
ode_stiff = DiffSol.Ode("""
u { 0.0 }
F { -1000.0 * (u - cos(t)) - sin(t) }
"""; matrix_type = DiffSol.NalgebraDense, linear_solver = DiffSol.Lu)

for (label, ode, tf) in [("Non-stiff logistic", ode_logistic, 5.0),
                         ("Stiff relaxation", ode_stiff, 10.0)]
    for solver in (DiffSol.Tsit45, DiffSol.Bdf)
        ode.ode_solver = solver
        sol = solve(ode, Float64[], tf)
        println(rpad(label, 20), " | ", rpad(string(solver), 16),
                " | steps = ", sol.nts, " | y(tf) = ", sol.ys[1, end])
    end
end
```

- On **non-stiff** problems, `DiffSol.Tsit45` requires far fewer steps and no
  nonlinear solves.
- On **stiff** problems, `DiffSol.Bdf` avoids stability limits and takes an
  order of magnitude fewer steps (e.g., ~188 steps for BDF vs ~2978 for Tsit45).
- As a rule of thumb, start with `DiffSol.Tsit45` for smooth non-stiff ODEs and
  `DiffSol.Bdf` for stiff ODEs/DAEs, comparing `DiffSol.TrBdf2` and
  `DiffSol.Esdirk34` when needed.

---

## 2. Events and Multistep Solvers (`Bdf` vs `Esdirk34`)

Multistep methods like `DiffSol.Bdf` rely on solution history from past steps
to reach high order. Frequent state jumps invalidate that history and force BDF
to restart at first order after every event. One-step implicit Runge-Kutta
methods such as `DiffSol.Esdirk34` or `DiffSol.TrBdf2` keep no multistep
history and maintain their order immediately after each jump.

### Stiff Slow Manifold with Periodic Jumps

Consider the stiff system with eigenvalues $-1$ and $-1000$ (stiffness ratio
1000):

```math
\begin{aligned}
y_1' &= -y_1, \\
y_2' &= 999 y_1 - 1000 y_2,
\end{aligned}
\qquad y(0) = \begin{pmatrix} 1 \\ 1 \end{pmatrix}
```

subject to periodic jumps $y(t_k^+) = y(t_k^-) + (1, 1)^T$ along the slow
eigenvector at $t_k = 0.05k$:

```julia
using DiffSol

ode = DiffSol.Ode("""
tevent_i { 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50 }
u_i {
    y1 = 1.0,
    y2 = 1.0,
}
F_i {
    -y1,
    999.0 * y1 - 1000.0 * y2,
}
stop_i {
    t - tevent_i,
}
reset_i {
    y1 + 1.0,
    y2 + 1.0,
}
"""; matrix_type = DiffSol.NalgebraDense, linear_solver = DiffSol.Lu)

ode.rtol = 1e-8
ode.atol = 1e-10

for solver in (DiffSol.Bdf, DiffSol.Esdirk34, DiffSol.TrBdf2)
    ode.ode_solver = solver
    sol = solve(ode, Float64[], 0.55)
    println(rpad(string(solver), 16), " | output points = ", sol.nts,
            " | final = ", Tuple(sol.ys[:, end]))
end
```

At tight tolerances with frequent discontinuities, `DiffSol.Esdirk34` can take
significantly fewer steps than `DiffSol.Bdf`. If events strongly excite fast
transients, however, `Bdf` may still win, so benchmark both on your model.

---

## 3. Solving Many ODEs in Parallel (CPU Ensemble)

Parameter sweeps and Monte Carlo ensembles parallelize naturally across CPU
threads in Julia (`julia -t auto`).

**Important:** A single `DiffSol.Ode` handle mutates internal state when
solving and must **not** be shared across threads. Allocate one `Ode` per
thread (mirroring the `ThreadLocal` pattern in the Rust `diffsol` book):

```julia
using DiffSol
using Statistics

const ENSEMBLE_CODE = """
in { r = 1.0 }
k { 10.0 }
u { 0.5 }
F { r * u * (1.0 - u / k) }
"""

function run_ensemble(rs::Vector{Float64}, t_eval)
    n_samples = length(rs)
    n_times = length(t_eval)
    trajectories = Matrix{Float64}(undef, n_times, n_samples)

    # One independent Ode instance per thread (JIT-compiled once per thread)
    nthreads = Threads.maxthreadid()
    odes = [DiffSol.Ode(ENSEMBLE_CODE;
                matrix_type = DiffSol.NalgebraDense,
                linear_solver = DiffSol.Lu,
                ode_solver = DiffSol.Tsit45)
            for _ in 1:nthreads]

    Threads.@threads for i in 1:n_samples
        tid = Threads.threadid()
        sol = DiffSol.solve_dense(odes[tid], [rs[i]], t_eval)
        @inbounds trajectories[:, i] .= view(sol.ys, 1, :)
    end

    q05 = [quantile(view(trajectories, j, :), 0.05) for j in 1:n_times]
    q50 = [quantile(view(trajectories, j, :), 0.50) for j in 1:n_times]
    q95 = [quantile(view(trajectories, j, :), 0.95) for j in 1:n_times]
    return q05, q50, q95
end

rs = exp.(0.2 .* randn(1000))
t_eval = collect(0.0:0.1:5.0)
q05, q50, q95 = run_ensemble(rs, t_eval)
println("t = ", t_eval[end], ": 5%/50%/95% = ", (q05[end], q50[end], q95[end]))
```

GPU ensemble batching and parallel-in-time (DEER) solvers are currently
Rust-crate-only features and are not exposed through `diffsol-c` / `DiffSol.jl`.

---

## 4. Benchmarks

The upstream [diffsol Benchmarks](https://martinjrobins.github.io/diffsol/benchmarks/benchmarks.html)
and [pydiffsol](https://pydiffsol.readthedocs.io/en/latest/) compare `diffsol`
against:

- **SUNDIALS** (CVODE / IDA in C)
- **Diffrax** (JAX-based Python ODE/SDE solvers)
- **CasADi** (C++ symbolic/numerical optimization and ODE/DAE framework)

on standard problems including Lotka-Volterra and the stiff Robertson DAE.

When benchmarking in Julia (e.g., with `BenchmarkTools.jl`), construct the
`DiffSol.Ode` once **outside** the timed loop so JIT compilation time is not
counted in per-solve timings:

```julia
using DiffSol

# Construct & JIT-compile once outside the benchmark loop
ode = DiffSol.Ode("""
a { 2.0/3.0 } b { 4.0/3.0 } c { 1.0 } d { 1.0 }
u_i { y1 = 1, y2 = 1 }
F_i { a * y1 - b * y1 * y2, c * y1 * y2 - d * y2 }
"""; matrix_type = DiffSol.NalgebraDense, linear_solver = DiffSol.Lu, ode_solver = DiffSol.Bdf)

# Warm-up, then time
solve(ode, Float64[], 40.0)
@time solve(ode, Float64[], 40.0)
```
