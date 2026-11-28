# Modelling & Examples

This page ports all modelling examples from
[Modelling with Diffsol](https://martinjrobins.github.io/diffsol/) and the
[pydiffsol documentation](https://pydiffsol.readthedocs.io/en/latest/) to
`DiffSol.jl`. Every example is self-contained with no plotting dependencies;
add `Plots.jl` or `CairoMakie.jl` separately if you want to visualize the
results.

---

## 1. First-Order ODEs

Any ODE system can be written as a system of first-order differential equations
$\frac{dy}{dt} = f(t, y, p)$, which is the standard form expected by `diffsol`.

### Population Dynamics (Lotka-Volterra Predator-Prey Model)

Two interacting populations, prey $x$ and predator $y$, evolve according to

```math
\begin{aligned}
\frac{dx}{dt} &= a x - b x y, \\
\frac{dy}{dt} &= c x y - d y
\end{aligned}
```

with $a = 2/3$, $b = 4/3$, $c = 1$, $d = 1$, and initial conditions
$x(0) = y(0) = 1$:

```julia
using DiffSol

ode = DiffSol.Ode("""
a { 2.0/3.0 } b { 4.0/3.0 } c { 1.0 } d { 1.0 }
u_i {
    y1 = 1,
    y2 = 1,
}
F_i {
    a * y1 - b * y1 * y2,
    c * y1 * y2 - d * y2,
}
"""; matrix_type = DiffSol.NalgebraDense,
     linear_solver = DiffSol.Lu,
     ode_solver = DiffSol.Bdf)

solution = solve(ode, Float64[], 40.0)

ys, ts = solution.ys, solution.ts

println(rpad("t", 8), rpad("prey", 12), "predator")
for index in 1:8:length(ts)
    println(rpad(round(ts[index]; digits = 2), 8),
            rpad(round(ys[1, index]; digits = 4), 12),
            round(ys[2, index]; digits = 4))
end
```

By exposing the initial condition as an input parameter `in { y0 = 1 }`, we can
sweep multiple phase-plane trajectories without recompiling the model:

```julia
ode = DiffSol.Ode("""
in { y0 = 1 }
a { 2.0/3.0 } b { 4.0/3.0 } c { 1.0 } d { 1.0 }
u_i {
    y1 = y0,
    y2 = y0,
}
F_i {
    a * y1 - b * y1 * y2,
    c * y1 * y2 - d * y2,
}
"""; linear_solver = DiffSol.Lu)

for y0 in 1.0:5.0
    solution = solve(ode, [y0], 40.0)
    ys = solution.ys
    prey, predator = ys[1, :], ys[2, :]
    println("y0 = ", y0,
            ": (prey, predator) = (", prey[end], ", ", predator[end], ")")
end
```

Because no `out` block is declared, the rows of `solution.ys` correspond to the
states $x$ and $y$. Plot `prey` against `predator` to draw the phase portrait.

---

## 2. Higher-Order ODEs

Higher-order ODEs are converted into a system of first-order ODEs by
introducing auxiliary variables for the intermediate derivatives.

### Spring-Mass-Damper System

A mass $m$ attached to a spring with stiffness $k$ and viscous damper $c$
obeys the second-order ODE

```math
m \frac{d^2x}{dt^2} = -k x - c \frac{dx}{dt}
```

Introducing velocity $v = dx/dt$ yields two first-order ODEs:

```math
\begin{aligned}
\frac{dx}{dt} &= v, \\
\frac{dv}{dt} &= -\frac{k}{m}x - \frac{c}{m}v
\end{aligned}
```

```julia
using DiffSol

ode = DiffSol.Ode("""
k { 1.0 } m { 1.0 } c { 0.1 }
u_i {
    x = 1,
    v = 0,
}
F_i {
    v,
    -k/m * x - c/m * v,
}
"""; matrix_type = DiffSol.NalgebraDense)

t_eval = 0.0:0.1:5.0
solution = DiffSol.solve_dense(ode, Float64[], t_eval)

solution.ts
solution.ys[1, :]   # position x
solution.ys[2, :]   # velocity v
```

Passing `t_eval` to `solve_dense` returns position and velocity directly at
every requested timestamp.

---

## 3. Discrete Events

Hybrid systems with discontinuous state changes triggered at specific times or
state conditions are expressed in DiffSL using `stop`/`stop_i` (root-finding)
and `reset`/`reset_i` (state updates).

### Compartmental Model of Drug Delivery (2-Compartment PK)

A two-compartment pharmacokinetic model tracks drug amounts in the central
compartment ($q_c$) and peripheral compartment ($q_{p1}$):

```math
\begin{aligned}
\frac{dq_c}{dt} &=
-\frac{q_c}{V_c} CL - Q_{p1}\left(\frac{q_c}{V_c} - \frac{q_{p1}}{V_{p1}}\right), \\
\frac{dq_{p1}}{dt} &=
Q_{p1}\left(\frac{q_c}{V_c} - \frac{q_{p1}}{V_{p1}}\right)
\end{aligned}
```

Discrete dosing times `tdose_i` and doses `dose_i` are handled via `stop_i` and
`reset_i`, where `N` is the index of the triggered event:

```julia
using DiffSol

ode = DiffSol.Ode("""
in_i {
    Vc = 1000.0,
    Vp1 = 1000.0,
    CL = 100.0,
    Qp1 = 50.0,
}
tdose_i { -1.0, 6.0, 12.0, 18.0 }
dose_i { 0.0, 1000.0, 2000.0, 1000.0 }
u_i {
    qc = 1000.0,
    qp1 = 0.0,
}
F_i {
    - qc / Vc * CL - Qp1 * (qc / Vc - qp1 / Vp1),
    Qp1 * (qc / Vc - qp1 / Vp1),
}
stop_i {
    tdose_i - t,
}
reset_i {
    qc + dose_i[N],
    qp1,
}
"""; matrix_type = DiffSol.NalgebraDense,
     ode_solver = DiffSol.Tsit45,
     linear_solver = DiffSol.Lu)

params = [1000.0, 1000.0, 100.0, 50.0]
solution = solve(ode, params, 24.0)

solution.ys[1, end]   # central compartment
solution.ys[2, end]   # peripheral compartment
```

### Bouncing Ball (State-Dependent Events)

A ball at height $x$ and velocity $v$ falls under gravity $g$ and rebounds off
the ground $x = 0$ with coefficient of restitution $e$:

```math
\begin{aligned}
\frac{dx}{dt} &= v, \\
\frac{dv}{dt} &= -g
\end{aligned}
```

When $x = 0$ is reached, the solver stops and resets the velocity to
$v^+ = -e v^-$:

```julia
using DiffSol

ode = DiffSol.Ode("""
in_i {
    g = 9.81,
    h = 10.0,
    e = 0.8,
}
u_i {
    x = h,
    v = 0.0,
}
F_i {
    v,
    -g,
}
stop {
    x,          // stop when x crosses 0
}
reset_i {
    1e-12,
    -e * v,
}
"""; matrix_type = DiffSol.NalgebraDense,
     ode_solver = DiffSol.Tsit45,
     linear_solver = DiffSol.Lu)

DiffSol.has_stop(ode)   # true

t_eval = 0.0:0.01:10.0
solution = DiffSol.solve_dense(ode, [9.81, 10.0, 0.8], t_eval)

solution.ys[1, end]   # final height
solution.ys[2, end]   # final velocity
```

The small offset `1e-12` in `reset_i` nudges the ball slightly above $x = 0$ so
the root-finder does not immediately re-trigger on the next step.

---

## 4. Mass Matrices and Semi-Explicit DAEs

Semi-explicit differential algebraic equations (DAEs) have the form

```math
M \frac{dy}{dt} = f(t, y, p)
```

In DiffSL, declare state derivatives in `dudt_i` and write $M \dot{y}$ in
`M_i` (with `0` for algebraic constraint rows). Because $M$ is singular, use an
implicit solver such as `DiffSol.Bdf`.

### Electrical Circuits (LRC Low-Pass Filter)

An LRC low-pass filter with currents $i_R, i_L, i_C$ and voltage $V$ produces
two differential equations and two algebraic equations from Kirchhoff's laws:

```math
\begin{aligned}
0 &= V - R i_R, \\
\frac{di_L}{dt} &= \frac{V_s - V}{L}, \\
0 &= i_L - i_R - i_C, \\
\frac{dV}{dt} &= \frac{i_C}{C}
\end{aligned}
```

```julia
using DiffSol

ode = DiffSol.Ode("""
R { 100.0 } L { 1.0 } C { 0.001 } V0 { 10 } omega { 100.0 }
Vs { V0 * sin(omega * t) }
u_i {
    iR = 0,
    iL = 0,
    iC = 0,
    V = 0,
}
dudt_i {
    diRdt = 0,
    diLdt = 0,
    diCdt = 0,
    dVdt = 0,
}
M_i {
    0,
    diLdt,
    0,
    dVdt,
}
F_i {
    V - R * iR,
    (Vs - V) / L,
    iL - iR - iC,
    iC / C,
}
out_i {
    iR,
}
"""; matrix_type = DiffSol.NalgebraDense)

solution = solve(ode, Float64[], 1.0)

solution.ys[1, end]   # output current iR
```

Because `out_i { iR }` is specified, `ode.nout` is 1 while `ode.nstates` is 4,
so `solution.ys` contains only $i_R$.

### Robertson Chemical Kinetics (Stiff DAE Benchmark)

The Robertson problem is a classic stiff chemical kinetics benchmark (also used
in `pydiffsol`'s benchmarks) involving three species $x, y, z$ with reaction
rates spanning many orders of magnitude. Writing mass conservation
$x + y + z = 1$ as an algebraic constraint yields a semi-explicit DAE:

```math
\begin{aligned}
\frac{dx}{dt} &= -k_1 x + k_2 y z, \\
\frac{dy}{dt} &= k_1 x - k_2 y z - k_3 y^2, \\
0 &= 1 - x - y - z
\end{aligned}
```

with $k_1 = 0.04$, $k_2 = 10^4$, $k_3 = 3 \times 10^7$, and initial state
$(x, y, z) = (1, 0, 0)$:

```julia
using DiffSol

ode = DiffSol.Ode("""
in_i { k1 = 0.04, k2 = 10000, k3 = 30000000 }
u_i {
    x = 1,
    y = 0,
    z = 0,
}
dudt_i {
    dxdt = 1,
    dydt = 0,
    dzdt = 0,
}
M_i {
    dxdt,
    dydt,
    0,
}
F_i {
    -k1 * x + k2 * y * z,
    k1 * x - k2 * y * z - k3 * y * y,
    1 - x - y - z,
}
out_i {
    x,
    y,
    z,
}
"""; matrix_type = DiffSol.NalgebraDense,
     linear_solver = DiffSol.Lu,
     ode_solver = DiffSol.Bdf)

ode.rtol = 1e-4
ode.atol = 1e-8

params = [0.04, 1e4, 3e7]
t_eval = [0.0, 0.4, 4.0, 40.0, 400.0, 4e3, 4e4, 4e5, 4e6, 4e7, 4e8, 4e9, 4e10]
solution = DiffSol.solve_dense(ode, params, t_eval)

ys, ts = solution.ys, solution.ts
println("t = ", ts[end], ": (x, y, z) = ", Tuple(ys[:, end]))
```

Because $y$ remains on the order of $10^{-5}$, setting a tight `atol` enables
accurate integration across the entire time span from $t = 0$ to
$t = 4 \times 10^{10}$.

---

## 5. Partial Differential Equations (Method of Lines)

Discretizing spatial derivatives on a grid turns a PDE into a system of ODEs.

### 1D Heat Equation

The 1D heat equation

```math
\frac{\partial u}{\partial t} = D \frac{\partial^2 u}{\partial x^2}
```

is discretized on 21 grid points with Dirichlet boundary conditions and an
elevated initial temperature in the center 10 points. `A_ij` is the second-order
finite-difference matrix and `b_i` encodes the boundary conditions:

```julia
using DiffSol

ode = DiffSol.Ode("""
D { 0.1 }
h { 1.0 / 21.0 }
g { 0.0 }
m { 1.0 }
A_ij {
    (0..20, 1..21): 1.0,
    (0..21, 0..21): -2.0,
    (1..21, 0..20): 1.0,
}
b_i {
    (0): g,
    (1:20): 0.0,
    (20): g,
}
u_i {
    (0:5): g,
    (5:15): g + m,
    (15:21): g,
}
heat_i { A_ij * u_j }
F_i {
    D * (heat_i + b_i) / (h * h)
}
out_i {
    u_i
}
"""; matrix_type = DiffSol.NalgebraDense)

solution = solve(ode, Float64[], 0.1)

size(solution.ys)          # (21, nts)
solution.ys[:, end]        # final temperature profile
```

For larger spatial grids, switch to `matrix_type = DiffSol.FaerSparse`. You can
also return multiple derived outputs from `out_i`, for example both Kelvin and
Celsius:

```text
out_i {
    u_i,
    u_i - 273.15
}
```

which produces a `42 × nts` matrix in `solution.ys`.
