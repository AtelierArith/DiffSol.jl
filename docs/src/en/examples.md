# Modelling & Examples

This page ports the complete set of modelling examples from
[Modelling with Diffsol](https://martinjrobins.github.io/diffsol/) and the
[pydiffsol documentation](https://pydiffsol.readthedocs.io/en/latest/) to
`DiffSol.jl`. The figures below are rendered with `Plots.jl` using
`DiffSol.jl`'s built-in `RecipesBase` recipe (`plot(solution)`).

For sensitivity analysis and parameter fitting (Lotka-Volterra fitting,
spring-mass adjoint fitting, and Neural ODEs), see
[Sensitivity Analysis & Fitting](sensitivity.md). For stiffness comparisons,
event-driven multistep overhead, and CPU parallel ensembles, see
[Performance & Benchmarks](performance.md).

---

## 1. Explicit First-Order ODEs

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

```@example ex_lv_en
using DiffSol
using Plots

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

p = plot(; xlabel = "prey", ylabel = "predator", title = "Lotka-Volterra Phase Portrait")
for y0 in 1.0:5.0
    solution = solve(ode, [y0], 40.0)
    plot!(p, solution; idxs = (1, 2), label = "y0 = $(Int(y0))")
end
p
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

```@example ex_smd_en
using DiffSol
using Plots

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

t_eval = 0.0:0.1:20.0
solution = DiffSol.solve_dense(ode, Float64[], t_eval)

plot(solution; label = ["position x" "velocity v"], lw = 2, title = "Spring-Mass-Damper")
```

Passing `t_eval` to `solve_dense` returns position and velocity directly at
every requested timestamp.

---

## 3. Discrete Events

Systems with discontinuous state changes triggered at specific times or state
conditions are expressed in DiffSL using `stop`/`stop_i` (root-finding) and
`reset`/`reset_i` (state updates).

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

```@example ex_pk_en
using DiffSol
using Plots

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

plot(solution; label = ["qc (central)" "qp1 (peripheral)"], ylabel = "amount", lw = 2,
     title = "2-Compartment Drug Delivery")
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

```@example ex_ball_en
using DiffSol
using Plots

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

t_eval = 0.0:0.01:10.0
solution = DiffSol.solve_dense(ode, [9.81, 10.0, 0.8], t_eval)

plot(solution; idxs = 1, label = "height x", ylabel = "x [m]", lw = 2, title = "Bouncing Ball")
```

The small offset `1e-12` in `reset_i` nudges the ball slightly above $x = 0$ so
the root-finder does not immediately re-trigger on the next step.

---

## 4. Hybrid ODEs

Systems that switch between multiple modes of behaviour over time (hybrid ODEs)
are formulated as a family of ODEs indexed by a discrete model index $N$:

```math
\begin{aligned}
\frac{d\mathbf{y}}{dt} &= \mathbf{f}_N(\mathbf{y}, t, \mathbf{p}), \\
\mathbf{y}(0) &= \mathbf{y}_0, \\
\mathbf{y}^+ &= \mathbf{r}_N(\mathbf{y}^-, t_e, \mathbf{p})
\quad \text{when} \quad 0 = \mathbf{s}_N(\mathbf{y}, t_e, \mathbf{p})
\end{aligned}
```

In `diffsol-c` and `DiffSol.jl`, integration starts at $t = 0$ with $N = 0$.
Whenever component $i$ of `stop_i` crosses zero, the solver sets $N \leftarrow i$,
applies `reset_i`, and continues integrating to the final time.

### Dosing Protocols (Three-Dose Protocol)

A three-dose protocol administers $d_0 = 1000$, $d_1 = 500$, and $d_2 = 2000$ ng
at $t_0 = 0$, $t_1 = 6$, and $t_2 = 12$ hours. Using the stopping vector

```math
\mathbf{s}(\mathbf{y}, t) = \begin{bmatrix} 1 \\ t - 6 \\ t - 12 \end{bmatrix}
```

ensures index 0 never triggers, while $t = 6$ sets $N = 1$ and $t = 12$ sets
$N = 2$ so `reset_i` adds `doses_i[N]` to the central compartment:

```julia
using DiffSol

ode = DiffSol.Ode("""
Vc { 1000.0 } Vp1 { 1000.0 } CL { 100.0 } Qp1 { 50.0 }
doses_i { 1000.0, 500.0, 2000.0 }
u_i {
    qc = doses_i[0],
    qp1 = 0,
}
F_i {
    -qc / Vc * CL - Qp1 * (qc / Vc - qp1 / Vp1),
    Qp1 * (qc / Vc - qp1 / Vp1),
}
stop_i {
    1.0,
    t - 6.0,
    t - 12.0,
}
reset_i {
    qc + doses_i[N],
    qp1,
}
"""; matrix_type = DiffSol.NalgebraDense,
     linear_solver = DiffSol.Lu,
     ode_solver = DiffSol.Bdf)

solution = solve(ode, Float64[], 24.0)
solution.ys[:, end]
```

### Epidemic SIR Model with Policy Switching (Hysteresis)

In an SIR model with susceptible ($S$), infected ($I$), and recovered ($R$)
compartments, the transmission rate $\beta_N$ switches between an open policy
($N = 0$, $\beta_{\text{open}} = 0.3$) and lockdown ($N = 1$,
$\beta_{\text{lockdown}} = 0.08$):

```math
\begin{aligned}
\frac{dS}{dt} &= -\beta_N \frac{S I}{P}, \\
\frac{dI}{dt} &= \beta_N \frac{S I}{P} - \gamma I, \\
\frac{dR}{dt} &= \gamma I
\end{aligned}
```

Hysteresis is encoded via $\mathbf{s}(\mathbf{y}, t) = [I - I_{\text{low}},\, I - I_{\text{high}}]^T$
with $I_{\text{low}} = 20$ and $I_{\text{high}} = 100$: crossing $I_{\text{high}}$
activates lockdown ($N = 1$), and crossing $I_{\text{low}}$ returns to the open
policy ($N = 0$).

```@example ex_sir_en
using DiffSol
using Plots

ode = DiffSol.Ode("""
population { 1000.0 }
gamma { 0.1 }
beta_i {
    0.3,
    0.08,
}
threshold_i {
    20.0,
    100.0,
}
u_i {
    S = 999.0,
    I = 1.0,
    R = 0.0,
}
F_i {
    -beta_i[N] * S * I / population,
    beta_i[N] * S * I / population - gamma * I,
    gamma * I,
}
stop_i {
    I - threshold_i,
}
reset_i {
    S,
    I,
    R,
}
"""; matrix_type = DiffSol.NalgebraDense,
     linear_solver = DiffSol.Lu,
     ode_solver = DiffSol.Bdf)

solution = solve(ode, Float64[], 300.0)

plot(solution; label = ["S" "I" "R"], ylabel = "population", lw = 2,
     title = "Epidemic SIR with Policy Switching")
```

**Note:** Even though the state $(S, I, R)$ is continuous across policy
switches, specifying the identity reset `reset_i { S, I, R }` instructs
`DiffSol.jl` (`diffsol-c`) to update `N` to the triggered root index and keep
integrating (omitting `reset_i` stops integration at the first root).

---

## 5. DAEs via the Mass Matrix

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

```@example ex_lrc_en
using DiffSol
using Plots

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

plot(solution; label = "iR", ylabel = "current [A]", lw = 2, title = "LRC Low-Pass Filter")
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

```@example ex_robertson_en
using DiffSol
using Plots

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
t_eval = 10.0 .^ range(-5, 10; length = 200)
solution = DiffSol.solve_dense(ode, params, t_eval)

ys, ts = solution.ys, solution.ts
plot(ts, [ys[1, :], 1e4 .* ys[2, :], ys[3, :]];
     xaxis = :log10, xlabel = "t", ylabel = "concentration",
     label = ["x" "1e4 * y" "z"], lw = 2, title = "Robertson Stiff DAE")
```

Because $y$ remains on the order of $10^{-5}$, setting a tight `atol` enables
accurate integration across the entire time span from $t = 0$ to
$t = 4 \times 10^{10}$.

---

## 6. Partial Differential Equations (Method of Lines)

Discretizing spatial derivatives on a grid turns a PDE into a system of ODEs.

### 1D Heat Equation

The 1D heat equation

```math
\frac{\partial u}{\partial t} = D \frac{\partial^2 u}{\partial x^2}
```

is discretized on 21 grid points with Dirichlet boundary conditions and an
elevated initial temperature in the center 10 points. `A_ij` is the second-order
finite-difference matrix and `b_i` encodes the boundary conditions:

```@example ex_heat_en
using DiffSol
using Plots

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

t_eval = [0.0, 0.01, 0.05, 0.1, 0.2]
solution = DiffSol.solve_dense(ode, Float64[], t_eval)

x_grid = range(0.0, 1.0; length = 21)
ys = solution.ys
plot(x_grid, ys;
     xlabel = "x", ylabel = "temperature u",
     label = permutedims(["t = $t" for t in t_eval]),
     lw = 2, title = "1D Heat Equation")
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

### Physics-Based Battery Simulation (Single Particle Model / SPM)

The Single Particle Model (SPM) of a lithium-ion battery models 1D radial
diffusion of lithium-ion concentrations $c_n, c_p$ inside representative
negative and positive electrode particles:

```math
\frac{\partial c_i}{\partial t} = \nabla \cdot (D_i \nabla c_i),
\qquad
\left.\frac{\partial c_i}{\partial r}\right|_{r=0} = 0,
\quad
\left.\frac{\partial c_i}{\partial r}\right|_{r=R_i} = -j_i,
\quad
\left.c_i\right|_{t=0} = c_i^0
```

with interfacial fluxes $j_n = \frac{I}{a_n \delta_n F \mathcal{A}}$ and
$j_p = \frac{-I}{a_p \delta_p F \mathcal{A}}$ determined by the applied
current $I$. The terminal voltage output combines open-circuit potentials $U_i$
and Butler-Volmer overpotentials $\eta_i$:

```math
V = U_p(x_p^s) - U_n(x_n^s) + \eta_p - \eta_n,
\qquad
\eta_i = \frac{2 R T}{F} \sinh^{-1}\!\left(\frac{j_i F}{2 i_{0,i}}\right)
```

and the simulation terminates via root-finding when the terminal voltage hits
cutoff thresholds $V_{\max} - V = 0$ or $V - V_{\min} = 0$.

Using a discretized DiffSL file (`spm.ds`) generated by
[PyBaMM](https://pybamm.org/) and
[pybamm2diffsl](https://github.com/martinjrobins/pybamm2diffsl), you can solve
the SPM across multiple C-rates in Julia with the sparse backend
`DiffSol.FaerSparse`:

```julia
using DiffSol

# Load a DiffSL file generated by PyBaMM + pybamm2diffsl
spm_code = read("spm.ds", String)

ode = DiffSol.Ode(spm_code;
    matrix_type = DiffSol.FaerSparse,
    linear_solver = DiffSol.Lu,   # or DiffSol.Klu if built with SuiteSparse
    ode_solver = DiffSol.Bdf,
)

for current in (0.5, 1.0, 2.0, 4.0)
    sol = solve(ode, [current], 3600.0)
    println("I = ", current, " A -> final t = ", sol.ts[end], " s, V = ", sol.ys[1, end])
end
```
