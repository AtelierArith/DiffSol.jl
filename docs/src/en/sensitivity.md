# Sensitivity Analysis & Fitting

This page ports the **Forward Sensitivity Analysis** and **Backwards
Sensitivity Analysis** chapters and fitting examples from
[Modelling with Diffsol](https://martinjrobins.github.io/diffsol/) to
`DiffSol.jl`.

!!! note "LLVM Build Required"
    Forward sensitivities ([`DiffSol.solve_fwd_sens`](@ref)) and adjoints
    ([`DiffSol.solve_continuous_adjoint`](@ref),
    [`DiffSol.solve_adjoint_fwd`](@ref), [`DiffSol.solve_adjoint_bkwd`](@ref))
    rely on DiffSL automatic differentiation and require an **LLVM build**.
    See [Installation](installation.md) for setup instructions.

---

## 1. Forward Sensitivity Analysis

Differentiating the ODE system

```math
\frac{dy}{dt} = f(t, y, p), \qquad y(t_0) = y_0(p)
```

with respect to the parameters $p$ gives the sensitivity equations for
$\frac{dy}{dp}$:

```math
\frac{d}{dt}\frac{dy}{dp} = \frac{\partial f}{\partial y}\frac{dy}{dp} + \frac{\partial f}{\partial p},
\qquad
\frac{dy}{dp}(t_0) = \frac{dy_0}{dp}
```

Rather than discretizing the continuous sensitivity equations separately,
`diffsol` differentiates the discrete steps of the solver directly (forward-mode
AD of the solver steps).

- **Error control:** By default, sensitivities are excluded from adaptive
  step-size control. Set both `ode.sens_rtol` and `ode.sens_atol` to include
  them.
- **Scaling:** Each additional parameter adds another sensitivity system, so
  forward sensitivities are best suited to small-to-moderate parameter counts
  (up to a few dozen). For large parameter counts (e.g. $>100$), prefer
  backwards/adjoint sensitivity analysis.
- **DiffSL automation:** DiffSL generates $\frac{\partial f}{\partial p}$ and
  $\frac{dy_0}{dp}$ automatically via Enzyme AD.

### Example: Fitting a Predator-Prey Model to Data

We fit parameters $(b, d)$ of the Lotka-Volterra model to synthetic data
$\hat{y}_i$ by minimizing the sum-of-squares loss

```math
\text{loss}(p) = \sum_i \|y_i(p) - \hat{y}_i\|_2^2,
\qquad
\frac{\partial \text{loss}}{\partial p} = 2 \sum_i (y_i(p) - \hat{y}_i) \cdot \frac{\partial y_i}{\partial p}
```

`DiffSol.solve_fwd_sens` returns both the trajectory `sol.ys` and the
per-parameter sensitivity matrices `sol.sens[k]` in a single pass:

```julia
using DiffSol

const LV_CODE = """
in_i { b = 1.3333333333333333, d = 1.0 }
a { 0.6666666666666666 }
c { 1.0 }
u_i {
    y1 = 1.0,
    y2 = 1.0,
}
F_i {
    a * y1 - b * y1 * y2,
    c * y1 * y2 - d * y2,
}
out_i {
    y1,
    y2,
}
"""

if DiffSol.sensitivities_supported()
    ode = DiffSol.Ode(LV_CODE;
        matrix_type = DiffSol.NalgebraDense,
        linear_solver = DiffSol.Lu,
        ode_solver = DiffSol.Bdf,
    )

    t_data = collect(0.0:0.5:20.0)
    p_true = [4.0 / 3.0, 1.0]
    y_data = DiffSol.solve_dense(ode, p_true, t_data).ys

    function loss_and_grad(p)
        sol = DiffSol.solve_fwd_sens(ode, p, t_data)
        resid = sol.ys .- y_data
        loss = sum(abs2, resid)
        grad = [2.0 * sum(resid .* sol.sens[k]) for k in 1:ode.nparams]
        return loss, grad
    end

    # Pass loss_and_grad directly to an optimizer such as Optim.jl's LBFGS()
    p0 = [1.2, 0.9]
    loss0, grad0 = loss_and_grad(p0)
    println("initial loss = ", loss0, ", grad = ", grad0)
end
```

---

## 2. Backwards / Adjoint Sensitivity Analysis

Backwards sensitivity analysis starts from a scalar loss function $G(p)$ and
computes $\frac{dG}{dp}$ at a cost that is **nearly independent of the number
of parameters $n_p$**. `diffsol` supports two classes of loss functions:

1. **Continuous time integral:**
   ```math
   G(p) = \int_0^{t_f} g(t, u)\,dt
   ```
2. **Sum at discrete observation times:**
   ```math
   G(p) = \sum_{j=1}^n h_j(t_j, u(t_j))
   ```

Two complementary methods are available:

### Continuous Adjoint Equations (Optimise-then-Discretise)

Introducing a Lagrange multiplier $\lambda(t)$ for $M \frac{du}{dt} = f(t, u, p)$
yields the backwards adjoint ODE

```math
M^T \frac{d\lambda}{dt} = -f_u^T \lambda - g_u^T, \qquad \lambda(t_f) = 0
```

with parameter gradient

```math
\frac{dG}{dp} = \lambda^T(0) M u_p(0) + \int_0^{t_f} \bigl(g_p + \lambda^T f_p\bigr)\,dt
```

- The forward pass stores checkpoints so the backward pass can interpolate $u(t)$.
- Supports singular mass matrices $M = \mathrm{diag}(M_{dd}, 0)$ (DAEs) and
  `reset` events (reset adjoints do not currently support a mass matrix).
- In `DiffSol.jl`, use [`DiffSol.solve_continuous_adjoint`](@ref) for
  continuous integrals, and [`DiffSol.solve_adjoint_fwd`](@ref) +
  [`DiffSol.solve_adjoint_bkwd`](@ref) for discrete-time objectives.

### Discrete Gradients / Reverse-Mode AD of Solver Steps (Discretise-then-Optimise)

Instead of integrating a separate adjoint ODE, reverse-mode AD records each
forward step $s_{i+1} = \Phi(s_i, p)$ and interpolation $u(t_j) = h(s_{k(j)}, t_j)$
and propagates vector-Jacobian products (VJPs) backwards through the tape:

```math
\bar{s}_i = \left(\frac{\partial \Phi}{\partial s_i}\right)^T \bar{s}_{i+1},
\qquad
\bar{p} \mathrel{+}= \left(\frac{\partial \Phi}{\partial p}\right)^T \bar{s}_{i+1}
```

- For implicit solvers, the Implicit Function Theorem avoids differentiating
  through Newton iterations.
- Produces the exact gradient of the numerical solver output (matching what the
  optimizer sees) and is typically much faster than continuous adjoints (e.g.,
  ~9x faster per gradient and ~4x faster full fit on the spring-mass problem).
- Limitations: $M$ must be parameter-independent, only discrete-time losses are
  supported (no `integrate_out`), and `stop`/`reset` events are not supported.

### Example: Fitting a Spring-Mass Model to Data

We fit spring stiffness $k$ and damping $c$ using the output gradient
$\frac{\partial \text{loss}}{\partial y_i} = 2(y_i(p) - \hat{y}_i)$ passed as
`dgdu` (`nout × nts`) to [`DiffSol.solve_adjoint_bkwd`](@ref):

```julia
using DiffSol

const SPRING_CODE = """
in_i { k = 1.0, c = 0.1 }
m { 1.0 }
u_i {
    x = 1.0,
    v = 0.0,
}
F_i {
    v,
    -k / m * x - c / m * v,
}
out_i {
    x,
}
"""

if DiffSol.sensitivities_supported()
    ode = DiffSol.Ode(SPRING_CODE;
        matrix_type = DiffSol.NalgebraDense,
        linear_solver = DiffSol.Lu,
        ode_solver = DiffSol.Bdf,
    )

    t_data = collect(0.0:0.1:5.0)
    p_true = [1.0, 0.1]
    y_data = DiffSol.solve_dense(ode, p_true, t_data).ys

    function adjoint_loss_and_grad(p)
        fwd = DiffSol.solve_adjoint_fwd(ode, p, t_data)
        resid = fwd.ys .- y_data
        loss = sum(abs2, resid)
        dgdu = 2.0 .* resid                        # nout × nts
        grad = DiffSol.solve_adjoint_bkwd(ode, fwd, dgdu)
        return loss, grad
    end

    p0 = [0.9, 0.09]
    loss0, grad0 = adjoint_loss_and_grad(p0)
    println("initial loss = ", loss0, ", grad = ", grad0)
end
```

Pairing `adjoint_loss_and_grad` with `Optim.jl`'s `LBFGS()` recovers the true
parameters `[1.0, 0.1]` cleanly.

### Example: Weather Prediction Using Neural ODEs

A Neural ODE replaces the right-hand side of an ODE with a neural network
$f(y, p)$:

```math
\frac{dy}{dt} = f(y, p)
```

When the network has thousands of parameters ($n_p > 2000$), forward
sensitivities become prohibitively expensive whereas **adjoint sensitivity
analysis** computes gradients at a cost independent of $n_p$ (trained with
AdamW over progressively longer time windows).

- In the upstream Rust `diffsol` example, a 3-layer Equinox/JAX network is
  exported to ONNX and wrapped via Rust's `OdeEquations` trait
  (`NonLinearOp`, `NonLinearOpJacobian`, `NonLinearOpAdjoint`,
  `NonLinearOpSensAdjoint`) with `ort`.
- Because `DiffSol.jl` operates on DiffSL models via `diffsol-c`, custom ONNX
  Rust trait implementations cannot be plugged in directly; however, any small
  to medium neural/hybrid right-hand side expressed in DiffSL can be trained
  using the exact same `solve_adjoint_fwd` / `solve_adjoint_bkwd` workflow
  shown above.
