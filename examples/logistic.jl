# Logistic growth, the smallest end-to-end example.
#
#     julia --project=. examples/logistic.jl
#
# DiffSL declares the inputs (`in_i`), the state (`u`) and the right-hand side
# (`F`). The value of `r` is supplied by the parameter vector at solve time.

using DiffSol

code = """
in_i { r = 1, k = 1, y0 = 0.1 }
u { y0 }
F { r * u * (1.0 - u / k) }
"""

ode = DiffSol.Ode(code; linear_solver = DiffSol.Lu)
println(ode)

params = [2.0, 1.0, 0.1]          # r, k, y0
solution = solve(ode, params, 2.0)

exact(t) = params[2] * params[3] /
           (params[3] + (params[2] - params[3]) * exp(-params[1] * t))

error = maximum(abs.(solution.ys[1, :] .- exact.(solution.ts)))
println("$(length(solution.ts)) output points, final t = $(solution.ts[end])")
println("final u = $(solution.ys[1, end]), maximum error = $error")
