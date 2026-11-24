# Two-state predator-prey system, adapted from pydiffsol's population dynamics
# example.
#
#     julia --project=. examples/population_dynamics.jl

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
"""; matrix_type = DiffSol.NalgebraDense, linear_solver = DiffSol.Lu, ode_solver = DiffSol.Bdf)

solution = solve(ode, Float64[], 40.0)

# Each property access copies the array out of Rust, so read them once.
ys, ts = solution.ys, solution.ts

println(rpad("t", 8), rpad("prey", 12), "predator")
for index in 1:8:length(ts)
    println(rpad(round(ts[index]; digits = 2), 8),
            rpad(round(ys[1, index]; digits = 4), 12),
            round(ys[2, index]; digits = 4))
end
