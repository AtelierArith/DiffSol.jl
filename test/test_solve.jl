# Solving, dense output and equation evaluation.

const LOGISTIC_CODE = """
in_i { r = 1, k = 1, y0 = 0.1 }
u { y0 }
F { r * u * (1.0 - u / k) }
"""

logistic_solution(t; r = 1.0, k = 1.0, y0 = 0.1) =
    k * y0 / (y0 + (k - y0) * exp(-r * t))

@testset "solve" begin
    ode = DiffSol.Ode(LOGISTIC_CODE)
    params = [1.0, 1.0, 0.1]

    @test ode.nstates == 1
    @test ode.nparams == 3
    @test ode.nout == 1
    @test !has_stop(ode)
    @test ode.code == LOGISTIC_CODE
    @test ode.scalar_type === F64
    @test ode.matrix_type === NalgebraDense
    @test ode.ode_solver === Bdf
    @test ode.linear_solver === DiffSol.Default
    @test ode.jit_backend isa JitBackendType

    solution = solve(ode, params, 0.4)
    ys, ts = solution.ys, solution.ts
    @test size(ys) == (1, length(ts))
    @test ts[1] == 0.0
    @test ts[end] == 0.4
    @test issorted(ts)
    @test maximum(abs.(ys[1, :] .- logistic_solution.(ts))) < 1e-6

    dense = solve_dense(ode, params, 0.0:0.1:0.4)
    @test dense.ts ≈ collect(0.0:0.1:0.4)
    @test maximum(abs.(dense.ys[1, :] .- logistic_solution.(dense.ts))) < 1e-6

    # Solution is a copy-on-read handle.
    ys[1, 1] = -Inf
    @test solution.ys[1, 1] == 0.1

    @test sprint(show, solution) == "Solution(1 states, $(length(ts)) time points)"
end

@testset "solver and matrix types" begin
    params = [1.0, 1.0, 0.1]
    for solver in (Bdf, Esdirk34, TrBdf2, Tsit45)
        ode = DiffSol.Ode(LOGISTIC_CODE; ode_solver = solver)
        solution = solve(ode, params, 0.4)
        @test maximum(abs.(solution.ys[1, :] .- logistic_solution.(solution.ts))) < 1e-5
    end
    for matrix in (NalgebraDense, FaerDense, FaerSparse)
        ode = DiffSol.Ode(LOGISTIC_CODE; matrix_type = matrix)
        solution = solve(ode, params, 0.4)
        @test maximum(abs.(solution.ys[1, :] .- logistic_solution.(solution.ts))) < 1e-6
    end
end

@testset "F32" begin
    ode = DiffSol.Ode(LOGISTIC_CODE; scalar_type = F32)
    @test ode.scalar_type === F32
    solution = solve(ode, [1.0, 1.0, 0.1], 0.4)
    @test eltype(solution.ys) === Float64   # solutions are always returned as Float64
    @test maximum(abs.(solution.ys[1, :] .- logistic_solution.(solution.ts))) < 1e-4
end

@testset "equation evaluation" begin
    ode = DiffSol.Ode(LOGISTIC_CODE)
    params = [1.0, 1.0, 0.1]

    @test y0(ode, params) ≈ [0.1]
    @test rhs(ode, params, 0.0, [0.25]) ≈ [0.1875]
    @test rhs_jac_mul(ode, params, 0.0, [0.25], [3.0]) ≈ [1.5]
    @test rhs(ode, [2.0, 1.0, 0.1], 0.0, [0.5]) ≈ [0.5]
end

@testset "parameter vector types" begin
    ode = DiffSol.Ode(LOGISTIC_CODE)
    @test solve(ode, [1, 1, 0.1], 0.1) isa Solution      # Vector{Int} → Float64
    @test solve(ode, (1.0, 1.0, 0.1), 0.1) isa Solution  # Tuple
    @test solve(ode, [1.0, 1.0, 0.1], 1) isa Solution    # final_time::Integer
end
