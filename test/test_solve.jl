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
    @test !DiffSol.has_stop(ode)
    @test ode.code == LOGISTIC_CODE
    @test ode.scalar_type === Float64
    @test ode.matrix_type === DiffSol.NalgebraDense
    @test ode.ode_solver === DiffSol.Bdf
    @test ode.linear_solver === DiffSol.Default
    @test ode.jit_backend isa DiffSol.JitBackendType

    solution = solve(ode, params, 0.4)
    ys, ts = solution.ys, solution.ts
    @test size(ys) == (1, length(ts))
    @test ts[1] == 0.0
    @test ts[end] == 0.4
    @test issorted(ts)
    @test maximum(abs.(ys[1, :] .- logistic_solution.(ts))) < 1e-6

    dense = DiffSol.solve_dense(ode, params, 0.0:0.1:0.4)
    @test dense.ts ≈ collect(0.0:0.1:0.4)
    @test maximum(abs.(dense.ys[1, :] .- logistic_solution.(dense.ts))) < 1e-6

    # Solution is a copy-on-read handle.
    ys[1, 1] = -Inf
    @test solution.ys[1, 1] == 0.1

    @test sprint(show, solution) == "Solution{Float64}(1 states, $(length(ts)) time points)"
end

@testset "solver and matrix types" begin
    params = [1.0, 1.0, 0.1]
    for solver in (DiffSol.Bdf, DiffSol.Esdirk34, DiffSol.TrBdf2, DiffSol.Tsit45)
        ode = DiffSol.Ode(LOGISTIC_CODE; ode_solver = solver)
        solution = solve(ode, params, 0.4)
        @test maximum(abs.(solution.ys[1, :] .- logistic_solution.(solution.ts))) < 1e-5
    end
    for matrix in (DiffSol.NalgebraDense, DiffSol.FaerDense, DiffSol.FaerSparse)
        ode = DiffSol.Ode(LOGISTIC_CODE; matrix_type = matrix)
        solution = solve(ode, params, 0.4)
        @test maximum(abs.(solution.ys[1, :] .- logistic_solution.(solution.ts))) < 1e-6
    end
end

@testset "Float32 solver" begin
    ode = DiffSol.Ode(LOGISTIC_CODE; scalar_type = Float32)
    @test ode isa DiffSol.Ode{Float32}
    @test ode.scalar_type === Float32
    solution = solve(ode, [1.0, 1.0, 0.1], 0.4)
    @test solution isa Solution{Float32}
    @test eltype(solution.ys) === Float32
    @test eltype(solution.ts) === Float32
    @test eltype(DiffSol.y0(ode, [1.0, 1.0, 0.1])) === Float32
    @test maximum(abs.(solution.ys[1, :] .- logistic_solution.(solution.ts))) < 1e-4

    # The same model in Float64, for reference.
    reference = solve(DiffSol.Ode(LOGISTIC_CODE), [1.0, 1.0, 0.1], 0.4)
    @test reference isa Solution{Float64}
    @test maximum(abs.(Float64.(solution.ys[1, :]) .- logistic_solution.(Float64.(solution.ts)))) < 1e-4
    @test abs(solution.ys[1, end] - reference.ys[1, end]) < 1e-4
end

@testset "scalar_type is a Julia type" begin
    ode = DiffSol.Ode(LOGISTIC_CODE)
    @test ode isa DiffSol.Ode{Float64}
    @test solve(ode, [1.0, 1.0, 0.1], 0.1) isa Solution{Float64}
    @test_throws ArgumentError DiffSol.Ode(LOGISTIC_CODE; scalar_type = BigFloat)
    @test_throws ArgumentError DiffSol.Ode(LOGISTIC_CODE; scalar_type = Int)
end

@testset "equation evaluation" begin
    ode = DiffSol.Ode(LOGISTIC_CODE)
    params = [1.0, 1.0, 0.1]

    @test DiffSol.y0(ode, params) ≈ [0.1]
    @test DiffSol.rhs(ode, params, 0.0, [0.25]) ≈ [0.1875]
    @test DiffSol.rhs(ode, (1.0, 1.0, 0.1), 0.0, (0.25,)) ≈ [0.1875]
    @test DiffSol.rhs_jac_mul(ode, params, 0.0, [0.25], [3.0]) ≈ [1.5]
    @test DiffSol.rhs_jac_mul(ode, (1.0, 1.0, 0.1), 0.0, (0.25,), (3.0,)) ≈ [1.5]
    @test DiffSol.rhs(ode, [2.0, 1.0, 0.1], 0.0, [0.5]) ≈ [0.5]
end

@testset "parameter vector types" begin
    ode = DiffSol.Ode(LOGISTIC_CODE)
    @test solve(ode, [1, 1, 0.1], 0.1) isa Solution      # Vector{Int} → Float64
    @test solve(ode, (1.0, 1.0, 0.1), 0.1) isa Solution  # Tuple
    @test solve(ode, [1.0, 1.0, 0.1], 1) isa Solution    # final_time::Integer
end
