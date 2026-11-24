# Configuration through properties and the options handles.

const SPRING_CODE = """
k { 1.0 } m { 1.0 } c { 0.1 }
u_i { x = 1, v = 0 }
F_i { v, -k/m * x - c/m * v }
"""

@testset "properties" begin
    ode = DiffSol.Ode(SPRING_CODE)

    @test ode.rtol == 1e-6
    @test ode.atol == 1e-6
    @test ode.t0 == 0.0
    @test ode.h0 == 1.0
    @test ode.integrate_out === false
    @test ode.sens_rtol === nothing
    @test ode.sens_atol === nothing
    @test ode.out_rtol === nothing
    @test ode.out_atol === nothing
    @test ode.param_rtol === nothing
    @test ode.param_atol === nothing

    ode.rtol = 1e-8
    ode.atol = 1e-9
    ode.t0 = 0.0
    ode.h0 = 0.01
    @test ode.rtol == 1e-8
    @test ode.atol == 1e-9
    @test ode.h0 == 0.01

    ode.sens_rtol = 1e-4
    @test ode.sens_rtol == 1e-4
    ode.sens_rtol = nothing
    @test ode.sens_rtol === nothing

    ode.ode_solver = Esdirk34
    @test ode.ode_solver === Esdirk34
    ode.ode_solver = Bdf
    @test ode.ode_solver === Bdf

    ode.linear_solver = Lu
    @test ode.linear_solver === Lu

    @test :rtol in propertynames(ode)
    @test_throws ArgumentError ode.no_such_option
    @test_throws ArgumentError (ode.no_such_option = 1)
end

@testset "options handles" begin
    ode = DiffSol.Ode(SPRING_CODE)
    options = ode.options
    @test options.max_nonlinear_solver_iterations > 0
    options.max_nonlinear_solver_iterations = 15
    @test ode.options.max_nonlinear_solver_iterations == 15
    @test options.min_timestep > 0
    options.min_timestep = 1e-10
    @test ode.options.min_timestep == 1e-10
    @test_throws ArgumentError options.no_such_option

    ic = ode.ic_options
    @test ic.use_linesearch isa Bool
    @test ic.max_newton_iterations > 0
    ic.max_newton_iterations = 7
    @test ode.ic_options.max_newton_iterations == 7
    @test_throws ArgumentError ic.no_such_option

    @test occursin("SolverOptions(", sprint(show, options))
    @test occursin("ICOptions(", sprint(show, ic))
end

@testset "copy and serialization" begin
    ode = DiffSol.Ode(SPRING_CODE)
    ode.rtol = 1e-7

    # `copy` is a second handle to the same Rust solver, as in pydiffsol.
    shallow = copy(ode)
    shallow.rtol = 1e-5
    @test ode.rtol == 1e-5

    if serialization_supported()
        independent = deepcopy(ode)
        independent.rtol = 1e-3
        @test ode.rtol == 1e-5
        restored = from_json(to_json(ode))
        @test restored.code == ode.code
        @test restored.rtol == ode.rtol
        @test solve(restored, Float64[], 1.0).ys ≈ solve(ode, Float64[], 1.0).ys
    else
        # Cranelift does not serialize JIT bytecode.
        @test_throws DiffSolError to_json(ode)
        @test_throws DiffSolError deepcopy(ode)
    end
end

@testset "module-level queries" begin
    @test version() isa String
    @test diffsol_c_version() isa String
    @test diffsol_version() isa String && !isempty(diffsol_version())
    @test diffsl_version() isa String && !isempty(diffsl_version())
    @test default_jit_backend() in ("cranelift", "llvm", "")
    @test is_klu_available() isa Bool
    @test is_sens_available() isa Bool
    @test sensitivities_supported() isa Bool
    @test serialization_supported() isa Bool
    # DiffSL derives sensitivity equations with autodiff: Cranelift-only builds
    # report it here rather than panicking inside the JIT.
    @test sensitivities_supported() == (default_jit_backend() == "llvm" && is_sens_available())
    @test serialization_supported() == (default_jit_backend() == "llvm")
end
