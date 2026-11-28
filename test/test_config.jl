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

    ode.ode_solver = DiffSol.Esdirk34
    @test ode.ode_solver === DiffSol.Esdirk34
    ode.ode_solver = DiffSol.Bdf
    @test ode.ode_solver === DiffSol.Bdf

    ode.linear_solver = DiffSol.Lu
    @test ode.linear_solver === DiffSol.Lu

    @test :rtol in propertynames(ode)
    @test_throws ArgumentError ode.no_such_option
    @test_throws ArgumentError (ode.no_such_option = 1)
end

@testset "options handles" begin
    ode = DiffSol.Ode(SPRING_CODE)
    options = ode.options
    @test options.max_nonlinear_solver_iterations isa Int
    @test options.max_nonlinear_solver_iterations > 0
    options.max_nonlinear_solver_iterations = 15
    @test ode.options.max_nonlinear_solver_iterations == 15
    @test options.min_timestep > 0
    options.min_timestep = 1e-10
    @test ode.options.min_timestep == 1e-10
    @test_throws ArgumentError options.no_such_option

    ic = ode.ic_options
    @test ic.use_linesearch isa Bool
    @test ic.max_newton_iterations isa Int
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

    if DiffSol.serialization_supported()
        independent = deepcopy(ode)
        independent.rtol = 1e-3
        @test ode.rtol == 1e-5
        restored = DiffSol.from_json(DiffSol.to_json(ode))
        @test restored.code == ode.code
        @test restored.rtol == ode.rtol
        @test solve(restored, Float64[], 1.0).ys ≈ solve(ode, Float64[], 1.0).ys
    else
        # Cranelift does not serialize JIT bytecode.
        @test_throws DiffSolError DiffSol.to_json(ode)
        @test_throws DiffSolError deepcopy(ode)
    end
end

@testset "exported names" begin
    # Keep the `using DiffSol` surface minimal: everything else is qualified.
    @test sort(names(DiffSol)) == [:DiffSol, :DiffSolError, :Ode, :Solution, :solve]
end

@testset "module-level queries" begin
    info = sprint(DiffSol.versioninfo)
    @test occursin("DiffSol.jl", info)
    @test occursin("diffsol-c:", info)
    @test occursin("diffsol:", info)
    @test occursin("diffsl:", info)
    @test occursin("JIT backend:", info)
    @test !isdefined(DiffSol, :version)
    @test DiffSol.diffsol_c_version() isa String
    @test DiffSol.diffsol_version() isa String && !isempty(DiffSol.diffsol_version())
    @test DiffSol.diffsl_version() isa String && !isempty(DiffSol.diffsl_version())
    @test DiffSol.default_jit_backend() in ("cranelift", "llvm", "")
    @test DiffSol.is_klu_available() isa Bool
    @test DiffSol.is_sens_available() isa Bool
    @test DiffSol.sensitivities_supported() isa Bool
    @test DiffSol.serialization_supported() isa Bool
    # DiffSL derives sensitivity equations with autodiff: Cranelift-only builds
    # report it here rather than panicking inside the JIT.
    @test DiffSol.sensitivities_supported() == (DiffSol.default_jit_backend() == "llvm" && DiffSol.is_sens_available())
    @test DiffSol.serialization_supported() == (DiffSol.default_jit_backend() == "llvm")
end
