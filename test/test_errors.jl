# Error paths: DiffSL compilation, option validation and the sensitivity gate.

@testset "DiffSL compilation errors" begin
    err = try
        DiffSol.Ode("this is not difsl")
        nothing
    catch e
        e
    end
    @test err isa DiffSolError
    @test occursin("DiffSL", err.msg)

    # The message from the Rust facade is surfaced unchanged.
    err = try
        DiffSol.Ode("""
            in_i { r = 1 }
            u { y }
            F { r * u * (1.0 - u / missing_parameter / k) }
            """)
        nothing
    catch e
        e
    end
    @test err isa DiffSolError
end

@testset "wrong parameter count" begin
    ode = DiffSol.Ode("""
        in_i { r = 1, k = 1, y0 = 0.1 }
        u { y0 }
        F { r * u * (1.0 - u / k) }
        """)
    err = try
        solve(ode, [1.0], 0.4)
        nothing
    catch e
        e
    end
    @test err isa DiffSolError
    @test occursin("params", err.msg)
end

@testset "sensitivity gate" begin
    ode = DiffSol.Ode("""
        in_i { r = 1 }
        u_i { y = 0.1 }
        dudt_i { dydt = 0 }
        F_i { (r * y) * (1 - y) }
        out_i { y }
        """)
    t_eval = collect(range(0.0, 1.0; length = 5))
    if DiffSol.sensitivities_supported()
        solution = DiffSol.solve_fwd_sens(ode, [1.0], t_eval)
        @test solution.nsens == ode.nparams
        @test size(solution.sens[1]) == (ode.nstates, length(t_eval))

        integral, gradient = DiffSol.solve_continuous_adjoint(ode, [1.0], 1.0)
        @test length(integral) == ode.nout
        @test size(gradient) == (ode.nparams, ode.nout)

        forward = DiffSol.solve_adjoint_fwd(ode, [1.0], t_eval)
        @test forward.has_adjoint_checkpoint
        dgdu = zeros(ode.nout, length(t_eval))
        dgdu[1, end] = 1.0
        @test length(DiffSol.solve_adjoint_bkwd(ode, forward, dgdu)) == ode.nparams
    else
        # DiffSL needs autodiff for sensitivities, which the Cranelift backend
        # does not implement: refuse before entering the JIT (where it panics).
        @test_throws DiffSolError DiffSol.solve_fwd_sens(ode, [1.0], t_eval)
        @test_throws DiffSolError DiffSol.solve_continuous_adjoint(ode, [1.0], 1.0)
        @test_throws DiffSolError DiffSol.solve_adjoint_fwd(ode, [1.0], t_eval)
    end
end

@testset "adjoint argument validation" begin
    ode = DiffSol.Ode("""
        in_i { r = 1 }
        u_i { y = 0.1 }
        dudt_i { dydt = 0 }
        F_i { (r * y) * (1 - y) }
        out_i { y }
        """)
    t_eval = collect(range(0.0, 1.0; length = 5))
    if DiffSol.sensitivities_supported()
        forward = DiffSol.solve_adjoint_fwd(ode, [1.0], t_eval)
        @test_throws DimensionMismatch DiffSol.solve_adjoint_bkwd(ode, forward, zeros(2, 3))
        # A solution from a plain solve has no checkpoint.
        plain = solve(ode, [1.0], 1.0)
        @test_throws DiffSolError DiffSol.solve_adjoint_bkwd(ode, plain, zeros(1, plain.nts))
    end
end
