module DiffSol

using RustCall

export Ode,
    Solution,
    solve,
    solve_dense,
    solve_fwd_sens,
    solve_continuous_adjoint,
    solve_adjoint_fwd,
    solve_adjoint_bkwd,
    y0,
    rhs,
    rhs_jac_mul,
    has_stop,
    ScalarType,
    F32,
    F64,
    MatrixType,
    NalgebraDense,
    FaerDense,
    FaerSparse,
    LinearSolverType,
    Lu,
    Klu,
    OdeSolverType,
    Bdf,
    Esdirk34,
    TrBdf2,
    Tsit45,
    JitBackendType,
    Cranelift,
    Llvm,
    SolverOptions,
    ICOptions,
    DiffSolError,
    version,
    diffsol_version,
    diffsl_version,
    diffsol_c_version,
    default_jit_backend,
    is_klu_available,
    is_sens_available,
    sensitivities_supported,
    serialization_supported,
    to_json,
    from_json

include("bindings.jl")
include("types.jl")
include("options.jl")
include("solution.jl")
include("ode.jl")

end # module DiffSol
