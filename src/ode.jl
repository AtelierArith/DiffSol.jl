# High-level Julia API around a JIT-compiled DiffSL problem.
#
# The layout follows `pydiffsol.Ode`: construction takes the DiffSL source and
# the runtime solver configuration, configuration is read and written as
# properties, and each solve entry point returns a `Solution`.

"""
    Ode(code; jit_backend=nothing, scalar_type=F64, matrix_type=NalgebraDense,
            linear_solver=Default, ode_solver=Bdf)

Compile a DiffSL model and return a solver handle.

`code` is DiffSL source.  The problem is JIT-compiled on construction, so the
backend, scalar type and matrix type are fixed afterwards; the solver method
and all tolerances remain configurable through properties.

- `jit_backend`: `Cranelift`, `Llvm`, or `nothing` for the build's default
  (see [`default_jit_backend`](@ref)).
- `scalar_type`: `F64` (default) or `F32`.
- `matrix_type`: `NalgebraDense` (default), `FaerDense` or `FaerSparse`.
- `linear_solver`: `DiffSol.Default` (default), `Lu` or `Klu`.
- `ode_solver`: `Bdf` (default), `Esdirk34`, `TrBdf2` or `Tsit45`.

# Example

```julia
ode = DiffSol.Ode(\"\"\"
in { r = 1.0 }
k { 1.0 }
u { 0.1 }
F { r * u * (1.0 - u / k) }
\"\"\")

solution = solve(ode, [2.0], 0.4)
solution.ys   # 1 × nts matrix
solution.ts   # nts vector
```
"""
struct Ode
    handle::Native.Ode

    Ode(handle::Native.Ode) = new(handle)
end

function Ode(
    code::AbstractString;
    jit_backend::Union{JitBackendType,Nothing} = nothing,
    scalar_type::ScalarType = F64,
    matrix_type::MatrixType = NalgebraDense,
    linear_solver::LinearSolverType = Default,
    ode_solver::OdeSolverType = Bdf,
)
    backend = jit_backend === nothing ? "" : _jit_backend_name(jit_backend)
    handle = _check(
        Native.Ode(
            String(code),
            backend,
            _scalar_name(scalar_type),
            _matrix_name(matrix_type),
            _linear_solver_name(linear_solver),
            _ode_solver_name(ode_solver),
        ),
    )
    return Ode(handle)
end

_handle(ode::Ode) = getfield(ode, :handle)

# -- properties ---------------------------------------------------------------

const _ODE_READONLY = (:code, :matrix_type, :scalar_type, :jit_backend, :nstates,
                       :nparams, :nout, :options, :ic_options)

const _ODE_TOLERANCES = (:sens_rtol, :sens_atol, :out_rtol, :out_atol,
                         :param_rtol, :param_atol)

const _ODE_PROPERTIES = (:rtol, :atol, :t0, :h0, :integrate_out, :ode_solver,
                         :linear_solver, _ODE_READONLY..., _ODE_TOLERANCES...)

_optional(value) = isnan(value) ? nothing : value

function Base.getproperty(ode::Ode, name::Symbol)
    name === :handle && return getfield(ode, :handle)
    handle = getfield(ode, :handle)
    name === :code && return _check(Native.code(handle))
    name === :matrix_type && return _matrix_from_name(_check(Native.matrix_type(handle)))
    name === :scalar_type && return _scalar_from_name(_check(Native.scalar_type(handle)))
    name === :jit_backend && return _jit_backend_from_name(_check(Native.jit_backend(handle)))
    name === :nstates && return Int(_check(Native.nstates(handle)))
    name === :nparams && return Int(_check(Native.nparams(handle)))
    name === :nout && return Int(_check(Native.nout(handle)))
    name === :rtol && return _check(Native.rtol(handle))
    name === :atol && return _check(Native.atol(handle))
    name === :t0 && return _check(Native.t0(handle))
    name === :h0 && return _check(Native.h0(handle))
    name === :integrate_out && return _check(Native.integrate_out(handle))
    name === :ode_solver && return _ode_solver_from_name(_check(Native.ode_solver(handle)))
    name === :linear_solver && return _linear_solver_from_name(_check(Native.linear_solver(handle)))
    name === :options && return SolverOptions(Native.options(handle))
    name === :ic_options && return ICOptions(Native.ic_options(handle))
    name in _ODE_TOLERANCES && return _optional(_check(getproperty(Native, name)(handle)))
    throw(ArgumentError("Ode has no property `$name`; available: $(_ODE_PROPERTIES)"))
end

function Base.setproperty!(ode::Ode, name::Symbol, value)
    handle = getfield(ode, :handle)
    if name === :rtol
        _check(Native.set_rtol(handle, Float64(value)))
    elseif name === :atol
        _check(Native.set_atol(handle, Float64(value)))
    elseif name === :t0
        _check(Native.set_t0(handle, Float64(value)))
    elseif name === :h0
        _check(Native.set_h0(handle, Float64(value)))
    elseif name === :integrate_out
        _check(Native.set_integrate_out(handle, Bool(value)))
    elseif name === :ode_solver
        _check(Native.set_ode_solver(handle, _ode_solver_name(value)))
    elseif name === :linear_solver
        _check(Native.set_linear_solver(handle, _linear_solver_name(value)))
    elseif name in _ODE_TOLERANCES
        if value === nothing
            _check(getproperty(Native, Symbol(:clear_, name))(handle))
        else
            _check(getproperty(Native, Symbol(:set_, name))(handle, Float64(value)))
        end
    else
        throw(ArgumentError(
            "Ode property `$name` is read-only or does not exist; " *
            "writable: rtol, atol, t0, h0, integrate_out, ode_solver, linear_solver, " *
            join(_ODE_TOLERANCES, ", ")))
    end
    return value
end

Base.propertynames(::Ode) = _ODE_PROPERTIES

"""
    copy(ode::Ode) -> Ode

Another handle to the same compiled problem. Like `pydiffsol`'s `copy.copy`,
the Rust wrapper is reference-counted, so configuration changes through either
handle are visible through the other. Use [`deepcopy`](@ref) (LLVM builds) or
[`from_json`](@ref)`(`[`to_json`](@ref)`(ode))` for an independent copy.
"""
Base.copy(ode::Ode) = Ode(Native.clone_ode(_handle(ode)))

"""
    deepcopy(ode::Ode) -> Ode

An independent copy of the compiled problem, restored from its serialized
form. Requires [`serialization_supported`](@ref) (an LLVM build); a
Cranelift-only build raises [`DiffSolError`](@ref).
"""
Base.deepcopy_internal(ode::Ode, ::IdDict) = from_json(to_json(ode))

function Base.show(io::IO, ode::Ode)
    print(io, "DiffSol.Ode(", ode.nstates, " states, ", ode.nparams,
          " params, ", ode.nout, " outputs; ")
    print(io, ode.ode_solver, "/", ode.matrix_type, "/", ode.scalar_type)
    print(io, ", ", ode.jit_backend, " JIT)")
end

"""
    has_stop(ode::Ode) -> Bool

Whether the DiffSL model defines a stop event.
"""
has_stop(ode::Ode) = _check(Native.has_stop(_handle(ode)))

# -- solves -------------------------------------------------------------------

"""
    solve(ode::Ode, params, final_time) -> Solution

Integrate the problem to `final_time`, letting the solver choose its output
times.  `params` is the parameter vector expected by the DiffSL model (use
`Float64[]` when it has none).

The returned [`Solution`](@ref) exposes `ys` (`nstates × nts`) and `ts`.
"""
function solve(ode::Ode, params, final_time::Real)
    return Solution(_check(Native.solve(_handle(ode), _params(params), Float64(final_time))))
end

"""
    solve_dense(ode::Ode, params, t_eval) -> Solution

Integrate up to the last entry of `t_eval` and report the solution at every
time in `t_eval`.
"""
function solve_dense(ode::Ode, params, t_eval)
    return Solution(_check(Native.solve_dense(_handle(ode), _params(params), _params(t_eval))))
end

"""
    solve_fwd_sens(ode::Ode, params, t_eval) -> Solution

Integrate the forward sensitivity equations along `t_eval`; the result's
`sens` property holds one `nstates × nts` matrix per parameter.

DiffSL derives the sensitivity equations with autodiff, so this requires a
build with the LLVM JIT backend; see [`sensitivities_supported`](@ref).
"""
function solve_fwd_sens(ode::Ode, params, t_eval)
    sensitivities_supported() || throw(DiffSolError(
        "forward sensitivities need the LLVM JIT backend, but this build uses " *
        "`$(default_jit_backend())`"))
    return Solution(_check(Native.solve_fwd_sens(_handle(ode), _params(params), _params(t_eval))))
end

"""
    solve_continuous_adjoint(ode::Ode, params, final_time) -> (integral, gradient)

Solve the continuous adjoint for the integral of the model output from `t0` to
`final_time`.  `integral` has length `nout`; `gradient` is an
`nparams × nout` matrix.
"""
function solve_continuous_adjoint(ode::Ode, params, final_time::Real)
    sensitivities_supported() || throw(DiffSolError(
        "the adjoint solves need the LLVM JIT backend, but this build uses " *
        "`$(default_jit_backend())`"))
    nout = ode.nout
    nparams = ode.nparams
    integral = Vector{Float64}(undef, nout)
    gradient = Vector{Float64}(undef, nparams * nout)
    _check(Native.solve_continuous_adjoint(_handle(ode), _params(params),
                                           Float64(final_time), integral, gradient))
    return integral, reshape(gradient, nparams, nout)
end

"""
    solve_adjoint_fwd(ode::Ode, params, t_eval) -> Solution

Forward discrete-adjoint pass.  The returned [`Solution`](@ref) keeps the
checkpoint needed by [`solve_adjoint_bkwd`](@ref).
"""
function solve_adjoint_fwd(ode::Ode, params, t_eval)
    sensitivities_supported() || throw(DiffSolError(
        "the adjoint solves need the LLVM JIT backend, but this build uses " *
        "`$(default_jit_backend())`"))
    return Solution(_check(Native.solve_adjoint_fwd(_handle(ode), _params(params), _params(t_eval))))
end

"""
    solve_adjoint_bkwd(ode::Ode, solution::Solution, dgdu) -> gradient

Backward discrete-adjoint pass using the forward solution from
[`solve_adjoint_fwd`](@ref).  `dgdu` is the `nout × nts` gradient of a scalar
objective with respect to the model outputs at the saved times; the result is
the parameter gradient (length `nparams`).
"""
function solve_adjoint_bkwd(ode::Ode, solution::Solution, dgdu)
    nout = ode.nout
    nts = solution.nts
    matrix = dgdu isa AbstractMatrix ? dgdu : reshape(collect(dgdu), nout, nts)
    size(matrix) == (nout, nts) || throw(DimensionMismatch(
        "dgdu must be $nout × $nts, got $(size(matrix, 1)) × $(size(matrix, 2))"))
    gradient = Vector{Float64}(undef, ode.nparams)
    _check(Native.solve_adjoint_bkwd(_handle(ode), _handle(solution),
                                     _params(vec(matrix)), gradient))
    return gradient
end

# -- equation evaluation ------------------------------------------------------

"""
    y0(ode::Ode, params) -> Vector

Initial state `y0(params)` implied by the DiffSL model.
"""
function y0(ode::Ode, params)
    out = Vector{Float64}(undef, ode.nstates)
    _check(Native.y0(_handle(ode), _params(params), out))
    return out
end

"""
    rhs(ode::Ode, params, t, y) -> Vector

Right-hand side `f(t, y, params)`.
"""
function rhs(ode::Ode, params, t::Real, y)
    out = Vector{Float64}(undef, ode.nstates)
    _check(Native.rhs(_handle(ode), _params(params), Float64(t), _vector(y), out))
    return out
end

"""
    rhs_jac_mul(ode::Ode, params, t, y, v) -> Vector

Jacobian-vector product `J(t, y, params) * v`.
"""
function rhs_jac_mul(ode::Ode, params, t::Real, y, v)
    out = Vector{Float64}(undef, ode.nstates)
    _check(Native.rhs_jac_mul(_handle(ode), _params(params), Float64(t),
                              _vector(y), _vector(v), out))
    return out
end

# -- module-level queries -----------------------------------------------------

"""
    version() -> String

Version of the `deps/diffsol_jl` facade crate (this package's Rust layer).
"""
version() = Native.version()

"""
    diffsol_c_version() -> String

Version of the `diffsol-c` crate the facade was built against.
"""
diffsol_c_version() = Native.diffsol_c_version()

"""
    diffsol_version() -> String

Version of the `diffsol` crate resolved by the facade's `Cargo.lock`.
"""
diffsol_version() = Native.diffsol_version()

"""
    diffsl_version() -> String

Version of the `diffsl` crate resolved by the facade's `Cargo.lock`.
"""
diffsl_version() = Native.diffsl_version()

"""
    to_json(ode::Ode) -> String

Serialize a compiled problem (DiffSL bytecode plus configuration) so it can be
restored with [`from_json`](@ref) without re-running the JIT compiler.

DiffSL serializes the JIT module's bytecode, which the Cranelift backend does
not implement: see [`serialization_supported`](@ref).
"""
to_json(ode::Ode) = _check(Native.to_json(_handle(ode)))

"""
    from_json(state::AbstractString) -> Ode

Restore a problem produced by [`to_json`](@ref).
"""
function from_json(state::AbstractString)
    return Ode(_check(Native.from_json(String(state))))
end

"""
    default_jit_backend() -> String

JIT backend used when `jit_backend` is left unset: `"cranelift"`, `"llvm"`, or
`""` when no backend was compiled in.
"""
default_jit_backend() = Native.default_jit_backend()

"""
    is_klu_available() -> Bool

Whether the KLU sparse linear solver was compiled in (requires the
`suitesparse` feature).
"""
is_klu_available() = Native.is_klu_available()

"""
    is_sens_available() -> Bool

Whether the platform supports sensitivity analysis at all.
"""
is_sens_available() = Native.is_sens_available()

"""
    serialization_supported() -> Bool

Whether [`to_json`](@ref) / [`from_json`](@ref) can round-trip a compiled
problem. DiffSL serializes JIT bytecode, so only an LLVM build returns `true`.
"""
serialization_supported() = Native.serialization_supported()

"""
    sensitivities_supported() -> Bool

Whether this build can integrate sensitivity and adjoint equations.  DiffSL
uses autodiff for those equations, which the Cranelift backend does not
implement, so only an LLVM build returns `true`.
"""
sensitivities_supported() = Native.sensitivities_supported()
