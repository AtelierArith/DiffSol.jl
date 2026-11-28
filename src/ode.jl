# High-level Julia API around a JIT-compiled DiffSL problem.
#
# The layout follows `pydiffsol.Ode`: construction takes the DiffSL source and
# the runtime solver configuration, configuration is read and written as
# properties, and each solve entry point returns a `Solution`.

"""
    Ode(code; jit_backend=nothing, scalar_type=Float64,
            matrix_type=DiffSol.NalgebraDense,
            linear_solver=DiffSol.Default, ode_solver=DiffSol.Bdf)

Compile a DiffSL model and return an `Ode{T}`, where `T` is the solver's
scalar type (`Float64` or `Float32`).

`code` is DiffSL source.  The problem is JIT-compiled on construction, so the
backend, scalar type and matrix type are fixed afterwards; the solver method
and all tolerances remain configurable through properties.

- `jit_backend`: `DiffSol.Cranelift`, `DiffSol.Llvm`, or `nothing` for the
  build's default (see [`default_jit_backend`](@ref)).
- `scalar_type`: `Float64` (default) or `Float32`, as a Julia type.
- `matrix_type`: `DiffSol.NalgebraDense` (default), `DiffSol.FaerDense` or
  `DiffSol.FaerSparse`.
- `linear_solver`: `DiffSol.Default` (default), `DiffSol.Lu` or `DiffSol.Klu`.
- `ode_solver`: `DiffSol.Bdf` (default), `DiffSol.Esdirk34`,
  `DiffSol.TrBdf2` or `DiffSol.Tsit45`.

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
struct Ode{T<:AbstractFloat}
    handle::Native.Ode

    Ode{T}(handle::Native.Ode) where {T<:AbstractFloat} = new{T}(handle)
end

function Ode(
    code::AbstractString;
    jit_backend::Union{JitBackendType,Nothing} = nothing,
    scalar_type::Type = Float64,
    matrix_type::MatrixType = NalgebraDense,
    linear_solver::LinearSolverType = Default,
    ode_solver::OdeSolverType = Bdf,
)
    scalar_type in (Float32, Float64) || throw(ArgumentError(
        "scalar_type must be Float32 or Float64, got $scalar_type"))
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
    return Ode{scalar_type}(handle)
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

function Base.getproperty(ode::Ode{T}, name::Symbol) where {T}
    name === :handle && return getfield(ode, :handle)
    handle = getfield(ode, :handle)
    name === :code && return _check(Native.code(handle))
    name === :matrix_type && return _matrix_from_name(_check(Native.matrix_type(handle)))
    # The solver's scalar type is the type parameter, so it is a Julia type:
    # `ode.scalar_type === Float64`.
    name === :scalar_type && return T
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
        _check(getproperty(Native, Symbol(:set_, name))(
            handle, value === nothing ? nothing : Float64(value)))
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
handle are visible through the other. Use `deepcopy` (LLVM builds) or
[`from_json`](@ref)`(`[`to_json`](@ref)`(ode))` for an independent copy.
"""
Base.copy(ode::Ode{T}) where {T} = Ode{T}(Native.clone_ode(_handle(ode)))

"""
    deepcopy(ode::Ode) -> Ode

An independent copy of the compiled problem, restored from its serialized
form. Requires [`serialization_supported`](@ref) (an LLVM build); a
Cranelift-only build raises [`DiffSolError`](@ref).
"""
function Base.deepcopy_internal(ode::Ode, stackdict::IdDict)
    haskey(stackdict, ode) && return stackdict[ode]
    copied = from_json(to_json(ode))
    stackdict[ode] = copied
    return copied
end

function Base.show(io::IO, ode::Ode{T}) where {T}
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
function solve(ode::Ode{T}, params, final_time::Real) where {T}
    return Solution{T}(_check(Native.solve(_handle(ode), _params(params), Float64(final_time))))
end

"""
    solve_dense(ode::Ode, params, t_eval) -> Solution

Integrate up to the last entry of `t_eval` and report the solution at every
time in `t_eval`.
"""
function solve_dense(ode::Ode{T}, params, t_eval) where {T}
    return Solution{T}(_check(Native.solve_dense(_handle(ode), _params(params), _params(t_eval))))
end

function _require_sensitivities(ode::Ode, op::AbstractString)
    if !sensitivities_supported()
        throw(DiffSolError(
            "$op need the LLVM JIT backend, but this build uses " *
            "`$(default_jit_backend())`"))
    end
    if ode.jit_backend !== Llvm
        throw(DiffSolError(
            "$op need the LLVM JIT backend, but this Ode was compiled with " *
            "`$(ode.jit_backend)`"))
    end
    return nothing
end

"""
    solve_fwd_sens(ode::Ode, params, t_eval) -> Solution

Integrate the forward sensitivity equations along `t_eval`; the result's
`sens` property holds one `nstates × nts` matrix per parameter.

DiffSL derives the sensitivity equations with autodiff, so this requires a
build with the LLVM JIT backend; see [`sensitivities_supported`](@ref).
"""
function solve_fwd_sens(ode::Ode{T}, params, t_eval) where {T}
    _require_sensitivities(ode, "forward sensitivities")
    return Solution{T}(_check(Native.solve_fwd_sens(_handle(ode), _params(params), _params(t_eval))))
end

"""
    solve_continuous_adjoint(ode::Ode, params, final_time) -> (integral, gradient)

Solve the continuous adjoint for the integral of the model output from `t0` to
`final_time`.  `integral` has length `nout`; `gradient` is an
`nparams × nout` matrix.
"""
function solve_continuous_adjoint(ode::Ode{T}, params, final_time::Real) where {T}
    _require_sensitivities(ode, "the adjoint solves")
    nout = ode.nout
    nparams = ode.nparams
    integral = Vector{Float64}(undef, nout)
    gradient = Vector{Float64}(undef, nparams * nout)
    _check(Native.solve_continuous_adjoint(_handle(ode), _params(params),
                                           Float64(final_time), integral, gradient))
    T === Float64 && return integral, reshape(gradient, nparams, nout)
    return T.(integral), reshape(T.(gradient), nparams, nout)
end

"""
    solve_adjoint_fwd(ode::Ode, params, t_eval) -> Solution

Forward discrete-adjoint pass.  The returned [`Solution`](@ref) keeps the
checkpoint needed by [`solve_adjoint_bkwd`](@ref).
"""
function solve_adjoint_fwd(ode::Ode{T}, params, t_eval) where {T}
    _require_sensitivities(ode, "the adjoint solves")
    return Solution{T}(_check(Native.solve_adjoint_fwd(_handle(ode), _params(params), _params(t_eval))))
end

"""
    solve_adjoint_bkwd(ode::Ode, solution::Solution, dgdu) -> gradient

Backward discrete-adjoint pass using the forward solution from
[`solve_adjoint_fwd`](@ref).  `dgdu` is the `nout × nts` gradient of a scalar
objective with respect to the model outputs at the saved times; the result is
the parameter gradient (length `nparams`).
"""
function solve_adjoint_bkwd(ode::Ode{T}, solution::Solution, dgdu) where {T}
    nout = ode.nout
    nts = solution.nts
    matrix = dgdu isa AbstractMatrix ? dgdu : reshape(collect(dgdu), nout, nts)
    size(matrix) == (nout, nts) || throw(DimensionMismatch(
        "dgdu must be $nout × $nts, got $(size(matrix, 1)) × $(size(matrix, 2))"))
    gradient = Vector{Float64}(undef, ode.nparams)
    _check(Native.solve_adjoint_bkwd(_handle(ode), _handle(solution),
                                     _params(vec(matrix)), gradient))
    return T === Float64 ? gradient : T.(gradient)
end

# -- equation evaluation ------------------------------------------------------

"""
    y0(ode::Ode, params) -> Vector

Initial state `y0(params)` implied by the DiffSL model.
"""
function y0(ode::Ode{T}, params) where {T}
    out = Vector{Float64}(undef, ode.nstates)
    _check(Native.y0(_handle(ode), _params(params), out))
    return T === Float64 ? out : T.(out)
end

"""
    rhs(ode::Ode, params, t, y) -> Vector

Right-hand side `f(t, y, params)`.
"""
function rhs(ode::Ode{T}, params, t::Real, y) where {T}
    out = Vector{Float64}(undef, ode.nstates)
    _check(Native.rhs(_handle(ode), _params(params), Float64(t), _vector(y), out))
    return T === Float64 ? out : T.(out)
end

"""
    rhs_jac_mul(ode::Ode, params, t, y, v) -> Vector

Jacobian-vector product `J(t, y, params) * v`.
"""
function rhs_jac_mul(ode::Ode{T}, params, t::Real, y, v) where {T}
    out = Vector{Float64}(undef, ode.nstates)
    _check(Native.rhs_jac_mul(_handle(ode), _params(params), Float64(t),
                              _vector(y), _vector(v), out))
    return T === Float64 ? out : T.(out)
end

# -- module-level queries -----------------------------------------------------

"""
    versioninfo(io::IO=stdout)

Print version and build capability information for `DiffSol.jl` and its
underlying Rust crates (`diffsol_jl`, `diffsol-c`, `diffsol`, `diffsl`),
including the default JIT backend and optional features (KLU, sensitivities,
serialization).
"""
function versioninfo(io::IO = stdout)
    pkgver = something(pkgversion(@__MODULE__), Native.version())
    println(io, "DiffSol.jl ", pkgver)
    println(io, "  facade crate:    ", Native.version())
    println(io, "  diffsol-c:       ", diffsol_c_version())
    println(io, "  diffsol:         ", diffsol_version())
    println(io, "  diffsl:          ", diffsl_version())
    println(io, "  JIT backend:     ", default_jit_backend())
    println(io, "  KLU available:   ", is_klu_available())
    println(io, "  sensitivities:   ", sensitivities_supported())
    println(io, "  serialization:   ", serialization_supported())
    return nothing
end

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
    handle = _check(Native.from_json(String(state)))
    T = _scalar_from_name(_check(Native.scalar_type(handle)))
    return Ode{T}(handle)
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
