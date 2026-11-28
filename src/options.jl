# Handles for the solver options owned by an `Ode`.
#
# `diffsol-c` keeps these options behind a shared `Arc<Mutex<...>>`, so a
# wrapper obtained from `ode.options` reads and writes the same state as the
# `Ode` it came from.

const _SOLVER_OPTION_FIELDS = (
    :max_nonlinear_solver_iterations,
    :max_error_test_failures,
    :update_jacobian_after_steps,
    :update_rhs_jacobian_after_steps,
    :threshold_to_update_jacobian,
    :threshold_to_update_rhs_jacobian,
    :min_timestep,
)

const _IC_OPTION_FIELDS = (
    :use_linesearch,
    :max_linesearch_iterations,
    :max_newton_iterations,
    :max_linear_solver_setups,
    :step_reduction_factor,
    :armijo_constant,
)

"""
    SolverOptions

Nonlinear-solver options of an [`Ode`](@ref), obtained with `ode.options`.
Read or assign fields as properties, e.g.

```julia
ode.options.max_nonlinear_solver_iterations = 20
```
"""
struct SolverOptions
    handle::Native.OdeSolverOptions
end

"""
    ICOptions

Initial-condition solver options of an [`Ode`](@ref), obtained with
`ode.ic_options`.
"""
struct ICOptions
    handle::Native.InitialConditionSolverOptions
end

function _option_getprop(handle, fields, name::Symbol)
    name in fields || throw(ArgumentError(
        "no option `$name`; available: $(join(fields, ", "))"))
    value = _check(getproperty(Native, name)(handle))
    return value isa Unsigned ? Int(value) : value
end

function _option_setprop!(handle, fields, name::Symbol, value)
    name in fields || throw(ArgumentError(
        "no option `$name`; available: $(join(fields, ", "))"))
    setter = getproperty(Native, Symbol(:set_, name))
    _check(setter(handle, value))
    return value
end

function Base.getproperty(options::SolverOptions, name::Symbol)
    name === :handle && return getfield(options, :handle)
    return _option_getprop(getfield(options, :handle), _SOLVER_OPTION_FIELDS, name)
end

function Base.setproperty!(options::SolverOptions, name::Symbol, value)
    _option_setprop!(getfield(options, :handle), _SOLVER_OPTION_FIELDS, name, value)
    return value
end

Base.propertynames(::SolverOptions) = _SOLVER_OPTION_FIELDS

function Base.getproperty(options::ICOptions, name::Symbol)
    name === :handle && return getfield(options, :handle)
    return _option_getprop(getfield(options, :handle), _IC_OPTION_FIELDS, name)
end

function Base.setproperty!(options::ICOptions, name::Symbol, value)
    _option_setprop!(getfield(options, :handle), _IC_OPTION_FIELDS, name, value)
    return value
end

Base.propertynames(::ICOptions) = _IC_OPTION_FIELDS

function Base.show(io::IO, options::SolverOptions)
    print(io, "SolverOptions(")
    print(io, "max_nonlinear_solver_iterations=", options.max_nonlinear_solver_iterations)
    print(io, ", min_timestep=", options.min_timestep, ")")
end

function Base.show(io::IO, options::ICOptions)
    print(io, "ICOptions(use_linesearch=", options.use_linesearch,
          ", max_newton_iterations=", options.max_newton_iterations, ")")
end
