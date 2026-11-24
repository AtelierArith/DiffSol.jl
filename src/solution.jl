# Julia handle around `Native.Solution`.
#
# The scalar type is a type parameter (`Solution{Float64}` or
# `Solution{Float32}`), matching the `Ode{T}` that produced it. The Rust side
# stores the result flattened in column-major order; the properties below copy
# it into fresh Julia arrays of the same element type and reshape without a
# second copy. As with `pydiffsol`, every property access copies, so keep the
# value in a local variable when it is used more than once.

"""
    Solution{T}

Result of a solve with an `Ode{T}`.  Fields are exposed as properties:

- `ys`: `nout × nts` matrix of output values, element type `T`. When the
  model has no `out` block, the rows are the state values and `nout ==
  nstates`.
- `ts`: vector of output times, element type `T`
- `sens`: vector of `nout × nts` sensitivity matrices (empty unless the
  problem was solved with [`DiffSol.solve_fwd_sens`](@ref))
- `nstates`: number of rows in `ys` (outputs, or states without `out`)
- `nts`: number of output times
- `nsens`: number of sensitivity matrices
- `has_adjoint_checkpoint`: whether the solution came from
  [`DiffSol.solve_adjoint_fwd`](@ref)

A `Solution` is a handle to Rust-owned memory; it is released by the garbage
collector. Each property access copies the array out of Rust.
"""
struct Solution{T<:AbstractFloat}
    handle::Native.Solution

    Solution{T}(handle::Native.Solution) where {T<:AbstractFloat} = new{T}(handle)
end

_handle(sol::Solution) = getfield(sol, :handle)

# The Rust facade stores one `Float64` buffer; an `F32` solution reads its own
# values through the `_f32` copies, so no precision is introduced or lost.
_copy_ys!(handle, values::Vector{Float64}) = Native.copy_ys(handle, values)
_copy_ys!(handle, values::Vector{Float32}) = Native.copy_ys_f32(handle, values)
_copy_ts!(handle, values::Vector{Float64}) = Native.copy_ts(handle, values)
_copy_ts!(handle, values::Vector{Float32}) = Native.copy_ts_f32(handle, values)
_copy_sens!(handle, index, values::Vector{Float64}) = Native.copy_sens(handle, index, values)
_copy_sens!(handle, index, values::Vector{Float32}) = Native.copy_sens_f32(handle, index, values)

function _ys(sol::Solution{T}) where {T}
    n = Int(Native.nstates(_handle(sol)))
    nt = Int(Native.nts(_handle(sol)))
    values = Vector{T}(undef, n * nt)
    _check(_copy_ys!(_handle(sol), values))
    return reshape(values, n, nt)
end

function _ts(sol::Solution{T}) where {T}
    nt = Int(Native.nts(_handle(sol)))
    values = Vector{T}(undef, nt)
    _check(_copy_ts!(_handle(sol), values))
    return values
end

function _sens(sol::Solution{T}) where {T}
    handle = _handle(sol)
    count = Int(Native.nsens(handle))
    n = Int(Native.sens_nstates(handle))
    nt = Int(Native.sens_nts(handle))
    return [begin
                values = Vector{T}(undef, n * nt)
                _check(_copy_sens!(handle, index - 1, values))
                reshape(values, n, nt)
            end for index in 1:count]
end

const _SOLUTION_PROPERTIES = (:ys, :ts, :sens, :nstates, :nts, :nsens, :has_adjoint_checkpoint)

function Base.getproperty(sol::Solution, name::Symbol)
    name === :handle && return getfield(sol, :handle)
    name === :ys && return _ys(sol)
    name === :ts && return _ts(sol)
    name === :sens && return _sens(sol)
    name === :nstates && return Int(Native.nstates(_handle(sol)))
    name === :nts && return Int(Native.nts(_handle(sol)))
    name === :nsens && return Int(Native.nsens(_handle(sol)))
    name === :has_adjoint_checkpoint && return Native.has_adjoint_checkpoint(_handle(sol))
    return throw(ArgumentError("Solution has no property `$name`; available: $(_SOLUTION_PROPERTIES)"))
end

Base.propertynames(::Solution) = _SOLUTION_PROPERTIES

function Base.show(io::IO, sol::Solution{T}) where {T}
    print(io, "Solution{", T, "}(", sol.nstates, " states, ", sol.nts, " time points")
    sol.nsens > 0 && print(io, ", ", sol.nsens, " sensitivities")
    print(io, ")")
end
