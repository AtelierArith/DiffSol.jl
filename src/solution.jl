# Julia handle around `Native.Solution`.
#
# The Rust side stores the result flattened in column-major order; the
# properties below copy it into fresh Julia arrays and reshape without a second
# copy.  As with `pydiffsol`, every property access copies, so keep the value
# in a local variable when it is used more than once.

"""
    Solution

Result of a solve.  Fields are exposed as properties:

- `ys`: `nstates × nts` matrix of state values
- `ts`: vector of output times
- `sens`: vector of `nstates × nts` sensitivity matrices (empty unless the
  problem was solved with [`solve_fwd_sens`](@ref))

A `Solution` is a handle to Rust-owned memory; it is released by the garbage
collector.
"""
struct Solution
    handle::Native.Solution

    Solution(handle::Native.Solution) = new(handle)
end

_handle(sol::Solution) = getfield(sol, :handle)

function _ys(sol::Solution)
    n = Int(Native.nstates(_handle(sol)))
    nt = Int(Native.nts(_handle(sol)))
    values = Vector{Float64}(undef, n * nt)
    _check(Native.copy_ys(_handle(sol), values))
    return reshape(values, n, nt)
end

function _ts(sol::Solution)
    nt = Int(Native.nts(_handle(sol)))
    values = Vector{Float64}(undef, nt)
    _check(Native.copy_ts(_handle(sol), values))
    return values
end

function _sens(sol::Solution)
    handle = _handle(sol)
    count = Int(Native.nsens(handle))
    n = Int(Native.sens_nstates(handle))
    nt = Int(Native.sens_nts(handle))
    return [begin
                values = Vector{Float64}(undef, n * nt)
                _check(Native.copy_sens(handle, index - 1, values))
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

function Base.show(io::IO, sol::Solution)
    print(io, "Solution(", sol.nstates, " states, ", sol.nts, " time points")
    sol.nsens > 0 && print(io, ", ", sol.nsens, " sensitivities")
    print(io, ")")
end
