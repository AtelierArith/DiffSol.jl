# Plotting recipes for `Solution`.
#
# `RecipesBase` provides zero-overhead integration with Plots.jl (`plot(sol)`,
# `plot!(sol)`, ...). The helper `_plot_data` is shared with the optional Makie
# package extension (`ext/DiffSolMakieExt.jl`) so both backends share identical
# `idxs` semantics and copy `sol.ts` / `sol.ys` from Rust at most once.

function _component_label(idx::Integer)
    idx == 0 && return "t"
    return "y$idx"
end

function _component_values(ts::AbstractVector, ys::AbstractMatrix, idx::Integer)
    idx == 0 && return ts
    n = size(ys, 1)
    if 1 <= idx <= n
        return vec(ys[idx, :])
    end
    throw(BoundsError(ys, idx))
end

function _plot_data(sol::Solution, idxs)
    ts = sol.ts
    ys = sol.ys
    n = size(ys, 1)

    if idxs === nothing
        labels = [_component_label(i) for i in 1:n]
        return (kind = :timeseries, x = ts, Y = ys, xlabel = "t", labels = labels)
    elseif idxs isa Integer
        y = _component_values(ts, ys, idxs)
        return (
            kind = :timeseries,
            x = ts,
            Y = reshape(y, 1, :),
            xlabel = "t",
            labels = [_component_label(idxs)],
        )
    elseif idxs isa AbstractVector{<:Integer}
        isempty(idxs) && throw(ArgumentError("`idxs` must not be empty"))
        rows = [_component_values(ts, ys, i) for i in idxs]
        Y = permutedims(reduce(hcat, rows))
        labels = [_component_label(i) for i in idxs]
        return (kind = :timeseries, x = ts, Y = Y, xlabel = "t", labels = labels)
    elseif idxs isa Tuple{Integer, Integer}
        i, j = idxs
        return (
            kind = :phase2d,
            x = _component_values(ts, ys, i),
            y = _component_values(ts, ys, j),
            xlabel = _component_label(i),
            ylabel = _component_label(j),
        )
    elseif idxs isa Tuple{Integer, Integer, Integer}
        i, j, k = idxs
        return (
            kind = :phase3d,
            x = _component_values(ts, ys, i),
            y = _component_values(ts, ys, j),
            z = _component_values(ts, ys, k),
            xlabel = _component_label(i),
            ylabel = _component_label(j),
            zlabel = _component_label(k),
        )
    else
        throw(ArgumentError(
            "Unsupported `idxs` of type $(typeof(idxs)); expected `nothing`, an integer, " *
            "a vector of integers, or a 2- or 3-tuple of integers."
        ))
    end
end

@recipe function f(sol::Solution; idxs = nothing)
    data = _plot_data(sol, idxs)
    if data.kind === :timeseries
        xlabel --> data.xlabel
        if size(data.Y, 1) == 1
            label --> data.labels[1]
            return data.x, vec(data.Y)
        else
            label --> permutedims(data.labels)
            return data.x, permutedims(data.Y)
        end
    elseif data.kind === :phase2d
        xlabel --> data.xlabel
        ylabel --> data.ylabel
        label --> ""
        return data.x, data.y
    elseif data.kind === :phase3d
        xlabel --> data.xlabel
        ylabel --> data.ylabel
        zlabel --> data.zlabel
        label --> ""
        return data.x, data.y, data.z
    end
end
