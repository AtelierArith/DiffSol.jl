module DiffSolMakieExt

using DiffSol
using Makie

Makie.plottype(::Solution) = Makie.Series

Makie.used_attributes(::Type{<:Makie.AbstractPlot}, ::Solution) = (:idxs,)

function Makie.convert_arguments(P::Type{<:Makie.Series}, sol::Solution; idxs = nothing)
    data = DiffSol._plot_data(sol, idxs)
    if data.kind === :timeseries
        return Makie.convert_arguments(P, data.x, data.Y)
    elseif data.kind === :phase2d
        return Makie.convert_arguments(P, data.x, reshape(data.y, 1, :))
    elseif data.kind === :phase3d
        return Makie.convert_arguments(P, [Makie.Point3.(data.x, data.y, data.z)])
    end
end

function Makie.convert_arguments(P::Makie.PointBased, sol::Solution; idxs = nothing)
    data = DiffSol._plot_data(sol, idxs)
    if data.kind === :timeseries
        if size(data.Y, 1) == 1
            return Makie.convert_arguments(P, data.x, vec(data.Y))
        end
        throw(ArgumentError(
            "Solution has $(size(data.Y, 1)) components; pass `idxs = i` for a single curve " *
            "(e.g. `lines(sol; idxs = 1)`) or use `plot(sol)` / `series(sol)` to plot all components."
        ))
    elseif data.kind === :phase2d
        return Makie.convert_arguments(P, data.x, data.y)
    elseif data.kind === :phase3d
        return Makie.convert_arguments(P, data.x, data.y, data.z)
    end
end

end # module DiffSolMakieExt
