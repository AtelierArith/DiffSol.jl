module DiffSol

using RecipesBase
using RustCall

# Keep the exported surface minimal: the type users construct (`Ode`), the type
# `solve` returns (`Solution`), the main entry point (`solve`) and the error
# (`DiffSolError`). Everything else — the other solve entry points, aliases such
# as `Bdf`/`NalgebraDense`, the options handles and the version queries — is
# reached as `DiffSol.name`, so it cannot collide with names in the caller's
# module. The solver's scalar type is a type parameter (`Ode{Float64}`), not a
# name to export.
export Ode, Solution, solve, DiffSolError

include("bindings.jl")
include("types.jl")
include("options.jl")
include("solution.jl")
include("recipes.jl")
include("ode.jl")

end # module DiffSol
