using Test
using DiffSol

@testset "DiffSol.jl" begin
    include("test_solve.jl")
    include("test_config.jl")
    include("test_errors.jl")
    include("test_recipes.jl")
end
