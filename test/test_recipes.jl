using Test
using DiffSol
using RecipesBase

# `Plots.jl` defines `RecipesBase.is_key_supported` at runtime; define it here
# so recipe unit tests can run without pulling in `Plots.jl`.
if !hasmethod(RecipesBase.is_key_supported, Tuple{Symbol})
    RecipesBase.is_key_supported(::Symbol) = true
end

const RECIPE_SCALAR_ODE = """
in { r = 1.0 }
u { 0.1 }
F { r * u * (1.0 - u) }
"""

const RECIPE_SYSTEM_ODE = """
u_i {
    x = 1.0,
    y = 0.5,
    z = 0.25,
}
F_i {
    -0.5 * x,
    0.5 * x - 0.2 * y,
    0.2 * y,
}
"""

@testset "Plotting recipes" begin
    @testset "Scalar solution (Float64 and Float32)" begin
        for T in (Float64, Float32)
            ode = Ode(RECIPE_SCALAR_ODE; scalar_type = T)
            sol = solve(ode, [1.0], 2.0)
            ts = sol.ts
            ys = sol.ys

            series = RecipesBase.apply_recipe(Dict{Symbol, Any}(), sol)
            @test length(series) == 1
            d = series[1].plotattributes
            @test d[:xlabel] == "t"
            @test d[:label] == "y1"
            @test series[1].args == (ts, vec(ys))
            @test eltype(series[1].args[1]) == T
            @test eltype(series[1].args[2]) == T
        end
    end

    @testset "Multi-state solution and idxs options" begin
        ode = Ode(RECIPE_SYSTEM_ODE)
        sol = solve(ode, Float64[], 2.0)
        ts = sol.ts
        ys = sol.ys

        # Default: all components vs time
        series = RecipesBase.apply_recipe(Dict{Symbol, Any}(), sol)
        @test length(series) == 1
        d = series[1].plotattributes
        @test d[:xlabel] == "t"
        @test d[:label] == ["y1" "y2" "y3"]
        @test series[1].args == (ts, permutedims(ys))

        # Single component by integer index
        s_int = RecipesBase.apply_recipe(Dict{Symbol, Any}(:idxs => 2), sol)
        @test s_int[1].plotattributes[:xlabel] == "t"
        @test s_int[1].plotattributes[:label] == "y2"
        @test s_int[1].args == (ts, vec(ys[2, :]))

        # Index 0 refers to time
        s_zero = RecipesBase.apply_recipe(Dict{Symbol, Any}(:idxs => 0), sol)
        @test s_zero[1].plotattributes[:label] == "t"
        @test s_zero[1].args == (ts, ts)

        # Multiple components by vector of indices
        s_vec = RecipesBase.apply_recipe(Dict{Symbol, Any}(:idxs => [3, 1]), sol)
        @test s_vec[1].plotattributes[:xlabel] == "t"
        @test s_vec[1].plotattributes[:label] == ["y3" "y1"]
        @test s_vec[1].args == (ts, hcat(vec(ys[3, :]), vec(ys[1, :])))

        # 2D phase plot
        s_2d = RecipesBase.apply_recipe(Dict{Symbol, Any}(:idxs => (1, 2)), sol)
        @test s_2d[1].plotattributes[:xlabel] == "y1"
        @test s_2d[1].plotattributes[:ylabel] == "y2"
        @test s_2d[1].plotattributes[:label] == ""
        @test s_2d[1].args == (vec(ys[1, :]), vec(ys[2, :]))

        # 2D with time on x-axis
        s_02 = RecipesBase.apply_recipe(Dict{Symbol, Any}(:idxs => (0, 2)), sol)
        @test s_02[1].plotattributes[:xlabel] == "t"
        @test s_02[1].plotattributes[:ylabel] == "y2"
        @test s_02[1].args == (ts, vec(ys[2, :]))

        # 3D phase plot
        s_3d = RecipesBase.apply_recipe(Dict{Symbol, Any}(:idxs => (1, 2, 3)), sol)
        @test s_3d[1].plotattributes[:xlabel] == "y1"
        @test s_3d[1].plotattributes[:ylabel] == "y2"
        @test s_3d[1].plotattributes[:zlabel] == "y3"
        @test s_3d[1].plotattributes[:label] == ""
        @test s_3d[1].args == (vec(ys[1, :]), vec(ys[2, :]), vec(ys[3, :]))

        # User-supplied attributes take precedence over recipe defaults
        custom = RecipesBase.apply_recipe(
            Dict{Symbol, Any}(:xlabel => "time [s]", :label => ["A" "B" "C"]),
            sol,
        )
        @test custom[1].plotattributes[:xlabel] == "time [s]"
        @test custom[1].plotattributes[:label] == ["A" "B" "C"]
    end

    @testset "Validation errors" begin
        ode = Ode(RECIPE_SYSTEM_ODE)
        sol = solve(ode, Float64[], 1.0)

        @test_throws BoundsError RecipesBase.apply_recipe(Dict{Symbol, Any}(:idxs => 4), sol)
        @test_throws BoundsError RecipesBase.apply_recipe(Dict{Symbol, Any}(:idxs => -1), sol)
        @test_throws BoundsError RecipesBase.apply_recipe(Dict{Symbol, Any}(:idxs => (1, 99)), sol)
        @test_throws ArgumentError RecipesBase.apply_recipe(Dict{Symbol, Any}(:idxs => Int[]), sol)
        @test_throws ArgumentError RecipesBase.apply_recipe(Dict{Symbol, Any}(:idxs => "y1"), sol)
    end
end
