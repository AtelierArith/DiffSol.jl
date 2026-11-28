# Installation

## Requirements

- **Julia 1.12 or later** (specified in `Project.toml`)
- **Rust toolchain**: [RustToolChain.jl](https://github.com/AtelierArith/RustToolChain.jl)
  uses `rustc`/`cargo` on `PATH`, or automatically provisions an isolated
  toolchain via Julia artifacts if none is found.

## Installing from a Local Checkout

Because `DiffSol.jl` is not yet registered in the General registry, clone the
repository and develop it locally:

```julia
using Pkg

Pkg.develop(path = "path/to/DiffSol.jl")
Pkg.instantiate()
Pkg.build("RustCall")   # builds RustCall's extractor tool and helper cdylib
```

`Project.toml` requires **RustCall.jl 0.10.3+** from the General registry, which
is downloaded automatically by `Pkg.instantiate()`. `Pkg.build("RustCall")`
builds `RustCall` itself and only needs to be run once per Julia depot.

The Rust facade crate `deps/diffsol_jl` is compiled during package
precompilation. The first build compiles `diffsol-c` and may take a few minutes.
The default JIT backend is **Cranelift**, a pure-Rust compiler backend that
requires no system LLVM installation.

## Verifying the Installation

```julia
julia> using DiffSol

julia> ode = DiffSol.Ode("""
       in { r = 1.0 }
       k { 1.0 }
       u { 0.1 }
       F { r * u * (1.0 - u / k) }
       """)
DiffSol.Ode(1 states, 1 params, 1 outputs; Bdf/NalgebraDense/Float64, Cranelift JIT)

julia> solution = solve(ode, [2.0], 0.4);

julia> solution.ys[1, end]
0.19825686919708235
```

Check the active default JIT backend with `DiffSol.default_jit_backend()`:

```julia
julia> DiffSol.default_jit_backend()
"cranelift"
```

## Enabling LLVM (Sensitivities, Adjoints, and Serialization)

Forward sensitivities ([`DiffSol.solve_fwd_sens`](@ref)), continuous adjoint
([`DiffSol.solve_continuous_adjoint`](@ref)), discrete adjoint
([`DiffSol.solve_adjoint_fwd`](@ref)/[`DiffSol.solve_adjoint_bkwd`](@ref)), and
serialization ([`DiffSol.to_json`](@ref)/[`DiffSol.from_json`](@ref)) require
the LLVM backend. Cranelift does not support the Enzyme-based automatic
differentiation used by DiffSL for sensitivity equations or JIT module
serialization.

Update the `@rust_crate` invocation in `src/bindings.jl`:

```julia
@rust_crate joinpath(@__DIR__, "..", "deps", "diffsol_jl") submodule = "Native" \
    features = ["llvm21"] default_features = false
```

Install LLVM 21 and ensure `llvm-config` is on `PATH` (for example,
`brew install llvm@21` on macOS). Features `llvm15` through `llvm21` are
supported. After rebuilding, verify:

```julia
julia> DiffSol.sensitivities_supported()
true

julia> DiffSol.serialization_supported()
true
```

In a Cranelift-only build, calling these functions throws a [`DiffSolError`](@ref)
rather than panicking inside the JIT.

## Enabling KLU (Sparse Direct Linear Solver)

The Rust facade exposes a `suitesparse` feature. Add `"suitesparse"` to the
`features` list in `@rust_crate` and install SuiteSparse on your system. You can
then select `linear_solver = DiffSol.Klu` per problem:

```julia
julia> DiffSol.is_klu_available()
true
```

Selecting `DiffSol.Klu` when `is_klu_available()` is `false` throws a
[`DiffSolError`](@ref).

## Building the Documentation Locally

```sh
julia --project=docs -e 'using Pkg; Pkg.instantiate()'
julia --project=docs docs/make.jl
```

HTML output is written to `docs/build/`. Because `docs/Project.toml` points to
the root package via `[sources]`, no extra `Pkg.develop` step is needed.
