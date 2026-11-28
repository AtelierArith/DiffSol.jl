# DiffSol.jl

Julia bindings to [diffsol](https://github.com/martinjrobins/diffsol), a Rust
library for solving ordinary differential equations (ODEs) and semi-explicit
differential algebraic equations (DAEs) using the
[DiffSL](https://martinjrobins.github.io/diffsl/) domain-specific language.

Rust で書かれた ODE/DAE ソルバ [diffsol](https://github.com/martinjrobins/diffsol)
の Julia バインディングです．方程式は [DiffSL](https://martinjrobins.github.io/diffsl/)
で記述し，Cranelift または LLVM で JIT コンパイルして解きます．

## Documentation / ドキュメント

| Language | Start Here | Modelling, Sensitivity & Performance | API Reference |
| --- | --- | --- | --- |
| **English** | [Overview](en/index.md) · [Installation](en/installation.md) · [Tutorial](en/tutorial.md) · [Usage](en/usage.md) | [Modelling & Examples](en/examples.md) · [Sensitivity & Fitting](en/sensitivity.md) · [Performance & Benchmarks](en/performance.md) | [API Reference](en/api.md) · [pydiffsol Comparison](en/pydiffsol.md) |
| **日本語** | [ホーム](ja/index.md) · [インストール](ja/installation.md) · [チュートリアル](ja/tutorial.md) · [使い方](ja/usage.md) | [モデリングと例](ja/examples.md) · [感度解析とパラメータ推定](ja/sensitivity.md) · [パフォーマンスとベンチマーク](ja/performance.md) | [API リファレンス](ja/api.md) · [pydiffsol との対応](ja/pydiffsol.md) |

## Quick Example / 最小例

```julia
using DiffSol

ode = DiffSol.Ode("""
in { r = 1.0 }
k { 1.0 }
u { 0.1 }
F { r * u * (1.0 - u / k) }
""")

solution = solve(ode, [2.0], 0.4)
solution.ys, solution.ts
```

## Upstream References

- [pydiffsol Documentation](https://pydiffsol.readthedocs.io/en/latest/)
- [Modelling with Diffsol](https://martinjrobins.github.io/diffsol/)
- [DiffSL Documentation](https://martinjrobins.github.io/diffsl/)
