# pydiffsol との対応

DiffSol.jl は，diffsol 同梱の Python バインディング
[pydiffsol](https://pydiffsol.readthedocs.io/en/latest/) と
同じ設計を Julia に移植しています．このページでは，Python 版のドキュメントを
読んだ人が Julia 版へ移行しやすいように，対応関係と違いをまとめます．

## 同じモデルを解く

pydiffsol:

```python
import pydiffsol as ds
import numpy as np

ode = ds.Ode(
    """
    in { r = 1.0 }
    k { 1.0 }
    u { 0.1 }
    F { r * u * (1.0 - u / k) }
    """,
    matrix_type=ds.nalgebra_dense,
)

params = np.array([2.0])
solution = ode.solve(params, 0.4)
print(solution.ys, solution.ts)

ode.ode_solver = ds.esdirk34
solution = ode.solve(params, 0.4)
```

DiffSol.jl:

```julia
using DiffSol

ode = DiffSol.Ode("""
in { r = 1.0 }
k { 1.0 }
u { 0.1 }
F { r * u * (1.0 - u / k) }
"""; matrix_type = DiffSol.NalgebraDense)

params = [2.0]
solution = solve(ode, params, 0.4)
println(solution.ys, solution.ts)

ode.ode_solver = DiffSol.Esdirk34
solution = solve(ode, params, 0.4)
```

## API 対応表

| pydiffsol | DiffSol.jl |
| --- | --- |
| `ds.Ode(code, ...)` | `DiffSol.Ode(code; ...)` |
| `ode.nstates`, `ode.nparams`, `ode.nout` | 同じプロパティ |
| `ode.code`, `ode.matrix_type`, `ode.scalar_type`, `ode.jit_backend` | 同じプロパティ |
| `ode.rtol = ...`, `ode.atol = ...` | 同じプロパティ |
| `ode.t0`, `ode.h0`, `ode.integrate_out` | 同じプロパティ |
| `ode.ode_solver`, `ode.linear_solver` | 同じプロパティ |
| `ode.sens_rtol`, `ode.sens_atol` など | 同じプロパティ（未設定は `nothing`） |
| `ode.options` / `ode.ic_options` | `ode.options` / `ode.ic_options` |
| `ode.solve(params, t)` | `solve(ode, params, t)` |
| `ode.solve_dense(params, t_eval)` | `DiffSol.solve_dense(ode, params, t_eval)` |
| `ode.solve_fwd_sens(params, t_eval)` | `DiffSol.solve_fwd_sens(ode, params, t_eval)` |
| `ode.solve_continuous_adjoint(...)` | `DiffSol.solve_continuous_adjoint(ode, ...)` |
| `ode.solve_adjoint_fwd(...)` | `DiffSol.solve_adjoint_fwd(ode, ...)` |
| `ode.solve_adjoint_bkwd(...)` | `DiffSol.solve_adjoint_bkwd(ode, ...)` |
| `ode.y0(params)` | `DiffSol.y0(ode, params)` |
| `ode.rhs(params, t, y)` | `DiffSol.rhs(ode, params, t, y)` |
| `ode.rhs_jac_mul(params, t, y, v)` | `DiffSol.rhs_jac_mul(ode, params, t, y, v)` |
| `ode.has_stop()` | `DiffSol.has_stop(ode)` |
| `solution.ys`, `solution.ts`, `solution.sens` | 同じプロパティ |
| `copy.copy(ode)` | `copy(ode)` |
| `copy.deepcopy(ode)` | `deepcopy(ode)` |
| pickle / serde | `DiffSol.to_json` / `DiffSol.from_json` |
| `ds.version()` | `DiffSol.versioninfo()`（バージョンと機能一覧を表示） |
| `ds.diffsol_version()`, `ds.diffsl_version()`, `ds.diffsol_c_version()` | 同じ名前（`DiffSol.` 修飾） |
| `ds.default_enabled_jit_backend()` | `DiffSol.default_jit_backend()` |
| `ds.is_klu_available()` | `DiffSol.is_klu_available()` |
| `ds.is_sens_available()` | `DiffSol.is_sens_available()` |

## 主な違い

### スカラー型は Julia の型パラメータ

pydiffsol では `scalar_type=ds.f64` のような enum を渡しますが，DiffSol.jl
では Julia の型を渡します．

```julia
code = """
in { r = 1.0 }
k { 1.0 }
u { 0.1 }
F { r * u * (1.0 - u / k) }
"""

ode64 = DiffSol.Ode(code; scalar_type = Float64)   # Ode{Float64}
ode32 = DiffSol.Ode(code; scalar_type = Float32)   # Ode{Float32}

ode32 isa DiffSol.Ode{Float32}
solution32 = solve(ode32, [2.0], 0.4)
solution32 isa Solution{Float32}
```

解の配列も `Matrix{Float32}` / `Vector{Float32}` になります．

### 未設定の許容誤差は `nothing`

`sens_rtol`，`out_atol` などのオプショナルな許容誤差は，未設定なら
`nothing` を返します．`nothing` を代入すると上書きを解除できます．

```julia
ode.sens_rtol = 1e-4
ode.sens_rtol = nothing
```

### 配列はアクセスごとにコピー

pydiffsol の NumPy プロパティと同じく，`solution.ys` などにアクセスするたびに
Rust 側から新しい Julia 配列へコピーします．同じ配列を複数回使う場合は
ローカル変数に取り出してください．

```julia
ys, ts = solution.ys, solution.ts
```

### `copy` は共有，`deepcopy` は独立

`copy(ode)` は同じ Rust ソルバへの別ハンドルで，設定を共有します．
`deepcopy(ode)` はシリアライズを経由した独立なコピーで，LLVM ビルドが必要です．

### 感度・adjoint・シリアライズは LLVM ビルド

pydiffsol の wheel は環境によって LLVM 機能の有無が変わります．DiffSol.jl でも
同じで，デフォルトの Cranelift ビルドでは `solve_fwd_sens`，adjoint，
`to_json`/`from_json` は使えません．`DiffSol.sensitivities_supported()` と
`DiffSol.serialization_supported()` で確認してください．有効化の手順は
[インストール](installation.md) を参照してください．

### 公開する名前は最小限

`using DiffSol` で公開されるのは `Ode`，`Solution`，`solve`，
`DiffSolError` だけです．pydiffsol の `ds.nalgebra_dense` などに対応する値は
`DiffSol.NalgebraDense` のように修飾して使います．

## 対応していない機能

`diffsol-c` が公開していないため，次の機能は DiffSol.jl からも使えません．

- 外部でコンパイル済みの DiffSL モジュール（`new_external` /
  `new_external_dynamic`）
- C FFI 層（Julia は pydiffsol と同じく Rust API を直接呼びます）
- ストリーミングの `step` / `interpolate` API
- `OdeBuilder` のクロージャ
- 利用者定義の行列・ベクトル型
- SUNDIALS IDA
- 利用者定義の非線形・線形ソルバ

DiffSL の質量行列，`stop`/`reset` イベント，`out` 出力方程式は DSL 経由で
利用できます．詳しくは [使い方](usage.md) と [モデリングと例](examples.md) を参照してください．

## 参考リンク

- [pydiffsol ドキュメント](https://pydiffsol.readthedocs.io/en/latest/)
- [diffsol リポジトリ](https://github.com/martinjrobins/diffsol)
- [DiffSL ドキュメント](https://martinjrobins.github.io/diffsl/)
- [Modelling with Diffsol](https://martinjrobins.github.io/diffsol/)
