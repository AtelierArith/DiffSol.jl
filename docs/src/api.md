# API リファレンス

このページでは，DiffSol.jl が公開する型・関数・プロパティをまとめます．
各節の **MWE** は，そのまま Julia で実行できる最小例です．断りがない限り
`using DiffSol` 済みで，次のモデルを使います．

```julia
using DiffSol

const LOGISTIC = """
in { r = 1.0 }
k { 1.0 }
u { 0.1 }
F { r * u * (1.0 - u / k) }
"""
```

## 目次

- [基本型](#基本型): `Ode`, `Solution`
- [求解](#求解): `solve`, `solve_dense`, 感度・adjoint
- [方程式の評価](#方程式の評価): `y0`, `rhs`, `rhs_jac_mul`, `has_stop`
- [設定](#設定): `SolverOptions`, `ICOptions`
- [設定用の型](#設定用の型): `MatrixType`, `LinearSolverType`, `OdeSolverType`, `JitBackendType`
- [コピーとシリアライズ](#コピーとシリアライズ)
- [エラー](#エラー)
- [バージョンと機能検出](#バージョンと機能検出)

## 基本型

### `Ode`

```@docs
DiffSol.Ode
```

```julia
ode = DiffSol.Ode(LOGISTIC)

ode.nstates      # 1
ode.nparams      # 1
ode.nout         # 1
ode.scalar_type  # Float64
ode.jit_backend  # DiffSol.JitBackendType（通常は DiffSol.Cranelift）
```

構築時に指定できるキーワード引数は `jit_backend`，`scalar_type`，
`matrix_type`，`linear_solver`，`ode_solver` です．`jit_backend` と
`scalar_type`，`matrix_type` は構築後に変更できません．

### 読み取り専用プロパティ

| プロパティ | 型 | 意味 |
| --- | --- | --- |
| `code` | `String` | DiffSL ソース |
| `matrix_type` | `MatrixType` | 行列バックエンド |
| `scalar_type` | `Type` | `Float64` または `Float32` |
| `jit_backend` | `JitBackendType` | JIT バックエンド |
| `nstates` | `Int` | 状態数 |
| `nparams` | `Int` | パラメータ数 |
| `nout` | `Int` | 出力数（`out` がなければ状態数） |
| `options` | `SolverOptions` | 非線形ソルバのオプション |
| `ic_options` | `ICOptions` | 初期条件ソルバのオプション |

### 書き換え可能なプロパティ

| プロパティ | 型 | 既定値 |
| --- | --- | --- |
| `rtol` | `Float64` | `1e-6` |
| `atol` | `Float64` | `1e-6` |
| `t0` | `Float64` | `0.0` |
| `h0` | `Float64` | `1.0` |
| `integrate_out` | `Bool` | `false` |
| `ode_solver` | `OdeSolverType` | `DiffSol.Bdf` |
| `linear_solver` | `LinearSolverType` | `DiffSol.Default` |
| `sens_rtol`, `sens_atol` | `Union{Nothing, Float64}` | `nothing` |
| `out_rtol`, `out_atol` | `Union{Nothing, Float64}` | `nothing` |
| `param_rtol`, `param_atol` | `Union{Nothing, Float64}` | `nothing` |

```julia
ode.rtol = 1e-8
ode.atol = 1e-9
ode.h0 = 0.01
ode.ode_solver = DiffSol.Esdirk34
ode.linear_solver = DiffSol.Lu

ode.sens_rtol = 1e-4
ode.sens_rtol = nothing   # 上書きを解除
```

存在しないプロパティ，または読み取り専用プロパティへの代入は
`ArgumentError` です．

### `Solution`

```@docs
DiffSol.Solution
```

```julia
solution = solve(ode, [2.0], 0.4)

ys, ts = solution.ys, solution.ts
size(ys)          # (1, nts)
ts[1], ts[end]    # (0.0, 0.4)
solution.nts      # length(ts)
solution.nsens    # 0（通常の solve では感度なし）
```

`ys` の行数は `nout` です．`out` ブロックを書かないモデルでは
`nout == nstates` なので，行が状態に対応します．`out` を書いた場合は
`solution.ys` の行が出力になります．

プロパティアクセスのたびに配列がコピーされるため，複数回使う場合は
`ys, ts = solution.ys, solution.ts` のようにローカル変数へ取り出してください．

## 求解

### `solve`

```@docs
solve
```

```julia
ode = DiffSol.Ode(LOGISTIC)

solution = solve(ode, [2.0], 0.4)       # r = 2，t = 0.4 まで
solution.ys[1, end]                     # ≈ 0.19825686919708235
solution.ts[end]                        # 0.4
```

パラメータがないモデルでは `Float64[]` を渡します．`solve` は出力時刻を
ソルバに任せるため，`ts` の長さは許容誤差やソルバによって変わります．

### `solve_dense`

```@docs
DiffSol.solve_dense
```

```julia
t_eval = 0.0:0.1:0.4
dense = DiffSol.solve_dense(ode, [2.0], t_eval)

dense.ts ≈ collect(t_eval)   # true
size(dense.ys)               # (1, 5)
```

### 前向き感度

感度解析の例では，出力付きのロジスティックモデルを使います．

```julia
const SENS_CODE = """
in_i { r = 1 }
u_i { y = 0.1 }
dudt_i { dydt = 0 }
F_i { (r * y) * (1 - y) }
out_i { y }
"""

sens_ode = DiffSol.Ode(SENS_CODE)
```

```@docs
DiffSol.solve_fwd_sens
```

```julia
if DiffSol.sensitivities_supported()
    t_eval = 0.0:0.1:0.5
    sens_solution = DiffSol.solve_fwd_sens(sens_ode, [2.0], t_eval)

    sens_solution.nsens          # 1（パラメータ数）
    size(sens_solution.sens[1])  # (nout, nts)
end
```

Cranelift のみのビルドでは `DiffSolError` になります．

### 連続 adjoint

```@docs
DiffSol.solve_continuous_adjoint
```

```julia
if DiffSol.sensitivities_supported()
    integral, gradient = DiffSol.solve_continuous_adjoint(sens_ode, [2.0], 1.0)

    length(integral)   # nout
    size(gradient)     # (nparams, nout)
end
```

### 離散 adjoint

```@docs
DiffSol.solve_adjoint_fwd
DiffSol.solve_adjoint_bkwd
```

```julia
if DiffSol.sensitivities_supported()
    forward = DiffSol.solve_adjoint_fwd(sens_ode, [2.0], 0.0:0.1:0.5)
    forward.has_adjoint_checkpoint   # true

    dgdu = zeros(forward.nstates, forward.nts)
    dgdu[:, end] .= 1.0

    gradient = DiffSol.solve_adjoint_bkwd(sens_ode, forward, dgdu)
    length(gradient)                 # nparams
end
```

`dgdu` のサイズは `nout × nts` でなければ `DimensionMismatch` です．
`solve_adjoint_fwd` 以外の `Solution` を渡すと `DiffSolError` になります．

## 方程式の評価

```@docs
DiffSol.y0
DiffSol.rhs
DiffSol.rhs_jac_mul
DiffSol.has_stop
```

```julia
ode = DiffSol.Ode(LOGISTIC)
params = [1.0]

DiffSol.y0(ode, params)                     # [0.1]
DiffSol.rhs(ode, params, 0.0, [0.25])       # [0.1875]
DiffSol.rhs_jac_mul(ode, params, 0.0, [0.25], [3.0])  # [1.5]
DiffSol.has_stop(ode)                       # false
```

`rhs_jac_mul` は Jacobian $J$ を明示的に構築せずに $Jv$ を計算します．
`y` と `v` は状態数と同じ長さの実数ベクトルです．

## 設定

### `SolverOptions`

```@docs
DiffSol.SolverOptions
```

```julia
ode = DiffSol.Ode(LOGISTIC)

ode.options.max_nonlinear_solver_iterations = 20
ode.options.min_timestep = 1e-12

ode.options.max_nonlinear_solver_iterations   # 20
```

### `ICOptions`

```@docs
DiffSol.ICOptions
```

```julia
ode.ic_options.max_newton_iterations = 8
ode.ic_options.use_linesearch          # Bool
```

`ode.options` と `ode.ic_options` は同じ `Ode` が持つ設定へのハンドルです．
別のハンドルから書き込んでも，元の `Ode` に反映されます．

```julia
options = ode.options
options.max_error_test_failures = 10
ode.options.max_error_test_failures   # 10
```

## 設定用の型

```@docs
DiffSol.MatrixType
DiffSol.LinearSolverType
DiffSol.OdeSolverType
DiffSol.JitBackendType
```

### `MatrixType`

| 値 | 意味 |
| --- | --- |
| `DiffSol.NalgebraDense` | nalgebra の密行列（既定） |
| `DiffSol.FaerDense` | faer の密行列 |
| `DiffSol.FaerSparse` | faer の疎行列 |

### `LinearSolverType`

| 値 | 意味 |
| --- | --- |
| `DiffSol.Default` | 行列型に応じたソルバの既定選択（通常は LU） |
| `DiffSol.Lu` | LU 分解 |
| `DiffSol.Klu` | KLU（`suitesparse` feature が必要） |

### `OdeSolverType`

| 値 | 意味 |
| --- | --- |
| `DiffSol.Bdf` | 可変次数 BDF（剛性問題，特異質量行列向け，既定） |
| `DiffSol.Esdirk34` | ESDIRK 3/4 次（中程度の剛性向け） |
| `DiffSol.TrBdf2` | TR-BDF2（中程度の剛性向け） |
| `DiffSol.Tsit45` | Tsitouras 4/5 次陽的 Runge-Kutta（非剛性向け） |

### `JitBackendType`

| 値 | 意味 |
| --- | --- |
| `DiffSol.Cranelift` | 純粋な Rust 実装（既定） |
| `DiffSol.Llvm` | LLVM（感度・adjoint・シリアライズに必要） |

```julia
ode = DiffSol.Ode(LOGISTIC;
    matrix_type = DiffSol.FaerDense,
    linear_solver = DiffSol.Lu,
    ode_solver = DiffSol.Esdirk34,
)

ode.matrix_type    # DiffSol.FaerDense
ode.linear_solver  # DiffSol.Lu
ode.ode_solver     # DiffSol.Esdirk34
```

## コピーとシリアライズ

`copy` は同じ Rust ソルバへの別ハンドルを返します．`pydiffsol` の
`copy.copy` と同じく，設定は共有されます．`deepcopy` は直列化を経由した
独立なコピーで，LLVM ビルドが必要です．

```@docs
Base.copy(::DiffSol.Ode)
Base.deepcopy_internal(::DiffSol.Ode, ::IdDict)
```

```julia
shallow = copy(ode)
shallow.rtol = 1e-5
ode.rtol    # 1e-5（同じソルバ）

if DiffSol.serialization_supported()
    independent = deepcopy(ode)
    independent.rtol = 1e-3
    ode.rtol    # 1e-5 のまま

    state = DiffSol.to_json(ode)
    restored = DiffSol.from_json(state)
    restored.code == ode.code   # true
end
```

```@docs
DiffSol.to_json
DiffSol.from_json
```

Cranelift のみのビルドでは `deepcopy`，`to_json`，`from_json` は
`DiffSolError` を投げます．

## エラー

```@docs
DiffSolError
```

```julia
try
    DiffSol.Ode("not difsl")
catch err
    err isa DiffSolError   # true
end

ode = DiffSol.Ode(LOGISTIC)

try
    solve(ode, Float64[], 0.4)   # パラメータが足りない
catch err
    err isa DiffSolError         # true
end
```

Rust 側の失敗はすべて `DiffSolError` です．Julia 側のプロパティ検証
（未知のプロパティ，読み取り専用プロパティへの代入）は `ArgumentError` です．

## バージョンと機能検出

```@docs
DiffSol.version
DiffSol.diffsol_c_version
DiffSol.diffsol_version
DiffSol.diffsl_version
DiffSol.default_jit_backend
DiffSol.is_klu_available
DiffSol.is_sens_available
DiffSol.sensitivities_supported
DiffSol.serialization_supported
```

```julia
DiffSol.version()
DiffSol.diffsol_version()
DiffSol.default_jit_backend()

DiffSol.is_klu_available()
DiffSol.sensitivities_supported()
DiffSol.serialization_supported()
```

`is_sens_available()` はプラットフォーム自体の対応を返し，
`sensitivities_supported()` は JIT バックエンドを含めた実際の可否を返します．
