# API リファレンス

このページでは，DiffSol.jl が公開する型・関数・プロパティをまとめます．
各シンボルのリンクは英語版の完全な docstring 定義（[API Reference](../en/api.md)）へ
移動します．各節の **MWE** は，そのまま Julia で実行できる最小例です．
断りがない限り `using DiffSol` 済みで，次のモデルを使います．

```julia
using DiffSol

const LOGISTIC = """
in { r = 1.0 }
k { 1.0 }
u { 0.1 }
F { r * u * (1.0 - u / k) }
"""
```

## 基本型

### [`DiffSol.Ode`](@ref)

DiffSL ソースコードを JIT コンパイルして ODE/DAE 問題を構築します．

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

#### 読み取り専用プロパティ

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

#### 書き換え可能なプロパティ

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

### [`DiffSol.Solution`](@ref)

求解結果を保持する型です．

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

### [`solve`](@ref)

```julia
ode = DiffSol.Ode(LOGISTIC)

solution = solve(ode, [2.0], 0.4)       # r = 2，t = 0.4 まで
solution.ys[1, end]                     # ≈ 0.19825686919708235
solution.ts[end]                        # 0.4
```

パラメータがないモデルでは `Float64[]` を渡します．`solve` は出力時刻を
ソルバに任せるため，`ts` の長さは許容誤差やソルバによって変わります．

### [`DiffSol.solve_dense`](@ref)

```julia
t_eval = 0.0:0.1:0.4
dense = DiffSol.solve_dense(ode, [2.0], t_eval)

dense.ts ≈ collect(t_eval)   # true
size(dense.ys)               # (1, 5)
```

### 前向き感度・adjoint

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

- 前向き感度: [`DiffSol.solve_fwd_sens`](@ref)
- 連続 adjoint: [`DiffSol.solve_continuous_adjoint`](@ref)
- 離散 adjoint: [`DiffSol.solve_adjoint_fwd`](@ref)，[`DiffSol.solve_adjoint_bkwd`](@ref)

```julia
if DiffSol.sensitivities_supported()
    t_eval = 0.0:0.1:0.5

    sens_solution = DiffSol.solve_fwd_sens(sens_ode, [2.0], t_eval)
    sens_solution.nsens          # 1（パラメータ数）
    size(sens_solution.sens[1])  # (nout, nts)

    integral, gradient = DiffSol.solve_continuous_adjoint(sens_ode, [2.0], 1.0)
    length(integral)             # nout
    size(gradient)               # (nparams, nout)

    forward = DiffSol.solve_adjoint_fwd(sens_ode, [2.0], t_eval)
    forward.has_adjoint_checkpoint   # true

    dgdu = zeros(forward.nstates, forward.nts)
    dgdu[:, end] .= 1.0

    gradient = DiffSol.solve_adjoint_bkwd(sens_ode, forward, dgdu)
    length(gradient)                 # nparams
end
```

Cranelift のみのビルドでは [`DiffSolError`](@ref) になります．`dgdu` のサイズが
`nout × nts` でない場合は `DimensionMismatch`，`solve_adjoint_fwd` 以外の
`Solution` を渡した場合は [`DiffSolError`](@ref) です．

## 方程式の評価

[`DiffSol.y0`](@ref)，[`DiffSol.rhs`](@ref)，[`DiffSol.rhs_jac_mul`](@ref)，
[`DiffSol.has_stop`](@ref):

```julia
ode = DiffSol.Ode(LOGISTIC)
params = [1.0]

DiffSol.y0(ode, params)                               # [0.1]
DiffSol.rhs(ode, params, 0.0, [0.25])                 # [0.1875]
DiffSol.rhs_jac_mul(ode, params, 0.0, [0.25], [3.0])  # [1.5]
DiffSol.has_stop(ode)                                 # false
```

`rhs_jac_mul` は Jacobian $J$ を明示的に構築せずに $Jv$ を計算します．
`y` と `v` は状態数と同じ長さの実数ベクトルです．

## 設定

### [`DiffSol.SolverOptions`](@ref) と [`DiffSol.ICOptions`](@ref)

```julia
ode = DiffSol.Ode(LOGISTIC)

ode.options.max_nonlinear_solver_iterations = 20
ode.options.min_timestep = 1e-12
ode.ic_options.max_newton_iterations = 8
ode.ic_options.use_linesearch          # Bool
```

`ode.options` と `ode.ic_options` は同じ `Ode` が持つ設定へのハンドルです．
別のハンドルから書き込んでも，元の `Ode` に反映されます．

## 設定用の型

- [`DiffSol.MatrixType`](@ref): `DiffSol.NalgebraDense`（既定），`DiffSol.FaerDense`，`DiffSol.FaerSparse`
- [`DiffSol.LinearSolverType`](@ref): `DiffSol.Default`（既定），`DiffSol.Lu`，`DiffSol.Klu`
- [`DiffSol.OdeSolverType`](@ref): `DiffSol.Bdf`（既定），`DiffSol.Esdirk34`，`DiffSol.TrBdf2`，`DiffSol.Tsit45`
- [`DiffSol.JitBackendType`](@ref): `DiffSol.Cranelift`（既定），`DiffSol.Llvm`

```julia
ode = DiffSol.Ode(LOGISTIC;
    matrix_type = DiffSol.FaerDense,
    linear_solver = DiffSol.Lu,
    ode_solver = DiffSol.Esdirk34,
)
```

## コピーとシリアライズ

[`Base.copy(::DiffSol.Ode)`](@ref)，[`Base.deepcopy_internal(::DiffSol.Ode, ::IdDict)`](@ref)，
[`DiffSol.to_json`](@ref)，[`DiffSol.from_json`](@ref):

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

## エラー

[`DiffSolError`](@ref):

```julia
try
    DiffSol.Ode("not difsl")
catch err
    err isa DiffSolError   # true
end
```

Rust 側の失敗はすべて [`DiffSolError`](@ref) です．Julia 側のプロパティ検証
（未知のプロパティ，読み取り専用プロパティへの代入）は `ArgumentError` です．

## バージョンと機能検出

[`DiffSol.versioninfo`](@ref)，[`DiffSol.diffsol_c_version`](@ref)，
[`DiffSol.diffsol_version`](@ref)，[`DiffSol.diffsl_version`](@ref)，
[`DiffSol.default_jit_backend`](@ref)，[`DiffSol.is_klu_available`](@ref)，
[`DiffSol.is_sens_available`](@ref)，[`DiffSol.sensitivities_supported`](@ref)，
[`DiffSol.serialization_supported`](@ref):

```julia
DiffSol.versioninfo()
DiffSol.diffsol_version()
DiffSol.default_jit_backend()

DiffSol.is_klu_available()
DiffSol.sensitivities_supported()
DiffSol.serialization_supported()
```

`is_sens_available()` はプラットフォーム自体の対応を返し，
`sensitivities_supported()` は JIT バックエンドを含めた実際の可否を返します．
