# 使い方

このページでは，DiffSol.jl の実用的な使い方をまとめます．まず
[インストール](installation.md) と [チュートリアル](tutorial.md) を読んでいることを前提にします．

## 名前の公開範囲

`using DiffSol` で公開される名前は次の 4 つだけです．

```julia
using DiffSol

# 公開
Ode
Solution
solve
DiffSolError

# それ以外は修飾して使う
DiffSol.solve_dense
DiffSol.Bdf
DiffSol.NalgebraDense
DiffSol.y0
DiffSol.version()
```

これは，`Default` や `Bdf` のような一般的な名前が利用者のモジュールの名前と
衝突しないようにするためです．

## DiffSL モデルの基本

DiffSL のモデルはブロックの集まりです．よく使うものを示します．

```text
in_i { r = 1, k = 1, y0 = 0.1 }   # パラメータ（既定値つき）
u { y0 }                          # スカラー状態の初期値
F { r * u * (1.0 - u / k) }       # スカラー右辺

u_i { y1 = 1, y2 = 1 }            # ベクトル状態
F_i { ..., ... }                  # ベクトル右辺

out_i { y1, y1 + y2 }             # 出力（観測量）
stop_i { ... }                    # 停止イベント
reset_i { ... }                   # イベント後の状態更新
```

- `in` / `in_i` に書いた順番がパラメータベクトルの順番です．既定値は求解時に
  渡す値で上書きされます．
- `u` / `u_i` は初期条件です．`in` の値を初期条件に使えます．
- `F` / `F_i` は右辺 $f(t,y,p)$ です．時間は `t`，状態は `u`/`u_i` の名前で
  参照できます．
- `out` / `out_i` を書くと，`solution.ys` の行は状態ではなく出力になります．
  `ode.nout` が出力数，`ode.nstates` が状態数です．
- 質量行列を使う DAE では `dudt_i` で微分の名前を宣言し，`M_i` に
  $M \dot{y}$ を書きます．例は [モデリングと例](examples.md) の電気回路と
  Robertson 化学反応系を参照してください．

DiffSL の文法全体は
[DiffSL のドキュメント](https://martinjrobins.github.io/diffsl/) を参照して
ください．

このページの例では，次のロジスティック方程式のモデルを使います．

```julia
const LOGISTIC = """
in { r = 1.0 }
k { 1.0 }
u { 0.1 }
F { r * u * (1.0 - u / k) }
"""

ode = DiffSol.Ode(LOGISTIC)
```

## `Ode` の構築と設定

[`DiffSol.Ode`](@ref) は DiffSL ソースと，構築時に固定する設定を受け取ります．

```julia
ode = DiffSol.Ode(LOGISTIC;
    jit_backend = nothing,               # nothing, DiffSol.Cranelift, DiffSol.Llvm
    scalar_type = Float64,               # Float64 または Float32（Julia の型）
    matrix_type = DiffSol.NalgebraDense, # NalgebraDense, FaerDense, FaerSparse
    linear_solver = DiffSol.Default,     # Default, Lu, Klu
    ode_solver = DiffSol.Bdf,            # Bdf, Esdirk34, TrBdf2, Tsit45
)
```

`jit_backend = nothing` はビルドのデフォルトを使う意味です．
`DiffSol.Default` は意図的に export していません．

### 読み取り専用プロパティ

| プロパティ | 型 | 意味 |
| --- | --- | --- |
| `code` | `String` | DiffSL ソース |
| `matrix_type` | `MatrixType` | 行列バックエンド |
| `scalar_type` | `Type` | `Float64` または `Float32` |
| `jit_backend` | `JitBackendType` | コンパイルに使った JIT バックエンド |
| `nstates` | `Int` | 状態数 |
| `nparams` | `Int` | モデルが期待するパラメータ数 |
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
ode.h0 = 1e-2
ode.ode_solver = DiffSol.Tsit45
ode.linear_solver = DiffSol.Lu

# 感度・出力・パラメータの許容誤差は nothing で「上書きなし」に戻せる
ode.sens_rtol = 1e-4
ode.sens_rtol = nothing
```

未知のプロパティを読んだり，読み取り専用プロパティに代入したりすると
`ArgumentError` になります．

### 許容誤差と適応ステップ制御

`diffsol` の各ソルバは，各ステップでの局所誤差推定値 $e_i$ が相対許容誤差
`rtol` と絶対許容誤差 `atol` から決まる重み付きノルム

```math
\|e\|_{\text{WRMS}} = \sqrt{\frac{1}{N} \sum_{i=1}^{N}
\left(\frac{e_i}{\text{atol} + \text{rtol} \cdot |y_i|}\right)^2} \le 1
```

を満たすように時間刻み幅 $h$ を自動調整します．

- `rtol` は解が大きい領域での有効桁数（相対精度）を制御します．
- `atol` は解が 0 に近い領域での誤差上限を制御します．特に剛性問題（例:
  [Robertson 化学反応系](examples.md)）では，成分のスケールが大きく異なるため
  `atol` を十分に小さく設定することが重要です．
- 感度解析や出力積分では，`sens_rtol`/`sens_atol`，`out_rtol`/`out_atol`，
  `param_rtol`/`param_atol` で個別に許容誤差を上書きできます．

### ソルバオプション

`ode.options` と `ode.ic_options` は，同じ `Ode` が持つ設定へのハンドルです．
どちらのハンドルから書き込んでも `ode` 側に反映されます．

`ode.options` のフィールド:

| フィールド | 型 |
| --- | --- |
| `max_nonlinear_solver_iterations` | `Int` |
| `max_error_test_failures` | `Int` |
| `update_jacobian_after_steps` | `Int` |
| `update_rhs_jacobian_after_steps` | `Int` |
| `threshold_to_update_jacobian` | `Float64` |
| `threshold_to_update_rhs_jacobian` | `Float64` |
| `min_timestep` | `Float64` |

`ode.ic_options` のフィールド:

| フィールド | 型 |
| --- | --- |
| `use_linesearch` | `Bool` |
| `max_linesearch_iterations` | `Int` |
| `max_newton_iterations` | `Int` |
| `max_linear_solver_setups` | `Int` |
| `step_reduction_factor` | `Float64` |
| `armijo_constant` | `Float64` |

```julia
ode.options.max_nonlinear_solver_iterations = 20
ode.options.min_timestep = 1e-12
ode.ic_options.max_newton_iterations = 8
```

## 求解関数

| 呼び出し | 結果 | 備考 |
| --- | --- | --- |
| [`solve`](@ref)`(ode, params, final_time)` | `Solution` | 出力時刻はソルバが選ぶ |
| [`DiffSol.solve_dense`](@ref)`(ode, params, t_eval)` | `Solution` | `t_eval` の各時刻で出力 |
| [`DiffSol.solve_fwd_sens`](@ref)`(ode, params, t_eval)` | `Solution` | 前向き感度（LLVM） |
| [`DiffSol.solve_continuous_adjoint`](@ref)`(ode, params, final_time)` | `(integral, gradient)` | 連続 adjoint（LLVM） |
| [`DiffSol.solve_adjoint_fwd`](@ref)`(ode, params, t_eval)` | `Solution` | 離散 adjoint の前向きパス（LLVM） |
| [`DiffSol.solve_adjoint_bkwd`](@ref)`(ode, solution, dgdu)` | 勾配ベクトル | 離散 adjoint の後向きパス（LLVM） |

`params` はモデルが期待するパラメータベクトルです．パラメータがないモデルでは
`Float64[]` を渡します．`AbstractVector{<:Real}` と `Tuple` を受け付け，
内部で `Vector{Float64}` に変換します．

```julia
solution = solve(ode, [2.0], 0.4)
solution = solve(ode, (2.0,), 0.4)     # Tuple も可
solution = solve(ode, Float64[], 1.0)  # パラメータなし
```

### `Solution` のプロパティ

| プロパティ | 型 | 意味 |
| --- | --- | --- |
| `ys` | `nout × nts Matrix{T}` | 出力値（`out` がなければ状態値） |
| `ts` | `Vector{T}` | 出力時刻 |
| `sens` | `Vector{Matrix{T}}` | 前向き感度（パラメータごと，`solve_fwd_sens` のみ） |
| `nstates` | `Int` | `ys` の行数（出力数，`out` がなければ状態数） |
| `nts` | `Int` | 出力時刻の数 |
| `nsens` | `Int` | 感度の本数 |
| `has_adjoint_checkpoint` | `Bool` | `solve_adjoint_fwd` の結果かどうか |

```julia
ys, ts = solution.ys, solution.ts   # 一度だけ取り出す
ys[1, end]
ts[end]
```

**注意:** `pydiffsol` の NumPy プロパティと同じく，プロパティにアクセスする
たびに Rust 側から新しい配列へコピーされます．同じ配列を複数回使う場合は
ローカル変数に代入してください．返した配列を書き換えても `Solution` には
影響しません．

### 指定時刻での出力

```julia
t_eval = 0.0:0.1:0.4
dense = DiffSol.solve_dense(ode, [2.0], t_eval)

dense.ts               # collect(t_eval)
dense.ys[1, :]         # 各時刻の値
```

### 方程式の評価

```julia
DiffSol.y0(ode, params)                    # 初期状態
DiffSol.rhs(ode, params, t, y)             # f(t, y, p)
DiffSol.rhs_jac_mul(ode, params, t, y, v)  # J(t, y, p) * v
DiffSol.has_stop(ode)                      # stop イベントがあるか
```

## スカラー型

スカラー型は Julia の型パラメータです．`scalar_type = Float32` を渡すと
`Ode{Float32}` になり，解も `Solution{Float32}` になります．

```julia
ode32 = DiffSol.Ode(LOGISTIC; scalar_type = Float32)

ode32 isa DiffSol.Ode{Float32}
solution32 = solve(ode32, [2.0], 0.4)
eltype(solution32.ys)   # Float32
eltype(solution32.ts)   # Float32
```

`Float64` と `Float32` 以外を渡すと `ArgumentError` です．`Float32` の解は
`Float32` の配列として返り，`Float64` への変換は利用者が行います．

## 感度解析と adjoint

前向き感度と adjoint は DiffSL の自動微分で方程式を生成するため，**LLVM
バックエンドのビルド**が必要です．Cranelift のみのビルドでは
[`DiffSolError`](@ref) になります．まず
`DiffSol.sensitivities_supported()` で確認してください．

```julia
if DiffSol.sensitivities_supported()
    sens_ode = DiffSol.Ode("""
    in_i { r = 1 }
    u_i { y = 0.1 }
    dudt_i { dydt = 0 }
    F_i { (r * y) * (1 - y) }
    out_i { y }
    """)

    t_eval = 0.0:0.1:0.5

    # 前向き感度: sens[i] は i 番目のパラメータに関する nout × nts 行列
    sens_solution = DiffSol.solve_fwd_sens(sens_ode, [2.0], t_eval)
    sens_solution.nsens          # パラメータ数
    size(sens_solution.sens[1])  # (nout, nts)

    # 連続 adjoint: ∫ out dt の値と，パラメータに関する勾配
    integral, gradient = DiffSol.solve_continuous_adjoint(sens_ode, [2.0], 1.0)
    length(integral)             # nout
    size(gradient)               # (nparams, nout)

    # 離散 adjoint: 前向きパスでチェックポイントを作り，後向きで勾配を計算
    forward = DiffSol.solve_adjoint_fwd(sens_ode, [2.0], t_eval)
    forward.has_adjoint_checkpoint

    dgdu = zeros(forward.nstates, forward.nts)  # nout × nts
    dgdu[:, end] .= 1.0
    gradient = DiffSol.solve_adjoint_bkwd(sens_ode, forward, dgdu)
    length(gradient)             # nparams
end
```

`dgdu` はスカラー目的関数の出力に関する勾配です．`solve_adjoint_bkwd` は
`nout × nts` の行列（または同じ要素数を持つコレクション）を受け取り，
パラメータ勾配を返します．サイズが合わない場合は `DimensionMismatch`，
チェックポイントのない `Solution` を渡した場合は [`DiffSolError`](@ref) です．

## イベント（`stop` / `reset`）

DiffSL の `stop`/`stop_i` は停止条件，`reset`/`reset_i` はイベント発生時の
状態更新を定義します．`solve` と `solve_dense` はイベントを処理し，
`reset` 後も積分を続けます．`has_stop` でモデルに停止イベントがあるかを
確認できます．

```julia
ode = DiffSol.Ode("""
in_i { g = 9.81, h = 10.0, e = 0.8 }
u_i { x = h, v = 0.0 }
F_i { v, -g }
stop { x }
reset_i { 1e-12, -e * v }
"""; ode_solver = DiffSol.Tsit45, linear_solver = DiffSol.Lu)

DiffSol.has_stop(ode)   # true

solution = DiffSol.solve_dense(ode, [9.81, 10.0, 0.8], 0.0:0.01:10.0)
```

`stop_i` と `reset_i` を使う複数イベントの例（投与時刻ごとのリセット）は
[モデリングと例](examples.md) を参照してください．

## コピーとシリアライズ

```julia
copy(ode)                          # 同じソルバへの別ハンドル（状態を共有）
deepcopy(ode)                      # 独立なコピー（LLVM ビルド）
state = DiffSol.to_json(ode)       # DiffSL バイトコードと設定
restored = DiffSol.from_json(state)
```

`copy` は `pydiffsol` の `copy.copy` と同じで，Rust 側のラッパーが参照カウント
されるため，どちらのハンドルから設定を変えても両方に見えます．

```julia
shallow = copy(ode)
shallow.rtol = 1e-5
ode.rtol            # 1e-5（同じソルバ）
```

`deepcopy`，`DiffSol.to_json`，`DiffSol.from_json` は LLVM ビルドが必要です．
Cranelift では DiffSL が JIT モジュールをシリアライズできないため
[`DiffSolError`](@ref) になります．

```julia
if DiffSol.serialization_supported()
    restored = DiffSol.from_json(DiffSol.to_json(ode))
    restored.code == ode.code
end
```

## エラー

Rust 側の失敗はすべて [`DiffSolError`](@ref) です．DiffSL のコンパイルエラー，
パラメータ数の不一致，バッファサイズの不一致，LLVM 専用機能の未サポートなどが
該当します．プロパティ名の誤りや読み取り専用プロパティへの代入は
`ArgumentError` です．

```julia
try
    DiffSol.Ode("this is not difsl")
catch err
    err isa DiffSolError   # true
end

try
    solve(ode, [1.0], 0.4) # パラメータ数が足りない
catch err
    err isa DiffSolError
end
```

## 機能とバージョンの問い合わせ

```julia
DiffSol.version()                  # この Julia パッケージ（ファサード crate）
DiffSol.diffsol_c_version()        # diffsol-c
DiffSol.diffsol_version()          # diffsol
DiffSol.diffsl_version()           # diffsl

DiffSol.default_jit_backend()      # "cranelift", "llvm", または ""
DiffSol.is_klu_available()         # suitesparse feature の有無
DiffSol.is_sens_available()        # プラットフォームが感度解析に対応しているか
DiffSol.sensitivities_supported()  # 感度・adjoint が使えるか
DiffSol.serialization_supported()  # to_json/from_json が使えるか
```

`is_sens_available()` はプラットフォーム自体の対応を返し，
`sensitivities_supported()` は JIT バックエンドも含めた実際の可否を返します．
