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
DiffSol.versioninfo()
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

`diffsol` の各ソルバは，1 ステップあたりの局所打切り誤差（Local Truncation Error, LTE）
$\delta_i$ が相対許容誤差 `rtol` と絶対許容誤差 `atol` から決まる重み付き平均二乗誤差ノルム

```math
|\delta| = \frac{1}{n} \sum_{i=1}^{n}
\left(\frac{\delta_i}{|y_i| \cdot \text{rtol} + \text{atol}}\right)^2 \le 1
```

を満たすように時間刻み幅 $h$ を自動調整します（既定値は `rtol = 1e-6`，`atol = 1e-6`）．

- **`rtol` と `atol`**: `rtol` は解が大きい領域での相対精度，`atol` は解が 0 に近い
  領域での絶対精度を制御します．剛性問題（例: [Robertson 化学反応系](examples.md)）では，
  成分のスケールが大きく異なるため `atol` を十分に小さく設定することが重要です．
- **出力積分の誤差制御**: `ode.integrate_out = true` に加えて `ode.out_rtol`・
  `ode.out_atol` を設定すると，状態と出力積分の両方の誤差ノルムの最大値でステップ幅を
  制御します．`nothing` を代入すると出力誤差制御を無効化できます．
- **前向き感度の誤差制御**: 既定では感度はステップ幅制御に含まれません．
  `ode.sens_rtol` と `ode.sens_atol` を設定すると，$n_p$ 組の感度方程式の誤差も
  ステップ幅制御に含まれます．
- **Adjoint のパラメータ勾配誤差制御**: 連続 adjoint の後向きパスでパラメータ勾配積分も
  誤差制御に含めたい場合は `ode.param_rtol` と `ode.param_atol` を設定します．
- **大域誤差との違い**: LTE は 1 ステップあたりの誤差であり，積分終了時の大域誤差
  （解析解との差）とは一致しません．より高い大域精度が必要な場合は `rtol`/`atol` を
  さらに小さく設定します．

### 初期化とソルバオプション

特異な質量行列をもつ半陰的 DAE では，陰的ソルバ（`Bdf`, `Esdirk34`, `TrBdf2`）の
求解開始時に代数拘束を満たす一貫した初期条件（consistent initial condition）を
Newton 法で自動的に求めます（`Tsit45` は陽的手法のため質量行列には非対応です）．
この初期条件計算の挙動は `ode.ic_options` で調整できます．

`ode.options` と `ode.ic_options` は，同じ `Ode` が持つ設定へのハンドルです．
どちらのハンドルから書き込んでも `ode` 側に反映されます．

`ode.options` のフィールド:

| フィールド | 型 | 説明 |
| --- | --- | --- |
| `max_nonlinear_solver_iterations` | `Int` | 非線形ソルバ（Newton 法）の最大反復回数（既定 10） |
| `max_error_test_failures` | `Int` | 1 ステップでの誤差テスト失敗の最大許容回数（既定 40） |
| `update_jacobian_after_steps` | `Int` | 線形ソルバの分解を再計算する最大ステップ間隔（既定 20） |
| `update_rhs_jacobian_after_steps` | `Int` | 右辺ヤコビアンを再評価する最大ステップ間隔（既定 50） |
| `threshold_to_update_jacobian` | `Float64` | ヤコビアン分解を更新するステップ幅変化の閾値 |
| `threshold_to_update_rhs_jacobian` | `Float64` | 右辺ヤコビアンを更新するステップ幅変化の閾値 |
| `min_timestep` | `Float64` | 最小時間刻み幅（既定は計算機イプシロン） |

`ode.ic_options` のフィールド（DAE の一貫初期条件 Newton 求解用）:

| フィールド | 型 | 説明 |
| --- | --- | --- |
| `use_linesearch` | `Bool` | バックトラッキング直線探索を使うか（既定 `true`） |
| `max_linesearch_iterations` | `Int` | 直線探索の最大反復回数（既定 10） |
| `max_newton_iterations` | `Int` | 初期条件 Newton 法の最大反復回数（既定 10） |
| `max_linear_solver_setups` | `Int` | 線形ソルバ再構築の最大回数（既定 4） |
| `step_reduction_factor` | `Float64` | 直線探索でのステップ縮小率（既定 `0.5`） |
| `armijo_constant` | `Float64` | 直線探索の Armijo 定数（既定 `1e-4`） |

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

## 解のプロット

`DiffSol.jl` は [`Solution`](@ref) に対して，`Plots.jl` 向けの
`RecipesBase.jl` レシピと，`Makie.jl`（`CairoMakie` / `GLMakie` / `WGLMakie`
など）向けの Package Extension を提供しています．どちらのプロットパッケージも
利用者が自分で `using` したときにだけ有効になり，通常のロードコストには影響しません．

### Plots.jl

```julia
using DiffSol
using Plots

sol = solve(ode, [1.0], 10.0)

plot(sol)                      # 全成分の時間変化
plot(sol; idxs = 1)            # 特定成分のみの時間変化
plot(sol; idxs = [1, 3])       # 複数成分を選択して描画
plot(sol; idxs = (1, 2))       # 2 次元の位相平面 (y1 vs y2)
plot(sol; idxs = (0, 2))       # 0 は時刻 t を表す (t vs y2)
plot(sol; idxs = (1, 2, 3))    # 3 次元の位相空間
```

たとえば Lotka-Volterra 方程式の解を時系列と位相平面で描画すると次のようになります．

```@example usage_plot_ja
using DiffSol
using Plots

lv = DiffSol.Ode("""
a { 2.0/3.0 } b { 4.0/3.0 } c { 1.0 } d { 1.0 }
u_i { y1 = 1.0, y2 = 1.0 }
F_i { a * y1 - b * y1 * y2, c * y1 * y2 - d * y2 }
""")
sol = solve(lv, Float64[], 40.0)

p1 = plot(sol; label = ["prey" "predator"], title = "Time series")
p2 = plot(sol; idxs = (1, 2), xlabel = "prey", ylabel = "predator", title = "Phase portrait")
plot(p1, p2; layout = (1, 2), size = (800, 320))
```

### Makie.jl

```julia
using DiffSol
using CairoMakie   # または GLMakie / WGLMakie

sol = solve(ode, [1.0], 10.0)

plot(sol)                      # 全成分の Series プロット
plot(sol; idxs = [1, 3])       # 複数成分を選択して描画
plot(sol; idxs = (1, 2))       # 2 次元の位相平面
lines(sol; idxs = 1)           # 単一成分の Lines プロット
lines(sol; idxs = (1, 2, 3))   # 3 次元の位相空間
```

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
DiffSol.versioninfo()              # パッケージ・クレート・JIT・機能一覧を表示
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
