# チュートリアル

このチュートリアルでは，1 状態のロジスティック方程式を題材に，
DiffSL モデルの書き方から [`DiffSol.Ode`](@ref) の構築，[`solve`](@ref)，
出力の取り出し，設定の変更までを一通り説明します．

## 解く方程式

ロジスティック方程式は

```math
\frac{du}{dt} = r u \left(1 - \frac{u}{k}\right), \qquad u(0)=y_0
```

です．$r$ は増殖率，$k$ は環境収容力，$y_0$ は初期値です．解析解は

```math
u(t) = \frac{k y_0}{y_0 + (k-y_0)e^{-rt}}
```

で与えられるので，数値解の確認に使えます．

## 1. DiffSL でモデルを書く

DiffSL では，パラメータ，状態，右辺をブロックで宣言します．

```julia
code = """
in_i { r = 1, k = 1, y0 = 0.1 }
u { y0 }
F { r * u * (1.0 - u / k) }
"""
```

- `in_i { ... }` は入力（パラメータ）です．`r = 1` などの値はデフォルト値で，
  求解時に渡すパラメータベクトルで上書きされます．
- `u { y0 }` は初期条件です．`u` はスカラー状態を表します．複数状態なら
  `u_i { y1 = ..., y2 = ... }` のように `_i` を付けます．
- `F { ... }` は右辺 $f(t,u,p)$ です．複数状態なら `F_i { ..., ... }` です．

スカラー版の `in`/`u`/`F` と，ベクトル版の `in_i`/`u_i`/`F_i` は
同じモデルでも書き方が違うだけです．たとえば次の 2 つは等価です．

```julia
# スカラー版
"""
in { r = 1.0 }
u { 0.1 }
F { r * u * (1.0 - u) }
"""

# ベクトル版
"""
in_i { r = 1.0 }
u_i { u = 0.1 }
F_i { r * u * (1.0 - u) }
"""
```

## 2. `Ode` を作る

DiffSL のソースを [`DiffSol.Ode`](@ref) に渡すと，その場で JIT コンパイルされ，
`Ode{Float64}` が返ります．

```julia
using DiffSol

ode = DiffSol.Ode(code)
```

```julia-repl
julia> ode
DiffSol.Ode(1 states, 3 params, 1 outputs; Bdf/NalgebraDense/Float64, Cranelift JIT)
```

`ode.nstates`，`ode.nparams`，`ode.nout` で状態数，パラメータ数，出力数を確認
できます．この例では

```julia-repl
julia> ode.nstates, ode.nparams, ode.nout
(1, 3, 1)
```

です．`nout` は `out` ブロックがなければ状態数と同じです．`out` を書いた場合は
出力の数になります（[使い方](usage.md) を参照）．

## 3. 求解する

[`solve`](@ref) にパラメータベクトルと最終時刻を渡します．パラメータは `in_i`
に書いた順番です．ここでは $r=2$，$k=1$，$y_0=0.1$ とします．

```julia
params = [2.0, 1.0, 0.1]   # r, k, y0
solution = solve(ode, params, 2.0)
```

[`Solution`](@ref) は次のプロパティを持ちます．

```julia
ys = solution.ys   # 1 × nts
ts = solution.ts   # nts
```

```julia-repl
julia> size(ys)
(1, 52)

julia> ts[1], ts[end]
(0.0, 2.0)
```

`ts` の長さはソルバが選んだ出力点の数です．出力点を自分で決めたい場合は
[`DiffSol.solve_dense`](@ref) を使います（後述）．

## 4. 解析解と比べる

```julia
exact(t) = params[2] * params[3] /
           (params[3] + (params[2] - params[3]) * exp(-params[1] * t))

error = maximum(abs.(ys[1, :] .- exact.(ts)))
```

```julia-repl
julia> error
1.4029771535639668e-5
```

デフォルトの相対・絶対許容誤差はどちらも `1e-6` です．厳しくするには
`ode.rtol` と `ode.atol` を設定します．

```julia
ode.rtol = 1e-8
ode.atol = 1e-8

solution = solve(ode, params, 2.0)
maximum(abs.(solution.ys[1, :] .- exact.(solution.ts)))
```

```julia-repl
julia> maximum(abs.(solution.ys[1, :] .- exact.(solution.ts)))
2.8140926000563837e-7
```

`Plots.jl` を読み込むと，[`Solution`](@ref) をそのまま `plot(solution)` で描画して
解析解と重ね合わせることができます．

```@example tutorial_ja
using DiffSol
using Plots

code = """
in_i { r = 1, k = 1, y0 = 0.1 }
u { y0 }
F { r * u * (1.0 - u / k) }
"""
ode = DiffSol.Ode(code)
params = [2.0, 1.0, 0.1]
solution = solve(ode, params, 2.0)

exact(t) = params[2] * params[3] /
           (params[3] + (params[2] - params[3]) * exp(-params[1] * t))

plot(solution; label = "DiffSol", lw = 2, ylabel = "u(t)", title = "Logistic Growth")
plot!(0.0:0.05:2.0, exact; label = "Exact", ls = :dash, lw = 2)
```

## 5. 指定した時刻で出力する

[`DiffSol.solve_dense`](@ref) は `t_eval` の各時刻で解を返します．

```julia
t_eval = 0.0:0.25:2.0
dense = DiffSol.solve_dense(ode, params, t_eval)

dense.ts
dense.ys[1, :]
```

```julia-repl
julia> dense.ts
9-element Vector{Float64}:
 0.0
 0.25
 0.5
 0.75
 1.0
 1.25
 1.5
 1.75
 2.0

julia> dense.ys[1, :]
9-element Vector{Float64}:
 0.1
 0.15482808768255646
 0.23196926606461502
 0.3324299027669032
 0.4508596677562023
 0.5751303233659673
 0.6905745307120059
 0.7863033395115796
 0.8584841692210802
```

`t_eval` は `AbstractVector{<:Real}` なら何でもよく，`Tuple` も受け付けます．
ベクトルは内部で `Vector{Float64}` に変換されます．

## 6. ソルバを変える

初期化後に変更できる設定はプロパティ経由で指定します．たとえば陰的な
ESDIRK34 に切り替えるには次のようにします．

```julia
ode.ode_solver = DiffSol.Esdirk34
solution = solve(ode, params, 2.0)
```

`DiffSol.Bdf`（デフォルト），`DiffSol.Esdirk34`，`DiffSol.TrBdf2`，
`DiffSol.Tsit45` が選べます．行列バックエンドや線形ソルバも同様に変更できます．

```julia
ode.matrix_type       # 読み取り専用（構築時に決まる）
ode.linear_solver = DiffSol.Lu
ode.options.max_nonlinear_solver_iterations = 20
ode.ic_options.max_newton_iterations = 8
```

`matrix_type`，`scalar_type`，`jit_backend` は構築時に固定される読み取り専用の
プロパティです．詳しくは [使い方](usage.md) と [API リファレンス](api.md) を参照して
ください．

## 7. 方程式を直接評価する

求解せずに初期値や右辺を評価できます．

```julia
DiffSol.y0(ode, params)                    # [0.1]
DiffSol.rhs(ode, params, 0.0, [0.25])      # [0.375]
DiffSol.rhs_jac_mul(ode, params, 0.0, [0.25], [3.0])
```

```julia-repl
julia> DiffSol.y0(ode, params)
1-element Vector{Float64}:
 0.1

julia> DiffSol.rhs(ode, params, 0.0, [0.25])
1-element Vector{Float64}:
 0.375

julia> DiffSol.rhs_jac_mul(ode, params, 0.0, [0.25], [3.0])
1-element Vector{Float64}:
 3.0
```

`rhs_jac_mul` は Jacobian を明示的に作らずに $J v$ を計算します．

## 8. 可視化する（任意）

`Plots.jl` は DiffSol.jl の依存ではないので，使う場合は別途追加します．

```julia
using Plots

plot(solution.ts, solution.ys[1, :];
     xlabel = "t", ylabel = "u", label = "u(t)")
```

## 次のステップ

- 複数状態のモデルや離散イベント，DAE，PDE は [モデリングと例](examples.md) を参照してください．
- パラメータに対する感度は [使い方](usage.md) の「感度解析と adjoint」を参照して
  ください（LLVM ビルドが必要です）．
- すべての関数とプロパティは [API リファレンス](api.md) にまとめてあります．
