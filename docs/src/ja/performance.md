# パフォーマンスとベンチマーク

このページでは，[diffsol book の Performance 章および Benchmarks 章](https://martinjrobins.github.io/diffsol/performance/performance.html)
の内容を `DiffSol.jl` 向けに移植しています．

---

## 1. 剛性問題と非剛性問題（Stiff vs Non-Stiff）

ODE は大きく**非剛性（non-stiff）**と**剛性（stiff）**に分類されます．
剛性問題には次の特徴があります．

- 時間スケールが大きく異なる速いモードと遅いモードが混在する（例: 減衰率 $1$ と $10^6$）
- ヤコビアン $J(t, y) = \frac{\partial f}{\partial y}$ に負の実部が非常に大きい固有値がある
- 陽的ソルバでは解が滑らかに見えても安定性制約により極端に小さいステップ幅を強いられる

なお，解が速く振動するだけでは剛性ではありません．たとえば $\frac{dy}{dt} = \cos(1000 t)$
は精度のために小さいステップが必要ですが非剛性です．一方，

```math
\frac{dy}{dt} = -1000\bigl(y - \cos t\bigr) - \sin t, \qquad y(0) = 0
```

は解析解が $y(t) = \cos t - e^{-1000t}$ であり，初期の急峻な過渡状態の後は滑らかな
$\cos t$ に沿って動くにもかかわらず，陽的ソルバは $h \lesssim 0.003$ の安定性制約に
縛られ続けます．

### 非剛性（ロジスティック成長）vs 剛性（急速緩和）の比較

`DiffSol.Tsit45`（陽的 Runge-Kutta）と `DiffSol.Bdf`（陰的多段階法）を
両方の問題で比較します．

```julia
using DiffSol

# 1. 非剛性: ロジスティック成長 y' = 2y(1 - y/10), y(0) = 0.5
ode_logistic = DiffSol.Ode("""
u { 0.5 }
F { 2.0 * u * (1.0 - u / 10.0) }
"""; matrix_type = DiffSol.NalgebraDense, linear_solver = DiffSol.Lu)

# 2. 剛性: 急速緩和 y' = -1000(y - cos(t)) - sin(t), y(0) = 0
ode_stiff = DiffSol.Ode("""
u { 0.0 }
F { -1000.0 * (u - cos(t)) - sin(t) }
"""; matrix_type = DiffSol.NalgebraDense, linear_solver = DiffSol.Lu)

for (label, ode, tf) in [("Non-stiff logistic", ode_logistic, 5.0),
                         ("Stiff relaxation", ode_stiff, 10.0)]
    for solver in (DiffSol.Tsit45, DiffSol.Bdf)
        ode.ode_solver = solver
        sol = solve(ode, Float64[], tf)
        println(rpad(label, 20), " | ", rpad(string(solver), 16),
                " | steps = ", sol.nts, " | y(tf) = ", sol.ys[1, end])
    end
end
```

- **非剛性問題**では `DiffSol.Tsit45` が少ないステップ数・低コストで解けます．
- **剛性問題**では `DiffSol.Bdf` が安定性制約を受けないため，`DiffSol.Tsit45` より
  1 桁以上少ないステップ数（例: BDF 約 188 ステップ vs Tsit45 約 2978 ステップ）で
  高速に解けます．
- 剛性問題ではまず `DiffSol.Bdf` を試し，必要に応じて `DiffSol.TrBdf2` や
  `DiffSol.Esdirk34` を比較するのが実用的です．

---

## 2. 離散イベントと多段階ソルバ（BDF vs ESDIRK34）

`DiffSol.Bdf` のような多段階法は過去数ステップの履歴を使って高次精度を達成します．
しかし，離散イベントによる状態の不連続ジャンプが頻繁に起きると履歴が無効化され，
毎回 1 次からやり直す必要があります．これに対し `DiffSol.Esdirk34` や
`DiffSol.TrBdf2` のような 1 段階陰的 Runge-Kutta 法は履歴を持たないため，
ジャンプ直後から高次精度を維持できます．

### 剛性スローマニホールド上の周期的ジャンプ

固有値 $-1$ と $-1000$（剛性比 1000）を持つ系

```math
\begin{aligned}
y_1' &= -y_1, \\
y_2' &= 999 y_1 - 1000 y_2,
\end{aligned}
\qquad y(0) = \begin{pmatrix} 1 \\ 1 \end{pmatrix}
```

に対して，遅い固有ベクトル $(1, 1)^T$ 方向のジャンプを時刻 $t_k = 0.05 k$ で
繰り返し加えるベンチマークです．

```julia
using DiffSol

# 10 回のイベント時刻で (1, 1) を加算するモデル
ode = DiffSol.Ode("""
tevent_i { 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50 }
u_i {
    y1 = 1.0,
    y2 = 1.0,
}
F_i {
    -y1,
    999.0 * y1 - 1000.0 * y2,
}
stop_i {
    t - tevent_i,
}
reset_i {
    y1 + 1.0,
    y2 + 1.0,
}
"""; matrix_type = DiffSol.NalgebraDense, linear_solver = DiffSol.Lu)

ode.rtol = 1e-8
ode.atol = 1e-10

for solver in (DiffSol.Bdf, DiffSol.Esdirk34, DiffSol.TrBdf2)
    ode.ode_solver = solver
    sol = solve(ode, Float64[], 0.55)
    println(rpad(string(solver), 16), " | output points = ", sol.nts,
            " | final = ", Tuple(sol.ys[:, end]))
end
```

厳しい許容誤差で頻繁なイベントが起きる場合，`Esdirk34` が `Bdf` より大幅に
少ないステップで解けることがあります．一方，イベント後に急峻な過渡応答が励起される
問題では `Bdf` が有利な場合もあるため，両方を試して計測することを推奨します．

---

## 3. CPU 並列アンサンブル（多数の ODE を並列に解く）

パラメータを変えながら同じ ODE を多数回解く（アンサンブル・モンテカルロ計算）場合，
Julia のマルチスレッド（`julia -t auto`）で簡単に並列化できます．

**重要:** 1 つの `DiffSol.Ode` インスタンスは内部状態や統計カウンタを書き換えるため，
**スレッド間で共有せず，スレッドごとに独立した `Ode` インスタンスを作成**してください
（Rust 版で `ThreadLocal` を使うのと同じ理由です）．

```julia
using DiffSol
using Statistics

const ENSEMBLE_CODE = """
in { r = 1.0 }
k { 10.0 }
u { 0.5 }
F { r * u * (1.0 - u / k) }
"""

function run_ensemble(rs::Vector{Float64}, t_eval)
    n_samples = length(rs)
    n_times = length(t_eval)
    trajectories = Matrix{Float64}(undef, n_times, n_samples)

    # スレッドごとに専用の Ode を用意（コンパイルはスレッド数回のみ）
    nthreads = Threads.maxthreadid()
    odes = [DiffSol.Ode(ENSEMBLE_CODE;
                matrix_type = DiffSol.NalgebraDense,
                linear_solver = DiffSol.Lu,
                ode_solver = DiffSol.Tsit45)
            for _ in 1:nthreads]

    Threads.@threads for i in 1:n_samples
        tid = Threads.threadid()
        sol = DiffSol.solve_dense(odes[tid], [rs[i]], t_eval)
        @inbounds trajectories[:, i] .= view(sol.ys, 1, :)
    end

    # 各時刻の 5%, 50%, 95% 分位点を集計
    q05 = [quantile(view(trajectories, j, :), 0.05) for j in 1:n_times]
    q50 = [quantile(view(trajectories, j, :), 0.50) for j in 1:n_times]
    q95 = [quantile(view(trajectories, j, :), 0.95) for j in 1:n_times]
    return q05, q50, q95
end

# 対数正規分布に従う成長率で 1000 本のアンサンブルを実行
rs = exp.(0.2 .* randn(1000))
t_eval = collect(0.0:0.1:5.0)
q05, q50, q95 = run_ensemble(rs, t_eval)
println("t = ", t_eval[end], ": 5%/50%/95% = ", (q05[end], q50[end], q95[end]))
```

なお，Rust 版 `diffsol` に含まれる GPU 並列アンサンブルおよび時間並列（DEER）は
Rust クレート側の機能であり，現在の `diffsol-c` / `DiffSol.jl` には公開されていません．

---

## 4. ベンチマーク

上流の [diffsol Benchmarks](https://martinjrobins.github.io/diffsol/benchmarks/benchmarks.html)
および [pydiffsol](https://pydiffsol.readthedocs.io/en/latest/) では，以下のライブラリと
Lotka-Volterra や Robertson 剛性 DAE などの問題で性能比較が行われています．

- **SUNDIALS**（C 実装の CVODE / IDA）
- **Diffrax**（JAX ベースの Python ODE/SDE ソルバ）
- **CasADi**（C++ 実装の数値最適化・ODE/DAE ライブラリ）

`DiffSol.jl` では DiffSL モデルを一度 `DiffSol.Ode(...)` で JIT コンパイルしておけば，
以降の `solve` / `solve_dense` 呼び出しはコンパイル時間を含まずネイティブコードで
実行されます．`BenchmarkTools.jl` などを使う際は，`Ode` の構築をベンチマークループの
外に出して計測してください．

```julia
using DiffSol

# 1. モデルの構築（JIT コンパイル）はループの外で行う
ode = DiffSol.Ode("""
a { 2.0/3.0 } b { 4.0/3.0 } c { 1.0 } d { 1.0 }
u_i { y1 = 1, y2 = 1 }
F_i { a * y1 - b * y1 * y2, c * y1 * y2 - d * y2 }
"""; matrix_type = DiffSol.NalgebraDense, linear_solver = DiffSol.Lu, ode_solver = DiffSol.Bdf)

# ウォームアップ後に計測
solve(ode, Float64[], 40.0)
@time solve(ode, Float64[], 40.0)
```
