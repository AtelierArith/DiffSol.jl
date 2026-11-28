# モデリングと例

このページでは，[Modelling with Diffsol](https://martinjrobins.github.io/diffsol/)
と [pydiffsol のドキュメント](https://pydiffsol.readthedocs.io/en/latest/) で
扱われている例題を網羅的に Julia（`DiffSol.jl`）へ移植しています．各例の図は
`DiffSol.jl` の `RecipesBase` レシピ（`plot(solution)`）を用いて `Plots.jl` で
描画しています．

感度解析とデータへのフィッティング（捕食者-被食者系，バネ-質量系，Neural ODE）
は [感度解析とパラメータ推定](sensitivity.md) を，剛性比較や並列アンサンブルは
[パフォーマンスとベンチマーク](performance.md) を参照してください．

---

## 1. 陽的 1 階 ODE

任意の常微分方程式系は 1 階 ODE の連立系として書けます．`diffsol` は
状態ベクトル $y$ に対して $\frac{dy}{dt} = f(t, y, p)$ の形を受け取ります．

### 捕食者-被食者系（Lotka-Volterra 方程式）

2 種の個体数 $x$（被食者）と $y$（捕食者）が

```math
\begin{aligned}
\frac{dx}{dt} &= a x - b x y, \\
\frac{dy}{dt} &= c x y - d y
\end{aligned}
```

に従うモデルです．$a=2/3$，$b=4/3$，$c=1$，$d=1$，初期値 $x(0)=y(0)=1$ と
します．

```julia
using DiffSol

ode = DiffSol.Ode("""
a { 2.0/3.0 } b { 4.0/3.0 } c { 1.0 } d { 1.0 }
u_i {
    y1 = 1,
    y2 = 1,
}
F_i {
    a * y1 - b * y1 * y2,
    c * y1 * y2 - d * y2,
}
"""; matrix_type = DiffSol.NalgebraDense,
     linear_solver = DiffSol.Lu,
     ode_solver = DiffSol.Bdf)

solution = solve(ode, Float64[], 40.0)

ys, ts = solution.ys, solution.ts

println(rpad("t", 8), rpad("prey", 12), "predator")
for index in 1:8:length(ts)
    println(rpad(round(ts[index]; digits = 2), 8),
            rpad(round(ys[1, index]; digits = 4), 12),
            round(ys[2, index]; digits = 4))
end
```

初期値をパラメータ `in { y0 = 1 }` にすれば，モデルを再コンパイルせずに
位相平面上の複数の軌道を計算できます．

```@example ex_lv_ja
using DiffSol
using Plots

ode = DiffSol.Ode("""
in { y0 = 1 }
a { 2.0/3.0 } b { 4.0/3.0 } c { 1.0 } d { 1.0 }
u_i {
    y1 = y0,
    y2 = y0,
}
F_i {
    a * y1 - b * y1 * y2,
    c * y1 * y2 - d * y2,
}
"""; linear_solver = DiffSol.Lu)

p = plot(; xlabel = "prey", ylabel = "predator", title = "Lotka-Volterra Phase Portrait")
for y0 in 1.0:5.0
    solution = solve(ode, [y0], 40.0)
    plot!(p, solution; idxs = (1, 2), label = "y0 = $(Int(y0))")
end
p
```

`out` を書いていないので `solution.ys` の行は状態 $x, y$ に対応します．
位相平面をプロットする場合は `prey` を横軸，`predator` を縦軸にします．

---

## 2. 高階 ODE

2 階以上の微分を含む ODE は，中間変数（速度など）を導入して 1 階 ODE の
連立系へ変換します．

### バネ-質量-ダンパ系

質量 $m$ がバネ定数 $k$ のバネと，速度に比例する減衰力（係数 $c$）で
つながれた系です．

```math
m \frac{d^2x}{dt^2} = -k x - c \frac{dx}{dt}
```

$v = dx/dt$ を導入して 2 本の 1 階 ODE にします．

```math
\begin{aligned}
\frac{dx}{dt} &= v, \\
\frac{dv}{dt} &= -\frac{k}{m}x - \frac{c}{m}v
\end{aligned}
```

```@example ex_smd_ja
using DiffSol
using Plots

ode = DiffSol.Ode("""
k { 1.0 } m { 1.0 } c { 0.1 }
u_i {
    x = 1,
    v = 0,
}
F_i {
    v,
    -k/m * x - c/m * v,
}
"""; matrix_type = DiffSol.NalgebraDense)

t_eval = 0.0:0.1:20.0
solution = DiffSol.solve_dense(ode, Float64[], t_eval)

plot(solution; label = ["position x" "velocity v"], lw = 2, title = "Spring-Mass-Damper")
```

`t_eval` を指定すると，各時刻での位置と速度がそのまま得られます．

---

## 3. 離散イベント

特定の時刻や状態条件（根の検出）で不連続な状態遷移が起きるシステムは，
DiffSL の `stop` / `stop_i` ブロックと `reset` / `reset_i` ブロックで記述します．

### 薬物動態の 2 コンパートメントモデル

中心コンパートメントの薬物量 $q_c$ と末梢コンパートメントの $q_{p1}$ を
追跡するモデルです．

```math
\begin{aligned}
\frac{dq_c}{dt} &=
-\frac{q_c}{V_c} CL - Q_{p1}\left(\frac{q_c}{V_c} - \frac{q_{p1}}{V_{p1}}\right), \\
\frac{dq_{p1}}{dt} &=
Q_{p1}\left(\frac{q_c}{V_c} - \frac{q_{p1}}{V_{p1}}\right)
\end{aligned}
```

投与時刻 `tdose_i` と投与量 `dose_i` を `stop_i` と `reset_i` で処理します．
`reset_i` の中で `N` は現在のイベント（モデル）番号です．

```@example ex_pk_ja
using DiffSol
using Plots

ode = DiffSol.Ode("""
in_i {
    Vc = 1000.0,
    Vp1 = 1000.0,
    CL = 100.0,
    Qp1 = 50.0,
}
tdose_i { -1.0, 6.0, 12.0, 18.0 }
dose_i { 0.0, 1000.0, 2000.0, 1000.0 }
u_i {
    qc = 1000.0,
    qp1 = 0.0,
}
F_i {
    - qc / Vc * CL - Qp1 * (qc / Vc - qp1 / Vp1),
    Qp1 * (qc / Vc - qp1 / Vp1),
}
stop_i {
    tdose_i - t,
}
reset_i {
    qc + dose_i[N],
    qp1,
}
"""; matrix_type = DiffSol.NalgebraDense,
     ode_solver = DiffSol.Tsit45,
     linear_solver = DiffSol.Lu)

params = [1000.0, 1000.0, 100.0, 50.0]
solution = solve(ode, params, 24.0)

plot(solution; label = ["qc (central)" "qp1 (peripheral)"], ylabel = "amount", lw = 2,
     title = "2-Compartment Drug Delivery")
```

### 反発するボール（状態依存イベント）

高さ $x$，速度 $v$ のボールが重力 $g$ で落下し，地面 $x=0$ で反発係数 $e$ で
跳ね返るハイブリッドシステムです．

```math
\begin{aligned}
\frac{dx}{dt} &= v, \\
\frac{dv}{dt} &= -g
\end{aligned}
```

地面に到達したら積分を止め，速度を $v^+ = -e v^-$ にリセットします．

```@example ex_ball_ja
using DiffSol
using Plots

ode = DiffSol.Ode("""
in_i {
    g = 9.81,
    h = 10.0,
    e = 0.8,
}
u_i {
    x = h,
    v = 0.0,
}
F_i {
    v,
    -g,
}
stop {
    x,          // x が 0 になったら停止
}
reset_i {
    1e-12,
    -e * v,
}
"""; matrix_type = DiffSol.NalgebraDense,
     ode_solver = DiffSol.Tsit45,
     linear_solver = DiffSol.Lu)

t_eval = 0.0:0.01:10.0
solution = DiffSol.solve_dense(ode, [9.81, 10.0, 0.8], t_eval)

plot(solution; idxs = 1, label = "height x", ylabel = "x [m]", lw = 2, title = "Bouncing Ball")
```

`solve_dense` はイベントを処理しながら `t_eval` の各時刻を出力します．
`reset_i` の 1 行目 `1e-12` は，リセット後の高さを数値的に 0 から少しだけ
離して再び停止条件を踏まないようにするためのものです．

---

## 4. ハイブリッド ODE

時間とともに複数の動作モードを切り替える系（ハイブリッド ODE）は，離散的な
「モデル番号」$N$ で添字付けされた ODE 群として定式化できます．

```math
\begin{aligned}
\frac{d\mathbf{y}}{dt} &= \mathbf{f}_N(\mathbf{y}, t, \mathbf{p}), \\
\mathbf{y}(0) &= \mathbf{y}_0, \\
\mathbf{y}^+ &= \mathbf{r}_N(\mathbf{y}^-, t_e, \mathbf{p})
\quad \text{when} \quad 0 = \mathbf{s}_N(\mathbf{y}, t_e, \mathbf{p})
\end{aligned}
```

`diffsol-c` と `DiffSol.jl` では，$t=0$ で $N=0$ から開始し，ベクトル停止条件
`stop_i` の第 $i$ 成分が 0 を横切るたびに $N \leftarrow i$ に切り替えて
`reset_i` を適用し，最終時刻まで積分を継続します．

### 投与プロトコル（3 回投与モデル）

$t_0 = 0$，$t_1 = 6$，$t_2 = 12$ 時間にそれぞれ $d_0 = 1000$，$d_1 = 500$，
$d_2 = 2000$ ng を投与する 3 回投与プロトコルです．停止条件ベクトルを

```math
\mathbf{s}(\mathbf{y}, t) = \begin{bmatrix} 1 \\ t - 6 \\ t - 12 \end{bmatrix}
```

とすると，第 0 成分（定数 1）は決して発火せず，$t = 6$ で $N = 1$，$t = 12$ で
$N = 2$ に切り替わり，`reset_i` で `doses_i[N]` が中心コンパートメントへ加算されます．

```julia
using DiffSol

ode = DiffSol.Ode("""
Vc { 1000.0 } Vp1 { 1000.0 } CL { 100.0 } Qp1 { 50.0 }
doses_i { 1000.0, 500.0, 2000.0 }
u_i {
    qc = doses_i[0],
    qp1 = 0,
}
F_i {
    -qc / Vc * CL - Qp1 * (qc / Vc - qp1 / Vp1),
    Qp1 * (qc / Vc - qp1 / Vp1),
}
stop_i {
    1.0,
    t - 6.0,
    t - 12.0,
}
reset_i {
    qc + doses_i[N],
    qp1,
}
"""; matrix_type = DiffSol.NalgebraDense,
     linear_solver = DiffSol.Lu,
     ode_solver = DiffSol.Bdf)

solution = solve(ode, Float64[], 24.0)
solution.ys[:, end]
```

### 政策切替を伴う感染症 SIR モデル（ヒステリシス制御）

感受性人口 $S$，感染者 $I$，回復者 $R$ の SIR モデルで，感染率 $\beta_N$ を
モード $N \in \{0, 1\}$ に応じて切り替えます．

```math
\begin{aligned}
\frac{dS}{dt} &= -\beta_N \frac{S I}{P}, \\
\frac{dI}{dt} &= \beta_N \frac{S I}{P} - \gamma I, \\
\frac{dR}{dt} &= \gamma I
\end{aligned}
```

通常モード（$N=0$，$\beta_{\text{open}} = 0.3$）で $I$ が上限 $I_{\text{high}} = 100$
に達するとロックダウン（$N=1$，$\beta_{\text{lockdown}} = 0.08$）へ移行し，
$I$ が下限 $I_{\text{low}} = 20$ まで下がると通常モードへ戻るヒステリシスを
停止条件 $\mathbf{s}(\mathbf{y}, t) = [I - I_{\text{low}},\, I - I_{\text{high}}]^T$
で表します．

```@example ex_sir_ja
using DiffSol
using Plots

ode = DiffSol.Ode("""
population { 1000.0 }
gamma { 0.1 }
beta_i {
    0.3,
    0.08,
}
threshold_i {
    20.0,
    100.0,
}
u_i {
    S = 999.0,
    I = 1.0,
    R = 0.0,
}
F_i {
    -beta_i[N] * S * I / population,
    beta_i[N] * S * I / population - gamma * I,
    gamma * I,
}
stop_i {
    I - threshold_i,
}
reset_i {
    S,
    I,
    R,
}
"""; matrix_type = DiffSol.NalgebraDense,
     linear_solver = DiffSol.Lu,
     ode_solver = DiffSol.Bdf)

solution = solve(ode, Float64[], 300.0)

plot(solution; label = ["S" "I" "R"], ylabel = "population", lw = 2,
     title = "Epidemic SIR with Policy Switching")
```

**ポイント:** 状態変数そのものは不連続に変化しませんが，`DiffSol.jl`（`diffsol-c`）
で根検出後にモード番号 `N` を更新して積分を継続するため，恒等リセット
`reset_i { S, I, R }` を明示しています（`reset_i` を省くと最初の停止条件で
積分が終了します）．

---

## 5. 質量行列と半陰的 DAE

微分方程式と代数拘束が混在する半陰的 DAE は

```math
M \frac{dy}{dt} = f(t, y, p)
```

の形で表されます．DiffSL では `dudt_i` で時間微分を宣言し，`M_i` ブロックに
$M \dot{y}$ を記述します（代数方程式に対応する行は `0` にします）．特異な
質量行列を扱うため，陰的ソルバ（`DiffSol.Bdf` など）を使います．

### 電気回路（LRC ローパスフィルタ）

LRC ローパスフィルタを，電流 $i_R, i_L, i_C$ と電圧 $V$ の 4 変数で表します．
キルヒホッフの法則から，2 本の微分方程式と 2 本の代数方程式が得られます．

```math
\begin{aligned}
0 &= V - R i_R, \\
\frac{di_L}{dt} &= \frac{V_s - V}{L}, \\
0 &= i_L - i_R - i_C, \\
\frac{dV}{dt} &= \frac{i_C}{C}
\end{aligned}
```

```@example ex_lrc_ja
using DiffSol
using Plots

ode = DiffSol.Ode("""
R { 100.0 } L { 1.0 } C { 0.001 } V0 { 10 } omega { 100.0 }
Vs { V0 * sin(omega * t) }
u_i {
    iR = 0,
    iL = 0,
    iC = 0,
    V = 0,
}
dudt_i {
    diRdt = 0,
    diLdt = 0,
    diCdt = 0,
    dVdt = 0,
}
M_i {
    0,
    diLdt,
    0,
    dVdt,
}
F_i {
    V - R * iR,
    (Vs - V) / L,
    iL - iR - iC,
    iC / C,
}
out_i {
    iR,
}
"""; matrix_type = DiffSol.NalgebraDense)

solution = solve(ode, Float64[], 1.0)

plot(solution; label = "iR", ylabel = "current [A]", lw = 2, title = "LRC Low-Pass Filter")
```

`out_i { iR }` を書いているので `ode.nout` は 1，`ode.nstates` は 4 です．
`solution.ys` の行は状態ではなく出力 $i_R$ になります．

### Robertson 化学反応系（剛性 DAE ベンチマーク）

Robertson 問題は，反応速度定数が何桁も異なる 3 種の化学物質 $x, y, z$ の
古典的な剛性ベンチマークです（`pydiffsol` のベンチマークでも扱われています）．
質量保存則 $x + y + z = 1$ を代数拘束として書くと，半陰的 DAE になります．

```math
\begin{aligned}
\frac{dx}{dt} &= -k_1 x + k_2 y z, \\
\frac{dy}{dt} &= k_1 x - k_2 y z - k_3 y^2, \\
0 &= 1 - x - y - z
\end{aligned}
```

既定の速度定数は $k_1 = 0.04$，$k_2 = 10^4$，$k_3 = 3 \times 10^7$，初期値は
$(x, y, z) = (1, 0, 0)$ です．

```@example ex_robertson_ja
using DiffSol
using Plots

ode = DiffSol.Ode("""
in_i { k1 = 0.04, k2 = 10000, k3 = 30000000 }
u_i {
    x = 1,
    y = 0,
    z = 0,
}
dudt_i {
    dxdt = 1,
    dydt = 0,
    dzdt = 0,
}
M_i {
    dxdt,
    dydt,
    0,
}
F_i {
    -k1 * x + k2 * y * z,
    k1 * x - k2 * y * z - k3 * y * y,
    1 - x - y - z,
}
out_i {
    x,
    y,
    z,
}
"""; matrix_type = DiffSol.NalgebraDense,
     linear_solver = DiffSol.Lu,
     ode_solver = DiffSol.Bdf)

ode.rtol = 1e-4
ode.atol = 1e-8

params = [0.04, 1e4, 3e7]
t_eval = 10.0 .^ range(-5, 10; length = 200)
solution = DiffSol.solve_dense(ode, params, t_eval)

ys, ts = solution.ys, solution.ts
plot(ts, [ys[1, :], 1e4 .* ys[2, :], ys[3, :]];
     xaxis = :log10, xlabel = "t", ylabel = "concentration",
     label = ["x" "1e4 * y" "z"], lw = 2, title = "Robertson Stiff DAE")
```

成分 $y$ の大きさが $10^{-5}$ 程度と非常に小さいため，`atol` を小さく設定する
ことで広い時間スケール（$t = 0$ から $t = 4 \times 10^{10}$ まで）にわたって
安定に解けます．

---

## 6. 偏微分方程式（直線法 / Method of Lines）

空間微分を有限差分などで離散化すると，偏微分方程式（PDE）を大規模な連立 ODE
として解けます．

### 1 次元熱方程式

1 次元の熱方程式

```math
\frac{\partial u}{\partial t} = D \frac{\partial^2 u}{\partial x^2}
```

を空間方向に 21 点で離散化し，両端に Dirichlet 境界条件，中央の 10 点だけ
初期温度を上げた例です．`A_ij` は 2 階差分の行列，`b_i` は境界条件です．

```@example ex_heat_ja
using DiffSol
using Plots

ode = DiffSol.Ode("""
D { 0.1 }
h { 1.0 / 21.0 }
g { 0.0 }
m { 1.0 }
A_ij {
    (0..20, 1..21): 1.0,
    (0..21, 0..21): -2.0,
    (1..21, 0..20): 1.0,
}
b_i {
    (0): g,
    (1:20): 0.0,
    (20): g,
}
u_i {
    (0:5): g,
    (5:15): g + m,
    (15:21): g,
}
heat_i { A_ij * u_j }
F_i {
    D * (heat_i + b_i) / (h * h)
}
out_i {
    u_i
}
"""; matrix_type = DiffSol.NalgebraDense)

t_eval = [0.0, 0.01, 0.05, 0.1, 0.2]
solution = DiffSol.solve_dense(ode, Float64[], t_eval)

x_grid = range(0.0, 1.0; length = 21)
ys = solution.ys
plot(x_grid, ys;
     xlabel = "x", ylabel = "temperature u",
     label = permutedims(["t = $t" for t in t_eval]),
     lw = 2, title = "1D Heat Equation")
```

格子点が多い大規模な系では `matrix_type = DiffSol.FaerSparse` が適しています．
また，`out_i` を

```text
out_i {
    u_i,
    u_i - 273.15
}
```

のように書くと，出力の行数が 42 になり，ケルビンと摂氏を同時に取り出せます．
その場合 `solution.ys` は `42 × nts` の行列になります．

### 物理ベースのリチウムイオン電池シミュレーション（単粒子モデル / SPM）

リチウムイオン電池の単粒子モデル（Single Particle Model, SPM）は，負極・正極の
球状粒子内部でのリチウムイオン濃度 $c_n, c_p$ の 1 次元動径拡散 PDE を解きます．

```math
\frac{\partial c_i}{\partial t} = \nabla \cdot (D_i \nabla c_i),
\qquad
\left.\frac{\partial c_i}{\partial r}\right|_{r=0} = 0,
\quad
\left.\frac{\partial c_i}{\partial r}\right|_{r=R_i} = -j_i,
\quad
\left.c_i\right|_{t=0} = c_i^0
```

ここで界面電流密度 $j_i$ は印加電流 $I$ により $j_n = \frac{I}{a_n \delta_n F \mathcal{A}}$，
$j_p = \frac{-I}{a_p \delta_p F \mathcal{A}}$ で与えられます．端子電圧（出力変数）は
開回路電位 $U_i$ と Butler-Volmer 過電圧 $\eta_i$ から

```math
V = U_p(x_p^s) - U_n(x_n^s) + \eta_p - \eta_n,
\qquad
\eta_i = \frac{2 R T}{F} \sinh^{-1}\!\left(\frac{j_i F}{2 i_{0,i}}\right)
```

で計算され，上限・下限カットオフ電圧 $V_{\max}, V_{\min}$ に達した時点で
停止条件 $V_{\max} - V = 0$，$V - V_{\min} = 0$ により積分を終了します．

離散化後の DiffSL ファイル（[PyBaMM](https://pybamm.org/) と
[pybamm2diffsl](https://github.com/martinjrobins/pybamm2diffsl) で生成される
`spm.ds`）を読み込めば，Julia でも疎行列バックエンド `DiffSol.FaerSparse` を
使って異なる放電レート（C-rate）の放電曲線をそのまま計算できます．

```julia
using DiffSol

# PyBaMM + pybamm2diffsl で生成した DiffSL ファイルを読み込む例
spm_code = read("spm.ds", String)

ode = DiffSol.Ode(spm_code;
    matrix_type = DiffSol.FaerSparse,
    linear_solver = DiffSol.Lu,   # KLU 有効ビルドなら DiffSol.Klu も可
    ode_solver = DiffSol.Bdf,
)

# 異なる印加電流（A）での放電シミュレーション
for current in (0.5, 1.0, 2.0, 4.0)
    sol = solve(ode, [current], 3600.0)
    println("I = ", current, " A -> final t = ", sol.ts[end], " s, V = ", sol.ys[1, end])
end
```
