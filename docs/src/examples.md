# 例

`pydiffsol` のドキュメントと
[Modelling with Diffsol](https://martinjrobins.github.io/diffsol/) の例を
Julia に移植したものです．ここではプロットには依存せず，数値の確認だけを
行います．可視化する場合は `Plots.jl` などを別途追加してください．

## 捕食者-被食者系（Lotka-Volterra 方程式）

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

初期値をパラメータにして，位相平面を描くための軌道をいくつか計算できます．

```julia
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

for y0 in 1.0:5.0
    solution = solve(ode, [y0], 40.0)
    prey, predator = solution.ys
    println("y0 = ", y0,
            ": (prey, predator) = (", prey[end], ", ", predator[end], ")")
end
```

`out` を書いていないので `solution.ys` の行は状態 $x, y$ に対応します．
プロットする場合は `prey` を横軸，`predator` を縦軸にします．

## バネ-質量-ダンパ系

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

```julia
using DiffSol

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

t_eval = 0.0:0.1:5.0
solution = DiffSol.solve_dense(ode, Float64[], t_eval)

solution.ts
solution.ys[1, :]   # 位置 x
solution.ys[2, :]   # 速度 v
```

`t_eval` を指定すると，各時刻での位置と速度がそのまま得られます．

## 反発するボール（イベント処理）

高さ $x$，速度 $v$ のボールが重力 $g$ で落下し，地面 $x=0$ で反発係数 $e$ で
跳ね返るハイブリッドシステムです．

```math
\begin{aligned}
\frac{dx}{dt} &= v, \\
\frac{dv}{dt} &= -g
\end{aligned}
```

地面に到達したら積分を止め，速度を $v^+ = -e v^-$ にリセットします．
DiffSL では `stop` で停止条件，`reset_i` で状態更新を書きます．

```julia
using DiffSol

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

DiffSol.has_stop(ode)   # true

t_eval = 0.0:0.01:10.0
solution = DiffSol.solve_dense(ode, [9.81, 10.0, 0.8], t_eval)

solution.ys[1, end]   # 最後の高さ
solution.ys[2, end]   # 最後の速度
```

`solve_dense` はイベントを処理しながら `t_eval` の各時刻を出力します．
`reset_i` の 1 行目 `1e-12` は，リセット後の高さを数値的に 0 から少しだけ
離して再び停止条件を踏まないようにするためのものです．

## 薬物動態の 2 コンパートメントモデル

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
`reset_i` の中で `N` は現在のイベント番号です．

```julia
using DiffSol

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

solution.ys[1, end]   # 中心コンパートメント
solution.ys[2, end]   # 末梢コンパートメント
```

## 電気回路（質量行列をもつ DAE）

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

質量行列 $M$ は対角成分が微分方程式の変数だけ 1 になります．DiffSL では
`M_i` に $M \dot{y}$ を直接書きます．

```julia
using DiffSol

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

solution.ys[1, end]   # 出力 iR
```

`out_i { iR }` を書いているので `ode.nout` は 1，`ode.nstates` は 4 です．
`solution.ys` の行は状態ではなく出力 $i_R$ になります．

## 1 次元熱方程式（PDE の離散化）

1 次元の熱方程式

```math
\frac{\partial u}{\partial t} = D \frac{\partial^2 u}{\partial x^2}
```

を空間方向に離散化すると，状態ベクトルについての ODE 系になります．
次の例は 21 点で離散化し，中央の 10 点だけ初期温度を上げたものです．
`A_ij` は 2 階差分の行列，`b_i` は境界条件です．

```julia
using DiffSol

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

solution = solve(ode, Float64[], 0.1)

size(solution.ys)          # (21, nts)
solution.ys[:, end]        # 最終時刻の温度分布
```

大規模な系では `matrix_type = DiffSol.FaerSparse` が適しています．
`out_i` を

```text
out_i {
    u_i,
    u_i - 273.15
}
```

のように書くと，出力の行数が 42 になり，ケルビンと摂氏を同時に取り出せます．
その場合 `solution.ys` は `42 × nts` の行列になります．
