# モデリングと例

このページでは，[Modelling with Diffsol](https://martinjrobins.github.io/diffsol/)
と [pydiffsol のドキュメント](https://pydiffsol.readthedocs.io/en/latest/) で
扱われているすべての例題を Julia（`DiffSol.jl`）に移植しています．プロット用の
パッケージには依存せず，数値の確認だけを行います．可視化する場合は `Plots.jl`
や `CairoMakie.jl` などを別途追加してください．

---

## 1. 1 階 ODE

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
    ys = solution.ys
    prey, predator = ys[1, :], ys[2, :]
    println("y0 = ", y0,
            ": (prey, predator) = (", prey[end], ", ", predator[end], ")")
end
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

---

## 3. 離散イベント

特定の時刻や状態条件（根の検出）で不連続な状態遷移が起きるハイブリッドシステムは，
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

---

## 4. 質量行列と半陰的 DAE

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

```julia
using DiffSol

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
t_eval = [0.0, 0.4, 4.0, 40.0, 400.0, 4e3, 4e4, 4e5, 4e6, 4e7, 4e8, 4e9, 4e10]
solution = DiffSol.solve_dense(ode, params, t_eval)

ys, ts = solution.ys, solution.ts
println("t = ", ts[end], ": (x, y, z) = ", Tuple(ys[:, end]))
```

成分 $y$ の大きさが $10^{-5}$ 程度と非常に小さいため，`atol` を小さく設定する
ことで広い時間スケール（$t = 0$ から $t = 4 \times 10^{10}$ まで）にわたって
安定に解けます．

---

## 5. 偏微分方程式（直線法 / Method of Lines）

空間微分を有限差分などで離散化すると，偏微分方程式（PDE）を大規模な連立 ODE
として解けます．

### 1 次元熱方程式

1 次元の熱方程式

```math
\frac{\partial u}{\partial t} = D \frac{\partial^2 u}{\partial x^2}
```

を空間方向に 21 点で離散化し，両端に Dirichlet 境界条件，中央の 10 点だけ
初期温度を上げた例です．`A_ij` は 2 階差分の行列，`b_i` は境界条件です．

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
