# 感度解析とパラメータ推定

このページでは，[Modelling with Diffsol](https://martinjrobins.github.io/diffsol/)
の「Forward Sensitivity Analysis」および「Backwards Sensitivity Analysis」の
理論と例題を `DiffSol.jl` 向けに移植しています．

!!! note "LLVM ビルドが必要"
    前向き感度（[`DiffSol.solve_fwd_sens`](@ref)）および adjoint 法
    （[`DiffSol.solve_continuous_adjoint`](@ref)，[`DiffSol.solve_adjoint_fwd`](@ref)，
    [`DiffSol.solve_adjoint_bkwd`](@ref)）は DiffSL の自動微分を使うため，
    **LLVM バックエンドを有効にしたビルド**が必要です．手順は
    [インストール](installation.md) を参照してください．

---

## 1. 前向き感度解析（Forward Sensitivity Analysis）

ODE 系

```math
\frac{dy}{dt} = f(t, y, p), \qquad y(t_0) = y_0(p)
```

をパラメータ $p$ で微分すると，感度 $\frac{dy}{dp}$ に関する方程式が得られます．

```math
\frac{d}{dt}\frac{dy}{dp} = \frac{\partial f}{\partial y}\frac{dy}{dp} + \frac{\partial f}{\partial p},
\qquad
\frac{dy}{dp}(t_0) = \frac{dy_0}{dp}
```

`diffsol` は連続感度方程式を別個に離散化するのではなく，**ソルバの離散ステップそのものを
前向き自動微分**して感度を計算します．

- **誤差制御**: 既定では感度はステップ幅の誤差制御に含まれません．感度も誤差制御に
  含めるには `ode.sens_rtol` と `ode.sens_atol` の両方を設定します．
- **計算量**: パラメータが 1 つ増えるごとに 1 組の感度方程式が増えるため，パラメータ数が
  少ない問題（数個〜数十個）に向いています．パラメータ数が多い場合（100 以上など）は
  後述の adjoint 法（後向き感度解析）が有利です．
- **DiffSL の利点**: DiffSL で書いたモデルでは $\frac{\partial f}{\partial p}$ や
  $\frac{dy_0}{dp}$ が自動微分で生成されるため，手計算は不要です．

### 例: 捕食者-被食者モデル（Lotka-Volterra）のデータへのフィッティング

Lotka-Volterra 方程式のパラメータ $b, d$ を観測データ $\hat{y}_i$ に
二乗誤差損失

```math
\text{loss}(p) = \sum_i \|y_i(p) - \hat{y}_i\|_2^2
```

でフィッティングします．勾配は前向き感度 $\frac{\partial y_i}{\partial p}$ を用いて

```math
\frac{\partial \text{loss}}{\partial p} = 2 \sum_i (y_i(p) - \hat{y}_i) \cdot \frac{\partial y_i}{\partial p}
```

で得られます．`DiffSol.solve_fwd_sens` を使うと，1 回の求解で `sol.ys` と
パラメータごとの感度行列 `sol.sens[k]` が同時に得られます．

```julia
using DiffSol

const LV_CODE = """
in_i { b = 1.3333333333333333, d = 1.0 }
a { 0.6666666666666666 }
c { 1.0 }
u_i {
    y1 = 1.0,
    y2 = 1.0,
}
F_i {
    a * y1 - b * y1 * y2,
    c * y1 * y2 - d * y2,
}
out_i {
    y1,
    y2,
}
"""

if DiffSol.sensitivities_supported()
    ode = DiffSol.Ode(LV_CODE;
        matrix_type = DiffSol.NalgebraDense,
        linear_solver = DiffSol.Lu,
        ode_solver = DiffSol.Bdf,
    )

    t_data = collect(0.0:0.5:20.0)
    p_true = [4.0 / 3.0, 1.0]
    y_data = DiffSol.solve_dense(ode, p_true, t_data).ys

    function loss_and_grad(p)
        sol = DiffSol.solve_fwd_sens(ode, p, t_data)
        resid = sol.ys .- y_data
        loss = sum(abs2, resid)
        grad = [2.0 * sum(resid .* sol.sens[k]) for k in 1:ode.nparams]
        return loss, grad
    end

    # 例: 初期推定値からの勾配評価（Optim.jl の LBFGS 等へそのまま渡せます）
    p0 = [1.2, 0.9]
    loss0, grad0 = loss_and_grad(p0)
    println("initial loss = ", loss0, ", grad = ", grad0)
end
```

---

## 2. 後向き感度解析（Adjoint 法・離散勾配）

後向き感度解析は，目的関数（損失関数）$G(p)$ から出発してパラメータ勾配
$\frac{dG}{dp}$ を**パラメータ数 $n_p$ にほぼ依存しない計算量**で求めます．
`diffsol` は次の 2 種類の損失関数をサポートしています．

1. **連続積分型**:
   ```math
   G(p) = \int_0^{t_f} g(t, u)\,dt
   ```
2. **離散時点の和**:
   ```math
   G(p) = \sum_{j=1}^n h_j(t_j, u(t_j))
   ```

また，勾配計算には次の 2 通りのアプローチがあります．

### 連続 adjoint 方程式（Optimise-then-Discretise）

ODE 拘束 $M \frac{du}{dt} = f(t, u, p)$ に対するラグランジュ乗数 $\lambda(t)$ を
導入すると，adjoint ODE

```math
M^T \frac{d\lambda}{dt} = -f_u^T \lambda - g_u^T, \qquad \lambda(t_f) = 0
```

を $t_f$ から $0$ へ逆向きに解くことで

```math
\frac{dG}{dp} = \lambda^T(0) M u_p(0) + \int_0^{t_f} \bigl(g_p + \lambda^T f_p\bigr)\,dt
```

が得られます．

- 前向き求解でチェックポイントを保存し，後向き求解では補間した $u(t)$ を参照します．
- 特異質量行列 $M = \mathrm{diag}(M_{dd}, 0)$ をもつ DAE や，`reset` イベントを含む
  問題にも対応しています（ただしリセットの adjoint は質量行列と併用できません）．
- `DiffSol.jl` では連続積分型は [`DiffSol.solve_continuous_adjoint`](@ref) で，
  離散時点の和は [`DiffSol.solve_adjoint_fwd`](@ref) と
  [`DiffSol.solve_adjoint_bkwd`](@ref) の組で計算します．

### 離散勾配 / ソルバステップの逆向き自動微分（Discretise-then-Optimise）

連続 adjoint 方程式を別に解く代わりに，前向き求解の各ステップ $s_{i+1} = \Phi(s_i, p)$
および補間 $u(t_j) = h(s_{k(j)}, t_j)$ をテープに記録し，逆順にベクトル-ヤコビアン積
（VJP）を伝搬させます．

```math
\bar{s}_i = \left(\frac{\partial \Phi}{\partial s_i}\right)^T \bar{s}_{i+1},
\qquad
\bar{p} \mathrel{+}= \left(\frac{\partial \Phi}{\partial p}\right)^T \bar{s}_{i+1}
```

- 陰的ソルバでは陰関数定理を用いて非線形反復を微分せずに VJP を計算します．
- 数値解そのものの厳密な勾配（最適化器が見る損失関数と一致する勾配）が得られ，
  多くの場合，連続 adjoint よりも高速です（バネ-質量系の例では 1 回の勾配計算が
  約 9 倍，全体のフィッティングが約 4 倍高速）．
- 制約: 質量行列 $M$ はパラメータ非依存であること，離散時点の和のみ対応
  （`integrate_out` 不可），`stop`/`reset` には非対応です．

### 例: バネ-質量-ダンパ系のデータへのフィッティング

バネ定数 $k$ と減衰係数 $c$ を観測データにフィッティングします．出力 $y_i(p)$
に対する損失関数の勾配

```math
\frac{\partial \text{loss}}{\partial y_i} = 2\bigl(y_i(p) - \hat{y}_i\bigr)
```

を `dgdu` 行列（サイズ `nout × nts`）として [`DiffSol.solve_adjoint_bkwd`](@ref)
に渡すと，パラメータ $[k, c]$ に関する勾配が返ります．

```julia
using DiffSol

const SPRING_CODE = """
in_i { k = 1.0, c = 0.1 }
m { 1.0 }
u_i {
    x = 1.0,
    v = 0.0,
}
F_i {
    v,
    -k / m * x - c / m * v,
}
out_i {
    x,
}
"""

if DiffSol.sensitivities_supported()
    ode = DiffSol.Ode(SPRING_CODE;
        matrix_type = DiffSol.NalgebraDense,
        linear_solver = DiffSol.Lu,
        ode_solver = DiffSol.Bdf,
    )

    t_data = collect(0.0:0.1:5.0)
    p_true = [1.0, 0.1]
    y_data = DiffSol.solve_dense(ode, p_true, t_data).ys

    function adjoint_loss_and_grad(p)
        fwd = DiffSol.solve_adjoint_fwd(ode, p, t_data)
        resid = fwd.ys .- y_data
        loss = sum(abs2, resid)
        dgdu = 2.0 .* resid                        # nout × nts
        grad = DiffSol.solve_adjoint_bkwd(ode, fwd, dgdu)
        return loss, grad
    end

    p0 = [0.9, 0.09]
    loss0, grad0 = adjoint_loss_and_grad(p0)
    println("initial loss = ", loss0, ", grad = ", grad0)
end
```

`Optim.jl` の `LBFGS()` 等と組み合わせれば，真値 `[1.0, 0.1]` へ数ミリ秒〜数十ミリ秒で
収束します．

### 例: Neural ODE による気象予測（大規模パラメータと Adjoint）

Neural ODE は ODE の右辺をニューラルネットワーク $f(y, p)$ に置き換えたモデルです．

```math
\frac{dy}{dt} = f(y, p)
```

気象時系列予測の例のようにパラメータ数 $n_p$ が 2,000 を超える場合，前向き感度は
パラメータ数に比例して遅くなりますが，**adjoint 法（後向き感度解析）** を使えば
パラメータ数にほぼ依存しないコストで勾配を計算できます（AdamW などの勾配法で
データ点数を段階的に増やしながら学習します）．

- Rust 版 `diffsol` の気象予測例では，JAX/Equinox で学習対象ネットワークを ONNX へ
  エクスポートし，Rust 側の `OdeEquations` trait（`NonLinearOp`, `NonLinearOpJacobian`,
  `NonLinearOpAdjoint`, `NonLinearOpSensAdjoint`）を実装して `ort` 経由で呼び出しています．
- `DiffSol.jl` は `diffsol-c` 経由で DiffSL モデルを扱うため，外部の ONNX ランタイムを
  直接 `OdeEquations` trait として差し込むことはできませんが，**DiffSL で表現できる
  小〜中規模の MLP / 力学系モデル**であれば，上のバネ-質量系とまったく同じ
  `solve_adjoint_fwd` / `solve_adjoint_bkwd` パターンで勾配計算・学習を行えます．
