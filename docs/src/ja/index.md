# DiffSol.jl（日本語）

**DiffSol.jl** は，Rust で書かれた ODE/DAE ソルバ
[diffsol](https://github.com/martinjrobins/diffsol) を Julia から使うための
バインディングです．方程式は [DiffSL](https://martinjrobins.github.io/diffsl/)
と呼ばれる小さな DSL で書き，Jacobian は自動微分，実行時コンパイル（JIT）は
Cranelift または LLVM が担当します．API は diffsol 同梱の Python バインディング
[pydiffsol](https://pydiffsol.readthedocs.io/en/latest/) に合わせてあるので，
Python 版と Julia 版を並べて使うことができます．

対象とする方程式は

```math
M \frac{dy}{dt} = f(t, y, p)
```

です．$M$ は特異になりうる（省略可能な）質量行列，$y$ は状態ベクトル，
$t$ は時間，$p$ はパラメータベクトルです．質量行列を省略すると単位行列として
扱われます．DiffSL の `M_i` ブロックで $M \dot{y}$ を直接書くことで，
半陰的 DAE も解けます．

## 30 秒でわかる MWE

ロジスティック方程式

```math
\frac{du}{dt} = r u \left(1 - \frac{u}{k}\right), \qquad u(0)=0.1
```

を $r=2$ として $t=0.4$ まで積分する最小例です．

```julia
using DiffSol

ode = DiffSol.Ode("""
in { r = 1.0 }
k { 1.0 }
u { 0.1 }
F { r * u * (1.0 - u / k) }
""")

solution = solve(ode, [2.0], 0.4)   # パラメータは [r]，t = 0.4 まで
solution.ys                          # 1 × nts の行列
solution.ts                          # 出力時刻のベクトル
```

```julia-repl
julia> size(solution.ys)
(1, 33)

julia> solution.ys[1, end]
0.19825686919708235
```

`solution.ts` の長さはソルバが誤差許容範囲を満たすように選んだ出力点の数です．
すべての出力点を指定したい場合は [`DiffSol.solve_dense`](@ref) を使います．

## 主な機能

- DiffSL による ODE と半陰的 DAE の記述（質量行列，`stop`/`reset` イベント，
  `out` 出力方程式に対応）
- BDF，ESDIRK34，TR-BDF2，TSIT45 の 4 種類のソルバ
- nalgebra/faer の密行列・疎行列バックエンド
- LU と KLU（SuiteSparse を有効にしたビルド）の線形ソルバ
- `Float64` と `Float32` のスカラー型
- 前向き感度，連続 adjoint，離散 adjoint（LLVM ビルド）
- 問題の JSON シリアライズ / 復元（LLVM ビルド）
- pydiffsol とほぼ 1 対 1 の API

## ドキュメントの構成

- [インストール](installation.md): ビルド方法とオプション機能
- [チュートリアル](tutorial.md): 最小例から一歩ずつ
- [使い方](usage.md): DiffSL の書き方，設定，許容誤差，求解，感度解析
- [モデリングと例](examples.md): 1 階 ODE，高階 ODE，離散イベント，DAE，PDE（[Modelling with Diffsol](https://martinjrobins.github.io/diffsol/) と [pydiffsol](https://pydiffsol.readthedocs.io/en/latest/) の例を移植）
- [API リファレンス](api.md): 型・関数・プロパティと MWE
- [pydiffsol との対応](pydiffsol.md): Python 版との違いと対応表

## バージョン情報

```julia
julia> DiffSol.version(), DiffSol.diffsol_version(), DiffSol.diffsl_version(),
       DiffSol.diffsol_c_version()
("0.1.0", "0.16.2", "0.12.6", "0.5.2")
```

実際の値は解決された依存関係によって変わります．`using DiffSol` で公開される
名前は `Ode`，`Solution`，`solve`，`DiffSolError` だけです．それ以外は
`DiffSol.Bdf` や `DiffSol.solve_dense` のように修飾して使います．
