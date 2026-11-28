# インストール

## 必要なもの

- **Julia 1.12 以上**（`Project.toml` の `julia` 互換指定）
- **Rust ツールチェーン**．[RustToolChain.jl](https://github.com/AtelierArith/RustToolChain.jl)
  が `PATH` 上の `rustc`/`cargo` を使い，見つからない場合は Julia の artifacts
  経由で隔離されたツールチェーンを用意します．

## チェックアウトから使う

DiffSol.jl は Julia のパッケージレジストリには登録されていないため，
リポジトリを取得して `Pkg.develop` します．

```julia
using Pkg

Pkg.develop(path = "path/to/DiffSol.jl")
Pkg.instantiate()
Pkg.build("RustCall")   # RustCall の抽出ツールと補助 cdylib をビルド
```

`Project.toml` は General レジストリの **RustCall.jl 0.10.3 以降**を要求するので，
最初の `instantiate` で RustCall がダウンロードされます．`Pkg.build("RustCall")`
はこのパッケージのビルドではなく RustCall 自身のビルドで，depot ごとに一度だけ
必要です．

Rust のファサード `deps/diffsol_jl` はパッケージのプリコンパイル時にビルドされ，
初回は `diffsol-c` のコンパイルを含むため数分かかります．デフォルトの JIT
バックエンドは **Cranelift** です．Cranelift は純粋な Rust 実装で，システムに
LLVM をインストールする必要がありません．

## 動作確認

```julia
julia> using DiffSol

julia> ode = DiffSol.Ode("""
       in { r = 1.0 }
       k { 1.0 }
       u { 0.1 }
       F { r * u * (1.0 - u / k) }
       """)
DiffSol.Ode(1 states, 1 params, 1 outputs; Bdf/NalgebraDense/Float64, Cranelift JIT)

julia> solution = solve(ode, [2.0], 0.4);

julia> solution.ys[1, end]
0.19825686919708235
```

`DiffSol.default_jit_backend()` で実際に使われるバックエンドを確認できます．

```julia
julia> DiffSol.default_jit_backend()
"cranelift"
```

## LLVM を有効にする（感度解析・adjoint・シリアライズ）

前向き感度 [`DiffSol.solve_fwd_sens`](@ref)，連続 adjoint
[`DiffSol.solve_continuous_adjoint`](@ref)，離散 adjoint
[`DiffSol.solve_adjoint_fwd`](@ref)/[`DiffSol.solve_adjoint_bkwd`](@ref)，および
[`DiffSol.to_json`](@ref)/[`DiffSol.from_json`](@ref) は LLVM バックエンドが必要です．
Cranelift は DiffSL が感度方程式の導出に使う自動微分と，JIT モジュールの
シリアライズを実装していません．

`src/bindings.jl` の `@rust_crate` 呼び出しを次のように変更します．

```julia
@rust_crate joinpath(@__DIR__, "..", "deps", "diffsol_jl") submodule = "Native" \
    features = ["llvm21"] default_features = false
```

LLVM 21 をインストールし，`llvm-config` を `PATH` に通してください．macOS なら
`brew install llvm@21` が使えます．`llvm15` から `llvm21` まで選択できます．
ビルド後に次のフラグが `true` になれば有効です．

```julia
julia> DiffSol.sensitivities_supported()
true

julia> DiffSol.serialization_supported()
true
```

Cranelift のみのビルドでは，これらの関数は JIT 内で panic する代わりに
[`DiffSolError`](@ref) を投げます．

## KLU（疎行列の直接解法）を有効にする

Rust ファサードには `suitesparse` feature があります．`@rust_crate` の
`features` に `"suitesparse"` を追加し，SuiteSparse をインストールしてください．
問題ごとに `linear_solver = DiffSol.Klu` を指定すると KLU が使われます．

```julia
julia> DiffSol.is_klu_available()
true
```

`is_klu_available()` が `false` のビルドで `DiffSol.Klu` を指定すると
[`DiffSolError`](@ref) になります．

## ドキュメントのビルド

```sh
julia --project=docs -e 'using Pkg; Pkg.instantiate()'
julia --project=docs docs/make.jl
```

生成物は `docs/build/` に出力されます．`docs/Project.toml` の `[sources]` が
リポジトリ直下のパッケージを指すため，別途パッケージを追加する必要はありません．
