# DiffSol.jl のドキュメント

このディレクトリには [Documenter.jl](https://documenter.juliadocs.org/) で
ビルドするドキュメントのソースが入っています。

```sh
# リポジトリのルートで
julia --project=docs -e 'using Pkg; Pkg.instantiate()'
julia --project=docs docs/make.jl
```

`docs/Project.toml` の `[sources]` がリポジトリ直下の `DiffSol.jl` を指すので，
事前にパッケージを開発環境へ追加しておく必要はありません。生成物は
`docs/build/` に書き出されます（`.gitignore` 済み）。

初回のビルドでは Rust のファサード crate と `diffsol-c` をコンパイルするため，
数分かかることがあります。
