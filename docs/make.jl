using Documenter
using DiffSol

makedocs(
    sitename = "DiffSol.jl",
    authors = "Satoshi Terasaki",
    modules = [DiffSol],
    repo = Remotes.GitHub("AtelierArith", "DiffSol.jl"),
    checkdocs = :exports,
    pages = [
        "ホーム" => "index.md",
        "インストール" => "installation.md",
        "チュートリアル" => "tutorial.md",
        "使い方" => "usage.md",
        "例" => "examples.md",
        "API リファレンス" => "api.md",
        "pydiffsol との対応" => "pydiffsol.md",
    ],
    format = Documenter.HTML(
        prettyurls = get(ENV, "CI", "false") == "true",
        canonical = "https://atelierarith.github.io/DiffSol.jl/",
        edit_link = "main",
    ),
)

deploydocs(
    repo = "github.com/AtelierArith/DiffSol.jl.git",
    devbranch = "main",
    push_preview = true,
)
