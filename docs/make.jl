ENV["GKSwstype"] = "100"

using Documenter
using DiffSol

makedocs(
    sitename = "DiffSol.jl",
    authors = "Satoshi Terasaki",
    modules = [DiffSol],
    repo = Remotes.GitHub("AtelierArith", "DiffSol.jl"),
    checkdocs = :exports,
    pages = [
        "Home" => "index.md",
        "English" => [
            "Overview" => "en/index.md",
            "Installation" => "en/installation.md",
            "Tutorial" => "en/tutorial.md",
            "Usage" => "en/usage.md",
            "Modelling & Examples" => "en/examples.md",
            "Sensitivity Analysis & Fitting" => "en/sensitivity.md",
            "Performance & Benchmarks" => "en/performance.md",
            "API Reference" => "en/api.md",
            "Comparison with pydiffsol" => "en/pydiffsol.md",
        ],
        "日本語" => [
            "ホーム" => "ja/index.md",
            "インストール" => "ja/installation.md",
            "チュートリアル" => "ja/tutorial.md",
            "使い方" => "ja/usage.md",
            "モデリングと例" => "ja/examples.md",
            "感度解析とパラメータ推定" => "ja/sensitivity.md",
            "パフォーマンスとベンチマーク" => "ja/performance.md",
            "API リファレンス" => "ja/api.md",
            "pydiffsol との対応" => "ja/pydiffsol.md",
        ],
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
