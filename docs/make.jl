# Generate documentation with this command:
# julia --project=docs -e 'using Pkg; Pkg.instantiate()'
# julia --project=docs docs/make.jl
# (requires Julia 1.11 or later, for the `[sources]` section in `docs/Project.toml`)

using Documenter
using AbstractSphericalHarmonics

makedocs(; sitename="AbstractSphericalHarmonics", format=Documenter.HTML(), modules=[AbstractSphericalHarmonics])

deploydocs(; repo="github.com/eschnett/AbstractSphericalHarmonics.jl.git", devbranch="main", push_preview=true)
