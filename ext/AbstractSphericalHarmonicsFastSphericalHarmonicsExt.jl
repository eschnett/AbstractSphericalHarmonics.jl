# Backend for `EquiangularGrid`, provided by the FastSphericalHarmonics
# package (FastTransforms).
#
# FSH uses θ midpoints (N = lmax+1 points), grid layout (ntheta, nphi), and
# stores spin-s coefficients in a 2-D array indexed by spinsph_mode(s,l,m);
# this extension converts to/from the canonical linear coefficient layout
# of AbstractSphericalHarmonics.  FSH's (FastTransforms') spin-weighted
# harmonic basis differs from the canonical (Wikipedia) one by the per-mode
# sign (−1)^max(m,−s) (independent of l; determined empirically against the
# analytic sYlm and verified by the cross-backend tests); the conversion
# applies this sign in both directions.
#
# Integration weights are Fejér's first quadrature rule (exact for
# integrands polynomial in cos θ up to degree N−1).

module AbstractSphericalHarmonicsFastSphericalHarmonicsExt

using AbstractSphericalHarmonics
const ASH = AbstractSphericalHarmonics
import FastSphericalHarmonics
const FSH = FastSphericalHarmonics
const FT = FSH.FastTransforms

_N(grid::EquiangularGrid) = grid.lmax + 1

ASH.ash_grid_size(grid::EquiangularGrid) = (_N(grid), 2 * _N(grid) - 1)
ASH.ash_ntheta(grid::EquiangularGrid) = _N(grid)
ASH.ash_nphi(grid::EquiangularGrid) = 2 * _N(grid) - 1

function ASH.ash_point_coord(grid::EquiangularGrid, ij::Union{CartesianIndex{2},NTuple{2,Int}})
    N = _N(grid)
    t, p = Tuple(ij)
    return (π / N * (t - 1 / 2), 2π / (2N - 1) * (p - 1))
end

function ASH.ash_point_delta(grid::EquiangularGrid, ij::Union{CartesianIndex{2},NTuple{2,Int}})
    N = _N(grid)
    t, p = Tuple(ij)
    θ = π / N * (t - 1 / 2)
    # Fejér's first rule for ∫₀^π g(θ) sin(θ) dθ at θ midpoints:
    # weight w_t = (2/N) (1 − 2 Σ_{k=1}^{⌊N/2⌋} cos(2kθ)/(4k²−1)) for the
    # measure d(cos θ); convert to the (dθ, dϕ) convention with the
    # integrand carrying an explicit sin(θ) factor.
    w = (2 / N) * (1 - 2 * sum(cos(2k * θ) / (4k^2 - 1) for k in 1:(N ÷ 2); init=0.0))
    dtheta = w / sin(θ)
    dphi = 2π / (2N - 1)
    return (dtheta, dphi)
end

ASH.ash_thetas(grid::EquiangularGrid) = FSH.sph_points(_N(grid))[1]
ASH.ash_phis(grid::EquiangularGrid) = FSH.sph_points(_N(grid))[2]

# Plan caches, keyed (s, N) as in FSH, and work arrays, keyed N. The plans
# contain work arrays as well. Use them only inside `_with_work`.
const SPINSPH_CACHE = FSH.SpinSphPlanCache{Complex{Float64}}()
const WORK_CACHE = Dict{Int,Matrix{Complex{Float64}}}()

"""
Call `f(C)` with an `N × (2N−1)` work array `C`, with exclusive access to
the caches and to FFTW
"""
function _with_work(f, N::Int)
    ASH._with_fftw() do
        C = get!(() -> Matrix{Complex{Float64}}(undef, N, 2N - 1), WORK_CACHE, N)
        # Use a single OpenMP thread. Small transforms are much faster this way.
        # Several threads also give wrong results on macOS when called from
        # Julia tasks, since libomp there identifies threads by their stack.
        # This setting is specific to the current OS thread, so we need to make
        # it every time.
        FT.ft_set_num_threads(1)
        FT.ft_fftw_plan_with_nthreads(1)
        f(C)
    end
    return nothing
end

"Sign relating FSH's harmonic basis to the canonical (Wikipedia) one"
_basis_sign(s::Int, m::Int) = isodd(max(m, -s)) ? -1 : 1

function ASH.ash_transform!(
    grid::EquiangularGrid, flm::AbstractVector{<:Complex}, f::AbstractMatrix{<:Complex}, s::Integer
)
    size(f) == ASH.ash_grid_size(grid) || throw(DimensionMismatch("Array size does not match grid"))
    _with_work(_N(grid)) do C
        copyto!(C, f)
        FSH.spinsph_transform!(C, Int(s); cache=SPINSPH_CACHE)
        fill!(flm, 0)
        for l in abs(Int(s)):(grid.lmax), m in (-l):l
            flm[l^2 + l + m + 1] = _basis_sign(Int(s), m) * C[FSH.spinsph_mode(Int(s), l, m)]
        end
    end
    return flm
end

function ASH.ash_evaluate!(
    grid::EquiangularGrid, f::AbstractMatrix{<:Complex}, flm::AbstractVector{<:Complex}, s::Integer
)
    size(f) == ASH.ash_grid_size(grid) || throw(DimensionMismatch("Array size does not match grid"))
    _with_work(_N(grid)) do C
        fill!(C, 0)
        for l in abs(Int(s)):(grid.lmax), m in (-l):l
            C[FSH.spinsph_mode(Int(s), l, m)] = _basis_sign(Int(s), m) * flm[l^2 + l + m + 1]
        end
        FSH.spinsph_evaluate!(C, Int(s); cache=SPINSPH_CACHE)
        copyto!(f, C)
    end
    return f
end

end
