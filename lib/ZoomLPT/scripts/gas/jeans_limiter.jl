# jeans_limiter.jl -- Jeans-unstable free-fall time-step limiter for the gas deep-zoom run (run_gas.jl, GAS_TFFMODE=jeans).  Pure functions, no dependencies.
#
# Old rule (GAS_TFFMODE=peak): dlna <= TFF * t_ff(densest cell).  In a shock/filament-compressed sheet the densest cell is NOT gravitationally unstable (c9d: clump 64-590 Msun vs M_J 2-6e3 Msun),
# so the limiter shrank dlna to 1e-5 for nothing.  New rule: a density contour rho_c is Jeans-unstable when the gas mass above it, M(>rho_c), reaches the Jeans mass of the gas AT that density and
# the temperature of that gas,  M(>rho_c) >= M_J(rho_c, T(>rho_c))  (the contour-level form of "M_cell >~ M_J / N" with N = 1/JMFAC: the region is big enough to collapse; an isolated cell never is,
# since the refinement keeps lambda_J >= 16-32 dx, i.e. M_cell/M_J <= 1e-4).  rho_ff = the highest-density unstable contour; the free-fall limit uses t_ff(rho_ff).  None unstable -> no free-fall limit
# (CFL + expansion + chemistry limits remain).
const JL_kB = 1.380649e-16; const JL_mH = 1.6735e-24; const JL_G = 6.674e-8; const JL_Msun = 1.989e33; const JL_XH = 0.76

"Jeans mass [Msun] (pi^2.5/6 cs^3 / (G^1.5 sqrt(rho))) at hydrogen number density nH [cm^-3] and temperature T [K]; mu = 1.22."
function jeans_mass_msun(nH, T)
    cs = sqrt(JL_kB * T / (1.22 * JL_mH)); rho = nH * JL_mH / JL_XH
    return (pi^2.5 / 6) * cs^3 / (JL_G^1.5 * sqrt(rho)) / JL_Msun
end
"Bonnor-Ebert mass [Msun] (1.18 cs^3 / (G^1.5 sqrt(rho_edge))) for external hydrogen density nH_edge."
function be_mass_msun(nH_edge, T)
    cs = sqrt(JL_kB * T / (1.22 * JL_mH)); rho = nH_edge * JL_mH / JL_XH
    return 1.18 * cs^3 / (JL_G^1.5 * sqrt(rho)) / JL_Msun
end

"""
    jeans_unstable_contour(nH, T, m; dex = 0.1, mfac = 1.0, nHmin = 0.0) -> (nH_ff, Mabove, MJ, T_above)

Cells with hydrogen density `nH` [cm^-3], temperature `T` [K], gas mass `m` [Msun].  Bins in log10 nH (width `dex`), cumulates mass and mass-weighted T from the top, and returns the highest-density
contour (its lower bin edge `nH_ff`) with `mfac * M(>nH_c) >= M_J(nH_c, T(>nH_c))`, with that contour's mass, M_J and T.  `nH_ff = 0` when no contour is unstable.
"""
function jeans_unstable_contour(nH::AbstractVector, T::AbstractVector, m::AbstractVector; dex = 0.1, mfac = 1.0, nHmin = 0.0)
    isempty(nH) && return (0.0, 0.0, 0.0, 0.0)
    lo = log10(max(minimum(nH), 1e-30)); hi = log10(maximum(nH)); nb = max(1, ceil(Int, (hi - lo) / dex) + 1)
    bm = zeros(nb); bmT = zeros(nb)
    @inbounds for i in eachindex(nH)
        nH[i] > 0 || continue
        b = clamp(1 + floor(Int, (log10(nH[i]) - lo) / dex), 1, nb); bm[b] += m[i]; bmT[b] += m[i] * T[i]
    end
    M = 0.0; MT = 0.0
    for b in nb:-1:1
        M += bm[b]; MT += bmT[b]; M > 0 || continue
        edge = 10.0^(lo + (b - 1) * dex); edge >= nHmin || break
        Tw = MT / M; MJ = jeans_mass_msun(edge, Tw)
        mfac * M >= MJ && return (edge, M, MJ, Tw)
    end
    return (0.0, 0.0, 0.0, 0.0)
end

"Free-fall dlna limit  max(tff_frac * 0.44 / sqrt(delta_ff), dlna_min) with delta_ff = nH_ff / nH_mean; `Inf` when nH_ff = 0 (no unstable region)."
jeans_dlna_limit(nH_ff, nH_mean; tff_frac = 0.2, dlna_min = 1e-6) = nH_ff > 0 ? max(tff_frac * 0.44 / sqrt(nH_ff / nH_mean), dlna_min) : Inf
