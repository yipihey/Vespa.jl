# Shared test geometries for WP-K (GPU table generator).
using ZoomLPT, Statistics, Random, Printf
const ZL = ZoomLPT
pk_t1(k) = 40.0 * (k / 0.3)^(-1.5) * exp(-(k / 3.0)^2)
"""
    geometry(name, Np; sigma=0.6, seed=3) -> (f::LinearField, kw::NamedTuple)
:t1   = WP-E/WP-D Ewald geometry (L=64, R_N=0.25L, w=0.16L, t=4h; the inner annulus is thin).
(:t2b = same with w = R_N: R_N/R_valid = 0.58, l_max = 24 truncation negligible, so Ewald comparisons are not truncation-limited)
:t2a  = T2a-like (L=500, off-centre q_c, R_N=0.06L, w=0.64 R_N, t=4h): a wide inner annulus, the production regime.
"""
function geometry(name::Symbol, Np::Int; sigma=0.6, seed=3)
    if name === :t1
        L = 64.0; h = L / Np
        f0 = ZL.linear_field_from_seed(Np, L, pk_t1; seed)
        f = ZL.linear_field(f0.delta .* (sigma / std(f0.delta)); L)
        return f, (; q_c = fill(L / 2, 3), R_N = 0.25L, w = 0.16L, t = 4h, order = 3, l_max = 24)
    else
        L = 500.0; h = L / Np
        wfac = name === :t2b ? 1.0 : 0.64
        f0 = ZL.linear_field_from_seed(Np, L, k -> pk_t1(k * 64 / 500 * 1.0); seed)
        f = ZL.linear_field(f0.delta .* (sigma / std(f0.delta)); L)
        R_N = 0.06L
        qc = get(ENV, "QC", "off") == "center" ? fill(L / 2, 3) : [0.37L, 0.52L, 0.44L]
        return f, (; q_c = qc, R_N, w = wfac * R_N, t = 4h, order = 3, l_max = 24)
    end
end
