# ic-l29: layout / patch sizes / particle counts of the mask hybrid.  CPU only.
#   julia --project=../p10 mask_plan.jl <mask cells.h5> <lmax> [dil=2] [buf=2] [nsph=6]
using ZoomLPT, HDF5, Printf
const ZL = ZoomLPT
f = ARGS[1]; lmax = parse(Int, ARGS[2]); dil = length(ARGS) >= 3 ? parse(Int, ARGS[3]) : 2; bf = length(ARGS) >= 4 ? parse(Int, ARGS[4]) : 2; nsph = length(ARGS) >= 5 ? parse(Int, ARGS[5]) : 6
cells = h5open(h -> Int.(read(h["cells"])), f); L = 16384.0; lvl = 24; K = lmax - lvl; levelmin = 9; USED = 0.7
m = build_tier_mask(cells, lvl; lmax, K, dil, buf=bf)
R_f = 0.15; RT0 = 16.5 * 0.0575; dm = L / 2.0^lvl; dxf = L / 2.0^lmax
c = mask_centre(m, L)
lay = mask_layout(m; R_f, R_T=RT0, L, n_tiers_sph=nsph, levelmin)
J = lay.J; h_top = lay.h_top; R_S0 = RT0 * (1 + 0.64); Rcov0 = R_S0 + 2h_top + h_top
@printf("mask cells %d  K=%d tiers (dil %d buf %d) ; centre %s ; ext (L-inf, incl. 2-cell margin) [kpc/h] %s\n", size(cells, 2), K, dil, bf, string(round.(c, digits=4)), string(round.(1e3 .* lay.mask_ext, digits=1)))
cnt = [length(R) for R in m.regions]; shell = [cnt[1]; diff(cnt)]
for j in 0:K-1
    d = dxf * 2.0^j; @printf("  tier %d L%d d %.4e : coarse cells %d -> particles %.4e (m_DM %.4g Msun)\n", j, lmax - j, d, shell[j+1], shell[j+1] * (dm / d)^3, 99.2 / 8.0^(lmax - 24 + j - (lmax - 24)) * 8.0^(24 - (lmax - j)))
end
E_f = (lay.tiers[1].r_out + 3.5 * dxf * 2) / USED + dxf
okpad(G) = all(t -> (t.j == J - 1 ? Rcov0 : t.r_out) + 3.5 * t.d <= USED * G[lmax-t.j-levelmin+1] * (1 + 1e-9), lay.tiers)
pad = 16; G = ZL.music_patch_extents(; E_f, lmax, levelmin, padding=pad, L)
while !okpad(G); global pad += 1; global G = ZL.music_patch_extents(; E_f, lmax, levelmin, padding=pad, L); 2 * G[2] > L / 2 && error("half-box rule"); end
@printf("E_f %.4f h^-1Mpc, global padding %d, 2 G[2] = %.0f (<= %.0f)\n", E_f, pad, 2G[2], L / 2)
ns = [2 * ceil(Int, 2 * G[l-levelmin+1] / (L / 2.0^l) / 2) + (l == lmax ? 4 : 2) for l in levelmin+1:lmax]
println("  patch cells per axis, finest 8 levels: ", join(["L$(l):$(ns[l-levelmin])" for l in lmax:-1:lmax-7], " "))
@printf("  finest^3 = %.3e cells ; sum n^3 = %.3e\n", Float64(ns[end])^3, sum(Float64.(ns) .^ 3))
sph = 4π / 3 * R_f^3 / dm^3
@printf("  sphere tier (L24) ball %.3e cells (before subtracting the mask) ; total particles (est) %.4e\n", sph, lay.n_total - sph * 0 )
