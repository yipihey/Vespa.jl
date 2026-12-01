# ic-l29: capacity planner (ZoomLPT.ic_plan, IC_fast4/5 calibration) for the mask hybrid at level L (lag set, padding mode global), with and without the level-stream design.
#   julia --project=../p10 mask_mem.jl <mask cells.h5> <lmax> [buf]
using ZoomLPT, HDF5, Printf
const ZL = ZoomLPT
f = ARGS[1]; lmax = parse(Int, ARGS[2]); bf = length(ARGS) >= 3 ? parse(Int, ARGS[3]) : max(1, ceil(Int, 17 * 2.0^(24 - lmax) - 1e-9))
cells = h5open(h -> Int.(read(h["cells"])), f); L = 16384.0; lvl = 24; K = lmax - lvl; levelmin = 9; USED = 0.7; dm = L / 2.0^lvl; dxf = L / 2.0^lmax
m = build_tier_mask(cells, lvl; lmax, K, dil=2, buf=bf); RT0 = 16.5 * 0.0575
lay = mask_layout(m; R_f=0.15, R_T=RT0, L, n_tiers_sph=6, levelmin); J = lay.J; Rcov0 = RT0 * 1.64 + 3 * lay.h_top
E_f = (lay.tiers[1].r_out + 7 * dxf) / USED + dxf
okpad(G) = all(t -> (t.j == J - 1 ? Rcov0 : t.r_out) + 3.5 * t.d <= USED * G[lmax-t.j-levelmin+1] * (1 + 1e-9), lay.tiers)
pad = 16; G = ZL.music_patch_extents(; E_f, lmax, levelmin, padding=pad, L)
while !okpad(G); global pad += 1; global G = ZL.music_patch_extents(; E_f, lmax, levelmin, padding=pad, L); end
n = Int[2^levelmin]; tfn = Int[2^levelmin]
for l in levelmin+1:lmax; g = 2 * G[l-levelmin+1] / (L / 2.0^l); push!(n, 2 * ceil(Int, g / 2) + (l == lmax ? 4 : 2)); push!(tfn, n[end] + 8); end
np = [i == 1 ? tfn[1] : tfn[i] + 8 for i in eachindex(tfn)]
Npart = lay.n_total - 4π / 3 * 0.15^3 / dm^3 + 1.5e7; Nout = Npart * 1.0 + 4.0e7
base = ZL.ic_layout(24)
ml = merge(base, (; level=lmax, lmax, J, pad, G, n, np, tfn, h_top=lay.h_top, NB=lay.NB, N_part=Npart, N_out=Nout, N_in=Npart, N_inner=Npart * 1.27, N_rem=0.28 * (Nout - Npart), twoG2=2G[2], estimated=true))
@printf("L%d  mask %d cells buf %d  pad %d  finest %d^3 = %.3e cells ; particles ~ %.3e\n", lmax, size(cells, 2), bf, pad, n[end], Float64(n[end])^3, Npart)
for (nm, kw) in [("round-5 design (in-core levels, ooc as validated)", (;)), ("+ level_stream, no_table_only, finest_stream (l29-run design)", (; level_stream=true, no_table_only=true, finest_stream=true, ooc_group=1, ics_v2=true, geo_qm=false, pan_fused=true, noise_gen=:gpu))]
    r = try; ZL.ic_plan(ml; host_budget=1.9e12, kw...); catch e; (; error=sprint(showerror, e)); end
    println("  ", nm, ": ", r isa NamedTuple && haskey(r, :error) ? r.error : join(["$k=$(round(v isa Number ? v : 0.0; sigdigits=4))" for (k, v) in pairs(r) if v isa Number], " "))
end
