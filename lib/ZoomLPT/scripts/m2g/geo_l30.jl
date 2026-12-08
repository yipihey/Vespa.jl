# L30 (any LEV) tier geometry of the mask-tier IC run WITHOUT ics.h5 (CPU only): per-level tier cells (counts + tile occupancy) and D[L] (mask_tiles) for the sparse driver.
# usage: julia --project=<p10> geo_l30.jl RUNDIR LEV lsp H OUT.jls [R_T_RL=14.2]    (RUNDIR/music_noise/meta.txt from music_stage.sh LEV RUNDIR)
# Mirrors prepare17.jl (ic-l29, branch ic-l29): MASK/build_tier_mask -> mask_layout -> pad search -> tier_rin -> mask_rin! -> tiered_geometry (levels <= lvl=24 directly,
# mask levels > 24 analytically: tier j = coarse cells R_j \ R_{j-1} x 8^(l-24)) -> hybrid_particles cut |qrel| < R_T -> tiles_of -> mask_tiles (same body as sp_geom.mask_tiles).
using Printf, Serialization, HDF5, TOML
using Panphasia, CUDA, KernelAbstractions
using HDF5: attributes
const M2G = "/home/tabel/Projects/Vespa.jl-m2g/lib/ZoomLPT"
include(joinpath(M2G, "src/m2g_ic.jl")); using .M2GIC
import ZoomLPT; const ZL = ZoomLPT; const DD = ZL.DeepDisp; const MG_ = M2GIC.M2GMG
include(joinpath(M2G, "src/m2g_sparse.jl")); using .M2GSP
include(joinpath(M2G, "scripts/m2g/sp_geom.jl"))      # ics_common (read_m2g_meta, true_start), tiles_of, dilate_tiles
include("/home/tabel/Projects/Vespa.jl-l29/lib/ZoomLPT/scripts/p11/tiered.jl")         # _axis_rel, tier_rin
include("/home/tabel/Projects/Vespa.jl-l29/lib/ZoomLPT/scripts/icfast/fastsrc.jl")     # tiered_geometry
RUN = ARGS[1]; LEV = parse(Int, ARGS[2]); lsp = parse(Int, ARGS[3]); H = parse(Int, ARGS[4]); OUT = ARGS[5]
RTRL = length(ARGS) >= 6 ? parse(Float64, ARGS[6]) : 14.2
B = 16; L = 16384.0; levelmin = 9; USED = 0.7; w_factor = 0.64; NT = 6; RL = 0.0575; R_f = 0.15; RT0 = 16.5RL
noisedir = joinpath(RUN, "music_noise"); meta = read_m2g_meta(noisedir)
# --- mask (c5b_lag2, dil 2, buf auto)
MASKF = get(ENV, "P17_MASK", "/zpool/nvme/data/tabel_scratch/deepzoom/gas/mask/c5b_lag2_cells.h5")
MASK = h5open(MASKF, "r") do h; cc = Int.(read(h["cells"])); lv = Int(read(attributes(h)["lvl"]))
    ZL.build_tier_mask(cc, lv; lmax=LEV, K=LEV - lv, dil=2, buf=max(1, ceil(Int, 17 * (L / 2.0^LEV) / (L / 2.0^lv) - 1e-9))); end
K = ZL.ntiers(MASK); lvl = MASK.lvl; qc0 = collect(Float64.(ZL.mask_centre(MASK, L)))
@printf("mask lvl %d K %d buf %s |R_j| = %s\n", lvl, K, string(MASK.buf), string([length(R) for R in MASK.regions]))
# --- metadata-only MusicFields (levels 9..LEV; fields empty)
levs = [ZL.MusicLevel(l, (0, 0, 0), meta.lev[l].poff_abs, meta.lev[l].pn, Dict{Symbol,Array{Float64,3}}()) for l in levelmin:LEV]
in1 = ZL.MusicFields(levelmin, LEV, L, 4, meta.shift, levs)
q_ref = collect(ZL.music_level_center(in1, LEV; near=qc0)); origin = ZL.lattice_origin(in1, LEV)
# --- layout (prepare17.jl: lay0 -> pad search (cube, P17_ANISO=0) -> final lay with R_T = floor(r_tau/(0.1 R_L)) 0.1 R_L)
LAYF(; R_T) = ZL.mask_layout(MASK; R_f, R_T, L, n_tiers_sph=NT, levelmin, R_L=RL, w_factor)
lay0 = LAYF(; R_T=RT0); lmax = lay0.lmax; dxf = lay0.dx_f; J = lay0.J
R_S0 = RT0 * (1 + w_factor); Rcov0 = R_S0 + 4lay0.h_top / 2 + lay0.h_top
E_f = (lay0.tiers[1].r_out + 3.5 * dxf * 2) / USED + dxf
okpad(G, lay, Rcov) = all(lay.tiers) do t; li = lmax - t.j - levelmin + 1; ((t.j == J - 1 ? Rcov : t.r_out) + 3.5 * t.d <= USED * G[li] * (1 + 1e-9)); end
pad = 16; G = ZL.music_patch_extents(; E_f, lmax, levelmin, padding=pad, L)
while !okpad(G, lay0, Rcov0); global pad += 1; global G = ZL.music_patch_extents(; E_f, lmax, levelmin, padding=pad, L); end
mpad = parse(Int, match(r"pad=(\d+)", readline(joinpath(noisedir, "layout.txt"))).captures[1]); @printf("pad %d (MUSIC layout.txt pad=%d) %s\n", pad, mpad, pad == mpad ? "OK" : "MISMATCH"); pad == mpad || error("pad mismatch")
R_T = floor(RTRL * RL / (0.1RL) + 1e-9) * 0.1RL
lay = LAYF(; R_T); lay.J == J && lay.lmax == lmax || error("tier count changed"); h_top = lay.h_top; R_S = lay.R_S; t_ = 4h_top; Rcov = R_S + t_ / 2 + h_top
rin, rout = tier_rin(lay, Rcov; lmax, levelmin, G, L, used_frac=USED); rin = Dict{Int,Any}(rin); ZL.mask_rin!(rin, MASK)
smax = R_T + 4h_top; @printf("R_T %.5f (%.2f R_L) Rcov %.4f smax %.5f h_top %.5f\n", R_T, R_T / RL, Rcov, smax, h_top)
# --- tier cells.  levels lvl..lvl-5 (<= 24): the real tiered_geometry on the truncated metadata hierarchy; levels > lvl: analytic from the mask regions.
in_tr = ZL.MusicFields(levelmin, lvl, L, 4, meta.shift, levs[1:lvl-levelmin+1])
geo = tiered_geometry(in_tr; q_ref, origin, rin, smax)
cells = Dict{Int,Matrix{Int}}(); cnt = Dict{Int,Int}(); occ = Dict{Int,Set{NTuple{3,Int}}}()
for g in geo
    isempty(g.sel) && continue
    n = g.n; e = length(g.sel); out = Matrix{Int}(undef, 3, e); keep = trues(e)
    for (a, s) in enumerate(g.sel)
        s0 = s - 1; i = s0 % n[1]; j = (s0 ÷ n[1]) % n[2]; k = s0 ÷ (n[1] * n[2])
        keep[a] = sqrt(g.ax[1][i+1]^2 + g.ax[2][j+1]^2 + g.ax[3][k+1]^2) < R_T      # hybrid_particles: centre distance < R_T
        out[1, a] = i; out[2, a] = j; out[3, a] = k
    end
    cells[g.level] = out[:, keep]; cnt[g.level] = count(keep); @printf("level %d: selected %d, particles (|qrel|<R_T) %d\n", g.level, e, cnt[g.level])
end
for (l, c) in cells; occ[l] = tiles_of(c, B); end
for j in 0:K-1       # mask tier j at level lmax-j: coarse cells of R_j \ R_{j-1}
    l = lmax - j; s = 1 << (l - lvl); nl = 1 << l; st = true_start(meta, l); pn = meta.lev[l].pn
    R = MASK.regions[j+1]; Rp = j == 0 ? nothing : MASK.regions[j]; S = Set{NTuple{3,Int}}(); nc = 0
    for I in findall(R.inside)
        c = ntuple(a -> mod(R.lo[a] + I[a] - 1, 1 << lvl), 3)
        Rp !== nothing && region_has(Rp, c...) && continue
        nc += 1; lo = ntuple(a -> (r = mod(c[a] * s - st[a], nl); r >= nl ÷ 2 ? r - nl : r), 3)
        all(a -> lo[a] >= 0 && lo[a] + s <= pn[a], 1:3) || error("mask tier cell of L$l outside the Poisson box")
        for z in lo[3]÷B:(lo[3]+s-1)÷B, y in lo[2]÷B:(lo[2]+s-1)÷B, x in lo[1]÷B:(lo[1]+s-1)÷B; push!(S, (x, y, z)); end
    end
    occ[l] = S; cnt[l] = nc * s^3; @printf("level %d (mask tier %d): %d coarse cells -> %d particles\n", l, j, nc, cnt[l])
end
tot = sum(values(cnt)); @printf("total tier cells %d\n", tot)
# --- D: mask_tiles body with tile occupancy given directly
m2 = DD.noise_meta(noisedir); geoD = Dict(Lv => MG_.Geo(m2.lev[Lv].p_n, m2.lev[Lv].p_off) for Lv in m2.levelmin:m2.levelmax)
m = cld(H, B); D = Dict{Int,Set{NTuple{3,Int}}}()
for Lv in lmax:-1:lsp
    pn = geoD[Lv].n; nt = ntuple(a -> cld(pn[a], B), 3); o = copy(get(occ, Lv, Set{NTuple{3,Int}}()))
    if Lv < lmax
        off = geoD[Lv+1].off
        for t in D[Lv+1]
            lo = ntuple(a -> off[a] + (t[a] * B) ÷ 2, 3); hi = ntuple(a -> off[a] + ((t[a] + 1) * B - 1) ÷ 2, 3)
            for z in lo[3]÷B:hi[3]÷B, y in lo[2]÷B:hi[2]÷B, x in lo[1]÷B:hi[1]÷B; push!(o, (x, y, z)); end
        end
    end
    D[Lv] = dilate_tiles(o, m, nt)
end
Serialization.serialize(OUT, D)
tots = 0.0
for Lv in lsp:lmax
    s = M2GSP.make_slev(geoD[Lv].n, B, D[Lv]); ni = length(s.it); ng = length(s.gt); global tots += (ni + ng) * 4096.0
    @printf("L%02d box %s tiles %d ghost %d  stored %.3e cells (interior %.3e)\n", Lv, string(geoD[Lv].n), ni, ng, (ni + ng) * 4096.0, ni * 4096.0)
end
@printf("total stored %.3e\n", tots)
# --- metadata outputs
if get(ENV, "GEO_WRITE_META", "0") == "1"
    h5open(joinpath(RUN, "ics_tiers.h5"), "w") do h
        h["r_out"] = [t.r_out for t in lay.tiers]; h["r_in"] = [t.r_in for t in lay.tiers]; h["d"] = [t.d for t in lay.tiers]
        ZL.write_tier_mask(h, MASK); h["mask_centre"] = qc0; h["n_mask_tiers"] = K
        h["tier_counts"] = [cnt[lmax-j] for j in 0:J-1]
        h["blocklocal"] = 1; h["blocklocal_base_level"] = 22; h["blocklocal_noise_filter"] = "sharp"; h["blocklocal_halo_fine"] = 32; h["blocklocal_halo_coarse"] = 48; h["blocklocal_halo_coarse_filtered"] = 64; h["blocklocal_restricted_levmin1"] = 1; h["blocklocal_levmax"] = lmax
        attributes(h)["note"] = "geometry-only (no per-particle /tier, no ics.h5): tier_counts[j+1] = particles of tier j (level lmax-j), made by geo_l30.jl"
    end
    ref = TOML.parsefile("/zpool/nvme/data/tabel_scratch/deepzoom/gas/maskic/l29bl_prod/run.toml")
    cfg = merge(ref, Dict{String,Any}("name" => "zoom_P17fast_geometry_only", "table" => "", "ics" => "", "tiers" => joinpath(RUN, "ics_tiers.h5"), "NB" => lay.NB, "L" => lay.L_dom, "h_top" => h_top,
        "levelmax" => lmax, "dx_fine" => dxf, "J" => J, "R_f" => R_f, "mask_tiers" => K, "R_N" => R_T, "R_T" => R_T, "R_S" => R_S, "t" => t_, "R_L" => RL, "target_centre" => qc0,
        "n_particles" => tot, "tier_d" => [t.d for t in lay.tiers], "tier_rout" => [t.r_out for t in lay.tiers], "tier_eps" => [t.eps for t in lay.tiers]))
    cfg["a_end"] = ref["a_end"]; cfg["geometry_only"] = true; cfg["r_tau_source"] = "R_T = $(RTRL) R_L assumed (L29 measured r_tau; not recomputed for this LEV)"
    open(joinpath(RUN, "run.toml"), "w") do io; TOML.print(io, cfg); end
end
