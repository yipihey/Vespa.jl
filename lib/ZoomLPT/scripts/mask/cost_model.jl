# ic-l29: expected-cost model (bytes) of prepare17 and species_ics for a mask hybrid at level LEV: the yardstick for the measured phases.
#   julia --project=../p10 cost_model.jl <mask cells.h5> <LEV> [nsel_L24...]
using ZoomLPT, HDF5, Printf; const ZL = ZoomLPT
f = ARGS[1]; lmax = parse(Int, ARGS[2]); L = 16384.0; lvl = 24; levelmin = 9; USED = 0.7; SPARSE_B = 32
cells = h5open(h -> Int.(read(h["cells"])), f); bf = max(1, ceil(Int, 17 * 2.0^(24 - lmax) - 1e-9)); K = lmax - lvl
maskm = build_tier_mask(cells, lvl; lmax, K, dil=2, buf=bf); dxf = L / 2.0^lmax; db_est = [2.1640e-02, -1.9438e-03, -4.9795e-02]
lay = mask_layout(maskm; R_f=0.15, R_T=16.5 * 0.0575, L, n_tiers_sph=6, levelmin); J = lay.J
Rcov0 = 16.5 * 0.0575 * 1.64 + 3 * lay.h_top; E_f = (lay.tiers[1].r_out + 7 * dxf) / USED + dxf
okpad(G) = all(t -> (t.j == J - 1 ? Rcov0 : t.r_out) + 3.5 * t.d <= USED * G[lmax-t.j-levelmin+1] * (1 + 1e-9), lay.tiers)
pad = 16; G = ZL.music_patch_extents(; E_f, lmax, levelmin, padding=pad, L); while !okpad(G); global pad += 1; global G = ZL.music_patch_extents(; E_f, lmax, levelmin, padding=pad, L); end
n = [2^levelmin; [2 * ceil(Int, 2 * G[l-levelmin+1] / (L / 2.0^l) / 2) + (l == lmax ? 4 : 2) for l in levelmin+1:lmax]]
src = read(joinpath(@__DIR__, "..", "species", "species_ics.jl"), String); a = findfirst("function level_block_mask", src)[1]; b = findfirst("function crop_rg", src)[1]
Lbox = L; SPARSE_B = 32; eval(Meta.parseall("begin\n" * src[a:b-1] * "\nend") |> x -> x)
@printf("LEV %d  pad %d  levels %d..%d  tiers %d (mask %d)\n", lmax, pad, levelmin, lmax, J, K)
GB(x) = x / 1e9; Mfields = sum(Float64.(n) .^ 3) * 8 * 6
@printf("species hierarchy M (6 species, Float64, all levels): %.1f GB\n", GB(Mfields))
@printf("%-5s %-14s %-11s %-12s %-11s %-12s %-12s %-12s\n", "level", "patch n^3", "cells", "dense crop", "sparse", "crops 6x16B", "derived 84B", "chain trans.")
db = db_est; mt = maskm; tot_c = 0.0; tot_d = 0.0
for l in max(lmax - 9, levelmin):lmax
    nl = n[l-levelmin+1]; cells_l = Float64(nl)^3
    if l > lvl
        R = mt.regions[lmax-l+1]; dm = L / 2.0^lvl; ratio = 2^(l - lvl); lo, hi = region_bbox(R); dxl = L / 2.0^l
        crop = [round(Int, (max(hi[a] + 1, hi[a] + 1 - db[a] / dm) - min(lo[a], lo[a] - db[a] / dm)) * ratio + 2 * (48 + 4 * ratio)) for a in 1:3]
        # level_block_mask needs (st, rg, n): place the crop at the bbox
        fc = ntuple(a -> (min(lo[a], lo[a] + round(Int, -db[a] / dm)) - 1) * ratio - 48 - 4 * ratio, 3)
        keep = level_block_mask(l, fc, (1:1, 1:1, 1:1), Tuple(crop)); stored = count(keep) * SPARSE_B^3; dense = prod(Float64.(crop))
    else
        dense = cells_l * 0 + (l >= 19 ? (Float64(nl) * 0.97)^3 : 0.0); stored = dense
    end
    global tot_c += stored * 16 * 6; global tot_d += stored * 84
    @printf("%-5d %-14s %-11.3e %-12.3e %-11.3e %-12.1f %-12.1f %-12.1f\n", l, string(nl) * "^3", cells_l, dense, stored, GB(stored * 16 * 6), GB(stored * 84), GB(cells_l * (8 + 12 + 8)))
end
@printf("sum over these levels: crops (psi 12 + delta 4 B, 6 species) %.1f GB, derived fields (84 B) %.1f GB\n", GB(tot_c), GB(tot_d))
