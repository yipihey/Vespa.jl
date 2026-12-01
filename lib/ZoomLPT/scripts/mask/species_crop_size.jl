# ic-l29: size of the per-level species crops (species_ics.jl level_range) for a mask hybrid: cells and bytes (84 B/cell: rc rb rm + sc sb sm + vc vb vm Float32)
using ZoomLPT, HDF5, Printf
f = ARGS[1]; lmax = parse(Int, ARGS[2]); L = 16384.0; lvl = 24; dm = L / 2.0^lvl; db = [2.1640e-02, -1.9438e-03, -4.9795e-02]
bf = max(1, ceil(Int, 17 * 2.0^(lvl - lmax) - 1e-9)); cells = h5open(h -> Int.(read(h["cells"])), f)
m = build_tier_mask(cells, lvl; lmax, K=lmax - lvl, dil=2, buf=bf); tot = 0.0
for l in lmax:-1:lvl+1
    R = m.regions[lmax-l+1]; lo, hi = region_bbox(R); dxl = L / 2.0^l
    n = [round(Int, (max(hi[a] + 1, hi[a] + 1 - db[a] / dm) - min(lo[a], lo[a] - db[a] / dm)) * dm / dxl + 2 * (48 + 4 * dm / dxl)) for a in 1:3]
    c = prod(Float64.(n)); global tot += c * 84
    @printf("L%d crop %s = %.3e cells, %.1f GB; region volume fraction of the box %.2f\n", l, string(n), c, c * 84 / 1e9, length(R) * (dm / dxl)^3 / c)
end
@printf("mask-level crops total %.1f GB (+ the spherical L24..L19 crops of the level-24 run: 15.7 GB file)\n", tot / 1e9)
