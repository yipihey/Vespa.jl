# ic-l29: how small can the finest MUSIC/DeepDisp patch be?  Per-axis extents of the outermost mask region, the 0.7 used-fraction rule, and the cell counts of
# (a) the current cube, (b) an axis-aligned anisotropic box, (c) the same split in m pieces along the longest axis (each piece its own nested patch with the 0.7 rule),
# (d) the volume of the oriented (PCA) box, which a lattice patch cannot use.  Host floor of one FFT-based solve: 4 n^3 (delta F32) + 12 n^3 (psi F32) + the padded complex
# half-spectrum of the Hockney solve (pruned): ~32 n^3 B => ~48 B/cell; measured prepare17 L28: 649 GB / 3.54e9 = 183 B/cell (pinned 87).
using ZoomLPT, HDF5, Printf, LinearAlgebra, Statistics
f = ARGS[1]; lmax = parse(Int, ARGS[2]); L = 16384.0; lvl = 24; dm = L / 2.0^lvl; dxf = L / 2.0^lmax; USED = 0.7
cells = h5open(h -> Int.(read(h["cells"])), f); bf = max(1, ceil(Int, 17 * 2.0^(24 - lmax) - 1e-9)); K = lmax - lvl
m = build_tier_mask(cells, lvl; lmax, K, dil=2, buf=bf); R = m.regions[1]; lo, hi = region_bbox(R); ext = (hi .- lo .+ 1) .* dm
need(e) = 2 * ceil(Int, (e / 2 + 3.5 * 2 * dxf) / USED / dxf) + 4          # patch cells along an axis holding an extent e inside 70 % of its half-width
nx = [need(e) for e in ext]; cube = maximum(nx)
@printf("L%d  finest-tier region R_0 bbox [kpc/h] %s ; cells per axis (0.7 rule): %s\n", lmax, string(round.(1e3 .* ext, digits=1)), string(nx))
@printf("  cube %d^3 = %.3e cells (current) ; anisotropic %s = %.3e cells (%.2fx smaller)\n", cube, Float64(cube)^3, string(nx), prod(Float64.(nx)), Float64(cube)^3 / prod(Float64.(nx)))
ax = argmax(ext)
for mp in (2, 3)
    e2 = collect(ext); e2[ax] = ext[ax] / mp + 2 * 8 * dm        # a piece: its share of the long axis + 8 coarse cells of overlap
    n2 = [need(e) for e in e2]; @printf("  split into %d pieces along axis %d: piece %s = %.3e cells, total %.3e (%.2fx smaller than the cube)\n", mp, ax, string(n2), prod(Float64.(n2)), mp * prod(Float64.(n2)), Float64(cube)^3 / (mp * prod(Float64.(n2))))
end
P = Float64.(hcat([[c.I...] for c in findall(R.inside)]...)) .* dm; C = P .- mean(P; dims=2); ev = eigvals(Symmetric(C * C' / size(C, 2))); ax_o = 2 .* sqrt.(3 .* ev)
@printf("  oriented box axes %s kpc/h -> volume %.3e cells (%.2fx smaller than the cube; not a lattice patch)\n", string(round.(1e3 .* ax_o, digits=1)), prod(ax_o ./ dxf), Float64(cube)^3 * dxf^3 / prod(ax_o))
@printf("  mask volume R_0: %.3e cells; the cube is %.0fx that\n", length(m.regions[1]) * (dm / dxf)^3, Float64(cube)^3 / (length(m.regions[1]) * (dm / dxf)^3))
for (nm, c) in (("cube", Float64(cube)^3), ("anisotropic", prod(Float64.(nx))))
    @printf("  host floor %s: %.0f GB (48 B/cell) ; measured-like 183 B/cell: %.0f GB ; opt-in OOC_GROUP (~140 B/cell): %.0f GB\n", nm, 48c / 1e9, 183c / 1e9, 140c / 1e9)
end
