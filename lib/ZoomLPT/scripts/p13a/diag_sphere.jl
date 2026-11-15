# Diagnostic: same pipeline with a SPHERICAL-collapse table (h = delta_R / 1.686), T4, z_end = 20: mass function vs FoF.
include("common.jl")
using CUDA
par = PARENTS["t4"]; N = par.N; L = par.L; h = L / N
δ = h5open(f -> Float32.(read(f["delta"])), par.delta, "r"); g = PP.GrowthTable(OMEGA_M)
n = 41; rs = range(-1, 1; length = n); lg = fill(Inf32, n, n)
for i2 in 1:n, i3 in 1:n; d0 = 1 + rs[i2] + rs[i3]; d0 > 0.05 && (lg[i3, i2] = Float32(log(PP.DELTA_SC / d0))); end
tab = PP.CollapseTable(n, lg, 0.0, 1.0)
radii = PP.ladder(par.rmin_cells * h, par.rmax_cells * h; per_decade = 30)
eng = StreamFFT.Engine(Float32; budget = 18 * 2^30, host_budget = 400 * 2^30)
scan = PP.scan_peaks(δ, L, radii; growth = g, zmin = 20.0, table = tab, engine = eng, nbatch = 3)
p = PP.find_patches(scan, 20.0; growth = g, Ωm = OMEGA_M)
mp = mpart(par); fNp = h5open(f -> read(f["Np"]), "/zpool/nvme/data/tabel_scratch/zoomlpt/wpL/halos_z20.h5", "r")
edges = 10 .^ (log10(300):0.25:log10(maximum(fNp) * 1.3))
println("sphere-only table: $(length(p)) patches")
for b in 1:length(edges)-1
    cf = count(x -> edges[b] <= x < edges[b+1], fNp); cp = count(x -> edges[b] <= x < edges[b+1], p.M ./ mp)
    @printf("  Np %8.0f-%8.0f FoF %4d patch %4d ratio %.2f\n", edges[b], edges[b+1], cf, cp, cf == 0 ? NaN : cp / cf)
end
