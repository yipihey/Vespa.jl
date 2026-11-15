# P13a: ladder scan + peak-patch catalogues of a periodic parent.  julia --project=../p10 -t16 run_scan.jl p10|t4 [per_decade=30] [excl=1.0]
# GPU CAP: run with JULIA_CUDA_HARD_MEMORY_LIMIT=20GiB (hard allocation limit, <= 20 GiB rule).  The Engine `budget` is only the conservative device-memory MODEL of StreamFFT Path A (it estimates 28 GB for P=1024; measured peak is lower).
include("common.jl")
using CUDA
parname = ARGS[1]; per_decade = length(ARGS) >= 2 ? parse(Float64, ARGS[2]) : 30.0; excl = length(ARGS) >= 3 ? parse(Float64, ARGS[3]) : 1.0
ZMIN = length(ARGS) >= 4 ? parse(Float64, ARGS[4]) : 9.0
par = PARENTS[parname]; N = par.N; L = par.L; h = L / N
say("parent $parname N=$N L=$L"); δ = h5open(f -> Float32.(read(f["delta"])), par.delta, "r"); say("delta loaded: mean $(mean(δ)) std $(std(δ))")
g = PP.GrowthTable(OMEGA_M); say("D(30,25,20) = $(PP.growth_at(g,30)) $(PP.growth_at(g,25)) $(PP.growth_at(g,20))")
tab = PP.default_table(); say("collapse table ready (calib $(tab.calib))")
radii = PP.ladder(par.rmin_cells * h, par.rmax_cells * h; per_decade)
say("ladder: $(length(radii)) radii, $(radii[1]/h)..$(radii[end]/h) cells")
eng = StreamFFT.Engine(Float32; budget = 30 * 2^30, host_budget = 400 * 2^30, path = :A)
CUDA.functional() && say("GPU: $(CUDA.name(CUDA.device()))")
t = @elapsed scan = PP.scan_peaks(δ, L, radii; growth = g, zmin = ZMIN, table = tab, engine = eng, nbatch = 3, verbose = true)
say(@sprintf("scan %.1f s  (fft %.1f s, kernels %.1f s, %d forward transforms)  candidates %d  peak GPU mem %.1f GiB", t, scan.stats["t_fft"], scan.stats["t_scan"], scan.stats["n_forward"], length(scan.h), (CUDA.total_memory() - CUDA.available_memory()) / 2^30))
pyr = PP.sphere_pyramid(δ)
tag = excl == 1.0 && per_decade == 30.0 ? "" : "_x$(excl)_pd$(Int(per_decade))"
fn = joinpath(OUT, "patches_$(parname)$(tag).h5")
h5open(fn, "w") do f
    f["radii"] = scan.radii; f["sigma"] = scan.sigma; f["Qs"] = scan.Qs
    attrs(f)["scan_seconds"] = t; attrs(f)["t_fft"] = scan.stats["t_fft"]; attrs(f)["t_kernels"] = scan.stats["t_scan"]; attrs(f)["N"] = N; attrs(f)["L"] = L
    for z in (30.0, 25.0, 20.0)
        p = PP.find_patches(scan, z; growth = g, Ωm = OMEGA_M, excl, pyr)
        say(@sprintf("z_end=%g: %d patches (%d excluded), max M = %.3g Msun/h, isolated %d", z, length(p), p.nrejected, maximum(p.M; init = 0.0), count(p.isolated)))
        save_patches(f, "z$(Int(z))", p)
    end
    for bs in (0.9, 0.84, 0.8, 0.7, 0.6, 0.5), z in (30.0, 25.0, 20.0)       # post-hoc sensitivity (NOT the frozen method)
        p = PP.find_patches(scan, z; growth = g, Ωm = OMEGA_M, excl, pyr, barrier_scale = bs)
        say(@sprintf("barrier_scale=%.1f z_end=%g: %d patches", bs, z, length(p)))
        save_patches(f, "z$(Int(z))_bs$(bs)", p)
    end
end
say("wrote $fn")
