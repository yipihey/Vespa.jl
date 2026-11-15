# GPU vs CPU peak-patch scan on a random Gaussian field (same candidates, same sigma).  julia --project=../p10 -t16 gpu_check.jl
using ZoomLPT, StreamFFT, CUDA, Random, FFTW, Printf, Statistics
const PP = ZoomLPT.PeakPatch
N = 96; L = 1.0; Random.seed!(5)
w = randn(N, N, N); F = rfft(w); k = [sqrt(min(i - 1, N - i + 1)^2 + min(j - 1, N - j + 1)^2 + min(kk - 1, N - kk + 1)^2) for i in 1:N÷2+1, j in 1:N, kk in 1:N]
F .*= (k .> 0) .* (max.(k, 1) .^ -1.5); δ = irfft(F, N); δ ./= std(δ); δ .*= 3.0
g = PP.GrowthTable(0.31); radii = PP.ladder(0.06, 0.3; per_decade = 12)
tab = PP.collapse_table(n = 25)
cpu = PP.scan_peaks(δ, L, radii; growth = g, zmin = 0.0, table = tab, gpu = false)
eng = StreamFFT.Engine(Float32; budget = 18 * 2^30)
gpu = PP.scan_peaks(δ, L, radii; growth = g, zmin = 0.0, table = tab, engine = eng, gpu = true)
@printf("cand cpu %d gpu %d ; sigma max rel diff %.2e\n", length(cpu.h), length(gpu.h), maximum(abs.(cpu.sigma ./ gpu.sigma .- 1)))
sc = Set(zip(cpu.kidx, cpu.pos)); sg = Set(zip(gpu.kidx, gpu.pos))
@printf("common %d  only cpu %d  only gpu %d\n", length(intersect(sc, sg)), length(setdiff(sc, sg)), length(setdiff(sg, sc)))
@printf("stats cpu-engine %s\n gpu %s\n", cpu.stats, gpu.stats)
