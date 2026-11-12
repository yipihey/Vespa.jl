# DeepDisp GPU (StreamFFT) vs CPU (FFTW) in lockstep, per-level timing + accuracy.
#   julia --project=. -t 16 compare.jl ICDIR LOGFILE LMIN NLEV [cpu|nocpu] [T=32|64] [budget_MiB]
using ZoomLPT, StreamFFT, CUDA, FFTW, Printf, Statistics, LinearAlgebra
FFTW.set_num_threads(1); LinearAlgebra.BLAS.set_num_threads(16)
const ZL = ZoomLPT; const DD = ZL.DeepDisp
dir, logf, lmin, nlev = ARGS[1], ARGS[2], parse(Int, ARGS[3]), parse(Int, ARGS[4])
docpu = length(ARGS) < 5 || ARGS[5] == "cpu"
Tn = length(ARGS) >= 6 ? parse(Int, ARGS[6]) : 32
bud = length(ARGS) >= 7 ? parse(Int, ARGS[7]) * 2^20 : nothing
L = parse(Float64, get(ENV, "BOXL", "1024.0"))
sh = ZL.music_domain_shift(logf)
lv = DD.read_deep(joinpath(dir, "ic.hdf5"), sh, lmin)[1:min(nlev, end)]
f = lv[end]; xs = Int64.(f.start) .+ f.n .÷ 2
lmax = lv[end].l
cidx(l) = Tuple(Int((xs[d] >> (lmax - l.l)) - l.start[d]) + 1 for d in 1:3)
@printf("levels %d..%d, sizes %s\n", lv[1].l, lv[end].l, string([l.n[1] for l in lv]))
eng = StreamFFT.Engine(Tn == 32 ? Float32 : Float64; budget=bud, path=Symbol(get(ENV, "SPATH", "auto")))
relrms(a, b) = norm(a .- b) / (norm(b) + 1e-300)
relmax(a, b) = maximum(abs.(a .- b)) / (maximum(abs.(b)) + 1e-300)
prC = nothing; prG = nothing
tC = 0.0; tG = 0.0
resC = nothing; resG = nothing
for (k, l) in enumerate(lv)
    c = cidx(l)
    if docpu
        empty!(DD.PROF); DD.use_engine!(nothing); DD.FASTFIT[] = get(ENV, "CPUFAST", "0") == "1"
        t = @elapsed (global resC = k == 1 ? DD.deep_root(l, L, c) : DD.deep_step(resC, lv[k-1], l, L, c))
        global tC += t; pc = copy(DD.PROF)
    end
    empty!(DD.PROF); DD.use_engine!(eng); DD.FASTFIT[] = get(ENV, "GPUFAST", "1") == "1"
    t2 = @elapsed (global resG = k == 1 ? DD.deep_root(l, L, c) : DD.deep_step(resG, lv[k-1], l, L, c))
    global tG += t2; pg = copy(DD.PROF)
    s = @sprintf("L%2d n=%s GPU %.2fs [fft %.2f S32 %.2f design %.2f lsq %.2f evalf %.2f interp %.2f] path=%s", l.l, string(l.n[1]), t2, get(pg,"fft_poisson",0.0), get(pg,"fft_S32",0.0), get(pg,"fit_design",0.0), get(pg,"fit_lsq",0.0), get(pg,"fit_evalfine",0.0), get(pg,"fit_interp",0.0), string(StreamFFT.last_path(eng)))
    if docpu
        s *= @sprintf("\n        CPU %.2fs [fft %.2f S32 %.2f design %.2f lsq %.2f evalf %.2f interp %.2f]  rel rms: psi %.1e T %.1e psi2 %.1e S %.1e (max: %.1e %.1e %.1e)", t,
                      get(pc,"fft_poisson",0.0), get(pc,"fft_S32",0.0), get(pc,"fit_design",0.0), get(pc,"fit_lsq",0.0), get(pc,"fit_evalfine",0.0), get(pc,"fit_interp",0.0),
                      relrms(resG.ψ, resC.ψ), relrms(resG.T, resC.T), relrms(resG.ψ2, resC.ψ2), relrms(resG.S, resC.S), relmax(resG.ψ, resC.ψ), relmax(resG.T, resC.T), relmax(resG.ψ2, resC.ψ2))
        s *= @sprintf("  V: %.1e V2 %.1e", norm(resG.V .- resC.V) / norm(resC.V), norm(resG.V2 .- resC.V2) / (norm(resC.V2) + 1e-300))
    end
    println(s); flush(stdout)
end
@printf("TOTAL GPU %.1f s%s\n", tG, docpu ? @sprintf("  CPU %.1f s  speedup %.2fx", tC, tC / tG) : "")
StreamFFT.report(eng)
