# IC-fast: per-level / per-phase profile of the (old) DeepDisp chain on a cached MUSIC run (P16 level 26 by default).
#   numactl --cpunodebind=6 --preferred=6 julia -t 16 --project=../p10 profile_deepdisp.jl <music_dir> <passes: o1,o2> <out.csv>
using ZoomLPT, CUDA, StreamFFT, FFTW, HDF5, Printf, Statistics, LinearAlgebra
const ZL = ZoomLPT; const DD = ZL.DeepDisp
include(joinpath(@__DIR__, "..", "p13b", "common13.jl")); include(joinpath(@__DIR__, "..", "p13b", "lin13.jl"))
FFTW.set_num_threads(1); LinearAlgebra.BLAS.set_num_threads(16)
mdir = ARGS[1]; passes = split(ARGS[2], ","); outcsv = ARGS[3]; L = BOX13
t0 = time(); in1 = ZL.read_music_generic(joinpath(mdir, "ic.hdf5"); boxlength=L, shift=ZL.music_domain_shift(joinpath(mdir, "music.conf_log.txt")), fields=(:delta,))
@printf("read_music_generic: %.1f s\n", time() - t0)
Din = ZL.lcdm_growth_ratio(ZSTART13; Om=COSMO13.Omega_m)
bg, lt = load_lin13(); kt = exp.(lt.lnk[:m])
law = ode_law_all(lt; kband=(kt[1] * 1.0001, kt[end]), arange=(exp(lt.lna[1]), min(1 / 9, exp(lt.lna[end]))), nodes=600, scale=Din)
qc0 = [14432.3388671875, 2691.4873046875, 364.5009765625]
q_ref = collect(ZL.music_level_center(in1, in1.levelmax; near=qc0))
eng = StreamFFT.Engine(Float32; budget=Int(20 * 2^30)); DD.use_engine!(eng); DD.FASTFIT[] = true
io = open(outcsv, "w"); keys_ = ["fft_poisson", "fft_S32", "host_B", "harmfit1", "harmfit2", "fit_design", "fit_lsq", "fit_evalfine", "fit_interp", "host_TfS", "host_win", "host_combine", "deep_step_total"]
println(io, "pass,level,n,total_s,", join(keys_, ","))
for ps in passes
    prov = ps == "o1" ? DD.deepdisp_provider(; order=1, filter=ZL.lin_Bfun(law, 1)) : DD.deepdisp_provider(; order=2, filter=nothing)
    tp = time()
    for (il, lev) in enumerate(in1.levels)
        empty!(DD.PROF); l = lev.level
        ld = (; level=l, dx=L / 2.0^l, n=lev.n, start=Int64.(ZL.music_true_start(in1, l)), shift=in1.shift, boxlength=L, delta=ZL.music_delta(lev, Din), q_ref=Float64.(q_ref), D=Float64(Din), order=ps == "o1" ? 1 : 2, first=il == 1)
        t1 = time(); prov(ld); dt = time() - t1
        @printf("%s level %d n %s: %.2f s  %s\n", ps, l, string(lev.n), dt, join([@sprintf("%s=%.2f", k, get(DD.PROF, k, 0.0)) for k in keys_ if haskey(DD.PROF, k)], " "))
        println(io, ps, ",", l, ",", lev.n[1], ",", dt, ",", join([get(DD.PROF, k, 0.0) for k in keys_], ",")); flush(io); flush(stdout)
    end
    @printf("pass %s total %.1f s\n", ps, time() - tp)
end
close(io); StreamFFT.report(eng)
