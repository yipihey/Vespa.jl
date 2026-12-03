# R7: concurrency stress test of the device block path: NB blocks evaluated by NB concurrent tasks with ALL caches cold (base upload, cell tiles, FFT plans, kernel spectra), vs the same blocks serially.
# usage: julia -t 16 --project=../p10 test_bl_stress.jl <meta> <ddchain> <TDIR> <l_base> <lt> [NB=8] [cuda]
using Serialization, Printf, Statistics, ZoomLPT, Panphasia, KernelAbstractions, FFTW
include(joinpath(@__DIR__, "blocklocal.jl")); using .BlockLocal
const BL = BlockLocal; const DD = ZoomLPT.DeepDisp; const P = Panphasia; FFTW.set_num_threads(2)
dn, ddir, tdir, l0, lt = ARGS[1], ARGS[2], ARGS[3], parse(Int, ARGS[4]), parse(Int, ARGS[5]); NB = length(ARGS) >= 6 ? parse(Int, ARGS[6]) : 8
backend = length(ARGS) >= 7 && ARGS[7] == "cuda" ? (using CUDA; CUDABackend()) : KernelAbstractions.CPU()
w = DD.KAWork(backend, Float32); c = BL.bl_context(dn; l_base=l0, order=1, dev_w=w, dev_engine=(backend isa KernelAbstractions.CPU ? nothing : P.Engine(backend)))
d0 = deserialize(joinpath(ddir, @sprintf("L%02d.jls", l0))); tb = deserialize(joinpath(tdir, @sprintf("T%02d.jls", l0)))
ab(A, V) = [Float64.(permutedims(A[:, :, :, k] .+ Float32(V[k]), (3, 2, 1))) for k in 1:3]
c.base[l0] = (; lo=Tuple(Int.(c.mt.lev[l0].p_abs)), psi=ab(d0.psi, d0.V), psi2=ab(d0.psi2, d0.V2), T=[Float64.(permutedims(tb.T[:, :, :, q], (3, 2, 1))) for q in 1:6])
org = c.mt.lev[lt].p_abs; n = c.mt.lev[lt].p_n; lo0 = ntuple(a -> org[a] + div(n[a], 2) - 32, 3)
blocks = [lo0 .+ (64 * (i % 2), 64 * ((i ÷ 2) % 2), 64 * (i ÷ 4)) for i in 0:NB-1]
ev(lo) = (r = BL.dev_fields_region(c, c.dev, lt, lo, lo .+ 63, [:psi, :T]); (Array.(r[:psi]), Array.(r[:T])))
t0 = time(); ser = [ev(lo) for lo in blocks]; ts = time() - t0
BL.dev_release!(c.dev)                                    # cold caches again
t0 = time(); tasks = [Threads.@spawn(ev(lo)) for lo in blocks]; par = fetch.(tasks); tp = time() - t0
md = maximum(maximum(maximum(abs.(a .- b)) for (a, b) in zip(s[k], p[k])) for (s, p) in zip(ser, par), k in 1:2)
@printf("stress: %d concurrent blocks (%d threads): serial %.1f s, concurrent %.1f s; max |serial - concurrent| = %.3e (cold caches both)\n", NB, Threads.nthreads(), ts, tp, md)
