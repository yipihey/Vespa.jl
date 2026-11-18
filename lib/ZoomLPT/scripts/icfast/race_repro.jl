# IC-fast 4 follow-up: minimal reproducer of the round-3/4 "kernel warm-up race" (prepare17.jl P17_WARMUP: device kernels compiled on a spawned task while
# the main task runs the device convolution, music_conv).  The convolution of a level-26-layout noise dump runs sequentially (twice: determinism) and with a
# concurrent load started BEFORE it on another task; every level of both transfer functions is compared bit for bit with the first sequential run.
#   julia -t 16 --project=../p10 race_repro.jl <noise dump dir> <modes, e.g. seq,ka,seq,gc,fft,ka> [out.txt]
# loads: ka  = the warm-up's KA DeepDisp chain (root + levels, order 2 and 1, resident and parity routing via DD.KA_FFT_BUDGET), fresh KAWork per round
#        gc  = device allocation / free / GC.gc storm (finalizers of the other task's objects run here)
#        fft = CUFFT plans of the convolution's own sizes created, executed and dropped on this task (released handles go back to the global cache)
using ZoomLPT, CUDA, KernelAbstractions, StreamFFT, FFTW, Random, Printf, LinearAlgebra
const ZL = ZoomLPT; const DDk = ZL.DeepDisp
const RR_MAIN = abspath(PROGRAM_FILE) == @__FILE__        # (included by test_race_gpu.jl for the helpers only)
if RR_MAIN
dir = ARGS[1]; modes = split(ARGS[2], ","); outf = length(ARGS) >= 3 ? ARGS[3] : ""
io = isempty(outf) ? stdout : open(outf, "a")
end
say(a...) = (s = string(a...); println(s); io === stdout || (println(io, s); flush(io)); flush(stdout))
FFTW.set_num_threads(1)

conv() = (r = DDk.music_conv(dir; backend=CUDABackend(), T=Float64, wait=false); CUDA.synchronize(); r.data)

function _ka_hierarchy(; N=32, nf=32, nlev=4, L=64.0, seed=11)      # (test/test_deepdisp_ka.jl)
    Random.seed!(seed)
    smooth(A, s) = (F = fft(A); n = size(A); for i in 1:n[1], j in 1:n[2], l in 1:n[3]
        q2 = sum(abs2, (min(i - 1, n[1] - i + 1) / n[1], min(j - 1, n[2] - j + 1) / n[2], min(l - 1, n[3] - l + 1) / n[3])); F[i, j, l] *= exp(-q2 * s)
    end; real(ifft(F)))
    lev = [DDk.DLevel(5, (0, 0, 0), (N, N, N), smooth(randn(N, N, N), 20.0))]
    st = (16, 16, 16)
    for k in 2:nlev
        push!(lev, DDk.DLevel(4 + k, Int64.(st), (nf, nf, nf), 0.5 .* smooth(randn(nf, nf, nf), 20.0))); st = 2 .* (st .+ 8)
    end
    return lev, L, Int64.(lev[end].start .+ nf ÷ 2)
end
function run_chain(be, T, lev, L, xstar; order, filter)            # (scripts/icfast/test_ka_gpu.jl)
    lmax = lev[end].l; cidx(lv) = Tuple(Int((xstar[d] >> (lmax - lv.l)) - lv.start[d]) + 1 for d in 1:3)
    w = DDk.KAWork(be, T); hmin = L / 2.0^lmax
    ftab = DDk._filter_table(w, filter, 2π / L * 0.5, sqrt(3.0) * π / hmin * 1.01)
    s, ψ, ψ2 = DDk.ka_root!(w, lev[1], lev[2], L, cidx(lev[1]); order, filter, ftab)
    for k in 2:length(lev)
        s, ψ, ψ2 = DDk.ka_level!(w, s, lev[k], k < length(lev) ? lev[k+1] : nothing, L, cidx(lev[k]); order, ftab, filter_B0=(filter === nothing ? 1.0 : filter(0.0)))
    end
    DDk._ka_release!(w)
    return ψ
end
const KAH = Ref{Any}(nothing)
function load_ka(stop)
    KAH[] === nothing && (KAH[] = _ka_hierarchy())
    lev, L, xs = KAH[]; n = 0
    filt = k -> 1 + 0.3 * tanh(log(k + 1e-3))
    while !stop[]
        for budget in (DDk.KA_FFT_BUDGET[], 0.0), (order, f) in ((2, nothing), (1, filt))
            old = DDk.KA_FFT_BUDGET[]; DDk.KA_FFT_BUDGET[] = budget     # (as warmup_gpu: a process-global routing switch flipped from this task)
            try; run_chain(CUDABackend(), Float32, lev, L, xs; order, filter=f); finally; DDk.KA_FFT_BUDGET[] = old; end
        end
        n += 1
    end
    CUDA.synchronize(); return n
end
function load_gc(stop)
    n = 0; Random.seed!(3)
    while !stop[]
        a = CUDA.rand(Float32, rand(1:8) * 2^22); b = a .* 2f0; c = CuArray{Float64}(undef, rand(1:4) * 2^20); fill!(c, 1.0)
        a = b = c = nothing; GC.gc(false); n += 1
    end
    CUDA.synchronize(); return n
end
function load_fft(stop, sizes)
    n = 0
    while !stop[]
        for np in sizes
            jn = (np[3], np[2], np[1]); x = CUDA.rand(Float64, jn...); p = plan_rfft(x); X = p * x; q = plan_brfft(X, jn[1]); y = q * X
            x = X = y = p = q = nothing; GC.gc(false); n += 1; stop[] && break
        end
    end
    CUDA.synchronize(); return n
end

function compare(ref, got)
    worst = 0.0; ndiff = 0; first = ""
    for t in eachindex(ref), l in sort(collect(keys(ref[t])))
        a = ref[t][l]; b = got[t][l]
        d = maximum(abs.(a .- b)) / maximum(abs.(a)); nd = count(a .!= b)
        nd > 0 && isempty(first) && (first = @sprintf("tf%d L%d (%d elements, rel %.2e)", t, l, nd, d))
        worst = max(worst, d); ndiff += nd
    end
    return (; worst, ndiff, first)
end

if RR_MAIN      # ---- the reproducer
meta = DDk.noise_meta(dir); m = meta.margin
sizes = unique([l == meta.levelmin ? meta.lev[l].tf_n : meta.lev[l].tf_n .+ 2m for l in meta.levelmin:meta.levelmax])
say("race_repro: ", dir, " modes ", join(modes, ","), " threads ", Threads.nthreads(), " ; CUDA ", CUDA.runtime_version(), " ; levels ", meta.levelmin, "..", meta.levelmax)
REF = Ref{Any}(nothing)
for (k, mode) in enumerate(modes)
    stop = Ref(false); task = nothing; t0 = time()
    if mode != "seq"
        f = mode == "ka" ? (() -> load_ka(stop)) : mode == "gc" ? (() -> load_gc(stop)) : mode == "fft" ? (() -> load_fft(stop, sizes)) : error("mode $mode")
        task = Threads.@spawn f(); sleep(2.0)          # the load starts first (the warm-up task was spawned before the convolution)
    end
    tc = time(); d = conv(); tc = time() - tc
    stop[] = true; nl = task === nothing ? 0 : fetch(task)
    if REF[] === nothing && mode == "seq"
        REF[] = d; say(@sprintf("run %d %-4s conv %.1f s : REFERENCE", k, mode, tc)); continue
    end
    if REF[] === nothing; say(@sprintf("run %d %-4s conv %.1f s (load rounds %d): no reference yet (put seq first)", k, mode, tc, nl)); continue; end
    c = compare(REF[], d)
    exr = Base.get_extension(StreamFFT, :StreamFFTCUDAExt)
    say(@sprintf("run %d %-4s [ordered CUFFT release %s, %d ordered releases] conv %.1f s, load rounds %d : %s  max rel %.3e, %d differing elements%s", k, mode, exr.CUFFT_SAFE_RELEASE[], exr.CUFFT_RELEASES[], tc, nl, c.ndiff == 0 ? "BIT-IDENTICAL" : "DIFFERS",
                 c.worst, c.ndiff, c.ndiff == 0 ? "" : " ; first: " * c.first))
    d = nothing; GC.gc(true)
end
end
