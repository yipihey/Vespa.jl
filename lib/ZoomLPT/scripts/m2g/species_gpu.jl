# Part B, GPU stage: the four first-order species fields dc, db, Gc, Gb of the R7 two-fluid pipeline (ZoomLPT.Species, scripts/species/species_ics.jl) computed with the MUSIC2-port machinery:
#   ONE PANPHASIA noise -> device convolution (musicconv.jl, tabs = the 4 CLASS species kernels, A_s normalisation, extended beyond CLASS' kmax with the run's own tf1.bin shape)
#   -> MUSIC coarsen/cut/normalize (music_conv_finish) -> per species: FAS MG solve of lap u = -f_s (6th-order, psi stop rule), psi_s = hybrid(f_s)/2^lmax + FD6(u) (box units), coarsen_density
#   -> psi_s per axis and level >= lamr0 (padded Poisson boxes, Float32) written to <outdir>/<species>_<axis>_L<level>.f32 for species_post.jl.
#   flock gpu.lock numactl --cpunodebind=6 --preferred=6 julia -t 8 --project=lib/ZoomLPT/scripts/p10 species_gpu.jl <noise dir (meta.txt, tf1.bin)> <total device budget GiB> <out dir> [lamr0=19]
using Printf, Statistics, KernelAbstractions, CUDA, FFTW, Panphasia
FFTW.set_num_threads(8)
include(joinpath(@__DIR__, "../../src/m2g_ic.jl")); using .M2GIC
include(joinpath(@__DIR__, "cuda_hooks.jl"))
import ZoomLPT; const ZL = ZoomLPT; const DD = ZL.DeepDisp; const SP = ZL.Species
include(joinpath(@__DIR__, "..", "p13b", "lin13.jl"))
const MG_ = M2GIC.M2GMG; const M = MG_.M2GStore; const P = Panphasia; const NB = 4
noisedir = ARGS[1]; TOT = parse(Float64, ARGS[2]) * 2^30; outdir = ARGS[3]; lamr0 = length(ARGS) >= 4 ? parse(Int, ARGS[4]) : 19
mkpath(outdir); be = CUDABackend(); Tm = Float64
NSPEC = parse(Int, get(ENV, "SPEC_GROUP", "4"))        # species convolved per noise pass (device memory: _conv_bytes grows with nT; DEEPDISP_CONV_GIB)
rows = Any[]; stores = Ref{Any}(nothing)
rss_hwm() = (for l in eachline("/proc/self/status"); startswith(l, "VmHWM") && return parse(Int, split(l)[2]) / 2^20; end; NaN)
function tmrec(f, name, be)
    KernelAbstractions.synchronize(be); ts = time(); r = f(); KernelAbstractions.synchronize(be); te = time()
    push!(rows, (; name, ts, te)); @printf("[stage] %-26s %8.2f s\n", name, te - ts); flush(stdout); return r
end
a0 = 1 / 201.0
bg, lt = load_lin13()
tf1 = DD.read_tf_table(joinpath(noisedir, "tf1.bin")); tfu1 = tf1.u0 + tf1.du * (tf1.n - 1)
RUN = (:dc, :db, :Gc, :Gb)
TABS = Dict(s => SP.kernel_table(lt, s, a0; u1=max(SP.KERNEL_U1, tfu1), ref=tf1) for s in RUN)
# sanity: f_c dc + f_b db = dm kernel vs the run's own tf1.bin (matter kernel); relative difference at a few k
fb = lt.bg.Ωb / (lt.bg.Ωb + lt.bg.Ωc); Tdm = SP.kernel_table(lt, :dm, a0; u1=max(SP.KERNEL_U1, tfu1), ref=tf1)
interp(tb, k) = (u = (log(k) - tb.u0) / tb.du; i0 = floor(Int, u); t = u - i0; exp((1 - t) * tb.lt[i0+1] + t * tb.lt[i0+2]))
for k in filter(k -> log(k) < tfu1 - 0.01, (0.05, 1.0, 100.0, 5000.0))
    @printf("kernel check k=%.3g: (fc dc + fb db)/dm %.8f   dm/tf1(MUSIC) %.8f\n", k, ((1 - fb) * interp(TABS[:dc], k) + fb * interp(TABS[:db], k)) / interp(Tdm, k), interp(Tdm, k) / interp(tf1, k))
end
println("== species_gpu ", noisedir, " budget ", TOT / 2^30, " GiB, group ", NSPEC)
FILEN = get(ENV, "SPEC_NOISE", "gpu") == "file"       # MUSIC's own noise_LXX.bin (small references with side-2 descriptors)
pm = FILEN ? nothing : P.music_meta(noisedir); pe = FILEN ? nothing : P.Engine(be)
noise = FILEN ? nothing : (l, np) -> (g = P.level_geom(pm, l); Tuple(g.n) == Tuple(np) || error("geom $l"); P.level_noise(pe, g; Tw=Float64, device_gib=16))
FH = Dict{Symbol,Any}(); meta = nothing
groups = [collect(RUN[i:min(i + NSPEC - 1, end)]) for i in 1:NSPEC:length(RUN)]
for grp in groups
    rc = tmrec("noise+conv " * join(grp, ","), be) do
        DD.music_conv(noisedir; backend=be, T=Float32, wait=false, noise, dc_fix=false, tabs=[TABS[s] for s in grp])
    end
    println("music_conv times: ", rc.times)
    global meta = rc.meta
    for (it, s) in enumerate(grp)
        FH[s] = tmrec("finish(host) $s", be) do; DD.music_conv_finish(meta, rc.data[it]); end
    end
    rc = nothing; GC.gc(); CUDA.reclaim()
end
lmin, lmax = meta.levelmin, meta.levelmax; Ls = lmin:lmax
geo = Dict(L => MG_.Geo(meta.lev[L].p_n, meta.lev[L].p_off) for L in Ls)
gL = geo[lmax]; Nh = maximum(gL.n) + 64; hy_bytes = Nh^3 * 4 + (Nh ÷ 2 + 1) * Nh^2 * 8 + Nh^3 * 4
slack = 2.0 * 2^30; budget_mg = Int(floor(TOT - slack)); budget_hy = Int(floor(TOT - slack - hy_bytes))
hk = CudaHooks(); store = M.Cache(hk, budget_mg); stores[] = store; M.reset_stats!(store)
mg = MG_.make_mg(be, Tm, lmin, lmax, geo; store)
bufs = M2GIC.psi_bufs(mg, geo, store)
mkh = () -> (M.drain!(store); store.budget = budget_hy; M.make_room!(store, 0); M.drain!(store); M2GIC.make_hybrid(be, Float32, maximum(gL.n)))
freeh = hy -> (CUDA.unsafe_free!(hy.cube); CUDA.unsafe_free!(hy.Fc); GC.gc(); CUDA.reclaim(); store.budget = budget_mg)
tstart = time(); cyc = Dict{Symbol,Any}()
for s in RUN
    tmrec("f -> host slots $s", be) do; for L in Ls; MG_.set_f!(mg, L, Tm.(FH[s][L])); end; end
    FH[s] = nothing; GC.gc()
    HIST = Any[]
    ns, out = tmrec("MG+psi $s", be) do
        M2GIC.run_psi_stream!(mg, geo, store, mkh, bufs; solve_kw=(; hist=HIST, syncf=be -> (st = CUDA.stream(); while !CUDA.isdone(st); end)), tm=(f, nm, be) -> f(), freehybrid=freeh)
    end
    cyc[s] = ns; @printf("  %s: MG cycles %d final dpsi %.3e\n", s, ns[1], ns[2])
    tmrec("dump psi $s", be) do
        for L in lamr0:lmax, c in 1:3
            A = M.host_get!(out[c], L); open(io -> write(io, A), joinpath(outdir, @sprintf("%s_%d_L%02d.f32", s, c - 1, L)), "w")
        end
    end
end
twall = time() - tstart
@printf("species MG+psi wall (4 species, excluding noise+conv) %.1f s ; total since start of conv %.1f s ; host RSS HWM %.1f GiB\n", twall, time() - rows[1].ts, rss_hwm())
println("STAGES_TSV"); for r in rows; @printf("%s\t%.3f\t%.3f\n", r.name, r.ts, r.te); end
open(joinpath(outdir, "meta.txt"), "w") do io; println(io, "lamr0 $lamr0\nlmax $lmax\nlmin $lmin"); end
println("===== DONE =====")
