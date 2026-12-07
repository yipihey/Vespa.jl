# DIAGNOSTIC (no production change): stage-by-stage dumps of the GPU port for ONE padding, to localise the padding dependence.
#   stages (T = Float32 as in ic_all): noise_L (white noise), y0_L (convolved, before the Fourier splice), y_L (after splice; = music_conv data), f_L (after coarsen/cut/normalise = f fed to MG, Poisson grid), u1_L (MG solution, Float64, 4 ghosts)
#   flock gpu.lock numactl --cpunodebind=6 --preferred=6 julia -t 8 --project=lib/ZoomLPT/scripts/p10 diag_pad_stages.jl <noise dir> <budget GiB> <out dir>
#   -> MUSIC 2LPT source, ONE more solve (u2), hybrid + FD6 outputs x = grad(u1 - 3/7 u2), v = vfact grad(u1 + 6/7 u2).
# psi_s (box units, padded level boxes) for dc, db, Gc, Gb are dumped for species_post.jl, x/v for ics_write.jl (same file formats as species_gpu.jl / l27_stream.jl).
#   env: M2G_MIXED=1 (default; 0 = Float64 V-cycles), M2G_TABN (kernel table nodes, default 2^20), SPEC_GROUP, M2G_RAD=1
#   flock gpu.lock numactl --cpunodebind=6 --preferred=6 julia -t 8 --project=lib/ZoomLPT/scripts/p10 ic_all.jl <noise dir> <total device budget GiB> <out dir> [lamr0=19]
using Printf, Statistics, KernelAbstractions, CUDA, FFTW, Panphasia
FFTW.set_num_threads(8)
include(joinpath(@__DIR__, "../../src/m2g_ic.jl")); using .M2GIC
include(joinpath(@__DIR__, "../../src/m2g_cosmo.jl")); using .M2GCosmo
include(joinpath(@__DIR__, "cuda_hooks.jl"))
import ZoomLPT; const ZL = ZoomLPT; const DD = ZL.DeepDisp; const SP = ZL.Species
include(joinpath(@__DIR__, "..", "p13b", "lin13.jl"))
const MG_ = M2GIC.M2GMG; const M = MG_.M2GStore; const P = Panphasia; const NB = 4
noisedir = ARGS[1]; TOT = parse(Float64, ARGS[2]) * 2^30; outdir = ARGS[3]; lamr0 = length(ARGS) >= 4 ? parse(Int, ARGS[4]) : 19
XDELTA = get(ENV, "M2G_XFROM", "delta") == "delta"      # DM displacement from the DENSITY transfer (dc, db), velocity from the VELOCITY transfer (Gc, Gb); M2G_XFROM=theta: MUSIC's single-field 2LPT branch (x and v both from theta)
MIXED = get(ENV, "M2G_MIXED", "1") == "1"; TABN = parse(Int, get(ENV, "M2G_TABN", string(1 << 20)))
FINE = get(ENV, "M2G_COVERED", "mg") == "fine" ? lamr0 : 0       # covered cells = 8-mean of the finest covering level, done on the device (dumps are then read with cmode mg)
xvdir = joinpath(outdir, "xv"); psidir = joinpath(outdir, "psi"); mkpath(xvdir); mkpath(psidir); be = CUDABackend()
rows = Any[]; stores = Ref{Any}(nothing)
rss_hwm() = (for l in eachline("/proc/self/status"); startswith(l, "VmHWM") && return parse(Int, split(l)[2]) / 2^20; end; NaN)
spin() = (s = CUDA.stream(); while !CUDA.isdone(s); end)
function tmrec(f, name, be)
    KernelAbstractions.synchronize(be); st = stores[]; b0 = st === nothing ? nothing : copy(st.st); ts = time(); r = f(); KernelAbstractions.synchronize(be); te = time()
    d(k) = st === nothing ? 0.0 : st.st[k] - b0[k]
    push!(rows, (; name, ts, te)); @printf("[stage] %-26s %8.2f s  H2D %6.2f GB  D2H %6.2f GB\n", name, te - ts, d(:h2d_bytes) / 1e9, d(:d2h_bytes) / 1e9); flush(stdout); return r
end
T00 = time()
DBG = get(ENV, "M2G_DBG", "0") == "1"
# ---------------------------------------------------------------------------------------------------------------- kernels (A_s normalisation, CLASS species)
a0 = 1 / 201.0; h = 0.67742; cf = 299792.458 / h; Om = 0.3099; Ob = 0.048891054; wc = (Om - Ob) / Om; wb = Ob / Om
bg, lt = load_lin13()
tf1 = DD.read_tf_table(joinpath(noisedir, "tf1.bin")); tfu1 = tf1.u0 + tf1.du * (tf1.n - 1)
DMDIRECT = get(ENV, "M2G_DMDIRECT", "0") == "1"       # DM u1 by its own solve of the combined f (the validated reference path) instead of the linear combination of the species u
# DM transfer functions (XDELTA): M2G_DMTF=music (default) = MUSIC's own camb_file kernels delta_matter / theta_matter (file spline, SP.music_file_kernel; validated 1e-14 vs MUSIC's kern_0/kern_3 dumps) for the DM x and v;
# M2G_DMTF=class = linear combinations of the CLASS species solutions (differs from MUSIC's spline interpolation by 1.8e-4 rms, 5e-4 max in k = 0.1-1 h/Mpc).  M2G_TFFILE = the camb_file.
DMTF = XDELTA ? get(ENV, "M2G_DMTF", "music") : "class"
TFFILE = get(ENV, "M2G_TFFILE", "/zpool/nvme/data/tabel_scratch/music_gpu_port/l27/tf_inside_class.txt")
ONLYDM = get(ENV, "M2G_ONLYG", "0") == "1"       # DM only (no species): music -> (Dt, Tt); class -> (Gc, Gb)
RUN = (:Dt,)
mktab(s) = s === :Dt ? SP.music_file_kernel(TFFILE, :delta_matter; n=TABN, u0=SP.KERNEL_U0, u1=max(SP.KERNEL_U1, tfu1)) : s === :Tt ? SP.music_file_kernel(TFFILE, :theta_matter; n=TABN, u0=SP.KERNEL_U0, u1=max(SP.KERNEL_U1, tfu1)) :
    SP.kernel_table(lt, s, a0; n=TABN, u1=max(SP.KERNEL_U1, tfu1), ref=tf1)
TABS = Dict(s => mktab(s) for s in RUN)
RAD = get(ENV, "M2G_RAD", "1") == "1"
cosmo = MusicCosmo(Omega_m=0.3099, Omega_L=0.6900999999999999, H0=67.742, Omega_r=omega_r_music(h=0.67742, Tcmb=2.7255, N_ur=2.046, zero_radiation=!RAD))
vfact, _ = vfact_music(cosmo, 200.0)
@printf("== ic_all %s budget %.1f GiB  mixed=%s  tabn=%d  vfact %.10f  w_c %.8f w_b %.8f\n", noisedir, TOT / 2^30, MIXED, TABN, vfact, wc, wb)
pm = P.music_meta(noisedir); pe = P.Engine(be)
NTW = get(ENV, "M2G_NOISE_TW", "64") == "32" ? Float32 : Float64      # PANPHASIA FFT working precision (the cell evaluation stays Float64); 32 = faster, gated vs 64 by the species/DM comparison
ntimer = Dict{String,Float64}()
stgdir = joinpath(outdir, "stages"); mkpath(stgdir)
wf32(name, A) = open(io -> write(io, Float32.(A)), joinpath(stgdir, name), "w")
wf64(name, A) = open(io -> write(io, Float64.(A)), joinpath(stgdir, name), "w")
mm = DD.noise_meta(noisedir); Lbox = mm.boxlength; marg = mm.margin
function noise(l, np)
    g = P.level_geom(pm, l); Tuple(g.n) == Tuple(np) || error("geom $l")
    h = P.level_noise(pe, g; Tw=NTW, device_gib=16, timer=ntimer)
    # stage dumps: noise and the convolved field BEFORE the splice (same arithmetic as music_conv's in-core path, dc_fix = false), interior (margin m) of the padded patch
    lv = mm.lev[l]; w = DD.KAWork(be, Float32); T = Float32; jn = (np[3], np[2], np[1])
    x = DD._dev(w, T.(h)); X = KernelAbstractions.allocate(be, Complex{T}, jn[1] ÷ 2 + 1, jn[2], jn[3]); pf = DD.plan_rfft(x); DD.mul!(X, pf, x)
    Y = similar(X); pb = DD.plan_brfft(Y, jn[1]); lx = ntuple(d -> np[d] / 2.0^l * Lbox, 3); kfac = 2π / lx[1]
    fftnorm = (2π)^1.5 / sqrt(lx[1] * lx[2] * lx[3]) / sqrt(Float64(np[1]) * np[2] * np[3])
    dcmode = Float64(real(Array(view(X, 1:1, 1:1, 1:1))[1])); tb = TABS[:Dt]; dlt = DD._dev(w, tb.lt)
    DD._launch!(DD._conv_k!, be, size(X), Y, X, jn..., kfac, fftnorm, dlt, tb.u0, tb.du, tb.n)
    y = similar(x); DD.mul!(y, pb, Y)
    DD._launch!(DD._dcadd_k!, be, size(y), y, dcmode * fftnorm / (Float64(np[1]) * np[2] * np[3]), jn[2], jn[1], 2 * (jn[1] ÷ 2 + 1), np[1] * np[2] * np[3])
    m = l == mm.levelmin ? 0 : marg; ti = lv.tf_n
    I = (m+1:m+ti[3], m+1:m+ti[2], m+1:m+ti[1])
    wf32(@sprintf("noise_L%02d.f32", l), Array(x)[I...]); wf32(@sprintf("y0_L%02d.f32", l), Array(y)[I...])
    for A in (x, X, Y, y); KernelAbstractions.synchronize(be); CUDA.unsafe_free!(A); end
    return h
end
FH = Dict{Symbol,Any}(); meta = nothing
tmrec("noise+conv", be) do
    rc = DD.music_conv(noisedir; backend=be, T=Float32, wait=false, noise, dc_fix=false, tabs=[TABS[s] for s in RUN])
    global meta = rc.meta; mc = meta; dat = rc.data
    for l in mc.levelmin:mc.levelmax; wf32(@sprintf("y_L%02d.f32", l), dat[1][l]); end
    FH[:Dt] = DD.music_conv_finish(mc, dat[1])
    rc = nothing; GC.gc(); CUDA.reclaim()
end
lmin, lmax = meta.levelmin, meta.levelmax; Ls = lmin:lmax
for L in Ls; wf32(@sprintf("f_L%02d.f32", L), FH[:Dt][L]); end
geo = Dict(L => MG_.Geo(meta.lev[L].p_n, meta.lev[L].p_off) for L in Ls)
open(joinpath(psidir, "meta.txt"), "w") do io; println(io, "lamr0 $lamr0\nlmax $lmax\nlmin $lmin"); end
gL = geo[lmax]; Nh = maximum(gL.n) + 64; hy_bytes = Nh^3 * 4 + (Nh ÷ 2 + 1) * Nh^2 * 8 + Nh^3 * 4
slack = 2.0 * 2^30; budget_mg = Int(floor(TOT - slack)); budget_hy = Int(floor(TOT - slack - hy_bytes))
hk = CudaHooks(); store = M.Cache(hk, budget_mg); stores[] = store; M.reset_stats!(store)
mg = MG_.make_mg(be, Float64, lmin, lmax, geo; store)
m32 = MIXED ? MG_.make_mg(be, Float32, lmin, lmax, geo; store) : nothing
solver = MIXED ? ((m; kw...) -> MG_.solve_mixed!(m, m32; kw...)) : ((m; kw...) -> MG_.solve!(m; kw...))
dvL = NTuple{3,Int}[MG_.dims(mg.geo[L+1]) for L in 1:lmax]; dv1 = NTuple{3,Int}[MG_.dims(mg.geo[lmax+1])]
outb = [M.LevelVec(store, Symbol(:psi_out, c), Float32, dvL) for c in 1:3]
keepu = Dict(s => (M.LevelVec(store, Symbol(:keep_u, s), Float64, dvL), M.LevelVec(store, Symbol(:keep_f, s), Float64, dv1)) for s in (XDELTA ? (DMTF == "music" ? RUN : (:dc, :db, :Gc, :Gb)) : (:Gc, :Gb)))
shared = M2GIC.psi_bufs(mg, geo, store; out=outb)
bufs = Dict(s => (haskey(keepu, s) ? (; u1=keepu[s][1], f1fin=keepu[s][2], out=outb) : shared) for s in RUN)
mkh = () -> (M.drain!(store); store.budget = budget_hy; M.make_room!(store, 0); M.drain!(store); M2GIC.make_hybrid(be, Float32, maximum(gL.n)))
freeh = hy -> (CUDA.unsafe_free!(hy.cube); CUDA.unsafe_free!(hy.Fc); GC.gc(); CUDA.reclaim(); store.budget = budget_mg)
# ---------------------------------------------------------------------------------------------------------------- stages
sc(f) = M.scoped(f, store)
function do_species(s)
    auxdm = s in (:Dt, :Tt)       # DM-only kernels: u1 and f only (no psi output / dump)
    tmrec("f -> slots $s", be) do; for L in Ls; MG_.set_f!(mg, L, Float64.(FH[s][L])); end; end
    (DMDIRECT && s in (:Gc, :Gb)) || (FH[s] = nothing); GC.gc()
    ns, out = tmrec("MG+psi $s", be) do
        M2GIC.run_psi_stream!(mg, geo, store, mkh, bufs[s]; solve_kw=(; syncf=be -> spin()), tm=(f, nm, be) -> f(), freehybrid=freeh, solver, fine_to=FINE, psi=!auxdm)
    end
    @printf("  %s: MG cycles %d final dpsi %.3e\n", s, ns[1], ns[2])
    auxdm && return
    tmrec("dump psi $s", be) do
        for L in lamr0:lmax, c in 1:3
            A = M.host_get!(out[c], L); open(io -> write(io, A), joinpath(psidir, @sprintf("%s_%d_L%02d.f32", s, c - 1, L)), "w")
        end
    end
    open(joinpath(psidir, "$(s).done"), "w") do io; println(io, "ok"); end          # species_post.jl gathers this species while the GPU continues
end
do_species(:Dt)
for L in Ls; A = M.host_get!(keepu[:Dt][1], L); wf64(@sprintf("u1_L%02d.f64", L), A); end
open(joinpath(outdir, "DONE"), "w") do io; println(io, "stages dumped"); end
println("===== DONE =====")
