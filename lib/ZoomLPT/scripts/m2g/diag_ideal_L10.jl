# DIAGNOSTIC: the IDEAL level-10 field: the whole periodic 1024^3 box of the level-10 PANPHASIA noise convolved with the same kernel (no splice, no padding); dumped on the TF box of a reference padding.
#   flock gpu.lock numactl ... julia -t 8 --project=lib/ZoomLPT/scripts/p10 diag_ideal_L10.jl <noise dir (meta of the box to dump, e.g. np124)> <budget GiB> <out dir (gets meta.txt copy + stages/{y,y0}_L10.f32)> [level=10]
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
LV = length(ARGS) >= 4 ? parse(Int, ARGS[4]) : 10
stgdir = joinpath(outdir, "stages"); mkpath(stgdir); cp(joinpath(noisedir, "meta.txt"), joinpath(outdir, "meta.txt"); force=true)
mm = DD.noise_meta(noisedir); Lbox = mm.boxlength; nfull = 2^LV; T = Float32
desc = P.Descriptor(pm.descriptor)
g = P.level_geom(desc, LV; levelmin=pm.levelmin, levelmin_final=pm.levelmin_final, ileft=(0, 0, 0), n=(nfull, nfull, nfull), margin=0, shift=pm.shift)
h = P.level_noise(pe, g; Tw=NTW, device_gib=16, timer=ntimer)
w = DD.KAWork(be, T); jn = (nfull, nfull, nfull)
x = DD._dev(w, T.(h)); h = nothing; X = KernelAbstractions.allocate(be, Complex{T}, jn[1] ÷ 2 + 1, jn[2], jn[3]); pf = DD.plan_rfft(x); DD.mul!(X, pf, x); CUDA.unsafe_free!(x)
Y = similar(X); pb = DD.plan_brfft(Y, jn[1]); lx = ntuple(d -> nfull / 2.0^LV * Lbox, 3); kfac = 2π / lx[1]
fftnorm = (2π)^1.5 / sqrt(lx[1] * lx[2] * lx[3]) / sqrt(Float64(nfull)^3); tb = TABS[:Dt]; dlt = DD._dev(w, tb.lt)
DD._launch!(DD._conv_k!, be, size(X), Y, X, jn..., kfac, fftnorm, dlt, tb.u0, tb.du, tb.n); CUDA.unsafe_free!(X)
y = KernelAbstractions.allocate(be, T, jn...); DD.mul!(y, pb, Y); CUDA.unsafe_free!(Y)
yh = Array(y)      # Julia (z, y, x); MUSIC abs index i (any axis) <-> array index i mod nfull + 1
lv = mm.lev[LV]; a = lv.tf_abs; n = lv.tf_n
I = (3, 2, 1) |> t -> ntuple(q -> mod.(a[t[q]] .+ (0:n[t[q]]-1), nfull) .+ 1, 3)
sub = yh[I[1], I[2], I[3]]
open(io -> write(io, sub), joinpath(stgdir, @sprintf("y_L%02d.f32", LV)), "w"); open(io -> write(io, sub), joinpath(stgdir, @sprintf("y0_L%02d.f32", LV)), "w")
open(joinpath(outdir, "DONE"), "w") do io; println(io, "ideal L$LV dumped"); end
println("ideal L$LV: box $nfull^3, dumped TF box $n at abs $a ; rms $(sqrt(sum(abs2, Float64.(sub)) / length(sub)))  ===== DONE =====")
