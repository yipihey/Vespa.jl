# Step 4b driver: DM x, v (MUSIC delta_matter / theta_matter, as ic_all.jl ONLYG) with block-sparse fine levels.
#   julia -t 8 --project=../p10 sp_ic.jl <noise dir> <out dir> <full|mask> <H cells> <lsp: first sparse level> [lamr0=19]
# full: sparse levels tiled over the whole dense box (machinery check, stage A);  mask: tiles of the tier cells + coarsened finer set, dilated by H (stage B).
# Environment: M2G_MIXED (default 1), M2G_ICYML (ics layout for the tier masks, default the L27 production layout), M2G_B (tile edge, 16).
using Printf, Statistics, Random, KernelAbstractions, CUDA, FFTW, Panphasia, Mmap, Serialization, SHA
FFTW.set_num_threads(8)
include(joinpath(@__DIR__, "../../src/m2g_ic.jl")); using .M2GIC
include(joinpath(@__DIR__, "../../src/m2g_sparse.jl")); using .M2GSP
include(joinpath(@__DIR__, "../../src/m2g_cosmo.jl")); using .M2GCosmo
include(joinpath(@__DIR__, "../../src/m2g_stream.jl")); using .M2GST
const MS_ = M2GST.MS
import ZoomLPT; const ZL = ZoomLPT; const DD = ZL.DeepDisp; const SP = ZL.Species
include(joinpath(@__DIR__, "../../src/m2g_spconv.jl")); using .M2GConv
using HDF5: attributes
include(joinpath(@__DIR__, "sp_tiles.jl"))
const MG_ = M2GIC.M2GMG; const P = Panphasia; const NB = 4
noisedir = ARGS[1]; outdir = ARGS[2]; mode = ARGS[3]; H = parse(Int, ARGS[4]); lsp = parse(Int, ARGS[5]); lamr0 = length(ARGS) >= 6 ? parse(Int, ARGS[6]) : 19
B = parse(Int, get(ENV, "M2G_B", "16")); MIXED = get(ENV, "M2G_MIXED", "1") == "1"
ICS = get(ENV, "M2G_ICYML", "/zpool/nvme/data/tabel_scratch/deepzoom/gas/maskic/l27/ics.h5")
xvdir = joinpath(outdir, "xv"); mkpath(xvdir); be = CUDABackend()
rows = Any[]
spin() = (s = CUDA.stream(); while !CUDA.isdone(s); end)
rss_hwm() = (for l in eachline("/proc/self/status"); startswith(l, "VmHWM") && return parse(Int, split(l)[2]) / 2^20; end; NaN)
T00 = time(); TLAUNCH = parse(Float64, get(ENV, "M2G_T_LAUNCH", string(T00)))
LASTEND = Ref(T00); GAPS = Ref(0.0); SUB = Dict{String,Float64}()
function tm(f, name; sync::Bool=true)
    sync && KernelAbstractions.synchronize(be); ts = time(); gap = ts - LASTEND[]; GAPS[] += gap; r = f(); sync && KernelAbstractions.synchronize(be); te = time(); LASTEND[] = te
    push!(rows, (; name, t=te - ts, gap, t0=ts - T00)); @printf("[stage] %-30s %8.2f s  (+%.2f s unaccounted before; at t=%.1f; GPU pool used %.2f GiB)\n", name, te - ts, gap, ts - T00, (CUDA.total_memory() - CUDA.free_memory()) / 2^30); flush(stdout); r
end
sub(f, name) = (KernelAbstractions.synchronize(be); t0 = time(); r = f(); KernelAbstractions.synchronize(be); SUB[name] = get(SUB, name, 0.0) + time() - t0; r)
@printf("[startup] julia launch -> T00 (using/include/JIT of the modules): %.1f s\n", T00 - TLAUNCH)
# ---------------------------------------------------------------------------------------------------------------- kernels (MUSIC camb_file delta_matter / theta_matter) and cosmology
TFFILE = get(ENV, "M2G_TFFILE", "/zpool/nvme/data/tabel_scratch/music_gpu_port/l27/tf_inside_class.txt")
TABN = parse(Int, get(ENV, "M2G_TABN", string(1 << 20)))
tf1 = DD.read_tf_table(joinpath(noisedir, "tf1.bin")); tfu1 = tf1.u0 + tf1.du * (tf1.n - 1)
RUN = (:Dt, :Tt)
mktab(s) = s === :Dt ? SP.music_file_kernel(TFFILE, :delta_matter; n=TABN, u0=SP.KERNEL_U0, u1=max(SP.KERNEL_U1, tfu1)) : SP.music_file_kernel(TFFILE, :theta_matter; n=TABN, u0=SP.KERNEL_U0, u1=max(SP.KERNEL_U1, tfu1))
tm("setup: kernel tables"; sync=false) do; global TABS = Dict(s => mktab(s) for s in RUN); end
tm("setup: cosmology + vfact"; sync=false) do
global cosmo = MusicCosmo(Omega_m=0.3099, Omega_L=0.6900999999999999, H0=67.742, Omega_r=omega_r_music(h=0.67742, Tcmb=2.7255, N_ur=2.046, zero_radiation=false))
global vfact, _ = vfact_music(cosmo, 200.0)
end
@printf("== sp_ic %s mode %s H %d lsp %d B %d mixed %s vfact %.10f\n", noisedir, mode, H, lsp, B, MIXED, vfact)
tm("setup: panphasia engine") do; global pm = P.music_meta(noisedir); global pe = P.Engine(be); end
include(joinpath(@__DIR__, "sp_warm.jl"))
t0 = time(); warm_conv(; be, pm, tabs=[TABS[s] for s in RUN]); @printf("[jit] warm_conv %.1f s\n", time() - t0)
t0 = time(); warm_conv(; be, pm, tabs=[TABS[s] for s in RUN]); @printf("[jit] warm_conv (2nd) %.1f s\n", time() - t0)
t0 = time(); warm_mg(; be); @printf("[jit] warm_mg %.1f s\n", time() - t0)
println("===== DONE =====")
