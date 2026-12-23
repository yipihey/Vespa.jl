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
xvdir = joinpath(outdir, "xv"); mkpath(xvdir); get(ENV, "M2G_SPILL", "0") == "1" && (M2GST.SPILL[] = joinpath(outdir, "spill")); be = CUDABackend()
rows = Any[]
const PEAK = Ref(0); const PEAKON = Ref(true)
const ANONPK = Ref(0.0)
anon_gib() = (for l in eachline("/proc/self/status"); startswith(l, "RssAnon") && return parse(Int, split(l)[2]) / 2^20; end; NaN)
# profile sampler (step 5): every 50 ms the CUDA.jl pool, every 1 s anon/RSS, every 200 ms the NVML GPU utilisation; per-stage tables at the end (M2G_PROFILE=1 default)
const SAMP = Tuple{Float64,Float64,Float64,Float64,Float64}[]     # (t, pool GiB, util, anon GiB, rss GiB)
rss_gib() = (for l in eachline("/proc/self/status"); startswith(l, "VmRSS") && return parse(Int, split(l)[2]) / 2^20; end; NaN)
const NSPIN = Ref(0)
Threads.@spawn (k = 0; nvd = try; CUDA.NVML.Device(0); catch; nothing; end; ut = 0.0; an = 0.0; rs = 0.0;
    while PEAKON[]
        PEAK[] = max(PEAK[], CUDA.used_memory()); k += 1
        k % 4 == 0 && nvd !== nothing && (ut = try; CUDA.NVML.utilization_rates(nvd).compute; catch; ut; end)
        k % 20 == 0 && (an = anon_gib(); ANONPK[] = max(ANONPK[], an); rs = rss_gib())
        push!(SAMP, (time(), CUDA.used_memory() / 2^30, ut, an, rs)); sleep(0.05);
    end)
spin() = (NSPIN[] += 1; s = CUDA.stream(); while !CUDA.isdone(s); end)
rss_hwm() = (for l in eachline("/proc/self/status"); startswith(l, "VmHWM") && return parse(Int, split(l)[2]) / 2^20; end; NaN)
T00 = time(); TLAUNCH = parse(Float64, get(ENV, "M2G_T_LAUNCH", string(T00)))
LASTEND = Ref(T00); GAPS = Ref(0.0); SUB = Dict{String,Float64}()
function xfer()
    u = 0.0; d = 0.0
    (@isdefined CHLS) && for h in values(CHLS); u += h.bytes_up; d += h.bytes_down; end
    if (@isdefined cache) && cache !== nothing; u += get(cache.st, :h2d_bytes, 0); d += get(cache.st, :d2h_bytes, 0); end
    return (u, d)
end
function tm(f, name; sync::Bool=true)
    sync && KernelAbstractions.synchronize(be); ts = time(); gap = ts - LASTEND[]; GAPS[] += gap; x0 = xfer(); n0 = NSPIN[]; r = f(); sync && KernelAbstractions.synchronize(be); te = time(); LASTEND[] = te; x1 = xfer()
    push!(rows, (; name, t=te - ts, gap, t0=ts - T00, ts, te, up=x1[1] - x0[1], down=x1[2] - x0[2], nspin=NSPIN[] - n0)); @printf("[stage] %-30s %8.2f s  (+%.2f s unaccounted before; at t=%.1f; GPU pool used %.2f GiB)\n", name, te - ts, gap, ts - T00, (CUDA.total_memory() - CUDA.free_memory()) / 2^30); flush(stdout); r
end
sub(f, name) = (KernelAbstractions.synchronize(be); t0 = time(); r = f(); KernelAbstractions.synchronize(be); SUB[name] = get(SUB, name, 0.0) + time() - t0; r)
@printf("[startup] julia launch -> T00 (using/include/JIT of the modules): %.1f s\n", T00 - TLAUNCH)
# ---------------------------------------------------------------------------------------------------------------- kernels (MUSIC camb_file delta_matter / theta_matter) and cosmology
TFFILE = get(ENV, "M2G_TFFILE", "/zpool/nvme/data/tabel_scratch/music_gpu_port/l27/tf_inside_class.txt")
TABN = parse(Int, get(ENV, "M2G_TABN", string(1 << 20)))
tf1 = DD.read_tf_table(joinpath(noisedir, "tf1.bin")); tfu1 = tf1.u0 + tf1.du * (tf1.n - 1)
# step 5: M2G_SPECIES=1 = complete ICs: the four CLASS species solves dc, db, Gc, Gb (ONE noise pass, 4 kernels), DM x from w_c dc + w_b db and v from (c/h/vfact)(wc Gc + wb Gb) by linearity
# (as ic_all.jl M2G_DMTF=class), each with its own 2LPT term; first-order species potentials psi_s dumped to <out>/psi (tile format) for species_post.jl.  Default 0 = MUSIC file kernels Dt, Tt (DM only).
SPECIES = get(ENV, "M2G_SPECIES", "0") == "1"
RUN = SPECIES ? (:Gc, :Gb, :dc, :db) : (:Dt, :Tt)
if SPECIES; include(joinpath(@__DIR__, "..", "p13b", "lin13.jl")); global _bg13, lt = load_lin13(); end
const ah0 = 1 / 201.0; const hh0 = 0.67742; const cf0 = 299792.458 / hh0; const Om0 = 0.3099; const Ob0 = 0.048891054
psidir = joinpath(outdir, "psi"); SPECIES && mkpath(psidir)
mktab(s) = SPECIES ? SP.kernel_table(lt, s, ah0; n=TABN, u1=max(SP.KERNEL_U1, tfu1), ref=tf1) : s === :Dt ? SP.music_file_kernel(TFFILE, :delta_matter; n=TABN, u0=SP.KERNEL_U0, u1=max(SP.KERNEL_U1, tfu1)) : SP.music_file_kernel(TFFILE, :theta_matter; n=TABN, u0=SP.KERNEL_U0, u1=max(SP.KERNEL_U1, tfu1))
tm("setup: kernel tables"; sync=false) do; global TABS = Dict(s => mktab(s) for s in RUN); end
tm("setup: cosmology + vfact"; sync=false) do
global cosmo = MusicCosmo(Omega_m=0.3099, Omega_L=0.6900999999999999, H0=67.742, Omega_r=omega_r_music(h=0.67742, Tcmb=2.7255, N_ur=2.046, zero_radiation=false))
global vfact, _ = vfact_music(cosmo, 200.0)
end
@printf("== sp_ic %s mode %s H %d lsp %d B %d mixed %s vfact %.10f\n", noisedir, mode, H, lsp, B, MIXED, vfact)
tm("setup: panphasia engine") do; global pm = P.music_meta(noisedir); global pe = P.Engine(be); end
include(joinpath(@__DIR__, "sp_warm.jl"))
# ---- step 4i: checkpoints.  M2G_CKPT=<dir> (or M2G_RESUME_OUT=<dir>, which must exist): the converged first-order potentials (u1 all levels + finest f1; marker u1_<Dt|Tt>.done) and the
# final potentials/sources of x and v (combined u1 + w u2, finest source; marker c2_<d|v>.done) are written there with deterministic names; a restart skips every stage whose marker is
# valid (sizes checked).  Needs the chunked path (M2G_CHUNK=1).  Removed at the end unless M2G_KEEP_CKPT=1.  M2G_STOP_AFTER=u1|c2v exits after that checkpoint (kill-and-resume tests).
CKPT = get(ENV, "M2G_RESUME_OUT", get(ENV, "M2G_CKPT", "")); CKON = !isempty(CKPT)
CKON && !isempty(get(ENV, "M2G_RESUME_OUT", "")) && !isdir(CKPT) && error("M2G_RESUME_OUT=$CKPT does not exist")
CKON && get(ENV, "M2G_CHUNK", "0") != "1" && error("M2G_CKPT needs M2G_CHUNK=1")
CKON && mkpath(CKPT)
ck_path(n) = joinpath(CKPT, n * ".done")
function ck_mark(n, files)
    CKON || return
    open(ck_path(n), "w") do io; for f in files; println(io, f, " ", filesize(joinpath(CKPT, f))); end; end
end
function ck_valid(n)
    CKON && isfile(ck_path(n)) || return false
    for l in eachline(ck_path(n)); f, sz = split(l); (isfile(joinpath(CKPT, f)) && filesize(joinpath(CKPT, f)) == parse(Int, sz)) || return false; end
    return true
end
ck_rm(n, files) = (rm(ck_path(n); force=true); foreach(f -> rm(joinpath(CKPT, f); force=true), files))
ckbuf(T, dims...; name) = CKON ? M2GST.hostbuf(T, dims...; name, det=true, dir=CKPT) : M2GST.hostbuf(T, dims...; name)
OUT_OLD = get(ENV, "M2G_OUT_OLD", "0") == "1"      # pre-4i output stage (halo-2 MG chunk buffers, all outbuf levels resident)
NEEDDM = Dict("d" => !ck_valid("c2_d"), "v" => !ck_valid("c2_v"))        # DM components whose final potentials are not yet checkpointed
NEEDSP = Dict(s => SPECIES && !isfile(joinpath(psidir, "$s.done")) for s in RUN)            # species whose psi dump is not done
NEED = SPECIES ? Dict(s => (NEEDSP[s] || any(values(NEEDDM))) for s in RUN) : Dict(:Dt => NEEDDM["d"], :Tt => NEEDDM["v"])    # first-order potentials that are needed at all
NEED_SOLVE = Dict(s => NEED[s] && !ck_valid("u1_$s") for s in RUN)       # first-order solves still to do
NEED_CONV = any(values(NEED_SOLVE)); NEED_MG = any(values(NEED_SOLVE)) || (SPECIES ? any(values(NEEDDM)) : any(values(NEED))) || OUT_OLD      # OUT_OLD (the pre-4i output stage) needs the MG chunk levels
CKON && @printf("[ckpt] dir %s: need u1 solves %s, MG state %s, output only %s\n", CKPT, string([s for s in RUN if NEED_SOLVE[s]]), NEED_MG, !NEED_MG)
WARM = get(ENV, "M2G_WARM", "1") == "1" && NEED_CONV
tm("setup: spawn JIT warm-up"; sync=false) do; global WARMT = WARM ? Threads.@spawn((tw = time(); try; warm_conv(; be, pm, tabs=[TABS[s] for s in RUN]); catch e; @warn "warm_conv failed" exception = (e, catch_backtrace()); end; tc = time() - tw; try; warm_mg(; be); catch e; @warn "warm_mg failed" exception = (e, catch_backtrace()); end; (tc, time() - tw))) : nothing; end
noise_raw = (l, np) -> (g = P.level_geom(pm, l); Tuple(g.n) == Tuple(np) || error("geom $l"); P.level_noise(pe, g; Tw=Float64, device_gib=16))
# one-ahead noise pipeline: while the main task convolves level l, a helper task generates the noise of level l+1 (single producer: the PANPHASIA engine is never used concurrently);
# dependency-free (noise of a level does not depend on the convolution of the coarser one).  M2G_NOISE_AHEAD=0 restores the sequential behaviour.
const NQ = Dict{Int,Task}(); AHEAD = get(ENV, "M2G_NOISE_AHEAD", "1") == "1"
function noise(l, np)
    t = pop!(NQ, l, nothing)
    r = t === nothing ? noise_raw(l, np) : fetch(t)
    if AHEAD && (l + 1) <= (LB > 0 ? LB - 1 : lmax) && !haskey(NQ, l + 1)
        np1 = meta0.lev[l+1].tf_n .+ 2 * meta0.margin
        NQ[l+1] = Threads.@spawn (x = noise_raw(l + 1, Tuple(np1)); KernelAbstractions.synchronize(be); x)
    end
    return r
end
FH = Dict{Symbol,Any}(); FB = Dict{Symbol,Any}()
tm("setup: noise meta + geometry tables"; sync=false) do
global meta0 = DD.noise_meta(noisedir); global lmin = meta0.levelmin; global lmax = meta0.levelmax
global geoT = Dict(L => (meta0.lev[L].p_n, meta0.lev[L].p_off) for L in lmin:lmax)
global Ls = lmin:lmax
global geo = Dict(L => MG_.Geo(geoT[L][1], geoT[L][2]) for L in Ls)
end
# ---------------------------------------------------------------------------------------------------------------- geometry
slev = Dict{Int,M2GSP.SLev}()
# M2G_FULLFROM=<L0>: levels L0..lsp-1 are FULL tile levels (every tile of the box) instead of dense padded boxes: same unknowns as dense L<lsp, but the tile kernels (warp GS, fused restrict/fc) are ~10x
# faster than the dense wavefront GS (0.7 s per level visit at 382^3), so dense coarse levels (no sparse-truncation bulk offset) stop costing 4x the MG wall.  The lowest level lmin stays dense (periodic).
FULLFROM = parse(Int, get(ENV, "M2G_FULLFROM", "0"))
if mode == "full"
    for L in lsp:lmax; slev[L] = M2GSP.make_slev(geo[L].n, B, M2GSP.full_tiles(geo[L].n, B)); end
else
    tm("geometry (tile sets)"; sync=false) do
        D = build_D(ICS, noisedir, lmax, lsp, B, H; geo)
        for L in lsp:lmax; slev[L] = M2GSP.make_slev(geo[L].n, B, D[L]); end
    end
end
FULLFROM > 0 && for L in max(FULLFROM, first(Ls) + 1):lsp-1; slev[L] = M2GSP.make_slev(geo[L].n, B, M2GSP.full_tiles(geo[L].n, B)); end
global cellsD = 0; global cellsDense = 0
tm("setup: cell report"; sync=false) do
for L in Ls
    nd = prod(geo[L].n); cd = haskey(slev, L) ? length(slev[L].it) * B^3 : nd; global cellsD += cd; global cellsDense += nd
    @printf("  L%02d box %s  dense %.3e cells  %s %.3e cells (%d tiles + %d ghost)  fill %.3f\n", L, string(geo[L].n), nd, haskey(slev, L) ? "sparse" : "dense ", cd, haskey(slev, L) ? length(slev[L].it) : 0, haskey(slev, L) ? length(slev[L].gt) : 0, cd / nd)
end
@printf("cells total: dense %.3e  sparse-hybrid %.3e  (%.3fx)\n", cellsDense, cellsD, cellsDense / cellsD)
end
# ---------------------------------------------------------------------------------------------------------------- noise + convolution
# M2G_LB = first block-wise level (0: all levels dense as before); levels < LB: dense music_conv + finish; levels >= LB: M2GConv.blk_conv (patches S + 2 Hc) + level means
REUSE_FB = get(ENV, "M2G_REUSE_FB", ""); CHUNK = get(ENV, "M2G_CHUNK", "0") == "1"; NCHUNK = parse(Int, get(ENV, "M2G_NCHUNK", "1")); CHSET = CHUNK ? collect(lmax-NCHUNK+1:lmax) : Int[]; const CHLS = Dict{Int,Any}(); const M2G_TBMIN = 1500
CHT = parse(Int, get(ENV, "M2G_CHUNK_TILES", "30000"))
LB = parse(Int, get(ENV, "M2G_LB", "0")); CS = parse(Int, get(ENV, "M2G_CONV_S", "96")); CH = parse(Int, get(ENV, "M2G_CONV_H", "32"))
FREF = get(ENV, "M2G_FREF", "")      # dense f cache (f.jls) used as the reference of the f gate
FC = get(ENV, "M2G_FCACHE", "")
if get(ENV, "M2G_PROBE", "0") == "1"
    println("[probe] conv skipped")
elseif !NEED_CONV
    println("[ckpt] noise+conv skipped (all needed first-order potentials are checkpointed)")
elseif LB > 0
    DFROM = get(ENV, "M2G_DENSE_FROM", "")     # dense f cache standing in for the dense levels (identical data; saves the dense conv in sweeps)
    tm("noise+conv (dense L<LB + finish)") do
      if !isempty(DFROM)
        global FH = Serialization.deserialize(joinpath(DFROM, "f.jls")).FH
      else
        rc = DD.music_conv(noisedir; backend=be, T=Float32, wait=false, noise, dc_fix=false, tabs=[TABS[s] for s in RUN], lmax_conv=LB - 1)
        fres = Vector{Any}(undef, length(RUN)); dat_ = rc.data
        @sync for it in eachindex(RUN); Threads.@spawn (fres[it] = DD.music_conv_finish(rc.meta, dat_[it]; lmax_data=LB - 1)); end
        for (it, s) in enumerate(RUN); FH[s] = fres[it]; end
        println("[dense conv] ", join([@sprintf("%s %.1f s", k, v) for (k, v) in sort(collect(rc.times))], ", "))
        rc = nothing; GC.gc(); CUDA.reclaim()
      end
    end
    tm("noise+conv (block-wise L>=LB)") do
        parent = [(A = FH[s][LB-1]; d = KernelAbstractions.allocate(be, Float32, size(A)...); copyto!(d, Float32.(A)); d) for s in RUN]
        out, st = M2GConv.blk_conv(; backend=be, pm, meta=meta0, tabs=[TABS[s] for s in RUN], slev, lb=LB, lmax=(isempty(REUSE_FB) ? lmax : minimum(CHSET) - 1), S=CS, Hc=CH, parent, geo, hostlev=CHSET, hostalloc=(T, d...) -> (A = M2GST.hostbuf(T, d...; name="fb"); M2GST.tfill!(A, zero(T)); A))
        for (it, s) in enumerate(RUN)          # stage the block-wise levels on the host (F32 tile storage) until the MG state exists
            FB[s] = Dict(L => (ta isa Array ? ta : Array(ta.d)) for (L, ta) in out[it]); for (_, ta) in out[it]; ta isa Array || CUDA.unsafe_free!(ta.d); end
        end
        if !isempty(REUSE_FB)        # step 4h: the host-staged block-conv outputs of an earlier run (spill files fb_<n>.bin, n = (level index) * nT + table, written in that order)
            for (it, s) in enumerate(RUN), (q, L) in enumerate(CHSET)
                path = joinpath(REUSE_FB, "fb_$((q - 1) * length(RUN) + it).bin"); dims_ = (slev[L].B, slev[L].B, slev[L].B, M2GSP.ntiles(slev[L]))
                filesize(path) == prod(dims_) * 4 || error("reuse: $path has the wrong size")
                FB[s][L] = open(io -> Mmap.mmap(io, Array{Float32,4}, dims_; shared=true), path, "r+")
            end
            println("[blkconv] block-conv outputs of levels ", CHSET, " reused from ", REUSE_FB)
        end
        @printf("[blkconv] %d patches, noise %.1f s, conv+splice %.1f s\n", st["patches"], st["noise"], st["conv"])
        foreach(KernelAbstractions.unsafe_free!, parent)
    end
    GC.gc(); CUDA.reclaim()
elseif !isempty(FC) && isfile(joinpath(FC, "f.jls"))
    tm("load f cache") do
        c = Serialization.deserialize(joinpath(FC, "f.jls")); global FH = c.FH
    end
else
    tm("noise+conv") do
        rc = DD.music_conv(noisedir; backend=be, T=Float32, wait=false, noise, dc_fix=false, tabs=[TABS[s] for s in RUN])
        meta = rc.meta
        fres = Vector{Any}(undef, length(RUN)); dat_ = rc.data
        @sync for it in eachindex(RUN); Threads.@spawn (fres[it] = DD.music_conv_finish(meta, dat_[it])); end
        for (it, s) in enumerate(RUN); FH[s] = fres[it]; end
        rc = nothing; GC.gc(); CUDA.reclaim()
        if !isempty(FC); mkpath(FC); Serialization.serialize(joinpath(FC, "f.jls"), (; lmin, lmax, geo=geoT, FH)); end
    end
end
# ---------------------------------------------------------------------------------------------------------------- MG
NEED_MG && tm("warm-up join (JIT of conv + MG kernels, overlapped)") do
    if WARMT !== nothing; r = fetch(WARMT); @printf("[warm] conv kernels ready after %.1f s, MG kernels after %.1f s (from spawn)\n", r[1], r[2]); end
    GC.gc(); CUDA.reclaim()
end
CHL = nothing; HOOK = nothing
if NEED_MG
tm("setup: make_mgs") do
MIXED && error("sp_ic_st: streaming supports the plain Float64 MG only (M2G_MIXED=0)")
global CGIB = parse(Float64, get(ENV, "M2G_CACHE_GIB", "24"))
global hooks = M2GST.CudaHooks(); global cache = MS_.Cache(hooks, round(Int, CGIB * 2^30))
M2GST.SC[] = cache
global mg = M2GST.make_mgs_paged(be, cache, lmin, lmax, geo, slev; chunked=CHSET)
global CHL = nothing; global HOOK = nothing
if CHUNK
    TBT_ = parse(Int, get(ENV, "M2G_TB_TILES", "0")); nfin = length(slev[lmax].it)
    for L in CHSET
        sc_ = length(slev[L].it) / nfin; tbl = TBT_ > 0 ? max(M2G_TBMIN, round(Int, TBT_ * sc_)) : 0; cht = max(M2G_TBMIN, round(Int, CHT * sc_))
        CHLS[L] = M2GST.make_chunklevel(be, L, slev[L], L == lmax ? CHT : cht; kt=parse(Int, get(ENV, "M2G_HYB_S", "96")) ÷ B, tb_target=L == lmax ? TBT_ : tbl, tb_halo=parse(Int, get(ENV, "M2G_TB_HALO", M2GST.CELLRB[] ? string(M2GST.cellrb_plan(3).H) : "11")), par=get(CHLS, L - 1, nothing), off=geo[L].off, f32=(L == lmax && M2GST.F32F[]))
        h_ = CHLS[L]
        @printf("[chunk] L%d%s: %d halo-2 chunks, %d TB chunks (target %d tiles), max %d tiles/chunk (TB max %d), device buffers %.2f GiB + parent slabs %.2f GiB (%d tiles), host arrays %.1f GiB\n", L, L == lmax ? " (finest)" : "", length(h_.chunks), h_.tb === nothing ? 0 : length(h_.tb.chunks), L == lmax ? TBT_ : tbl, h_.nmax, h_.tb === nothing ? 0 : maximum(M2GST.ntile(t.ch) for t in h_.tb.chunks), M2GST.chunk_bytes(h_) / 2^30, M2GST.parent_bytes(h_) / 2^30, h_.pnmax, (3 * 8 + sizeof(h_.ft) + (h_.par === nothing ? 0 : 8)) * 4096 * h_.ntot / 2^30)
    end
    global CHL = CHLS[lmax]; global HOOK = M2GST.chunk_hook([CHLS[L] for L in CHSET])
end
M2GST.prepare_defect_ws!(mg, slev; chunked=CHSET, extra_nz=maximum((h_.pnmax * B^3 for h_ in values(CHLS) if h_.par !== nothing); init=0))
if get(ENV, "M2G_PROBE", "0") == "1"
    for L in sort(CHSET; rev=true)
        h_ = CHLS[L]; M2GST.alloc_bufs!(h_; wide=true); KernelAbstractions.synchronize(be)
        @printf("[probe] L%d wide buffers allocated: GPU used %.2f GiB, CUDA.jl pool %.2f GiB (%s)\n", L, (CUDA.total_memory() - CUDA.free_memory()) / 2^30, CUDA.used_memory() / 2^30, h_.lazy ? "lazy" : "eager")
        M2GST.free_bufs!(h_); M2GST.alloc_bufs!(h_); KernelAbstractions.synchronize(be)
        @printf("[probe] L%d TB buffers allocated: GPU used %.2f GiB, CUDA.jl pool %.2f GiB\n", L, (CUDA.total_memory() - CUDA.free_memory()) / 2^30, CUDA.used_memory() / 2^30)
        M2GST.free_bufs!(h_)
    end
    println("===== PROBE DONE ====="); exit(0)
end
global stubs = Dict{Int,Any}(L + 1 => M2GST.stub_ta(be, slev[L]) for L in Ls if haskey(slev, L))
for L in Ls; haskey(slev, L) || (stubs[L+1] = KernelAbstractions.zeros(be, Float32, 1, 1, 1)); end
global m32 = nothing
end
end
solver = ((m; syncf=nothing, tag="") -> M2GST.solve_st!(m, cache, stubs; hook=HOOK, syncf=be -> spin(), tag))
function load_f!(A, s)
  begin
    for L in Ls
      MS_.scoped(cache) do
        if haskey(CHLS, L)
            LB > 0 ? M2GST.tconv!(CHLS[L].f, FB[s][L]) : M2GST.set_dense!(CHLS[L].f, slev[L], A[L])
        elseif LB > 0 && L >= LB
            h = FB[s][L]; tmp = KernelAbstractions.allocate(be, Float32, size(h)...); copyto!(tmp, h); mg.f[L+1].d .= tmp; CUDA.unsafe_free!(tmp)
        elseif haskey(slev, L); M2GSP.set_ta!(mg.f[L+1], slev[L], Float64.(A[L]))
        else MG_.set_f!(mg, L, Float64.(A[L])); end
      end
    end
    if LB > 0
        CHUNK ? M2GST.restrict_f_chunk!(mg, CHL, lmax) : MS_.scoped(cache) do; M2GSP.restrict!(mg, mg.f[lmax+1], mg.f[lmax], geo[lmax]); end         # coarsen_density: the finest level's 8-means replace the cells under it in lmax-1
        for L in LB:lmax
          c = MS_.scoped(cache) do
            haskey(CHLS, L) ? M2GST.shift_chunk!(mg, CHLS[L], mg.f[L], geo[L].off, geo[L].n) : M2GConv.level_shift!(be, mg.f[L+1], slev[L], mg.f[L], geo[L].off, geo[L].n)
          end
            @printf("  [fshift] %s L%d mean-enforcement constant %.4e\n", s, L, c)
        end
        FB[s] = nothing
    end
  end
    if !isempty(FREF)
        ref = Serialization.deserialize(joinpath(FREF, "f.jls")).FH[s]
        for L in max(LB, lmin):lmax
            haskey(slev, L) || continue
            F = M2GSP.get_ta(mg.f[L+1], slev[L]); R = ref[L]; msk = .!isnan.(F)
            d = F[msk] .- R[msk]; rr = R[msk]; n = length(d)
            md = sum(d) / n; rms = sqrt(sum(abs2, rr) / n)
            @printf("  [fgate] %s L%d  cells %d  rms f %.4e  rms diff/rms %.3e  mean-removed %.3e  mean diff/rms %.3e\n", s, L, n, rms, sqrt(sum(abs2, d) / n) / rms, sqrt(sum(abs2, d .- md) / n) / rms, md / rms)
        end
    end
end
alloc_like(a, T) = a isa M2GSP.TA ? M2GSP.similar_ta(a, T) : KernelAbstractions.zeros(be, T, size(a)...)
alloc_lev(L, T) = haskey(slev, L) ? M2GSP.alloc_ta(be, T, slev[L]) : KernelAbstractions.zeros(be, T, MG_.dims(geo[L])...)
# first-order potentials are kept on the HOST (pinned-free plain arrays; 8 B/cell each) and uploaded level by level: GPU memory = MG state only
struct HL; h::Dict{Int,Any}; end
getlev(x::HL, L) = (cache === nothing || MS_.make_room!(cache, 8 * length(x.h[L])); a = alloc_lev(L, Float64); copyto!(vec(M2GSP.dat(a)), vec(x.h[L])); a)
putlev!(x::HL, L, a) = (x.h[L] = Array(M2GSP.dat(a)); nothing)
function keep_u(tag)
    u1 = HL(Dict(L => (haskey(CHLS, L) ? M2GST.tconv!(ckbuf(Float64, size(CHLS[L].u)...; name="u1_$(tag)_L$L"), CHLS[L].u) : copy(MS_.host_get!(mg.u, L + 1))) for L in Ls))
    f1 = CHUNK ? M2GST.tf32(CHL.f; name="f1_$tag", det=CKON, dir=CKON ? CKPT : "") : MS_.scoped(cache) do; (t = Float32.(M2GSP.dat(mg.f[lmax+1])); h = Array(t); CUDA.unsafe_free!(t); h); end       # the finest f is Float32 data: kept on the host in Float32
    if CKON       # step 4i checkpoint: u1 (chunk levels are the det-named files above) + the other levels + finest f1
        Serialization.serialize(joinpath(CKPT, "u1_$(tag)_lo.jls"), Dict(L => u1.h[L] for L in Ls if !haskey(CHLS, L)))
        ck_mark("u1_$tag", vcat(["u1_$(tag)_L$L.bin" for L in CHSET], ["f1_$tag.bin", "u1_$(tag)_lo.jls"]))
        @printf("[ckpt] u1 %s written to %s\n", tag, CKPT)
    end
    return u1, f1
end
ckdims(L) = (slev[L].B, slev[L].B, slev[L].B, length(slev[L].it) + length(slev[L].gt))
function load_u1(tag)
    lo = Serialization.deserialize(joinpath(CKPT, "u1_$(tag)_lo.jls"))
    u1 = HL(Dict(L => (L in CHSET ? M2GST.hostmap(Float64, ckdims(L)...; name="u1_$(tag)_L$L", dir=CKPT) : lo[L]) for L in Ls))
    return u1, M2GST.hostmap(Float32, ckdims(lmax)...; name="f1_$tag", dir=CKPT)
end
function load_c2(nm)
    lo = Serialization.deserialize(joinpath(CKPT, "uc_$(nm)_lo.jls"))
    return HL(Dict(L => (L in CHSET ? M2GST.hostmap(Float64, ckdims(L)...; name="uc_$(nm)_L$L", dir=CKPT) : lo[L]) for L in Ls)), M2GST.hostmap(Float32, ckdims(lmax)...; name="fvfin_$nm", dir=CKPT)
end
keep = Dict{Symbol,Any}()
M2GSP.PROF[] = get(ENV, "M2G_PROF", "0") == "1"
for s in RUN
    NEED[s] || continue
    if !NEED_SOLVE[s]; keep[s] = load_u1(string(s)); @printf("[ckpt] u1 %s loaded from %s (solve skipped)\n", s, CKPT); continue; end
    tm("f -> device $s") do; load_f!(FH[s], s); end; FH[s] = nothing; GC.gc()
    n1 = tm("MG u1 $s") do; solver(mg; syncf=be -> spin(), tag=string(s)); end
    @printf("  %s: MG cycles %d final dpsi %.3e\n", s, n1[1], n1[2])
    if get(ENV, "M2G_DEBUG_RES", "0") == "1"
        for L in (lmax, lmax - 1, lmax - 4, lmin + 1)
            haskey(slev, L) || continue
            u = mg.u[L+1]; f = mg.f[L+1]; r = alloc_like(u, Float64); g = geo[L]
            MG_.launch(M2GSP.k_resfield!, be, (g.n[3], g.n[2], g.n[1]), r, u, f, exp2(-2.0 * L))
            R = M2GSP.get_ta(r, slev[L]); F = M2GSP.get_ta(f, slev[L]); S = slev[L]
            msk = .!isnan.(R); rr = abs.(R[msk]); ff = abs.(F[msk])
            @printf("[dbg] L%d cells %d  rms res %.3e rms f %.3e max res %.3e\n", L, length(rr), sqrt(sum(abs2, rr) / length(rr)), sqrt(sum(abs2, ff) / length(ff)), maximum(rr))
            # distance (in tiles) to the boundary of D
            iset = Set(S.it); dist = Dict{NTuple{3,Int},Int}(); fr = NTuple{3,Int}[]
            for t in S.it
                for dz in -1:1, dy in -1:1, dx in -1:1
                    (t[1] + dx, t[2] + dy, t[3] + dz) in iset || (dist[t] = 1; push!(fr, t); @goto nx)
                end
                @label nx
            end
            while !isempty(fr)
                nf = NTuple{3,Int}[]
                for t in fr, dz in -1:1, dy in -1:1, dx in -1:1
                    q = (t[1] + dx, t[2] + dy, t[3] + dz); (q in iset && !haskey(dist, q)) && (dist[q] = dist[t] + 1; push!(nf, q))
                end
                fr = nf
            end
            sums = Dict{Int,Tuple{Float64,Int}}()
            for (sl, t) in enumerate(S.it)
                x0 = t[1] * B; y0 = t[2] * B; z0 = t[3] * B; dd = min(dist[t], 6)
                blk = view(R, z0+1:min(z0 + B, g.n[3]), y0+1:min(y0 + B, g.n[2]), x0+1:min(x0 + B, g.n[1]))
                a, nn = get(sums, dd, (0.0, 0)); sums[dd] = (a + sum(abs2, blk), nn + length(blk))
            end
            println("[dbg]   rms res by tile distance: ", join([@sprintf("d%d %.2e (%d)", k, sqrt(v[1] / v[2]), v[2]) for (k, v) in sort(collect(sums))], "  "))
            # location of the max
            ci = argmax(abs.(replace(R, NaN => 0.0))); println("[dbg]   max at (k,j,i)=", Tuple(ci) .- 1)
        end
        error("debug exit")
    end
    keep[s] = keep_u(s)
    get(ENV, "M2G_STOP_AFTER", "") == "u1first" && (println("[tb] ", join([@sprintf("%s %.1f s", k, v) for (k, v) in sort(collect(M2GST.TBT))], ", ")); for (L_, h_) in sort(collect(CHLS); by=first); @printf("[chunk-xfer] L%d up %.1f s %.1f GB, down %.1f s %.1f GB\n", L_, h_.t_up, h_.bytes_up / 1e9, h_.t_down, h_.bytes_down / 1e9); end; @printf("[cache] %s\n", join(["$k=$(round(v, digits=2))" for (k, v) in sort(collect(MS_.stats(cache)))], " ")); println("===== STOP u1first ====="); exit(0))
    if M2GSP.PROF[]
        println("[prof] kernel time by name for the solve of $s (sync after every launch):")
        for (k, v) in sort(collect(M2GSP.PROFT); by=x -> -x[2][1]); @printf("[prof]   %-16s %8.2f s %8d launches %8.1f us/launch\n", k, v[1], v[2], 1e6 * v[1] / v[2]); end
        empty!(M2GSP.PROFT)
        get(ENV, "M2G_PROF_EXIT", "1") == "1" && error("profile exit")
    end
end
# ---------------------------------------------------------------------------------------------------------------- DM (MUSIC x_from_delta branch: v from theta, x from delta, each with its own 2LPT term)
f2fin = nothing          # finest-level 2LPT source (the other levels live in mg.f only: saves 8 B/cell)
function lpt2!(uin, tag)
    tm("src2 $tag") do
        for L in Ls
            haskey(CHLS, L) && (M2GST.src2_chunk!(CHLS[L], uin.h[L], L); continue)
            MS_.scoped(cache) do
            g = geo[L]; M2GSP.zer!(mg.f[L+1])
            ul = getlev(uin, L)
            MG_.launch(M2GIC.k_src2!, be, (g.n[3], g.n[2], g.n[1]), mg.f[L+1], ul, (2.0^L)^2 / 144.0)
            KernelAbstractions.synchronize(be); CUDA.unsafe_free!(M2GSP.dat(ul))
            end
        end
        for L in lmax:-1:lmin+1; haskey(CHLS, L) ? M2GST.restrict_f_chunk!(mg, CHLS[L], L) : MS_.scoped(cache) do; M2GSP.restrict!(mg, mg.f[L+1], mg.f[L], geo[L]); end; end
        m = MS_.scoped(cache) do; M2GSP.level_mean(mg.f[lmin+1], geo[lmin]); end
        for L in Ls; haskey(CHLS, L) ? M2GST.subc_chunk!(CHLS[L], m) : MS_.scoped(cache) do; M2GSP.sub_const!(be, mg.f[L+1], geo[L], m); end; end
        global f2fin = CHUNK ? M2GST.tf32(CHL.f; name="f2fin_$tag") : MS_.scoped(cache) do; (t = Float32.(M2GSP.dat(mg.f[lmax+1])); h = Array(t); CUDA.unsafe_free!(t); h); end
    end
    n = tm("MG u2 $tag") do; solver(mg; syncf=be -> spin(), tag="u2" * tag); end
    @printf("  u2(%s): MG cycles %d final dpsi %.3e\n", tag, n[1], n[2])
    return n
end
get(ENV, "M2G_STOP_AFTER", "") == "u1" && (println("===== STOP_AFTER u1 ====="); exit(0))
fin = geo[lmax]
if haskey(slev, lmax)
    ts = slev[lmax].it; lo = ntuple(a -> minimum(t[a] for t in ts) * B, 3); hi = ntuple(a -> min(maximum(t[a] for t in ts) * B + B, fin.n[a]), 3)
else lo = (0, 0, 0); hi = fin.n; end
nbb = ntuple(a -> hi[a] - lo[a], 3)
@printf("hybrid bbox of the finest level: lo %s n %s  (dense %s)\n", string(lo), string(nbb), string(fin.n))
hy = nothing
HYBMODE = get(ENV, "M2G_HYB", "blk"); HS = parse(Int, get(ENV, "M2G_HYB_S", "96")); HH = parse(Int, get(ENV, "M2G_HYB_H", "16"))
mkhy() = (global hy; hy === nothing && (hy = M2GIC.make_hybrid(be, Float32, (HYBMODE == "blk" && haskey(slev, lmax)) ? HS + 2HH : maximum(nbb))); hy)
xvd = xvdir

"tile-format level dump (<name>.tiles): Int64 header (magic, B, ni, nx, ny, nz, 0, 0), Int32 (3, ni) tile coords (x, y, z), then Float32 (B, B, B, ni) cells in (z, y, x) order = TA slot order"
function dump_level(path, a, L)
    g = geo[L]
    if a isa M2GSP.TA
        s = slev[L]; ni = length(s.it)
        tc = Int32[t[q] for q in 1:3, t in s.it]
        open(replace(path, ".f32" => ".tiles"), "w") do io
            write(io, Int64[0x4d32475449, s.B, ni, g.n[1], g.n[2], g.n[3], 0, 0]); write(io, tc)
            write(io, Array(view(a.d, :, :, :, 1:ni)))
        end
    else
        dims = (g.n[3] + 2NB, g.n[2] + 2NB, g.n[1] + 2NB)
        open(io -> write(io, Array(a)), path, "w")
    end
end
function out_comp_chunk_old!(nm, c, u1c, ffin_h, scale)
    h = sub(mkhy, "out: make_hybrid")
    sub("out: getlev+fd6 (levels)") do
        for L in lmin:lmax-1
            M2GSP.zer!(outbuf[L]); ul = getlev(u1c, L); M2GSP.fd6_sp!(be, outbuf[L], ul, geo[L], L, c; scale); KernelAbstractions.synchronize(be); CUDA.unsafe_free!(M2GSP.dat(ul))
        end
    end
    sub("out: finest (chunked hybrid+fd6+restrict+write)") do
        s = slev[lmax]; ni = length(s.it); g = geo[lmax]; tc = Int32[t[q] for q in 1:3, t in s.it]
        open(joinpath(xvd, @sprintf("%s_%d_L%02d.tiles", nm, c, lmax)), "w") do io
            write(io, Int64[0x4d32475449, s.B, ni, g.n[1], g.n[2], g.n[3], 0, 0]); write(io, tc)
            M2GST.out_finest!(CHL, h, c, u1c.h[lmax], ffin_h, outbuf[lmax-1], lmax, g.off, scale, HS, HH, io)
        end
    end
    sub("out: restrict+mean") do
        m = M2GSP.level_mean(outbuf[lmin], geo[lmin]); M2GSP.sub_const!(be, outbuf[lmin], geo[lmin], m)
    end
    tdump = @elapsed sub("out: dump (D2H + mmap write)") do; for L in lamr0:lmax-1; dump_level(joinpath(xvd, @sprintf("%s_%d_L%02d.f32", nm, c, L)), outbuf[L], L); end; end
    tdumps[1] += tdump
end
const OUTPLAN = Ref{Any}(nothing)
function out_comp_chunk!(nm, c, u1c, ffin_h, scale)
    OUT_OLD && return out_comp_chunk_old!(nm, c, u1c, ffin_h, scale)
    h = sub(mkhy, "out: make_hybrid")
    function dump_if(L, a); L >= lamr0 && (td = @elapsed sub("out: dump (D2H + mmap write)") do; dump_level(joinpath(xvd, @sprintf("%s_%d_L%02d.f32", nm, c, L)), a, L); end; tdumps[1] += td); end
    sub("out: getlev+fd6 (levels)") do
        for L in lmin:lmax-2          # transient output levels: fd6, (mean at lmin), dump, free
            ob = alloc_lev(L, Float32); ul = getlev(u1c, L); M2GSP.fd6_sp!(be, ob, ul, geo[L], L, c; scale); KernelAbstractions.synchronize(be); CUDA.unsafe_free!(M2GSP.dat(ul))
            L == lmin && (m = M2GSP.level_mean(ob, geo[lmin]); M2GSP.sub_const!(be, ob, geo[lmin], m))
            dump_if(L, ob); CUDA.unsafe_free!(M2GSP.dat(ob))
        end
        L = lmax - 1; M2GSP.zer!(outbuf[L]); ul = getlev(u1c, L); M2GSP.fd6_sp!(be, outbuf[L], ul, geo[L], L, c; scale); KernelAbstractions.synchronize(be); CUDA.unsafe_free!(M2GSP.dat(ul))
        L == lmin && (m = M2GSP.level_mean(outbuf[L], geo[lmin]); M2GSP.sub_const!(be, outbuf[L], geo[lmin], m))
    end
    CUDA.reclaim()
    sub("out: finest (sized chunks: hybrid+fd6+restrict+write)") do
        s = slev[lmax]; ni = length(s.it); g = geo[lmax]; tc = Int32[t[q] for q in 1:3, t in s.it]
        if OUTPLAN[] === nothing
            avail = M2GST.pool_limit_bytes() - CUDA.used_memory() - round(Int, parse(Float64, get(ENV, "M2G_OUT_MARGIN_GIB", "3")) * 2^30)
            avail > 0 || error("output stage: no pool memory left ($(CUDA.used_memory() / 2^30) GiB used of $(M2GST.pool_limit_bytes() / 2^30) GiB)")
            OUTPLAN[], nm_ = M2GST.out_plan(be, s, HS ÷ B, avail)
            @printf("[out] finest output: %d slabs (halo 1), max %d tiles = %.2f GiB of %.2f GiB free pool\n", length(OUTPLAN[]), nm_, nm_ * 4096 * 16 / 2^30, avail / 2^30)
        end
        open(joinpath(xvd, @sprintf("%s_%d_L%02d.tiles", nm, c, lmax)), "w") do io
            write(io, Int64[0x4d32475449, s.B, ni, g.n[1], g.n[2], g.n[3], 0, 0]); write(io, tc)
            M2GST.out_finest_sized!(be, s, h, c, u1c.h[lmax], ffin_h, outbuf[lmax-1], lmax, g.off, scale, HS, HH, io; avail=0, chunks=OUTPLAN[])
        end
    end
    CUDA.reclaim()
    dump_if(lmax - 1, outbuf[lmax-1])
end
function out_comp!(nm, c, u1c, ffin_h, scale)
    CHUNK && return out_comp_chunk!(nm, c, u1c, ffin_h, scale)
    ffin = alloc_lev(lmax, Float32); copyto!(M2GSP.dat(ffin), ffin_h)
    h = sub(mkhy, "out: make_hybrid")
    o = outbuf[lmax]
    sub("out: hybrid FFT") do
        if HYBMODE == "blk" && haskey(slev, lmax); M2GSP.hybrid_blk!(h, o, ffin, slev[lmax], c; S=HS, Hh=HH)
        else M2GSP.hybrid_sp!(h, o, ffin, lo, nbb, c); end
    end
    M2GSP.scale_all!(be, o, 1.0 / 2.0^lmax)
    sub("out: getlev+fd6 (finest)") do; ul = getlev(u1c, lmax); M2GSP.fd6_sp!(be, o, ul, geo[lmax], lmax, c; scale); KernelAbstractions.synchronize(be); CUDA.unsafe_free!(M2GSP.dat(ul)); end
    sub("out: getlev+fd6 (levels)") do
        for L in lmin:lmax-1
            M2GSP.zer!(outbuf[L]); ul = getlev(u1c, L); M2GSP.fd6_sp!(be, outbuf[L], ul, geo[L], L, c; scale); KernelAbstractions.synchronize(be); CUDA.unsafe_free!(M2GSP.dat(ul))
        end
    end
    sub("out: restrict+mean") do
        M2GSP.restrict!(mgb, outbuf[lmax], outbuf[lmax-1], geo[lmax])
        m = M2GSP.level_mean(outbuf[lmin], geo[lmin]); M2GSP.sub_const!(be, outbuf[lmin], geo[lmin], m)
    end
    KernelAbstractions.synchronize(be); CUDA.unsafe_free!(M2GSP.dat(ffin))
    tdump = @elapsed sub("out: dump (D2H + mmap write)") do; for L in lamr0:lmax; dump_level(joinpath(xvd, @sprintf("%s_%d_L%02d.f32", nm, c, L)), outbuf[L], L); end; end
    tdumps[1] += tdump
end
tdumps = [0.0]
"u1 += w u2 (all levels, host), finest source f1 + w f2 -> Float32 host array.  With checkpointing the result is written to new det-named files (u1 stays valid), else in place as before; returns (u, fvfin)"
function combine_host!(u1, f1, f2, w, nm)
    tm("combine $nm") do
        uc = CKON ? Dict{Int,Any}() : u1.h
        for L in Ls
            a = haskey(CHLS, L) ? CHLS[L].u : MS_.host_get!(mg.u, L + 1); h = u1.h[L]
            o = !CKON ? h : (haskey(CHLS, L) ? ckbuf(Float64, size(h)...; name="uc_$(nm)_L$L") : similar(h))
            Threads.@threads for i in eachindex(h); @inbounds o[i] = h[i] + a[i] * w; end
            CKON && (uc[L] = o)
        end
        fa = CHUNK ? ckbuf(Float32, size(f1)...; name="fvfin_$nm") : similar(f1); Threads.@threads for i in eachindex(f1); @inbounds fa[i] = Float32(Float64(f1[i]) + Float64(f2[i]) * w); end
        if CKON
            Serialization.serialize(joinpath(CKPT, "uc_$(nm)_lo.jls"), Dict(L => uc[L] for L in Ls if !haskey(CHLS, L)))
            ck_mark("c2_$nm", vcat(["uc_$(nm)_L$L.bin" for L in CHSET], ["fvfin_$nm.bin", "uc_$(nm)_lo.jls"]))
            @printf("[ckpt] final potentials of %s written to %s\n", nm, CKPT)
            get(ENV, "M2G_KEEP_CKPT", "0") == "1" || SPECIES || (s_ = nm == "v" ? "Tt" : "Dt"; ck_rm("u1_$s_", vcat(["u1_$(s_)_L$L.bin" for L in CHSET], ["f1_$s_.bin", "u1_$(s_)_lo.jls"])))
        end
        (CKON ? HL(uc) : u1, fa)
    end
end
function component(nm, s, tag, w)
    if !NEED[s]; r = load_c2(nm); @printf("[ckpt] final potentials of %s loaded from %s (src2, u2 solve, combine skipped)\n", nm, CKPT); return r; end
    u1, f1 = keep[s]
    lpt2!(u1, tag)
    return combine_host!(u1, f1, f2fin, w, nm)
end
# species mode: DM first-order potentials by linearity from the species solutions (host arrays; the finest source likewise)
function comb2!(o, a, b, ca::Float64, cb::Float64)       # type-stable two-term combination, threaded over contiguous chunks (the first version used a Vector{Any} of sources: 45 s at L27)
    n = length(o); nt = Threads.nthreads(); cs = cld(n, 8nt)
    Threads.@threads for t in 1:cld(n, cs)
        r = (t-1)*cs+1:min(t*cs, n); @inbounds @simd for i in r; o[i] = ca * a[i] + cb * b[i]; end
    end
    return o
end
function comb2f!(o, a, b, ca::Float64, cb::Float64)
    n = length(o); nt = Threads.nthreads(); cs = cld(n, 8nt)
    Threads.@threads for t in 1:cld(n, cs)
        r = (t-1)*cs+1:min(t*cs, n); @inbounds @simd for i in r; o[i] = Float32(ca * Float64(a[i]) + cb * Float64(b[i])); end
    end
    return o
end
function lincomb(nm, parts)       # parts = [(coef, species), (coef, species)]
    tm("DM u1 = comb $nm") do
        (ca, sa), (cb, sb) = parts; ka = keep[sa]; kb = keep[sb]
        u1 = HL(Dict(L => (L in CHSET ? ckbuf(Float64, size(ka[1].h[L])...; name="cmb_$(nm)_L$L") : similar(ka[1].h[L])) for L in Ls))
        for L in Ls; comb2!(u1.h[L], ka[1].h[L], kb[1].h[L], ca, cb); end
        f1 = CHUNK ? ckbuf(Float32, size(ka[2])...; name="cmbf_$nm") : similar(ka[2])
        comb2f!(f1, ka[2], kb[2], ca, cb)
        (u1, f1)
    end
end
function component_sp(nm, tag, w, parts)
    if !NEEDDM[nm]; r = load_c2(nm); @printf("[ckpt] final potentials of %s loaded from %s (src2, u2 solve, combine skipped)\n", nm, CKPT); return r; end
    u1, f1 = lincomb(nm, parts)
    lpt2!(u1, tag)
    return combine_host!(u1, f1, f2fin, w, nm)
end
if SPECIES
    wbx = lt.bg.Ωb / (lt.bg.Ωb + lt.bg.Ωc); wcx = 1 - wbx       # CLASS d_tot weights (cdm + baryons only) of the density transfer; the velocity weights are (Om - Ob)/Om, Ob/Om (MUSIC theta_matter)
    al_ = cf0 / vfact * (Om0 - Ob0) / Om0; be_ = cf0 / vfact * Ob0 / Om0
    u1v, fvfin_v = component_sp("v", "v", 6.0 / 7.0, [(al_, :Gc), (be_, :Gb)])
    get(ENV, "M2G_STOP_AFTER", "") == "c2v" && (println("===== STOP_AFTER c2v ====="); exit(0))
    u1x, fvfin_x = component_sp("d", "x", 3.0 / 7.0, [(wcx, :dc), (wbx, :db)])
else
u1v, fvfin_v = component("v", :Tt, "v", 6.0 / 7.0)
get(ENV, "M2G_STOP_AFTER", "") == "c2v" && (println("===== STOP_AFTER c2v ====="); exit(0))
u1x, fvfin_x = component("d", :Dt, "x", 3.0 / 7.0)
end
# the MG state is no longer needed: free it before the output stage (u1 hierarchies live on the host)
tm("free MG state") do
    if NEED_MG
        M2GST.release!(cache); empty!(M2GSP.DEFSH); global mg = nothing; global m32 = nothing; global cache = nothing; global f2fin = nothing
    else
        global cache = nothing
    end
    for sl in values(slev); empty!(sl.ex); sl.cl = nothing; end       # cached device lists (GS warp lists, ghost/face lists)
    OUT_OLD || foreach(M2GST.release_chunk_caches!, values(CHLS))     # step 4i: the lists of the MG chunks/TB visits (GiBs at L30)
    empty!(M2GSP.DENSE_WL); empty!(M2GSP.DEFWS); empty!(M2GSP.DEFSH)
    GC.gc(); CUDA.reclaim()
end
mgb = (backend=be,)
# one component at a time (4 B/cell).  Step 4i: only level lmax-1 stays resident (it receives the restricted finest level); the lower levels are computed, dumped and freed one by one
tm("setup: outbuf") do; global outbuf = Dict(L => alloc_lev(L, Float32) for L in Ls if !(CHUNK && L == lmax) && (OUT_OLD || !CHUNK || L == lmax - 1)); end
@printf("[out] pool after outbuf %.2f GiB (limit %.2f GiB)\n", CUDA.used_memory() / 2^30, M2GST.pool_limit_bytes() / 2^30)
tm("hybrid+FD+coarsen v (all comps, excl dump)") do; for c in 0:2; out_comp!("v", c, u1v, fvfin_v, vfact); end; end
tm("hybrid+FD+coarsen d (all comps, excl dump)") do; for c in 0:2; out_comp!("x", c, u1x, fvfin_x, 1.0); end; end
if SPECIES
    open(joinpath(psidir, "meta.txt"), "w") do io; println(io, "lamr0 $lamr0\nlmax $lmax\nlmin $lmin"); end
    global xvd = psidir
    tm("hybrid+FD+coarsen species psi (4 x 3 comps, incl dump)") do
        for s in RUN
            NEEDSP[s] || continue
            u1s, f1s = keep[s]
            for c in 0:2; out_comp!(string(s), c, u1s, f1s, 1.0); end
            open(joinpath(psidir, "$s.done"), "w") do io; println(io, "ok"); end
        end
    end
    global xvd = xvdir
end
@printf("dump time (in the two stages above): %.1f s\n", tdumps[1])
for (L_, h_) in sort(collect(CHLS); by=first); @printf("[chunk-xfer] L%d up %.1f s %.1f GB, down %.1f s %.1f GB\n", L_, h_.t_up, h_.bytes_up / 1e9, h_.t_down, h_.bytes_down / 1e9); end
if CHUNK && CHL !== nothing; println("[tb] ", join([@sprintf("%s %.1f s", k, v) for (k, v) in sort(collect(M2GST.TBT))], ", ")); @printf("[chunk-xfer] up %.1f s %.1f GB, down %.1f s %.1f GB\n", CHL.t_up, CHL.bytes_up / 1e9, CHL.t_down, CHL.bytes_down / 1e9); end
@printf("GPU stages done; pool used %.2f GiB; wall %.1f s\n", (CUDA.total_memory() - CUDA.free_memory()) / 2^30, time() - T00)
open(joinpath(xvdir, "DONE"), "w") do io; println(io, "x v dumped"); end
println("STAGES_TSV"); for r in rows; @printf("%s\t%.3f\t(gap before %.2f)\n", r.name, r.t, r.gap); end
println("PROFILE_TABLE  stage | wall s | GPU util % (NVML mean) | chunk+cache H2D GB | D2H GB | spin syncs | peak CUDA pool GiB | peak anon GiB | RSS at end GiB")
for r in rows
    ss = filter(x -> r.ts <= x[1] <= r.te, SAMP); isempty(ss) && continue
    @printf("PROF %-52s %8.1f %6.1f %8.1f %8.1f %6d %6.2f %7.1f %7.1f\n", r.name, r.t, sum(x[3] for x in ss) / length(ss) * 100, r.up / 1e9, r.down / 1e9, r.nspin, maximum(x[2] for x in ss), maximum(x[4] for x in ss), ss[end][5])
end
tt_ = time() - T00; ssall = filter(x -> x[1] >= T00, SAMP)
@printf("PROF TOTAL wall %.1f s  GPU util mean %.1f %%  peak pool %.2f GiB  peak anon %.1f GiB\n", tt_, 100 * sum(x[3] for x in ssall) / max(length(ssall), 1), maximum(x[2] for x in ssall), maximum(x[4] for x in ssall))
@printf("sum of stages %.1f s, sum of inter-stage gaps %.1f s, tail after last stage %.1f s\n", sum(r.t for r in rows), GAPS[], time() - LASTEND[])
println("SUBSTAGES (inside the out/hybrid stages)"); for (k, v) in sort(collect(SUB)); @printf("%-34s %8.2f s\n", k, v); end
PEAKON[] = false
@printf("sp_ic total %.1f s; host RSS HWM %.1f GiB (anon peak %.1f GiB, sampled 1 s); GPU pool now %.2f GiB; CUDA.jl pool peak (sampled 50 ms) %.2f GiB\n", time() - T00, rss_hwm(), ANONPK[], (CUDA.total_memory() - CUDA.free_memory()) / 2^30, PEAK[] / 2^30)
isdir(joinpath(outdir, "spill")) && rm(joinpath(outdir, "spill"); recursive=true)
CKON && get(ENV, "M2G_KEEP_CKPT", "0") != "1" && rm(CKPT; recursive=true)
println("===== DONE =====")
