# P17 / IC-fast (docs/zoomlpt/reports/IC_fast.md): prepare16.jl with the fast IC pipeline as the default (IC_FAST=1); IC_FAST=0 is prepare16 unchanged.
#   fast path: MUSIC2-deep-fast (music2-deep-fast) in density_only mode; the OUTSIDE run truncated at the level where exp(-(k/k_c)^6) is resolved (levelmax_density = lcut,
#   P17_LCUT or outside_lcut()), its finer levels prolonged (order 8); DeepDisp on the device (DeepDisp.deepdisp_provider_ka: KernelAbstractions kernels, Float32 fields,
#   Float64 fit/sums/frame); 2 chains instead of 3 (tiered_sources_law_fast: the unfiltered order-2 chain gives the unity growth component); no source caches by default
#   (P17_CACHE=1 to write them); per-stage and per-level timings in driver.log and timing.toml.
#   env as prepare16 plus: IC_FAST (1), P17_LCUT (auto), P17_MUSIC_EXE (the music2-deep-fast build), P17_CACHE (0), P17_PADMODE (global|perlevel, default global), P17_INSIDE_MUSIC / P17_OUTSIDE_MUSIC
#   (reuse an existing music directory with ic.hdf5, e.g. for validation against P16)
# P16: prepare15.jl at particle level P16_LEVEL (default 26, 1.85 Msun) with the smallest allowed fine region R_f = P13_RF_KPC (2.6 R_L), J = P13_NTIERS (6), table valid past z_end.
# (P15 part 2: prepare14.jl for a LARGER fine region (R_f = P13_RF_KPC, 1.30 x the P13c/P14 value), everything else as P14 (R_T = 27.6 R_L from z_end = 15, 5 tiers, table D domain from D(a_start), law to z = 8, table valid to z = 10).
# New stage P13_STAGE=music: only the two MUSIC runs (inside, outside; CPU, cached by layout fingerprint) so that they can run while the GPU is busy; the later P13_STAGE=all reuses them.
#   P13_ZEND=15 P13_RF_KPC=59.08 P13_NTIERS=5 P13_RT_RL=33 P14_ZRUN=10 P14_ZLAW=8 JULIA_CUDA_HARD_MEMORY_LIMIT=20GiB julia -t 16 --project=lib/ZoomLPT/scripts/p10 prepare15.jl <workdir> <target.toml>
# P14 part A/B: re-generate the P13c outside table (same MUSIC runs, same cached DeepDisp sources, same layout and particles) with
#  (a) the table's D domain starting EXACTLY at D(a_start) (P13c used 0.97 D0, where the law is clamped: a kink in alm(D) that the Chebyshev interpolant turns into +-4e-4 wiggles of the l = 1 force near a_start),
#  (b) the growth law extended to P14_ZLAW (default 8) so the run can go to P14_ZRUN (default 10); the layout (R_T from z_end = P13_ZEND = 15, tiers, particles) is the P13c one,
#  (c) logging of the inside/outside zone-N mean displacements (the filtered-vs-unfiltered frame question).
# env: P13_ZEND=15 P13_RF_KPC=45.44510674286004 P13_NTIERS=5 P13_RT_RL=33 (the P13c settings), P14_ZRUN (10), P14_ZLAW (8), P14_DSTART (1.0), P14_NT (32)
# P13c task 3: preparation of the zoom ICs for the SELECTED 3-sigma 1e6 Msun target (target13c.toml), all-matter DM-only law, z_start = 200.  Adapted from p13b/prepare13.jl; changes:
#  - R_f from P13_RF_KPC (1.2 max(3 R_L, p99 of the predicted infall |q|)); R_T from the LAST downward crossing of y(r) = D_eff(k = 2.5/r, z_end) dbar(<r) through tau (the profile is non-monotonic), D_eff at the scale
#    of the sphere, not at the fine-grid Nyquist; the first crossing and the Nyquist-D variants are logged.
# Based on p12/prepare_p12.jl: MUSIC2-deep inside + outside (camb_file from the CLASS delta_m(z = 200), outside x exp(-(k/k_c)^6)), GPU DeepDisp (StreamFFT) for all levels, spherical tiers,
# the all-matter rank-2 ODE law (CLASS radiation-aware E(a), theta-based velocities), nested table, hybrid particles.
#   JULIA_CUDA_HARD_MEMORY_LIMIT=20GiB julia -t 16 --project=lib/ZoomLPT/scripts/p10 prepare13.jl <workdir> <placeholder_target.toml>
# env: P13_ZEND (17.5), P13_RF_RL (3), P13_RT_FACTOR (1.25), P13_LEVELMIN (9), P13_NTIERS, P13_STAGE (music|rtau|all)
using ZoomLPT, CUDA, StreamFFT, FFTW, HDF5, TOML, Printf, Statistics, LinearAlgebra, DelimitedFiles, Serialization, SHA
const ZL = ZoomLPT; const DD = ZL.DeepDisp
include(joinpath(@__DIR__, "..", "p13b", "common13.jl")); include(joinpath(@__DIR__, "..", "p13b", "lin13.jl")); include(joinpath(@__DIR__, "..", "p12", "tiered.jl"))
include(joinpath(@__DIR__, "..", "icfast", "fastsrc.jl"))
# R7 (ic-l29): P17_BLOCKLOCAL=1 -> dense DeepDisp up to level P17_BL_BASE (default 22), block-local psi1/psi2 above (blocklocal.jl), outside chains cut at the same level (prolonged); default OFF = unchanged
const BLOCKLOCAL = get(ENV, "P17_BLOCKLOCAL", "0") == "1"; const BL_BASE = parse(Int, get(ENV, "P17_BL_BASE", "22"))
if BLOCKLOCAL; include(joinpath(@__DIR__, "..", "mask", "blocklocal.jl")); using .BlockLocal; const BL = BlockLocal; end
const FAST = get(ENV, "IC_FAST", "1") == "1"; const GEO = FAST && get(ENV, "P17_GEO", "1") == "1";   # IC-fast 2: shared tier geometry + device gather (P17_GEO=0: round-1 tiered_sources)
  const CACHE = get(ENV, "P17_CACHE", FAST ? "0" : "1") == "1"; const PADMODE = get(ENV, "P17_PADMODE", "global")
# Panphasia GPU (docs/zoomlpt/reports/Panphasia_GPU.md): P17_NOISE_GEN = gpu: MUSIC only writes meta.txt + the kernel tables ([setup] noise_external), the
# PANPHASIA white noise of every level is generated on the device by lib/Panphasia (cells bit-identical to MUSIC's, FFT build = MUSIC to round-off) straight into
# the device convolution, never written to disk;  = music (default): MUSIC's noise dump as in IC-fast 2-4.  The gpu path needs the music2-deep-fast build with
# noise_external (icfast/build-music2-pan, default for gpu).
const NOISE_GEN = get(ENV, "P17_NOISE_GEN", "music")
const MUSIC_FAST_EXE = get(ENV, "P17_MUSIC_EXE", NOISE_GEN == "gpu" ? "/zpool/nvme/data/tabel_scratch/icfast/build-music2-pan/MUSIC" :
                                                  "/zpool/nvme/data/tabel_scratch/icfast/build-music2-aocl/MUSIC")     # music2-deep-fast, tools/vespa/build_icfast2.sh (one FFTW, RPATH); round 1: icfast/build-music
NOISE_GEN == "gpu" && @eval using Panphasia
const PAN_TIMES = Dict{String,Float64}()
"""the Panphasia device generator for music_conv (`noise(l, np)`).  Storage per level: the three half-spectra on the device if they fit next to the
convolution's carried coarse grids (2 TFs x the previous padded patch, Float64) and ~6 GB of slab work within P17_PAN_DEV_GIB (default 38), else two
(the independent field in a second sweep, same bits), else host memory (pinned, staged through the device; P17_PAN_NSPEC = 3 or 2 there)"""
function panphasia_noise(dn)
    meta = Panphasia.music_meta(dn); eng = Panphasia.Engine(CUDABackend(); bm32=get(ENV, "P17_PAN_BM32", "0") == "1"); devgib = parse(Float64, get(ENV, "P17_PAN_DEV_GIB", "38"))
    hostns = parse(Int, get(ENV, "P17_PAN_NSPEC", "3"))
    return function (l, np)
        g = Panphasia.level_geom(meta, l); g.n == Tuple(np) || error("Panphasia: level $l patch $(g.n) != music_conv's $np")
        lp = l - 1; npp = l == meta.levelmin ? 0.0 : prod(Float64.(lp == meta.levelmin ? meta.lev[lp].tf_n : meta.lev[lp].tf_n .+ 2 * meta.margin))
        room = devgib * 2^30 - 2 * 8 * npp - 6e9
        st, ns = Panphasia._hostbytes(g.n[1], 3) <= room ? (:device, 3) : Panphasia._hostbytes(g.n[1], 2) <= room ? (:device, 2) : (:host, hostns)
        t0 = time(); R = Panphasia.level_noise(eng, g; storage=st, nspec=ns, timer=PAN_TIMES, Ts=PAN_TS)
        lg(@sprintf("  Panphasia L%02d %d^3 (%s, %d spectra, %s): %.1f s", l, g.n[1], st, ns, PAN_TS, time() - t0))
        return R
    end
end
# IC-fast 5: storage precision of the PANPHASIA spectra (P17_PAN_TS = 32 (default; T. Abel: "F32 is plenty for noise") or 64 = round 4)
const PAN_TS = get(ENV, "P17_PAN_TS", "32") == "64" ? Float64 : Float32
# IC-fast 5: the spectrum hand-off (P17_PAN_FUSED = 1, default with P17_NOISE_GEN = gpu): music_conv gets PANPHASIA's spectrum N(k) instead of the noise
#   in-core levels: the device half spectrum (3 / 2 spectra on the device as above) or, when the spectra do not fit, the noise array (host spectra, PAN_TS);
#   out-of-core levels: the blocked host spectra (PAN_TS, P17_PAN_NSPEC_FUSED = 2 default) filled into the convolution's Path B pencils on the device;
#   the convolution's output spectra overwrite the noise spectra block by block (no noise array, no forward FFT, no separate Path B spectrum).
const PAN_FUSED = get(ENV, "P17_PAN_FUSED", "1") == "1"
function panphasia_spec(dn)
    meta = Panphasia.music_meta(dn); eng = Panphasia.Engine(CUDABackend(); bm32=get(ENV, "P17_PAN_BM32", "0") == "1"); devgib = parse(Float64, get(ENV, "P17_PAN_DEV_GIB", "38"))
    hostns = parse(Int, get(ENV, "P17_PAN_NSPEC", "3")); fns = parse(Int, get(ENV, "P17_PAN_NSPEC_FUSED", "2"))
    geom(l, np) = (g = Panphasia.level_geom(meta, l); g.n == Tuple(np) || error("Panphasia: level $l patch $(g.n) != music_conv's $np"); g)
    incore = function (l, np)
        g = geom(l, np)
        lp = l - 1; npp = l == meta.levelmin ? 0.0 : prod(Float64.(lp == meta.levelmin ? meta.lev[lp].tf_n : meta.lev[lp].tf_n .+ 2 * meta.margin))
        room = devgib * 2^30 - 2 * 8 * npp - 6e9
        t0 = time()
        ns = Panphasia._hostbytes(g.n[1], 3) <= room ? 3 : Panphasia._hostbytes(g.n[1], 2) <= room ? 2 : 0
        R = ns > 0 ? Panphasia.level_spectrum(eng, g; nspec=ns, timer=PAN_TIMES) : Panphasia.level_noise(eng, g; storage=:host, nspec=hostns, timer=PAN_TIMES, Ts=PAN_TS)
        lg(@sprintf("  Panphasia L%02d %d^3 (%s): %.1f s", l, g.n[1], ns > 0 ? "device spectrum hand-off, $ns spectra" : "host, noise array", time() - t0))
        return R
    end
    blocked = function (l, np, c)
        g = geom(l, np); t0 = time()
        bs = Panphasia.level_spectrum_blocked(eng, g; c, Ts=PAN_TS, nspec=fns, timer=PAN_TIMES)
        pb = sum(sizeof, bs.As); ZL.PINNED_EXTRA[] += pb
        lg(@sprintf("  Panphasia L%02d %d^3 (blocked host spectra, %d x %.1f GB %s, c = %d): %.1f s", l, g.n[1], fns, sizeof(bs.As[1]) / 1e9, PAN_TS, c, time() - t0))
        return (; c, fill=(xp, i0, cc, slot) -> Panphasia.spec_fill!(bs, xp, i0, cc, slot), store=bs.As,
                free=() -> (Panphasia.release!(bs); ZL.PINNED_EXTRA[] -= pb; Panphasia.release_staging!(); GC.gc(true); nothing))
    end
    return (; incore, blocked)
end
# IC-fast 2: ONE MUSIC run writes both density hierarchies (same PANPHASIA noise, the outside transfer function as density_tf2_file; bit-identical to two runs).
# P17_MUSIC_COMBINED=0: two runs as round 1.  With the combined run, stage `all` started while stage `music` is still running WAITS for `<dir>/ic.hdf5.done`
# (prep17_fast.sh starts both: the GPU stage reads the inside hierarchy as soon as it is written, while MUSIC convolves the outside one).
const COMBINED = FAST && get(ENV, "P17_MUSIC_COMBINED", "1") == "1"
# IC-fast 2: MUSIC only generates the PANPHASIA white noise (noise_only, dumped level by level to music_noise/), the GPU stage convolves it with both transfer
# functions on the device as it arrives (ZoomLPT.music_conv_fields, Float64 device arithmetic: = MUSIC's density to 1e-11).  P17_MUSIC_CONV=0: MUSIC writes the
# densities (combined run, round-2 a).
const CONV = COMBINED && get(ENV, "P17_MUSIC_CONV", "1") == "1"
const OUT_CONV = Ref{Any}(nothing)
# BLAS threads: 16 BLAS threads on the 8 cores of the --cpunodebind=6 binding made every new harmonic design matrix take 80-120 s instead of 1.6 s (IC_fast.md §2): 4 on the fast path
FFTW.set_num_threads(1); LinearAlgebra.BLAS.set_num_threads(parse(Int, get(ENV, "P17_BLAS_THREADS", get(ENV, "IC_FAST", "1") == "1" ? "4" : "16")))
wd = ARGS[1]; mkpath(wd); mkpath(joinpath(wd, "cache")); tgt = TOML.parsefile(ARGS[2])
levelmin = parse(Int, get(ENV, "P13_LEVELMIN", "9")); RF_RL = parse(Float64, get(ENV, "P13_RF_RL", "3")); z_end = parse(Float64, get(ENV, "P13_ZEND", "17.5")); RTF = parse(Float64, get(ENV, "P13_RT_FACTOR", "1.25"))
stage = get(ENV, "P13_STAGE", "all"); z_run = parse(Float64, get(ENV, "P14_ZRUN", "10")); DSTART = parse(Float64, get(ENV, "P14_DSTART", "1.0")); NTAB = parse(Int, get(ENV, "P14_NT", "32")); tau = 0.4; w_factor = 0.64; USED = 0.7; NT = get(ENV, "P13_NTIERS", "")
const LOGSUF = (stage == "music" && get(ENV, "IC_FAST", "1") == "1" && get(ENV, "P17_MUSIC_COMBINED", "1") == "1") ? "_music" : ""    # the overlapped music stage logs separately
logf = open(joinpath(wd, "driver$(LOGSUF).log"), "a"); lg(args...) = (s = string(args...); println(s); println(logf, s); flush(logf))
T0 = time(); tm = Dict{String,Float64}(); tdone = Dict{String,Float64}()
# IC-fast 4: memory sampler (1 s): per-stage peak host RSS (VmRSS), page-locked bytes (StreamFFT pools + the table's pinned chunks) and device bytes in use;
# written to mem<suffix>.toml with the timings (the measurements behind the capacity planner, ZoomLPT.ic_plan)
const MEM = Dict{String,Dict{String,Float64}}(); const MEM_STAGE = Ref("init"); const MEM_ON = Ref(true)
_vmrss() = (for l in eachline("/proc/self/status"); startswith(l, "VmRSS:") && return parse(Float64, split(l)[2]) * 1024; end; 0.0)
function _pinned_bytes()            # the live pooled buffers of the StreamFFT engines in use (all page-locked) + the table's pinned chunks
    tot = 0.0
    for e in (DD.CONV_ENGINE[], DD.OOC_ENGINE[], DD.ENGINE[]); e === nothing || (tot += sum((sizeof(a) for a in values(e.pool)); init=0)); end
    return tot + ZL.PINNED_EXTRA[]
end
_devused() = stage == "music" ? 0.0 : (try; Float64(CUDA.total_memory() - CUDA.available_memory()); catch; 0.0; end)     # (the CPU music stage must not create a CUDA context)
const MEM_TL = Any[]          # IC-fast 4: the 1 s timeline (t, stage, ledger tag, rss, pinned, device) -> mem_timeline.csv
function _mem_sample!()
    st = MEM_STAGE[]; d = get!(() -> Dict("rss" => 0.0, "pinned" => 0.0, "device" => 0.0), MEM, st)
    r = _vmrss(); pb = _pinned_bytes(); dv = _devused()
    d["rss"] = max(d["rss"], r); d["pinned"] = max(d["pinned"], pb); d["device"] = max(d["device"], dv)
    push!(MEM_TL, (time() - T0, st, DD.LEDGER_TAG[], r, pb, dv))
end
DD.LEDGER_ON[] = get(ENV, "P17_LEDGER", "1") == "1"; DD.GATHER32[] = get(ENV, "P17_GATHER32", "0") == "1"     # (off: changed the level-26 inside sources in the full pipeline, cause not found; unit test bit-identical)
led!(name, x; kw...) = DD.ledger!(name, x; kw...)
const MEM_TASK = Threads.@spawn (while MEM_ON[]; try; _mem_sample!(); catch; end; sleep(1.0); end)
tic(name) = (tm[name] = time(); _mem_sample!(); MEM_STAGE[] = name; DD.LEDGER_TAG[] = name)
toc(name) = (dt = time() - tm[name]; tdone[name] = get(tdone, name, 0.0) + dt; _mem_sample!(); m = get(MEM, name, nothing);
             lg(@sprintf("[time] %s: %.1f s", name, dt), Libc.strftime(" (end %H:%M:%S)", time()), m === nothing ? "" : @sprintf("  [mem] peak RSS %.1f GB, pinned %.1f GB, device %.1f GB", m["rss"] / 1e9, m["pinned"] / 1e9, m["device"] / 1e9)); MEM_STAGE[] = "between"; dt)
write_timing() = (open(joinpath(wd, "timing$(LOGSUF).toml"), "w") do io; TOML.print(io, Dict("stages" => tdone, "fast" => FAST, "total_s" => time() - T0)); end;
                  open(joinpath(wd, "mem$(LOGSUF).toml"), "w") do io; TOML.print(io, Dict(k => Dict(a => round(b / 1e9; digits=3) for (a, b) in v) for (k, v) in MEM)); end;
                  open(joinpath(wd, "mem_timeline$(LOGSUF).csv"), "w") do io; println(io, "t_s,stage,tag,rss_GB,pinned_GB,device_GB")
                      for r in MEM_TL; @printf(io, "%.1f,%s,%s,%.2f,%.2f,%.2f\n", r[1], r[2], r[3], r[4] / 1e9, r[5] / 1e9, r[6] / 1e9); end; end;
                  open(joinpath(wd, "ledger$(LOGSUF).csv"), "w") do io; println(io, "t_s,tag,name,type,shape,GB,where,ev")
                      for r in DD.LEDGER; @printf(io, "%.1f,%s,%s,%s,%s,%.3f,%s,%s\n", r.t - T0, r.tag, r.name, r.type, r.shape, r.bytes / 1e9, r.where, r.ev); end; end)
LEV = parse(Int, get(ENV, "P16_LEVEL", "26")); L = BOX13; a0 = 1 / (1 + ZSTART13); a_end = 1 / (1 + z_end); RL = tgt["R_L_hMpc"]; qc0 = Float64.(tgt["q_hMpc"])
Din = ZL.lcdm_growth_ratio(ZSTART13; Om=COSMO13.Omega_m)
# ic-l29: mask-shaped finest tiers (P17_MASK = HDF5 with `cells` (3 x N global level-`lvl` indices), see scripts/mask/make_mask.jl; P17_MASK_DIL / P17_MASK_BUF in mask cells).
# The K = LEV - lvl finest tiers are the nested mask regions; the spherical tiers (P13_NTIERS of them, the level-`lvl` run's tiers, R_f = P13_RF_KPC) are unchanged;
# the target / MUSIC refinement centre moves to the centre of the mask's bounding box.
const MASK = (mf = get(ENV, "P17_MASK", ""); isempty(mf) ? nothing :
              (h5open(mf, "r") do h; cc = Int.(read(h["cells"])); lv = Int(read(HDF5.attributes(h)["lvl"]));
                  ZL.build_tier_mask(cc, lv; lmax=LEV, K=LEV - lv, dil=parse(Int, get(ENV, "P17_MASK_DIL", "2")), buf=(bs = get(ENV, "P17_MASK_BUF", "auto"); bs == "auto" ? max(1, ceil(Int, 17 * (L / 2.0^LEV) / (L / 2.0^lv) - 1e-9)) : parse(Int, bs))); end))
const MASKLVL = MASK === nothing ? 1000 : MASK.lvl      # (levels above it: cube-shaped mask tiers, L-infinity extent vs the inscribed half-width)
const KMASK = MASK === nothing ? 0 : ZL.ntiers(MASK)
MASK === nothing || (qc0 = collect(Float64.(ZL.mask_centre(MASK, L))))
finish_rin(rin) = MASK === nothing ? rin : ZL.mask_rin!(Dict{Int,Any}(rin), MASK)
LAYF(; R_f, R_T, dx_f, L, R_L, levelmin, w_factor, n_tiers) = MASK === nothing ? ZL.many_level_layout(; R_f, R_T, dx_f, L, R_L, levelmin, w_factor, n_tiers) :
    ZL.mask_layout(MASK; R_f, R_T, L, n_tiers_sph=n_tiers - KMASK, levelmin, R_L, w_factor)
lg("== prepare13 ", wd, " target q = ", qc0, " nu = ", tgt["nu_sigma"], " R_L = ", RL, " z_end = ", z_end)
# ---- transfer: CLASS delta_m(z=200) as a camb_file, outside = inside x supergaussian (as P12)
tic("setup_law"); bg, lt = load_lin13(); kt = exp.(lt.lnk[:m]); nsg = 6.0
tfs = write_tfs13(LOGSUF == "" && get(ENV, "P17_MUSIC_COMBINED", "1") == "1" && FAST ? joinpath(wd, "tf_gpu") : wd, lt; levelmin);   # (the GPU stage must not rewrite the files the overlapped MUSIC reads)
 tf_in = tfs.tf_in; tf_out = tfs.tf_out; s8_in = tfs.s8_in; s8_out = tfs.s8_out; kc = tfs.kc; sigA = tfs.sigA
abs(tfs.Din / Din - 1) < 1e-12 || error("Din mismatch")
lg(@sprintf("transfer: sigma_8conf(z=200 amplitude) %.6e -> sigma_8 key inside %.6f (Din %.8f); outside k_c %.4e h/Mpc sigma_8 key %.6f ; CLASS kmax %.3e", sigA, s8_in, Din, kc, s8_out, kt[end]))
# ---- ALL-MATTER growth law (DM-only, all matter clusters; CLASS radiation-aware E(a), theta_m-based initial growth rate)
kmaxc = kt[end]
law = ode_law_all(lt; kband=(kt[1] * 1.0001, kmaxc), arange=(exp(lt.lna[1]), min(1 / (1 + parse(Float64, get(ENV, "P14_ZLAW", "8"))), exp(lt.lna[end]))), nodes=600, scale=Din)
LT = ZL.LawTime(law, bg; order2=true, kref=π / (L / 2.0^LEV))
Dend_k(k) = sum(ZL.lin_c(law, a_end) .* ZL.lin_B(law, k)); Dtau = Dend_k(π / (L / 2.0^LEV))
toc("setup_law"); lg("particle level LEV = ", LEV, " (dx_f = ", L / 2.0^LEV, " h^-1Mpc)")
lg(@sprintf("law (all-matter ODE, rank 2): D_eff(kref=%.0f): a0 %.5e -> z=%g %.5e (x%.2f); err vs CLASS delta_m %.2e (physics: baryon pressure, two-fluid)", LT.kref, ZL.lt_D(LT, a0), z_end, ZL.lt_D(LT, a_end), ZL.lt_D(LT, a_end) / ZL.lt_D(LT, a0), law.err))
# ---- layout (design R_T = RTF x analytic r_tau estimate given in the placeholder file, or the P13_RT_RL override)
R_f = haskey(ENV, "P13_RF_KPC") ? parse(Float64, ENV["P13_RF_KPC"]) * 1e-3 : RF_RL * RL
RT_RL = parse(Float64, get(ENV, "P13_RT_RL", string(RTF * get(tgt, "rtau_RL_est", 100.0))))
R_T0 = RT_RL * RL
lay0 = LAYF(; R_f, R_T=R_T0, dx_f=L / 2.0^LEV, L, R_L=RL, levelmin, w_factor, n_tiers=isempty(NT) ? nothing : parse(Int, NT) + KMASK)
lmax = lay0.lmax; dxf = lay0.dx_f; J = lay0.J; h_top = lay0.h_top
R_S0 = R_T0 * (1 + w_factor); t_ = 4h_top; Rcov0 = R_S0 + t_ / 2 + h_top
E_f = (lay0.tiers[1].r_out + 3.5 * dxf * 2) / USED + dxf
# ic-l29 anisotropic finest patch (P17_ANISO = 1: per-axis MUSIC extents from the mask; = cube: the same code path with equal extents, bit-identical to the old path (gate); needs P17_MASK, global padding)
const ANISO = get(ENV, "P17_ANISO", "0"); ANISO == "0" || MASK !== nothing || error("P17_ANISO needs P17_MASK")
E_ax = ANISO == "0" ? (E_f, E_f, E_f) : ANISO == "cube" ? (E_f, E_f, E_f) : ntuple(a -> (lay0.tiers[1].r_axes[a] + 3.5 * dxf * 2) / USED + dxf, 3)
pad = parse(Int, get(ENV, "P17_PADMIN", "16"))      # ic-l29: P17_PADMIN starts the padding search higher (control runs)
Gaxes(pad) = [ZL.music_patch_extents(; E_f=E_ax[a], lmax, levelmin, padding=pad, L) for a in 1:3]
Gmin(Ga) = [minimum(Ga[a][i] for a in 1:3) for i in eachindex(Ga[1])]
okpad(G, lay, Rcov; Ga=nothing) = all(lay.tiers) do t
    li = lmax - t.j - levelmin + 1
    (Ga !== nothing && get(t, :mask, false)) ? all(a -> t.r_axes[a] + 3.5 * t.d <= USED * Ga[a][li] * (1 + 1e-9), 1:3) : (t.j == J - 1 ? Rcov : t.r_out) + 3.5 * t.d <= USED * G[li] * (1 + 1e-9)
end
Gax = Gaxes(pad); G = ANISO == "0" ? ZL.music_patch_extents(; E_f, lmax, levelmin, padding=pad, L) : Gmin(Gax)
while PADMODE != "perlevel" && !okpad(G, lay0, Rcov0; Ga=ANISO == "1" ? Gax : nothing)
    global pad += 1; global Gax = Gaxes(pad); global G = ANISO == "0" ? ZL.music_patch_extents(; E_f, lmax, levelmin, padding=pad, L) : Gmin(Gax)
    2 * G[2] > L / 2 && error("padding $pad breaks MUSIC's half-box rule")
end
# IC-fast per-level padding (P17_PADMODE=perlevel): the smallest padding >= 16 for EACH level that satisfies that level's tier rule (top-down; MUSIC [setup] padding_per_level)
padl = fill(pad, lmax)                                     # padl[l] = padding of level l (coarse cells of level l around level l+1), levels levelmin+1..lmax-1 used
function extents_perlevel(padl)
    G = zeros(lmax - levelmin + 1); g = E_f / (L / 2.0^lmax) - 1; G[end] = g * L / 2.0^lmax
    for l in lmax:-1:levelmin+1; g = g / 2 + padl[l-1]; G[l-levelmin] = g * L / 2.0^(l - 1); end
    G[1] = Inf; return G
end
if PADMODE == "perlevel"
    padl .= 16
    for l in lmax-1:-1:levelmin+1
        while true
            Gt = extents_perlevel(padl)
            ok = all(t -> (lmax - t.j) != l || (t.j == J - 1 ? Rcov0 : t.r_out) + 3.5 * t.d <= USED * Gt[l-levelmin+1] * (1 + 1e-9), lay0.tiers)
            ok && break
            padl[l] += 1
        end
    end
    G = extents_perlevel(padl); okpad(G, lay0, Rcov0) || error("per-level padding fails the tier rule"); 2 * G[2] > L / 2 && error("per-level padding breaks the half-box rule")
    lg("per-level padding (levels $(levelmin+1)..$(lmax-1)): ", join(padl[levelmin+1:lmax-1], ","))
end
lg(@sprintf("layout: %d tiers, lmax %d dx_f %.4e (%.2f cells/R_L), R_f %.2f R_L, design R_T %.1f R_L, h_top %.4e = %.1f R_L (NB %d, L_dom %.4e), E_f %.3f R_L, MUSIC padding %d, 2*G[2] = %.1f (<= L/2 = %.0f)",
            J, lmax, dxf, RL / dxf, R_f / RL, RT_RL, h_top, h_top / RL, lay0.NB, lay0.L_dom, E_f / RL, pad, 2G[2], L / 2))
ref_ext = 2E_f / L; ref_c = Tuple(qc0 ./ L); ref_ext3 = ANISO == "1" ? Tuple(2 .* E_ax ./ L) : (ref_ext, ref_ext, ref_ext)
cfg_fp() = @sprintf("pad=%d lmax=%d ext=%.17g ctr=%s lmin=%d tf=%s", pad, lmax, ref_ext, string(ref_c), levelmin, string(s8_in)) * (ANISO == "1" ? " ext3=" * string(ref_ext3) : "") * (PADMODE == "perlevel" ? " padl=" * join(padl[levelmin+1:lmax-1], ",") : "")
# outside truncation (opt-in, P17_LCUT < lmax): NOT the default.  The outside run's finer levels are not interpolation of the coarser ones: every level adds 0.2-1 % rms of
# long-wave content (the low-k tails of the finer PANPHASIA levels through the filtered transfer function; IC_fast.md §3), so truncating changes the outside field at ~1 %.
LCUT = BLOCKLOCAL ? parse(Int, get(ENV, "P17_BL_LCUT", string(BL_BASE))) : haskey(ENV, "P17_LCUT") ? parse(Int, ENV["P17_LCUT"]) : lmax      # P17_BL_LCUT=<lmax>: the outside run is NOT truncated at the block-local base (the truncated outside prolongs full fine levels: 3 x 1500^3 Float32 = 38 GiB at L28)
FAST && LCUT < lmax && lg(@sprintf("IC-fast: OUTSIDE TRUNCATED at level %d of %d (P17_LCUT; approximation: changes the outside field at the %% level)", LCUT, lmax))
# IC-fast 3: MUSIC thread count (MUSIC reads [execution] NumThreads, not OMP_NUM_THREADS): 32 by default (the L27 noise-only run: 16 threads 420 s, 32 on 4 NUMA
# nodes 207 s, 64 on 8 nodes 277 s: PANPHASIA's cells scale to 64, its FFTW plans and build loops slow down beyond 32; IC_fast3.md §1).  P17_MUSIC_THREADS overrides.
const MUSIC_THREADS = parse(Int, get(ENV, "P17_MUSIC_THREADS", "32"))
set_numthreads(conf, n) = (txt = read(conf, String); write(conf, occursin(r"(?m)^\s*NumThreads", txt) ? replace(txt, r"(?m)^\s*NumThreads\s*=.*$" => "NumThreads   = $n") :
                                                              replace(txt, r"(\[execution\]\n)" => SubstitutionString("\\1NumThreads   = $n\n"))); conf)
# IC-fast 4: PANPHASIA's cell-evaluation team ([execution] panphasia_cell_threads, music2-deep-fast >= IC-fast 4; P17_MUSIC_CELL_THREADS, 0/unset = NumThreads)
const MUSIC_CELL_THREADS = parse(Int, get(ENV, "P17_MUSIC_CELL_THREADS", "0"))
set_cellthreads(conf, n) = (n > 0 && (txt = read(conf, String); occursin("panphasia_cell_threads", txt) ||
                                      write(conf, replace(txt, r"(\[execution\]\n)" => SubstitutionString("\\1panphasia_cell_threads = $n\n")))); conf)
function run_music_fast(conf; exe=MUSIC_FAST_EXE, timeout=7200, threads=MUSIC_THREADS, out=joinpath(dirname(conf), "ic.hdf5"))
    set_numthreads(conf, threads); set_cellthreads(conf, MUSIC_CELL_THREADS)
    wd_ = dirname(conf)
    while music_busy(); @info "MUSIC/CLASS busy, waiting"; sleep(30); end
    # (IC-fast 3: OMP_PROC_BIND / OMP_PLACES only in MUSIC's environment: exported to the Julia driver they made an OpenMP runtime loaded by Julia pin its
    #  main thread to one CPU, and MUSIC, which inherits that affinity, ran all 32 threads on that CPU)
    menv = merge(ENV, Dict("OMP_NUM_THREADS" => string(threads), "OMP_PROC_BIND" => get(ENV, "P17_MUSIC_BIND", "spread"), "OMP_PLACES" => "cores"))
    p = run(pipeline(setenv(Cmd(`$exe $conf`; dir=wd_), menv), stdout=joinpath(wd_, "stdout.txt"), stderr=joinpath(wd_, "stderr.txt")); wait=false)
    t0 = time(); while process_running(p) && time() - t0 < timeout; sleep(2); end
    process_running(p) && (kill(p); error("MUSIC hung in $wd_"))
    isfile(out) || error("MUSIC failed; see $wd_/stderr.txt and stdout.txt")
    out
end
music_fpstr(name) = cfg_fp() * (FAST ? " fast=density_only" * (name == "outside" ? " lcut=$LCUT" : "") : "") * (name == "noise" ? " noise_only tf2=$(repr(s8_out))" * (NOISE_GEN == "gpu" ? " external" : "") : "")
"the combined MUSIC run (stage music): both hierarchies from one PANPHASIA evaluation; writes the layout fingerprints and the outside log copy at the end"
function music_noise()
    d = joinpath(wd, "music_inside"); dn = joinpath(wd, "music_noise"); mkpath(dn)
    fpn = joinpath(dn, "layout.txt")
    fresh = isfile(fpn) && read(fpn, String) == music_fpstr("noise") && isfile(joinpath(dn, "noise.done"))
    t0 = time()
    if !fresh
        for f in readdir(dn); rm(joinpath(dn, f); force=true); end
        conf = music_conf13(d; levelmin, levelmax=lmax, ref_center=ref_c, ref_extent=ref_ext3, padding=pad, tf=tf_in, sigma8=s8_in)
        txt = read(conf, String)
        LCUT < lmax && !BLOCKLOCAL && error("P17_LCUT needs P17_MUSIC_COMBINED=0")
        add = "density_only = yes\nnoise_only = yes\nnoise_dump = $(dn)\ndensity_tf2_file = $(tf_out)\ndensity_tf2_sigma8 = $(repr(s8_out))\n" *
              (NOISE_GEN == "gpu" ? "noise_external = yes\n" : "") *
              (PADMODE == "perlevel" ? "padding_per_level = " * join(padl[levelmin+1:lmax-1], ",") * "\n" : "")
        write(conf, replace(txt, r"(\[setup\]\n)" => SubstitutionString("\\1" * add)))
        run_music_fast(conf; out=joinpath(dn, "noise.done"))
    end
    write(fpn, music_fpstr("noise"))
    lg(@sprintf("MUSIC noise only (PANPHASIA, both transfer-function tables) %.1f s%s", time() - t0, fresh ? " (cached)" : ""))
end
function music_combined()
    d_in = joinpath(wd, "music_inside"); d_out = joinpath(wd, "music_outside"); mkpath(d_out)
    fresh = all(nm -> (fp = joinpath(wd, "music_" * nm, "layout.txt"); isfile(fp) && read(fp, String) == music_fpstr(nm) && isfile(joinpath(wd, "music_" * nm, "ic.hdf5.done"))), ("inside", "outside"))
    t0 = time()
    if !fresh
        for d in (d_in, d_out), f in ("ic.hdf5", "ic.hdf5.done", "layout.txt"); rm(joinpath(d, f); force=true); end
        conf = music_conf13(d_in; levelmin, levelmax=lmax, ref_center=ref_c, ref_extent=ref_ext3, padding=pad, tf=tf_in, sigma8=s8_in)
        txt = read(conf, String)
        add = "density_only = yes\ndensity_tf2_file = $(tf_out)\ndensity_tf2_sigma8 = $(repr(s8_out))\n" * (LCUT < lmax && !BLOCKLOCAL ? error("P17_LCUT needs P17_MUSIC_COMBINED=0") : "") *
              (PADMODE == "perlevel" ? "padding_per_level = " * join(padl[levelmin+1:lmax-1], ",") * "\n" : "")
        txt = replace(txt, r"(\[setup\]\n)" => SubstitutionString("\\1" * add))
        txt = replace(txt, r"(filename\s*=.*\n)" => SubstitutionString("\\g<1>filename2    = $(joinpath(d_out, "ic.hdf5"))\n"))
        write(conf, txt)
        run_music_fast(conf)
        isfile(joinpath(d_out, "ic.hdf5.done")) || error("combined MUSIC: no outside hierarchy (see $d_in/stdout.txt)")
    end
    cp(joinpath(d_in, "music.conf_log.txt"), joinpath(d_out, "music.conf_log.txt"); force=true)       # the outside reader parses the domain shift / D+ from it
    write(joinpath(d_in, "layout.txt"), music_fpstr("inside")); write(joinpath(d_out, "layout.txt"), music_fpstr("outside"))
    lg(@sprintf("MUSIC combined (inside + outside, one PANPHASIA) %.1f s%s", time() - t0, fresh ? " (cached)" : ""))
end
"stage all with the combined run: wait for `<d>/ic.hdf5.done` (MUSIC may still be running in the music stage)"
function wait_done(d; timeout=4 * 3600)
    f = joinpath(d, "ic.hdf5.done"); t0 = time(); said = false
    while !isfile(f)
        time() - t0 > timeout && error("timeout waiting for $f")
        (time() - t0 > 600 && !music_busy()) && error("no $f and no MUSIC running (run the music stage first)")
        said || (lg("waiting for ", f); said = true); sleep(2)
    end
    lg(@sprintf("  %s ready after %.1f s", f, time() - t0))
end
function music_job(name, tf, s8)
    ext = get(ENV, name == "inside" ? "P17_INSIDE_MUSIC" : "P17_OUTSIDE_MUSIC", "")
    d = isempty(ext) ? joinpath(wd, "music_" * name) : ext
    fpstr = music_fpstr(name)
    fp = joinpath(d, "layout.txt"); stale = isempty(ext) && !(isfile(fp) && read(fp, String) == fpstr); t0 = time()
    if CONV && isempty(ext)
        stale = false; out = ""
        if name == "inside"
            dn = joinpath(wd, "music_noise"); f = joinpath(dn, "meta.done"); tw = time()
            while !isfile(f)
                time() - tw > 4 * 3600 && error("timeout waiting for $f")
                (time() - tw > 600 && !music_busy()) && error("no $f and no MUSIC running (run the music stage first)")
                sleep(1)
            end
            lg(@sprintf("  noise dump started after %.1f s; device convolution as the levels arrive", time() - tw))
            sh = ZL.music_domain_shift(joinpath(d, "music.conf_log.txt"))
            r = ZL.music_conv_fields(dn; backend=CUDABackend(), T=Float64, wait=true, shift=sh, lmax_conv=(BLOCKLOCAL ? BL_BASE : nothing), noise=(NOISE_GEN == "gpu" && !PAN_FUSED) ? panphasia_noise(dn) : nothing,
                                     noise_spec=(NOISE_GEN == "gpu" && PAN_FUSED) ? panphasia_spec(dn) : nothing,
                                     store=(d_ = get(ENV, "DELTA_STORE", ""); isempty(d_) ? nothing : ZL.DeepDisp.ConvStore(d_)))
            NOISE_GEN == "gpu" && lg("  Panphasia: ", join([@sprintf("%s %.1f", k, v) for (k, v) in sort(collect(PAN_TIMES); by=first)], ", "))
            lg("  music_conv: ", join([@sprintf("%s %.1f", k, v) for (k, v) in sort(collect(r.times); by=first)], ", "))
            OUT_CONV[] = r.fields[2]; m = r.fields[1]
            BLOCKLOCAL && (o_ = OUT_CONV[]; OUT_CONV[] = ZL.MusicFields(o_.levelmin, BL_BASE, o_.boxlength, o_.nbnd, o_.shift, o_.levels[1:BL_BASE-o_.levelmin+1]))      # R7: the outside hierarchy ends at the dense base level (finer levels prolonged)
        else
            m = OUT_CONV[]; OUT_CONV[] = nothing; d = joinpath(wd, "music_inside")
        end
        lg(@sprintf("MUSIC %-8s %.1f s (device convolution of the noise dump)", name, time() - t0))
        D_ = ZL.music_dplus_start(joinpath(d, "music.conf_log.txt")); abs(D_ / Din - 1) < 2e-4 || error("D+ mismatch $D_ vs $Din")
        return m
    elseif COMBINED && isempty(ext)
        wait_done(d); stale = false
        out = joinpath(d, "ic.hdf5")
        name == "outside" && !isfile(joinpath(d, "music.conf_log.txt")) && (cp(joinpath(wd, "music_inside", "music.conf_log.txt"), joinpath(d, "music.conf_log.txt"); force=true))
    elseif FAST && isempty(ext)
        conf = music_conf13(d; levelmin, levelmax=lmax, ref_center=ref_c, ref_extent=ref_ext3, padding=pad, tf, sigma8=s8)
        txt = read(conf, String); add = "density_only = yes\n" * (name == "outside" && LCUT < lmax ? "levelmax_density = $LCUT\n" : "") * (PADMODE == "perlevel" ? "padding_per_level = " * join(padl[levelmin+1:lmax-1], ",") * "\n" : "")
        write(conf, replace(txt, r"(\[setup\]\n)" => SubstitutionString("\\1" * add)))
        out = (stale || !isfile(joinpath(d, "ic.hdf5"))) ? run_music_fast(conf) : joinpath(d, "ic.hdf5")
    elseif isempty(ext)
        out = run_music13(music_conf13(d; levelmin, levelmax=lmax, ref_center=ref_c, ref_extent=ref_ext3, padding=pad, tf, sigma8=s8); force=stale)
    else
        out = joinpath(d, "ic.hdf5"); isfile(out) || error("no $out")
    end
    isempty(ext) && !COMBINED && write(fp, fpstr); lg(@sprintf("MUSIC %-8s %.1f s%s", name, time() - t0, stale ? "" : " (cached/external/combined $d)"))
    t1 = time()
    m = ZL.read_music_generic(out; boxlength=L, shift=ZL.music_domain_shift(joinpath(d, "music.conf_log.txt")), fields=(:delta,))
    if FAST && name == "outside" && m.levelmax > LCUT          # an external full outside run: use only its levels <= lcut (identical to a truncated run, MUSIC levelmax_density)
        m = ZL.MusicFields(m.levelmin, LCUT, m.boxlength, m.nbnd, m.shift, m.levels[1:LCUT-m.levelmin+1])
    end
    lg(@sprintf("read %s: %.1f s (levels %d..%d)", name, time() - t1, m.levelmin, m.levelmax))
    D_ = ZL.music_dplus_start(joinpath(d, "music.conf_log.txt")); abs(D_ / Din - 1) < 2e-4 || error("D+ mismatch $D_ vs $Din")
    return m
end
# IC-fast 3: compile every device kernel of the DeepDisp sweep (root, resident/pruned and parity solves, filter lookup, fine evaluation, S, gathers, state
# offload) and the table's direct-sum / deposit kernels on a tiny synthetic hierarchy WHILE the GPU stage waits for PANPHASIA (~20 s of first-call
# compilation that sat on the critical path of the first chain in rounds 1-2).  P17_WARMUP=0: off.
function warmup_gpu()
    t0 = time()
    lmin = 5; N = 32; Lb = 64.0
    levs = [ZL.MusicLevel(lmin, (0, 0, 0), (0, 0, 0), (N, N, N), Dict(:delta => 0.01 .* randn(N, N, N)))]
    for k in 2:4
        o = (8, 8, 8); st = ntuple(a -> 2 * (levs[end].start[a] + o[a]), 3)
        push!(levs, ZL.MusicLevel(lmin + k - 1, o, st, (N, N, N), Dict(:delta => 0.005 .* randn(N, N, N))))
    end
    m = ZL.MusicFields(lmin, lmin + 3, Lb, 4, (0, 0, 0), levs); lm = m.levelmax; dxw = Lb / 2.0^lm
    qr_ = collect(ZL.music_level_center(m, lm)); orw = ZL.lattice_origin(m, lm)
    rinw = Dict(lm => 0.0, lm - 1 => 6dxw, lm - 2 => 14dxw, lm - 3 => 30dxw); lw = music_layouts(m)
    gw = tiered_geometry(m; q_ref=qr_, origin=orw, rin=rinw)
    for (budget, hostn) in ((DD.KA_FFT_BUDGET[], 0), (0.0, 0), (DD.KA_FFT_BUDGET[], get(ENV, "P17_WARMUP_HOST", "0") == "1" ? 1 : -1))     # (0: every solve through the parity path; hostn: the IC-fast 4 host-resident levels)
        hostn < 0 && continue
        old = DD.KA_FFT_BUDGET[]; DD.KA_FFT_BUDGET[] = budget; DD.KA_HOST_N[] = hostn
        try
            ww = DD.KAWork(CUDABackend(), Float32); mk = (f, o) -> DD.deepdisp_provider_ka(lw; order=o, filter=f, backend=CUDABackend(), T=Float32, work=ww)
            tiered_sources_multi([m, m], [gw, gw]; q_ref=qr_, D=Din, law, make_provider=[mk, mk])
            DD._ka_release!(ww)
        finally
            DD.KA_FFT_BUDGET[] = old; DD.KA_HOST_N[] = nothing
        end
    end
    EXT = Base.get_extension(ZoomLPT, :ZoomLPTCUDAExt)
    if EXT !== nothing
        n = 5000; X = CUDA.rand(Float32, n, 3) .+ 0.5f0; Wv = CUDA.rand(Float32, n); tab = ZL.harm_table(24)
        ca = CuArray(Float32.(tab.ca)); cb = CuArray(Float32.(tab.cb)); fm = CuArray(Float32.(tab.fm)); km = CuArray(Float32.(tab.km))
        part = CUDA.zeros(Float32, ZL.nlm(24), cld(n, 2048))
        @cuda threads = 32 * EXT._NW_DIRECT blocks = cld(cld(n, 2048), EXT._NW_DIRECT) EXT.k_nest_direct_reg!(Val(24), part, n, 2048, cld(n, 2048), X, Wv, 1f0, ca, cb, fm, km)
        rho = CUDA.zeros(Float32, 16, 16, 16)
        @cuda threads = 256 blocks = cld(n, 256) EXT.k_nest_dep_seg!(rho, 16, n, X, Wv, 1f0, 0.1f0, 0.2f0, 0.3f0, 1, 2, 3, 1f0)
        CUDA.synchronize()
    end
    return time() - t0
end
const WARM = Ref{Any}(nothing)

if stage == "music" && CONV; tic("music_noise"); music_noise(); toc("music_noise"); write_timing(); lg("stage music done"); exit(0); end
if stage == "music" && COMBINED; tic("music_combined"); music_combined(); toc("music_combined"); write_timing(); lg("stage music done"); exit(0); end
# IC-fast 4: the warm-up task is OFF by default: running concurrently with the device convolution it made the level-26 outputs differ from round 3
# (1e-6 .. 0.9 relative, run-dependent; a cross-task reuse of freed device memory is the likely cause); without it the outputs are bit-identical.
GEO && stage == "all" && get(ENV, "P17_WARMUP", "0") == "1" && (WARM[] = Threads.@spawn (try; warmup_gpu(); catch err; lg("warm-up failed (ignored): ", sprint(showerror, err)); -1.0; end))
tic("music_inside"); in1 = music_job("inside", tf_in, s8_in); toc("music_inside")
get(ENV, "P17_STOP", "") == "densities" && (write_timing(); lg("stage densities done (P17_STOP)"); exit(0))      # Panphasia GPU: noise + convolution only
if WARM[] !== nothing
    tic("warmup_wait"); tw_ = fetch(WARM[]); toc("warmup_wait"); lg(@sprintf("  device kernels compiled on the warm-up task in %.1f s (overlapped with the density wait)", tw_)); tdone["warmup_task"] = tw_
    # IC-fast 4: nothing the warm-up task created (StreamFFT streams, pinned pools) is reused by the main task: a finalizer of a stream-ordered object whose
    # task has exited crashed one level-28 attempt ("attempt to switch to exited task"); the host-level warm-up variant is off by default (P17_WARMUP_HOST)
    DD.OOC_ENGINE[] = nothing
end
if stage == "music"; tic("music_outside"); music_job("outside", tf_out, s8_out); toc("music_outside"); lg("stage music done"); exit(0); end
led!("MUSIC density hierarchy inside (Float64)", in1; ev="live")
tic("gact"); q_ref = collect(ZL.music_level_center(in1, in1.levelmax; near=qc0)); origin = ZL.lattice_origin(in1, in1.levelmax)
lg(@sprintf("finest patch centre offset from the target: %s h^-1Mpc = %s finest cells; levels %d..%d", string(round.(q_ref .- qc0, sigdigits=3)), string(round.((q_ref .- qc0) ./ dxf, digits=2)), in1.levelmin, in1.levelmax))
Gact = fill(Inf, length(in1.levels)); Gact_ax = fill((Inf, Inf, Inf), length(in1.levels))
for (il, lev) in enumerate(in1.levels)
    lev.level == in1.levelmin && continue
    st = ZL.music_true_start(in1, lev.level); dxl = L / 2.0^lev.level
    cl = [Float64(origin.idx2[a]) / 2.0^(origin.level - lev.level + 1) for a in 1:3]
    Gact[il] = minimum(min(cl[a] - st[a], st[a] + lev.n[a] - cl[a]) for a in 1:3) * dxl
    Gact_ax[il] = ntuple(a -> min(cl[a] - st[a], st[a] + lev.n[a] - cl[a]) * dxl, 3)        # per axis (anisotropic patches)
end
toc("gact"); rin0, rout0 = tier_rin(lay0, Rcov0; lmax, levelmin, G, L, used_frac=USED); rin0 = finish_rin(rin0)
# R7: levels above the dense base carry no delta; the r_tau top-hat profile (volume-weighted spherical means) takes the delta of the base-level cell that contains the cell (the cell-scale part averages out)
function _delta_from_base(m, lev, sel, lb, Din)
    base = m.levels[lb - m.levelmin + 1]; A = base.fields[:delta]; bst = ZL.music_true_start(m, lb); st = ZL.music_true_start(m, lev.level); sh = lev.level - lb; n = lev.n
    out = Vector{Float64}(undef, length(sel))
    Threads.@threads for e in eachindex(sel)
        s0 = sel[e] - 1; i = s0 % n[1]; j = (s0 ÷ n[1]) % n[2]; k = s0 ÷ (n[1] * n[2])
        out[e] = A[((st[1] + i) >> sh) - bst[1] + 1, ((st[2] + j) >> sh) - bst[2] + 1, ((st[3] + k) >> sh) - bst[3] + 1] / Din
    end
    out
end
dummy = ld -> (zeros(ld.n..., 3), nothing, zeros(3), zeros(3))
tic("rtau")
if GEO        # the rtau profile needs only qrel, delta, V of the selection: no provider, no zero psi arrays
    geo0 = tiered_geometry(in1; q_ref, origin, rin=rin0, smax=40 * R_T0)
    src0 = (; qrel=_qrel_cat(geo0), delta=reduce(vcat, [haskey(lev.fields, :delta) ? ZL.music_delta(lev, Din)[g.sel] : _delta_from_base(in1, lev, g.sel, BL_BASE, Din) for (lev, g) in zip(in1.levels, geo0)]),
            V=reduce(vcat, [fill(g.dx^3, length(g.sel)) for g in geo0])); geo0 = nothing
else
    src0 = tiered_sources(in1, nothing; q_ref, D=Din, provider=dummy, origin, rin=rin0, smax=40 * R_T0)
end
toc("rtau")
tic("rtau_profile"); radii = exp.(range(log(2 * dxf), log(30 * R_T0), length=300))
dbar = GEO ? ZL.tophat_profile_binned(src0.qrel, src0.delta, src0.V, radii) : ZL.tophat_profile(src0.qrel, src0.delta, src0.V, radii)
Dr = [Dend_k(2.5 / r) for r in radii]                       # D_eff(k = 2.5/r, z_end) in the same normalisation as Dtau
y = Dr .* dbar; yN = Dtau .* dbar                           # scale-matched (used) and fine-Nyquist (the P12/P13b convention; logged only)
function last_crossing(r, y, tau; rmax)                      # outermost downward crossing y: >= tau -> < tau with r <= rmax; NaN if none
    out = NaN
    for i in 1:length(r)-1
        r[i+1] <= rmax && y[i] >= tau && y[i+1] < tau && (out = exp(log(r[i]) + (y[i] - tau) / (y[i] - y[i+1]) * (log(r[i+1]) - log(r[i]))))
    end
    out
end
rt_first = ZL.crossing_radius(radii, y, tau; rstart=radii[1]); rt = last_crossing(radii, y, tau; rmax=8 * R_T0)
rtN_first = ZL.crossing_radius(radii, yN, tau; rstart=radii[1]); rtN = last_crossing(radii, yN, tau; rmax=8 * R_T0)
lg(@sprintf("r_tau variants [R_L]: scale-matched D: first crossing %.1f, LAST crossing %.1f (USED) ; fine-Nyquist D: first %.1f, last %.1f ; max y beyond the last crossing out to 8 R_T0: %.3f",
            rt_first / RL, rt / RL, rtN_first / RL, rtN / RL, maximum(y[(radii .> rt) .& (radii .<= 8 * R_T0)])))
lg(@sprintf("r_tau(%.2f, z_end=%g) on the embedded field (last crossing, scale-matched D) = %.4e h^-1Mpc = %.1f R_L (design R_T = %.1f R_L); D_eff(Nyquist)(z_end)/D_eff(z_start) = %.3f", tau, z_end, rt, rt / RL, RT_RL, Dtau / Din))
open(joinpath(wd, "rtau_profile.csv"), "w") do io; println(io, "r_RL,y_scalematched,y_nyquistD,dbar"); for i in eachindex(radii); @printf(io, "%.8e,%.8e,%.8e,%.8e\n", radii[i] / RL, y[i], yN[i], dbar[i]); end; end
toc("rtau_profile"); stage == "rtau" && (lg("stage rtau done"); exit(0))
isnan(rt) && error("r_tau not found")
rt <= R_T0 * 1.0001 || error(@sprintf("r_tau %.1f R_L exceeds the layout design R_T %.1f R_L: rerun with P13_RT_RL >= %.0f", rt / RL, RT_RL, rt / RL))
R_T = floor(rt / (0.1RL)) * 0.1RL
lay = LAYF(; R_f, R_T, dx_f=L / 2.0^LEV, L, R_L=RL, levelmin, w_factor, n_tiers=J)
lay.J == J && lay.lmax == lmax || error("tier count changed with R_T")
R_S = lay.R_S; h_top = lay.h_top; t_ = 4h_top; Rcov = R_S + t_ / 2 + h_top
okpad(G, lay, Rcov; Ga=ANISO == "1" ? Gax : nothing) || error("the final layout violates the used-fraction rule for the MUSIC patches")
rin, rout = tier_rin(lay, Rcov; lmax, levelmin, G, L, used_frac=USED); rin = finish_rin(rin)
lg(@sprintf("FINAL R_T = r_tau = %.2f R_L (%.4e h^-1Mpc); R_S = %.4e (%.1f R_L), taper t = %.3e, Rcov = %.1f R_L, NB %d, L_dom %.4e (%.0f R_L); tier boundaries [R_L]: %s",
            R_T / RL, R_T, R_S, R_S / RL, t_, Rcov / RL, lay.NB, lay.L_dom, lay.L_dom / RL, join([@sprintf("%.1f", t.r_out / RL) for t in lay.tiers], " ")))
lg("level  rin[R_L]  rout[R_L]  : " * join([@sprintf("%d:%.1f/%.1f", l, rin[l] isa Real ? rin[l] / RL : NaN, get(rout, l, NaN) / RL) for l in sort(collect(keys(rin)); rev=true)], "  "))
for (nm, ch) in (("rules: tier_shell_check", () -> ZL.tier_shell_check(; r_out=[t.r_out for t in lay.tiers], dx_f=dxf, B=8)),
                 ("rules: coarse_tile_check", () -> ZL.coarse_tile_check(; R_f, h_top, B=8, R_S, t=t_, nbuf=1)),
                 ("rules: ext_validity_check", () -> ZL.ext_validity_check(; h_top, R_S, t=t_, n_amr=J - 1)))
    r = ch(); lg(nm, " OK ", string(r))
end
lg(@sprintf("rule R_f >= 2.6 R_L: R_f = %.2f R_L OK ; marg_fac = 3 ; B = 8", R_f / RL)); R_f >= 2.6 * RL || error("R_f < 2.6 R_L")
# ---- engine, DeepDisp (inside)
eng = StreamFFT.Engine(Float32; budget=Int((FAST ? 8 : 20) * 2^30)); DD.use_engine!(eng); DD.FASTFIT[] = true
mkprov(f, o) = DD.deepdisp_provider(; order=o, filter=f)
const KAW = Ref{Any}(nothing)
lays_in = music_layouts(in1)
const KAWS = Any[]; const PROV_T = Dict{String,Float64}()          # per-chain device profiles (KAWork.prof) and provider wall time (the rest of a chain is host source assembly)
function mkprov_ka(lays)
    return function (f, o)
        w = DD.KAWork(CUDABackend(), Float32); key = "o$(o)_" * (f === nothing ? "unfilt" : "filt"); push!(KAWS, (key, w))
        p = DD.deepdisp_provider_ka(lays; order=o, filter=f, backend=CUDABackend(), T=Float32, work=w)
        return ld -> (t0 = time(); p0 = copy(w.prof); r = p(ld); dt = time() - t0; PROV_T[key] = get(PROV_T, key, 0.0) + dt;
                      PROV_L[(key, ld.level)] = merge(Dict(k => v - get(p0, k, 0.0) for (k, v) in w.prof), Dict("wall" => dt)); r)
    end
end
# R7: block-local providers (P17_BLOCKLOCAL): per chain (filter f, order o) a dense KA provider that exports its base level, wrapped by the block-local recursion above it
const BL_PANENG = Ref{Any}(nothing)
function mkprov_bl(lays, dn_noise)
    BL_PANENG[] === nothing && (BL_PANENG[] = Panphasia.Engine(CUDABackend()))
    BL.DEV_SYNC[] = be -> (s = CUDA.stream(); while !CUDA.isdone(s); GC.safepoint(); end)       # spin on the task's own stream: scheduler-wake synchronize costs 25-100 ms per call at -t 32 (micro_sync2.jl)
    BL.NOISE_PIN[] = R -> CUDA.pin(R)
    BL.NOISE_COPY3D[] = (B, R, ix, nb) -> CUDA.unsafe_copy3d!(pointer(B), CUDA.DeviceMemory, pointer(R), CUDA.HostMemory, nb, nb, nb; srcPos=(ix[3], ix[2], ix[1]), srcPitch=size(R, 1) * 4, srcHeight=size(R, 2), dstPitch=nb * 4, dstHeight=nb, async=true)
        CF = CUDA.CUFFT
    BL.PLAN_RFFT[] = X -> (T = eltype(X); h = CF.cufftGetPlan(complex(T), T, size(X), (1, 2, 3)); yd = (size(X, 1) ÷ 2 + 1, size(X, 2), size(X, 3)); CF.CuFFTPlan{complex(T),T,CF.CUFFT_FORWARD,false,3,3,Nothing}(h, size(X), yd, (1, 2, 3), nothing))
    BL.PLAN_BRFFT[] = (X, d) -> (T = eltype(X); yd = (d, size(X, 2), size(X, 3)); h = CF.cufftGetPlan(real(T), T, yd, (1, 2, 3)); CF.CuFFTPlan{real(T),T,CF.CUFFT_INVERSE,false,3,3,Nothing}(h, size(X), yd, (1, 2, 3), nothing))      # no output/input buffers (those are for ldiv!)
    BL.PLAN_EXEC[] = (p, X) -> (p isa CF.CuFFTPlan && p.buffer === nothing && typeof(p).parameters[1] <: Real ? (Y = CuArray{typeof(p).parameters[1]}(undef, p.output_size...); CF.unsafe_execute_trailing!(p, X, Y); Y) : p * X)
    BL.PLAN_EXECM[] = (Y, p, X) -> (p isa CF.CuFFTPlan && p.buffer === nothing && typeof(p).parameters[1] <: Real ? (CF.unsafe_execute_trailing!(p, X, Y); Y) : mul!(Y, p, X))
    BL.BL_RECLAIM[] = () -> (GC.gc(); CUDA.reclaim())
    BL.BL_FREEMEM[] = () -> (hard = CUDA.memory_limits()[2]; fr = Int(CUDA.available_memory()) + Int(CUDA.cached_memory());      # cheap (no GC): driver-free + pool-cached bytes, bounded by the HARD memory limit of the pool
                             hard == 0 ? fr : min(fr, Int(hard) - Int(CUDA.used_memory())))
    BL.BL_FREEMEM_HOOK[] = BL.BL_FREEMEM[]
    BL.BL_USED_HOOK[] = () -> Int(CUDA.used_memory())
    BL.BL_MEMLOG[] = tag -> println("[BL mem] ", tag, ": free ", round(CUDA.available_memory() / 2^30; digits=2), " GiB, pool used ", round(CUDA.used_memory() / 2^30; digits=2), " GiB")
    BL.BL_MEMLOG_HOOK[] = BL.BL_MEMLOG[]
    get!(ENV, "BL_BLOCKTHREADS", "3")                          # concurrent blocks on the device (each ~1-2 GB of Float32 work arrays)
    return function (f, o)
        w = DD.KAWork(CUDABackend(), Float32)
        ctx = BL.bl_context(dn_noise; l_base=BL_BASE, filt=f, order=o, S=(f === nothing ? 48 : 64), hH=32, H2=24, B=64, dev_w=w, dev_engine=BL_PANENG[])      # block recursion on the device (Float32 per-cell data)
        p = DD.deepdisp_provider_ka(lays; order=o, filter=f, backend=CUDABackend(), T=Float32, work=w, export_level=BL_BASE, export_cb=BL.bl_capture_ka(ctx))
        return BL.bl_provider(p, ctx)
    end
end
const PROV_L = Dict{Any,Dict{String,Float64}}()
# IC-fast 4 (P17_GC_LEVEL=1): a full GC after every chain-level step (device memory of unreachable CuArrays / CUFFT plan buffers otherwise waits for an
# allocation failure), logged with the pool usage before and after
const GC_LEVEL = get(ENV, "P17_GC_LEVEL", "1") == "1"
function _level_gc(key, l)
    GC_LEVEL || return
    u0 = CUDA.used_memory(); t0 = time(); GC.gc(true); u1 = CUDA.used_memory()
    lg(@sprintf("  [dev] %s L%d: pool used %.2f GB -> %.2f GB after GC (%.1f s)", key, l, u0 / 1e9, u1 / 1e9, time() - t0))
end       # IC-fast 3: per-(chain, level) provider wall + device-op deltas -> ddprof_<stage>.toml
function write_ddprof(stage)
    isempty(PROV_L) && return
    d = Dict{String,Any}()
    for ((key, l), v) in PROV_L; d["$(key)_L$(l)"] = Dict(k => round(x; digits=3) for (k, x) in v if x > 0); end
    open(joinpath(wd, "ddprof_$(stage).toml"), "w") do io; TOML.print(io, d); end
    empty!(PROV_L)
end
function log_kaprof(stage)
    for (key, w) in KAWS
        lg(@sprintf("  %s %s: provider %.1f s; device ops: ", stage, key, get(PROV_T, key, 0.0)), join([@sprintf("%s %.1f", k, v) for (k, v) in sort(collect(w.prof); by=first)], ", "))
    end
    empty!(KAWS); empty!(PROV_T); write_ddprof(stage)
end
tmc = Dict{String,Float64}()
smax_in = R_T + 4 * h_top
# Cache identity (a stale cache must be impossible by construction): the file names carry a SHA-1 of the code that produced the sources (this script, the block-local files, fastsrc, every ZoomLPT src file),
# every P13_/P14_/P16_/P17_/BL_/DEEPDISP_/IC_FAST environment flag, and the hierarchy it was built from (MUSIC meta, transfer tables, inside ic.hdf5).  Any change gives a new name, so an old file is never reused.
function cache_signature()
    h = SHA.SHA1_CTX(); upd(x) = SHA.update!(h, x isa AbstractString ? Vector{UInt8}(x) : x)
    srcdir = dirname(pathof(ZoomLPT)); files = vcat([joinpath(@__DIR__, "prepare17.jl"), joinpath(@__DIR__, "..", "mask", "blocklocal.jl"), joinpath(@__DIR__, "..", "mask", "blocklocal_dev.jl"), joinpath(@__DIR__, "..", "icfast", "fastsrc.jl")],
                                                    [joinpath(srcdir, f) for f in sort(readdir(srcdir)) if endswith(f, ".jl")])
    for f in files; isfile(f) && (upd(basename(f)); upd(read(f))); end
    for (k, v) in sort(collect(ENV)); occursin(r"^(P1[3-7]_|BL_|DEEPDISP_|IC_FAST)", k) && upd(k * "=" * v * ";"); end
    for f in (joinpath(wd, "music_noise", "meta.txt"), joinpath(wd, "music_noise", "tf1.bin"), joinpath(wd, "music_noise", "tf2.bin"), joinpath(wd, "music_inside", "ic.hdf5"), joinpath(wd, "music_outside", "ic.hdf5")); isfile(f) && (upd(basename(f)); upd(read(f))); end
    bytes2hex(SHA.digest!(h))[1:20]
end
const CACHE_SIG = cache_signature(); lg("cache signature ", CACHE_SIG)
cin = haskey(ENV, "P17_CACHE_IN") ? ENV["P17_CACHE_IN"] : joinpath(wd, "cache", "src_in_$(CACHE_SIG).jls"); cout = joinpath(wd, "cache", "src_out_$(CACHE_SIG).jls")      # P17_CACHE_IN: an explicit src_in cache (the inside sources do not depend on the outside truncation)
# IC-fast 3: P17_SINGLE=1 (default on the fast GEO path): inside and outside DeepDisp in ONE sweep over the levels (tiered_sources_multi: every chain of both
# fields per level, one shared KAWork = one set of FFT plans/buffers, the delta converted once per level and field, threaded assembly; bit-identical sources)
# P17_TABLE_ONLY=1 (regeneration of table.h5 only): block-local runs skip the inside DeepDisp (the table is built from the outside sources alone), no particles / ics files / run.toml are made, exit after the table is written
const TABLE_ONLY = get(ENV, "P17_TABLE_ONLY", "0") == "1"
const SINGLE = GEO && !BLOCKLOCAL && get(ENV, "P17_SINGLE", "1") == "1" && !isfile(cin) && !isfile(cout)
function mkprov_shared(lays, w, fld)
    return function (f, o)
        key = "$(fld)_o$(o)_" * (f === nothing ? "unfilt" : "filt")
        p = DD.deepdisp_provider_ka(lays; order=o, filter=f, backend=CUDABackend(), T=Float32, work=w)
        return ld -> (ld isa Symbol ? p(ld) : (t0 = time(); p0 = copy(w.prof); r = p(ld); dt = time() - t0; PROV_T[key] = get(PROV_T, key, 0.0) + dt;
                      PROV_L[(key, ld.level)] = merge(Dict(k => v - get(p0, k, 0.0) for (k, v) in w.prof), Dict("wall" => dt, "dev_used_GB" => CUDA.used_memory() / 1e9)); _level_gc(key, ld.level); r))
    end
end
if SINGLE
    tic("deepdisp")
    geo_t = time(); geo_in = tiered_geometry(in1; q_ref, origin, rin, smax=smax_in); tmc["geometry_in"] = time() - geo_t
    out1 = music_job("outside", tf_out, s8_out); out1.levelmax == lmax || error("P17_SINGLE needs the full outside hierarchy (no P17_LCUT)")
    outm = outside_fields(out1, in1); led!("MUSIC density hierarchy outside (Float64)", out1; ev="live")
    geo_t = time(); geo_out = tiered_geometry(outm; q_ref, origin, rin); tmc["geometry_out"] = time() - geo_t
    led!("tier geometry inside (sel Int64 + qm 3xFloat64)", geo_in; ev="live"); led!("tier geometry outside", geo_out; ev="live")
    wsh = DD.KAWork(CUDABackend(), Float32)
    get(ENV, "P17_PREFETCH", "1") == "1" && DD.prefetch_fits(lays_in)        # IC-fast 3: the harmonic-design QRs of all levels on a host task, ahead of the sweep
    # IC-fast 4: from the first host-resident DeepDisp level on (DeepDisp.ka_level_bytes > DEEPDISP_KA_RESIDENT_GIB: level 28 = levels 26-28) the waiting
    # chains' carried states live on the host (P17_OFFLOAD_CELLS, default 2.5e8 cells: unchanged at levels 26/27, where only the finest level offloads)
    srcs = tiered_sources_multi([in1, outm], [geo_in, geo_out]; q_ref, D=Din, law, make_provider=[mkprov_shared(lays_in, wsh, "in"), mkprov_shared(lays_in, wsh, "out")], verbose=true, tm=tmc,
                                offload_cells=parse(Int, get(ENV, "P17_OFFLOAD_CELLS", "250000000")),
                                free_fields=get(ENV, "P17_FREE_FIELDS", "1") == "1", after_sweep=() -> (DD.ooc_release!(); DD._ka_release!(wsh); GC.gc(true)))
    src_in, src_out = srcs; srcs = nothing; geo_in = nothing; geo_out = nothing
    led!("NestedSources inside (qrel, V, li, psi x3, delta)", src_in; ev="live"); led!("NestedSources outside", src_out; ev="live")
    DD.ooc_release!(); DD._ka_release!(wsh)
    if get(ENV, "P17_FREE_FIELDS", "1") == "1"         # IC-fast 4: the MUSIC density hierarchies are not used after DeepDisp (level 28: ~90 GB of Float64)
        for m_ in (in1, out1, outm), lev in m_.levels; empty!(lev.fields); end
        GC.gc(true)
    end
    toc("deepdisp"); lg("  deepdisp (single pass) timers: ", string(tmc))
    lg(@sprintf("  shared KAWork device ops: "), join([@sprintf("%s %.1f", k, v) for (k, v) in sort(collect(wsh.prof); by=first)], ", "))
    lg("  providers: ", join([@sprintf("%s %.1f", k, v) for (k, v) in sort(collect(PROV_T); by=first)], ", ")); empty!(PROV_T); write_ddprof("deepdisp")
    lg(@sprintf("inside sources: %d cells in s < %.0f R_L", length(src_in), smax_in / RL))
end
if SINGLE
elseif TABLE_ONLY && BLOCKLOCAL; global src_in = nothing; lg("P17_TABLE_ONLY: inside sources skipped")
elseif isfile(cin); lg("loading cached src_in"); src_in = deserialize(cin)
else
    tic("deepdisp_in")
    src_in = GEO ? (geo_t = time(); geo_in = tiered_geometry(in1; q_ref, origin, rin, smax=smax_in); tmc["geometry"] = time() - geo_t; BLOCKLOCAL && (BL.PLAN_GEO[] = geo_in; BL.start_plan_async!(BL.bl_context(joinpath(wd, "music_noise"); l_base=BL_BASE, filt=nothing, order=2, S=48, hH=32, H2=24, B=64, dev_w=DD.KAWork(CUDABackend(), Float32), dev_engine=BL_PANENG[] === nothing ? (BL_PANENG[] = Panphasia.Engine(CUDABackend())) : BL_PANENG[])));          # block-local noise stores are planned from the whole tier geometry before the first gather
                    tiered_sources_law_geo(in1, geo_in; q_ref, D=Din, law, make_provider=(BLOCKLOCAL ? mkprov_bl(lays_in, joinpath(wd, "music_noise")) : mkprov_ka(lays_in)), verbose=true, tm=tmc)) :
             FAST ? tiered_sources_law_fast(in1; q_ref, D=Din, law, make_provider=mkprov_ka(lays_in), origin, rin, smax=smax_in, verbose=true, tm=tmc) :
                    tiered_sources_law(in1, in1; q_ref, D=Din, law, make_provider=mkprov, origin, rin, smax=smax_in, verbose=true)
    toc("deepdisp_in"); BLOCKLOCAL && BL.release_all!(); FAST && (lg("  deepdisp_in chains: ", string(tmc)); log_kaprof("deepdisp_in")); CACHE && serialize(cin, src_in)
    BLOCKLOCAL && (CUDA.synchronize(); lg("CUDA sync after deepdisp_in: OK (no pending device fault from the block-local tier)"))
end
(SINGLE || src_in === nothing) || lg(@sprintf("inside sources: %d cells in s < %.0f R_L", length(src_in), smax_in / RL))
SINGLE || (tic("music_outside"); global out1 = music_job("outside", tf_out, s8_out); toc("music_outside"))
if SINGLE
elseif FAST && out1.levelmax == lmax
    outm = outside_fields(out1, in1); mkprov_out = mkprov_ka(lays_in)
elseif FAST
    outm = outside_fields(out1, in1)                     # levels <= lcut: the outside run (layouts checked equal to the inside), finer: the inside layout, prolonged fields
    lc = out1.levelmax; lays_lc = [x for x in lays_in if x[1] <= lc]
    mkprov_out = (f, o) -> DD.prolong_provider(DD.deepdisp_provider_ka(lays_lc; order=o, filter=f, backend=CUDABackend(), T=Float32), lc, lays_in; backend=CUDABackend(), T=Float32, m=8)
else
    for (a, b) in zip(in1.levels, out1.levels); (a.start == b.start && a.n == b.n) || error("inside/outside layouts differ at level $(a.level)"); end
end
if SINGLE
elseif isfile(cout); lg("loading cached src_out"); src_out = deserialize(cout)
else
    tic("deepdisp_out"); empty!(tmc)
    src_out = (GEO && (out1.levelmax == lmax || BLOCKLOCAL)) ? (geo_t = time(); geo_out = tiered_geometry(outm; q_ref, origin, rin); tmc["geometry"] = time() - geo_t;
                    tiered_sources_law_geo(outm, geo_out; q_ref, D=Din, law, make_provider=mkprov_out, verbose=true, tm=tmc)) :
              FAST ? tiered_sources_law_fast(outm; q_ref, D=Din, law, make_provider=mkprov_out, origin, rin, verbose=false, tm=tmc) :
                     tiered_sources_law(out1, out1; q_ref, D=Din, law, make_provider=mkprov, origin, rin, verbose=false)
    toc("deepdisp_out"); FAST && (lg("  deepdisp_out chains: ", string(tmc)); log_kaprof("deepdisp_out")); CACHE && serialize(cout, src_out)
end
DD.use_engine!(nothing); StreamFFT.report(eng)
get(ENV, "P17_STOP", "") == "deepdisp" && (write_timing(); lg("stage deepdisp done (P17_STOP)"); exit(0))
tic("checks")
lg(@sprintf("outside sources: %d elements, tiling err %.2e (sum V / L^3 - 1); per level own cells: %s", length(src_out), ZL.nested_check_tiling(src_out), string(src_out.level_sizes)))
ZL.nested_check_tiling(src_out) < 1e-12 || error("outside tiling is not exact")
let mx = 0.0, bad = String[]
    for (il, l) in enumerate(src_out.levels)
        o = src_out.level_offsets[il]; n = src_out.level_sizes[il]; n == 0 && continue
        l == levelmin && continue
        dxl = src_out.level_dx[il]; qq = src_out.qrel                     # IC-fast 3: threaded max |qrel| (sqrt is monotone: = maximum of the sqrt'd vector)
        pm = zeros(Threads.nthreads() * 4); gax = Gact_ax[il]
        Threads.@threads for ch in 1:length(pm)
            lo = o + div((ch - 1) * n, length(pm)) + 1; hi = o + div(ch * n, length(pm)); m_ = 0.0
            @inbounds for e in lo:hi; m_ = max(m_, (l > MASKLVL ? max((qq[1, e] / gax[1])^2, (qq[2, e] / gax[2])^2, (qq[3, e] / gax[3])^2) : qq[1, e]^2 + qq[2, e]^2 + qq[3, e]^2)); end
            pm[ch] = m_
        end
        used = l > MASKLVL ? sqrt(maximum(pm)) + 0.866 * dxl / minimum(gax) : (sqrt(maximum(pm)) + 0.866 * dxl) / Gact[il]; mx = max(mx, used); used > 0.76 && push!(bad, @sprintf("level %d used/inscribed %.3f", l, used))
    end
    lg(@sprintf("max used/inscribed over levels: %.3f %s", mx, isempty(bad) ? "" : "WARN: " * join(bad, "; ")))
end
toc("checks")
# ---- frame from the OUTSIDE (filtered) field; table; hybrid particles (as P12)
src_in === nothing || lg("bulk psi (out - in): ", string(round.(src_out.bulk .- src_in.bulk, sigdigits=3)))
tic("mean_psi"); mpsi = ZL.nested_mean_psi(src_out, R_T); toc("mean_psi")
tic("nested_setup"); NS = ZL.nested_setup(src_out; R_N=R_T, w=w_factor * R_T, h_top, t=t_, l_max=24, mean_psi=mpsi, law=LT)
toc("nested_setup"); lg("nested_setup info: ", string(NS.info))
led!("NestedSetup minus its sources (indices, weights)", Base.summarysize(NS) - Base.summarysize(NS.src); ev="live")
a_run_t = 1 / (1 + z_run); D_end = ZL.lt_D(LT, a_run_t); D_end15 = ZL.lt_D(LT, a_end)
# IC-fast 3 (P17_OVERLAP): nested_valid_range (CPU, ~20 s at level 27) runs on a host task while the GPU builds the table SPECULATIVELY with
# D_run = min(1.002 D(z_run), 0.999 D_law_end), i.e. assuming 0.98 Dmax does not cut the run (it never has: Dmax = the grid end at levels 26/27);
# if the finished valid range does cut it, the table is rebuilt with the true D_run (the result is the round-2 table either way).
vr_grid = range(LT.D[1], LT.D[end]; length=120)
vr_dev = (FAST && get(ENV, "P17_VR_GPU", "0") == "1") ? :gpu : :cpu
const OVERLAP = FAST && get(ENV, "P17_OVERLAP", "1") == "1"
function finish_valid_range(vr)
    global D_run = min(D_end * 1.002, 0.98 * vr.Dmax, LT.D[end] * 0.999)
    lg(@sprintf("law range: a = %.5f..%.5f (z = %.2f..%.2f), D = %.5f..%.5f ; nested_valid_range Dmax = %.5f (z = %.2f) [grid end %.5f] ; D(z=%g) = %.5f, D(z=%g) = %.5f -> D_run = %.5f (z = %.2f)",
            LT.a[1], LT.a[end], 1 / LT.a[1] - 1, 1 / LT.a[end] - 1, LT.D[1], LT.D[end], vr.Dmax, 1 / ZL.lt_a(LT, min(vr.Dmax, LT.D[end])) - 1, vr.D[end], z_end, D_end15, z_run, D_end, D_run, 1 / ZL.lt_a(LT, D_run) - 1))
    D_run >= D_end || lg(@sprintf("WARNING: the run is cut at z = %.2f (D_run %.5f < D(z_run) %.5f)", 1 / ZL.lt_a(LT, D_run) - 1, D_run, D_end))
    D_run < 1.1 * LT.D[1] && error("table valid only to D_max < 1.1 D_start")
    return D_run
end
if OVERLAP
    vr_t0 = time(); vr_task = Threads.@spawn (v = ZL.nested_valid_range(NS; Dgrid=vr_grid, device=vr_dev); (v, time() - vr_t0))
    D_run = min(D_end * 1.002, LT.D[end] * 0.999)                  # the speculative D_run
else
    tic("valid_range"); vr = ZL.nested_valid_range(NS; Dgrid=vr_grid, device=vr_dev); toc("valid_range"); finish_valid_range(vr)
end
# (c) the frame question: zone-N mean displacement of the inside (unfiltered) and outside (filtered) fields, per order, in units of R_T at D(a_start) and D(z_end)
tic("frames"); src_in === nothing || let mi = ZL.nested_mean_psi(src_in, R_T), mo = mpsi
    for (lab, D) in (("a_start", LT.D[1]), ("z=15", D_end15))
        w = ZL.lt_weights(LT, D)[1:size(mi, 2)]; xi = [sum(w[o] * mi[c, o] for o in eachindex(w)) for c in 1:3]; xo = [sum(w[o] * mo[c, o] for o in eachindex(w)) for c in 1:3]
        lg(@sprintf("FRAME (i) %s: zone-N mean displacement  inside(unfiltered) %s  outside(filtered, the table frame) %s  difference %.3e = %.3e R_T (|outside| %.3e)", lab,
                    string(round.(xi, sigdigits=4)), string(round.(xo, sigdigits=4)), norm(xi .- xo), norm(xi .- xo) / R_T, norm(xo)))
    end
end
toc("frames")
# IC-fast 3 (P17_OVERLAP=1): the particles (hybrid_particles + the ics.h5 / ics_tiers.h5 writes) are made on a host task while the GPU builds the table
ip = joinpath(wd, "ics.h5")
# Round 5: P17_ICS_FORMAT = 2: deepzoom-ics/2 (ZoomLPT/src/deepzoom_ics2.jl, 31 B/particle: Float32 xrel - qrel and prel, Int16 lattice offsets,
# UInt8 level), the particles made block by block from src_in and written as produced (no hybrid_particles arrays: 112 B/particle less on the host);
# P17_ICS_FORMAT = 1 (default for now): the legacy hybrid_particles + deepzoom-ics/1 file.  Both are read by ZL.read_deep_zoom_ics (run17.jl).
const ICS_FORMAT = parse(Int, get(ENV, "P17_ICS_FORMAT", "1"))
function make_ics()
    t0 = time(); nzone = NS.info.n_N; sumV_N = sum(NS.src.V[NS.idxN])
    ats = Dict("R_N" => R_T, "R_T" => R_T, "levelmax" => lmax, "spec" => "zoom_P17", "descriptor" => DESC13)
    if ICS_FORMAT == 2
        w = ZL.write_deep_zoom_ics_streamed(ip, src_in, R_T; a0, Omega_m=COSMO13.Omega_m, law=LT, attrs=ats, origin)
        th = time() - t0; t1 = time(); n_ = w.n; levv = w.level; sumV_in = w.sumV; pf0 = w.p_f0
        DD.ledger!("particles level (UInt8, v2 writer)", levv; tag="hybrid (host task)")
        lg(@sprintf("ics.h5 deepzoom-ics/2: %d particles, %.1f B/particle, qrel %s (%s), V %s, Float32 error max %.2e h^-1Mpc, per level (own cells) max %.2e, prel rel %.2e, written in %.1f s",
                    n_, filesize(ip) / n_, w.qrel_mode, string(w.qidx_type), w.V_mode, w.dxq_err_max, maximum(w.dxq_err_cells), w.prel_relerr_max, th))
    else
        ic = ZL.hybrid_particles(src_in, R_T; a0, Omega_m=COSMO13.Omega_m, law=LT); th = time() - t0
        for k in (:xrel, :p, :prel, :qrel, :V, :level); haskey(ic, k) && DD.ledger!("particles $(k)", getfield(ic, k); tag="hybrid (host task)"); end
        n_ = length(ic.V); levv = ic.level; sumV_in = sum(ic.V); pf0 = ic.p_f0
        t1 = time(); ZL.write_deep_zoom_ics(ip, ic; attrs=ats, origin); ic = nothing
    end
    tier_of = Int8.(lmax .- levv); levv = nothing
    n_ == nzone || error("particle count $n_ != table zone-N element count $nzone")
    abs(sumV_in / sumV_N - 1) < 1e-12 || error("particle volume differs from the table's zone N")
    lg(@sprintf("S2(a) partition: %d particles = table zone-N elements, sum V ratio - 1 = %.2e", n_, sumV_in / sumV_N - 1))
    lg("particles per tier: ", join([@sprintf("t%d:%d", j, count(==(j), tier_of)) for j in 0:J-1], " "), @sprintf(" ; total %d ; |p_f0| %.3e", n_, norm(pf0)))
    h5open(joinpath(wd, "ics_tiers.h5"), "w") do h
        h["tier"] = tier_of; h["r_out"] = [t.r_out for t in lay.tiers]; h["r_in"] = [t.r_in for t in lay.tiers]; h["d"] = [t.d for t in lay.tiers]
        MASK === nothing || (ZL.write_tier_mask(h, MASK); h["mask_centre"] = collect(qc0); h["n_mask_tiers"] = KMASK)
        BLOCKLOCAL && (h["blocklocal"] = 1; h["blocklocal_base_level"] = BL_BASE; h["blocklocal_noise_filter"] = "sharp"; h["blocklocal_halo_fine"] = 32; h["blocklocal_halo_coarse"] = 48; h["blocklocal_halo_coarse_filtered"] = 64; h["blocklocal_restricted_levmin1"] = 1; h["blocklocal_levmax"] = lmax)
    end
    return (; n=n_, th, tw=time() - t1)
end
ics_task = (OVERLAP && !TABLE_ONLY) ? Threads.@spawn(make_ics()) : nothing
if !OVERLAP && !TABLE_ONLY
    tic("hybrid"); ics_res = make_ics(); toc("hybrid")
end
function build_table(D_run)
    ZL.generate_table_nested(NS; N_t=NTAB, Drange=(LT.D[1] * DSTART, D_run), device=:gpu, Omega_m=COSMO13.Omega_m, filter_kc=kc, filter_n=nsg, rel_frame=true,
                               cosmology=Dict("box_size" => L, "Omega_m" => COSMO13.Omega_m, "Omega_b" => COSMO13.Omega_b, "H0" => COSMO13.H0, "sigma_8" => s8_in, "n_s" => COSMO13.nspec, "z_start" => ZSTART13),
                               provenance=Dict("panphasia_descriptor" => DESC13, "p16" => "level-$(LEV), R_f = 2.6 R_L, P13c layout, table D domain from D(a_start), law to z=8; selected 3-sigma 1e6 Msun target; all-matter ODE growth law rank 2, CLASS delta_m z=200, spherical tiers, level-$(LEV) particles", "target_nu" => tgt["nu_sigma"]), growth=ZL.law_dict(LT, law))
end
tic("table"); tab = build_table(D_run); toc("table")
if OVERLAP
    tic("valid_range_wait"); vr, tvr = fetch(vr_task); toc("valid_range_wait"); tdone["valid_range_task"] = tvr
    lg(@sprintf("  nested_valid_range on the host task (overlapped with the table): %.1f s", tvr))
    Dspec = D_run; finish_valid_range(vr)
    if D_run != Dspec
        lg(@sprintf("  the valid range cuts the run (D_run %.5f != speculative %.5f): table rebuilt", D_run, Dspec))
        tic("table_rebuild"); tab = build_table(D_run); toc("table_rebuild")
    end
end
tab.criterion["q_ref_level"] = origin.level; tab.criterion["q_ref_idx2"] = join(string.(origin.idx2), ",")
ZL.GPU_LAST[] isa NamedTuple && haskey(ZL.GPU_LAST[], :timers) && lg("  table timers: ", join([@sprintf("%s %.1f", k, v) for (k, v) in sort(collect(ZL.GPU_LAST[].timers); by=first)], ", "), " ; M = ", ZL.GPU_LAST[].M)
tic("write_table"); tp = joinpath(wd, "table.h5"); ZL.write_table(tp, tab); toc("write_table")
lg(@sprintf("table: D in [%.5f, %.5f], shell %d elements (order %d)", tab.domain[1], tab.domain[2], length(tab.shell.V), tab.lpt_order))
TABLE_ONLY && (write_timing(); lg("table written (P17_TABLE_ONLY): ", tp, " sha256 root checksum in the file"); exit(0))
if OVERLAP
    tic("ics_wait"); ics_res = fetch(ics_task); toc("ics_wait")
    lg(@sprintf("  particles on the host task (overlapped with the table): hybrid %.1f s, ics writes %.1f s", ics_res.th, ics_res.tw))
    tdone["hybrid_task"] = ics_res.th; tdone["write_ics_task"] = ics_res.tw
end
tic("write")
a_run = min(ZL.lt_a(LT, D_run), a_run_t)
cfg = Dict{String,Any}("name" => (FAST ? "zoom_P17fast" : "zoom_P17"), "table" => tp, "ics" => ip, "tiers" => joinpath(wd, "ics_tiers.h5"), "Omega_m" => LT.bg.Ωc + LT.bg.Ωb, "NB" => lay.NB, "L" => lay.L_dom, "h_top" => h_top,
                       "levelmax" => lmax, "dx_fine" => dxf, "J" => J, "a_start" => a0, "a_end" => a_run, "z_end_requested" => z_run, "z_end_valid" => 1 / a_run - 1,
                       "R_f" => R_f, "mask_tiers" => KMASK, "R_N" => R_T, "R_T" => R_T, "R_S" => R_S, "t" => t_, "R_L" => RL, "target_centre" => qc0, "target_nu" => tgt["nu_sigma"],
                       "n_particles" => ics_res.n, "tier_d" => [t.d for t in lay.tiers], "tier_rout" => [t.r_out for t in lay.tiers], "tier_eps" => [t.eps for t in lay.tiers], "source_mode" => "all")
open(joinpath(wd, "run.toml"), "w") do io; TOML.print(io, cfg); end
toc("write"); write_timing()
MEM_ON[] = false
lg(@sprintf("PREP DONE in %.1f s wall (%.2f h); peak RSS %.1f GB (Sys.maxrss)", time() - T0, (time() - T0) / 3600, Sys.maxrss() / 1e9))
