# ic-l29: CPU-only inside-field particle ICs on the mask hybrid (no GPU, no table): MUSIC noise dump (stage music of prepare17, P17_NOISE_GEN=music) -> CPU Float64 convolution
# -> tiered geometry with the mask tiers -> chains (CPU KA provider) -> deepzoom-ics/2 particles, by ONE of two routes:
#   mode mem    in-memory sources (tiered_sources_multi) + write_deep_zoom_ics_streamed         (the existing generator)
#   mode stream level-streamed store (levelstream_sources, rmax = R_T) + write_deep_zoom_ics_levelstream  (Task B)
# The layout is prepare17's (same functions, same pad rule, design R_T0 for the MUSIC padding, final R_T given).  Peak RSS is logged.
#   P17_MASK=<cells.h5> julia -t 32 --project=../p10 ics_cpu.jl <mem|stream> <wd with music_noise/, music_inside/> <LEV> <outdir> [R_T in R_L (default 14.2)]
using ZoomLPT, HDF5, TOML, Printf, Statistics, LinearAlgebra, KernelAbstractions, FFTW
FFTW.set_num_threads(parse(Int, get(ENV, "ICS_FFTW_THREADS", "24"))); LinearAlgebra.BLAS.set_num_threads(4)
const ZL = ZoomLPT; const DD = ZL.DeepDisp
# ICS_BACKEND=cuda: the same script on the GPU (Float32 chains, Float64 device convolution as prepare17); run it under the gpu.lock (scripts/mask/gates_gpu.sh pattern)
const USE_CUDA = get(ENV, "ICS_BACKEND", "cpu") == "cuda"; USE_CUDA && @eval using CUDA
include(joinpath(@__DIR__, "..", "p13b", "common13.jl")); include(joinpath(@__DIR__, "..", "p13b", "lin13.jl")); include(joinpath(@__DIR__, "..", "p12", "tiered.jl"))
include(joinpath(@__DIR__, "..", "icfast", "fastsrc.jl")); include(joinpath(@__DIR__, "..", "icfast", "levelstream.jl"))
mode = ARGS[1]; wd = ARGS[2]; LEV = parse(Int, ARGS[3]); out = ARGS[4]; mkpath(out); RTRL = length(ARGS) >= 5 ? parse(Float64, ARGS[5]) : 14.2
logf = open(joinpath(out, "ics_cpu_$(mode).log"), "a"); lg(args...) = (s = string(args...); println(s); println(logf, s); flush(logf))
hwm() = (for l in eachline("/proc/self/status"); startswith(l, "VmHWM:") && return parse(Int, split(l)[2]) / 1e6; end; NaN)
T0 = time(); L = BOX13; RL = 0.0575; levelmin = 9; USED = 0.7; w_factor = 0.64; R_f = 0.15; NT = 6; tau = 0.4
a0 = 1 / (1 + ZSTART13); Din = ZL.lcdm_growth_ratio(ZSTART13; Om=COSMO13.Omega_m)
mf = ENV["P17_MASK"]
MASK = h5open(mf, "r") do h; cc = Int.(read(h["cells"])); lv = Int(read(HDF5.attributes(h)["lvl"]))
    ZL.build_tier_mask(cc, lv; lmax=LEV, K=LEV - lv, dil=parse(Int, get(ENV, "P17_MASK_DIL", "2")), buf=(bs = get(ENV, "P17_MASK_BUF", "auto"); bs == "auto" ? max(1, ceil(Int, 17 * (L / 2.0^LEV) / (L / 2.0^lv) - 1e-9)) : parse(Int, bs))); end
KM = ZL.ntiers(MASK); qc0 = collect(Float64.(ZL.mask_centre(MASK, L)))
LAYF(; R_T, n_tiers) = ZL.mask_layout(MASK; R_f, R_T, L, n_tiers_sph=n_tiers - KM, levelmin, R_L=RL, w_factor)
# ---- layout exactly as prepare17: the MUSIC padding from the design layout, the tiers from the final R_T
R_T0 = 16.5 * RL; lay0 = LAYF(; R_T=R_T0, n_tiers=NT + KM); lmax = lay0.lmax; dxf = lay0.dx_f; J = lay0.J; h_top = lay0.h_top
R_S0 = R_T0 * (1 + w_factor); t0_ = 4h_top; Rcov0 = R_S0 + t0_ / 2 + h_top
E_f = (lay0.tiers[1].r_out + 3.5 * dxf * 2) / USED + dxf; pad = 16
okpad(G, lay, Rcov) = all(t -> (t.j == J - 1 ? Rcov : t.r_out) + 3.5 * t.d <= USED * G[lmax-t.j-levelmin+1] * (1 + 1e-9), lay.tiers)
G = ZL.music_patch_extents(; E_f, lmax, levelmin, padding=pad, L)
while !okpad(G, lay0, Rcov0); global pad += 1; global G = ZL.music_patch_extents(; E_f, lmax, levelmin, padding=pad, L); end
R_T = RTRL * RL; lay = LAYF(; R_T, n_tiers=J); R_S = lay.R_S; t_ = 4 * lay.h_top; Rcov = R_S + t_ / 2 + lay.h_top
okpad(G, lay, Rcov) || error("final layout violates the used-fraction rule")
rin, rout = tier_rin(lay, Rcov; lmax, levelmin, G, L, used_frac=USED); rin = ZL.mask_rin!(Dict{Int,Any}(rin), MASK)
lg(@sprintf("[%s] LEV %d: %d tiers (%d mask), pad %d, R_T %.4f, centre %s", mode, LEV, J, KM, pad, R_T, string(round.(qc0, digits=5))))
# ---- the convolved density hierarchy (inside TF) on the CPU
dn = joinpath(wd, "music_noise"); sh = ZL.music_domain_shift(joinpath(wd, "music_inside", "music.conf_log.txt")); t1 = time()
BE = USE_CUDA ? Base.invokelatest(() -> CUDA.CUDABackend()) : KernelAbstractions.CPU(); TC = USE_CUDA ? Float32 : Float64
r = ZL.music_conv_fields(dn; backend=BE, T=Float64, wait=true, shift=sh); in1 = r.fields[1]; r = nothing; GC.gc()
lg(@sprintf("conv: %d levels %d..%d in %.0f s, RSS HWM %.1f GB", length(in1.levels), in1.levelmin, in1.levelmax, time() - t1, hwm()))
q_ref = collect(ZL.music_level_center(in1, in1.levelmax; near=qc0)); origin = ZL.lattice_origin(in1, in1.levelmax)
lg("finest patch centre offset from the mask centre [finest cells]: ", string(round.((q_ref .- qc0) ./ dxf, digits=2)), "; patches ", join(["$(lv.level):$(lv.n[1])" for lv in in1.levels[end-5:end]], " "))
# ---- growth law as prepare17
bg, lt = load_lin13(); kt = exp.(lt.lnk[:m]); kmaxc = kt[end]
law = ode_law_all(lt; kband=(kt[1] * 1.0001, kmaxc), arange=(exp(lt.lna[1]), min(1 / (1 + 8.0), exp(lt.lna[end]))), nodes=600, scale=Din)
LT = ZL.LawTime(law, bg; order2=true, kref=π / (L / 2.0^LEV))
lays = music_layouts(in1); be = BE; smax_in = R_T + 4 * lay.h_top
geo = tiered_geometry(in1; q_ref, origin, rin, smax=smax_in)
lg("selected cells per level: ", join(["$(g.level):$(length(g.sel))" for g in geo], " "))
mkp = (f, o) -> DD.deepdisp_provider_ka(lays; order=o, filter=f, backend=be, T=TC, work=wshare)
wshare = DD.KAWork(be, TC)
function run_mode(mode)
    local ip = joinpath(out, "ics_$(mode).h5"); ats = Dict("R_N" => R_T, "R_T" => R_T, "levelmax" => lmax, "spec" => "zoom_P17_maskcpu")
    t1 = time(); local w
    if mode == "mem"
        src = tiered_sources_multi([in1], [geo]; q_ref, D=Din, law, make_provider=[mkp], verbose=true)[1]
        lg(@sprintf("[mem] sources: %d elements, RSS HWM %.1f GB, %.0f s", length(src), hwm(), time() - t1))
        w = ZL.write_deep_zoom_ics_streamed(ip, src, R_T; a0, law=LT, attrs=ats, origin); src = nothing; GC.gc()
    else
        sp = joinpath(out, "store_$(mode).h5")
        levelstream_sources(in1, geo; q_ref, D=Din, law, make_provider=mkp, path=sp, rmax=R_T, verbose=true)
        lg(@sprintf("[stream] store %s: %.2f GB, RSS HWM %.1f GB, %.0f s", sp, filesize(sp) / 1e9, hwm(), time() - t1))
        w = ZL.write_deep_zoom_ics_levelstream(ip, sp, R_T; a0, law=LT, attrs=ats, origin)
    end
    n_ = w.n; tier_of = Int8.(lmax .- w.level)
    lg(@sprintf("[%s] ics %s: %d particles, %.1f B/particle, RSS HWM %.1f GB, total %.0f s", mode, ip, n_, filesize(ip) / n_, hwm(), time() - T0))
    lg("[", mode, "] particles per tier: ", join([@sprintf("t%d:%d", j, count(==(j), tier_of)) for j in 0:J-1], " "))
    h5open(joinpath(out, "ics_tiers_$(mode).h5"), "w") do h
        h["tier"] = tier_of; h["r_out"] = [t.r_out for t in lay.tiers]; h["r_in"] = [t.r_in for t in lay.tiers]; h["d"] = [t.d for t in lay.tiers]; ZL.write_tier_mask(h, MASK)
    end
    open(joinpath(out, "run_$(mode).toml"), "w") do io; TOML.print(io, Dict("ics" => ip, "tiers" => joinpath(out, "ics_tiers_$(mode).h5"), "R_T" => R_T, "levelmax" => lmax, "J" => J)); end
end
for md in (mode == "both" ? ["stream", "mem"] : [mode]); run_mode(md); end
if mode == "both"
    same = Ref(true)
    h5open(joinpath(out, "ics_mem.h5")) do a; h5open(joinpath(out, "ics_stream.h5")) do b
        for k in ("dxq", "prel", "level", "qidx", "mean_psi", "level_fc"); eq = read(a[k]) == read(b[k]); same[] &= eq; lg("  dataset ", k, ": ", eq ? "IDENTICAL" : "DIFFERENT"); end
        for k in keys(HDF5.attributes(a)); (k == "dxq_err_max" || true) || continue; eq = read(HDF5.attributes(a)[k]) == read(HDF5.attributes(b)[k]); eq || (same[] = false; lg("  attribute ", k, " differs")); end
    end; end
    lg("STREAM == MEM (all datasets and attributes): ", same[])
end
lg("===== DONE ", mode)
