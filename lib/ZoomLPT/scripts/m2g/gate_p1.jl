# P1 gate (docs: /zpool/nvme/data/tabel_scratch/music_gpu_port/port_plan.md): the device MUSIC convolution (musicconv.jl) vs the MUSIC2 reference dump
# (music-ref branch music2-deep-gpuref, MUSIC_DUMP_DIR), per level, interior cells only.
#   flock /zpool/nvme/data/tabel_scratch/gpu.lock numactl --cpunodebind=6 --preferred=6 \
#     julia -t 8 --project=lib/ZoomLPT/scripts/p10 lib/ZoomLPT/scripts/m2g/gate_p1.jl <ref dump dir> <noise/meta dir> [cuda|cpu] [music|panphasia]
# <noise/meta dir> = a music-icfast `noise_only = yes, noise_dump` directory of the SAME config (meta.txt, tf1.bin, noise_LXX.bin).
# Stages compared: delta_TF (after convolution + Fourier splice + unpad), f (after coarsen_density + cut_patch + normalize_density).
using KernelAbstractions, Printf, Statistics, FFTW
FFTW.set_num_threads(8)
import ZoomLPT; const ZL = ZoomLPT; const DD = ZL.DeepDisp
const BE = length(ARGS) >= 3 ? ARGS[3] : "cuda"
const NS = length(ARGS) >= 4 ? ARGS[4] : "music"
# MUSIC's resolved dc_fix of the reference conf: unset in the conf and levelmax <= 30 -> dc_fix = no (historic constant added to the first N entries of the padded layout)
const DCFIX = length(ARGS) >= 5 ? parse(Bool, ARGS[5]) : false
startswith(BE, "cuda") && (using CUDA)
refdir, dir = ARGS[1], ARGS[2]
backend, T = BE == "cuda" ? (CUDABackend(), Float32) : (KernelAbstractions.CPU(), Float64)

# reference dump: raw Float64, MUSIC C order [x][y][z] -> Julia (z, y, x)
function readref(tag, l, n)
    A = Array{Float64,3}(undef, n[3], n[2], n[1])
    open(io -> read!(io, A), joinpath(refdir, @sprintf("%s_L%02d.f64", tag, l)))
    return A
end
function cmp(a, b)
    d = a .- b
    rms = sqrt(mean(abs2, d)) / sqrt(mean(abs2, b)); mx = maximum(abs, d)
    return rms, mx, mx / maximum(abs, b)
end

noise = nothing
if NS == "panphasia"          # PANPHASIA white noise generated on the same backend (lib/Panphasia) instead of MUSIC's noise_LXX.bin
    using Panphasia; const P = Panphasia
    pm = P.music_meta(dir); pe = P.Engine(backend)
    noise = (l, np) -> (g = P.level_geom(pm, l); Tuple(g.n) == Tuple(np) || error("geom $l"); P.level_noise(pe, g))
end
t0 = time()
r = DD.music_conv(dir; backend, T, wait=false, noise, dc_fix=DCFIX)
@info "music_conv" BE T DCFIX time = time() - t0 r.times
meta = r.meta; d = r.data[1]
println("== stage delta_TF (device Float$(sizeof(T) * 8)) vs MUSIC delta_TF, per level: rel rms, max abs, max abs / max|ref|")
ok = true
for l in meta.levelmin:meta.levelmax
    n = meta.lev[l].tf_n
    rms, mx, rel = cmp(d[l], readref("delta_TF", l, n))
    @printf("delta_TF L%02d n=%s  rel_rms %.3e  max_abs %.3e  max_rel %.3e\n", l, string(n), rms, mx, rel)
end
g = DD.music_conv_finish(meta, d)
println("== stage f (coarsen + cut_patch + normalize_density) vs MUSIC f")
gate = 1e-6
for l in meta.levelmin:meta.levelmax
    n = meta.lev[l].p_n
    size(g[l]) == (n[3], n[2], n[1]) || error("level $l size $(size(g[l])) != $n")
    rms, mx, rel = cmp(g[l], readref("f", l, n))
    pass = rms <= gate; global ok &= pass
    @printf("f L%02d n=%s  rel_rms %.3e  max_abs %.3e  max_rel %.3e  %s\n", l, string(n), rms, mx, rel, pass ? "PASS" : "FAIL")
end
println(ok ? "P1 GATE PASS (rel rms <= $gate, all levels)" : "P1 GATE FAIL")
println("===== EXIT $(ok ? 0 : 1) =====")
