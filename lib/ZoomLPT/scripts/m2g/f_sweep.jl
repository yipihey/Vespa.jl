# Step 4a, cheap halo sweep: f only (noise + convolution + splice + restrict/cut, NO MG / 2LPT / x) on 3-level noise dirs (meta from MUSIC noise_external runs), both IC definitions.
#   flock gpu.lock numactl --cpunodebind=6 --preferred=6 julia -t 8 --project=../p10 f_sweep.jl <sweep dir> <ref cfg> <cfg1> <cfg2> ...
# For each definition (meyer = MUSIC default + patch Nyquist; cinf = C-inf window + zero Nyquist) the reference is the largest-halo cfg; per level the difference f_cfg - f_ref on the common
# Poisson-box interior (shrunk by mrg=8 cells; level mean removed): overall rel rms, and in the band lambda = 6-24 cells (Hann-tapered cube crop, bandpassed FFT).
using Printf, Statistics, KernelAbstractions, CUDA, FFTW, Panphasia
FFTW.set_num_threads(8)
include(joinpath(@__DIR__, "../../src/m2g_ic.jl")); using .M2GIC
import ZoomLPT; const ZL = ZoomLPT; const DD = ZL.DeepDisp; const SP = ZL.Species; const P = Panphasia
sdir = ARGS[1]; refcfg = ARGS[2]; cfgs = ARGS[3:end]; be = CUDABackend(); mrg = 8; const EX = 24
TFFILE = "/zpool/nvme/data/tabel_scratch/music_gpu_port/l27/tf_inside_class.txt"
tf1 = DD.read_tf_table(joinpath(sdir, refcfg, "dump", "tf1.bin")); tfu1 = tf1.u0 + tf1.du * (tf1.n - 1)
tab = SP.music_file_kernel(TFFILE, :delta_matter; n=1 << 20, u0=SP.KERNEL_U0, u1=max(SP.KERNEL_U1, tfu1))
function fields(cfg, def)
    dir = joinpath(sdir, cfg, "dump")
    def == :cinf ? (DD.set_splice_window!(:cinf); P.set_nyquist!(:zero)) : (DD.set_splice_window!(:meyer); P.set_nyquist!(:patch))
    pm = P.music_meta(dir); pe = P.Engine(be)
    noise = (l, np) -> (g = P.level_geom(pm, l); Tuple(g.n) == Tuple(np) || error("geom $l"); P.level_noise(pe, g; Tw=Float64, device_gib=16))
    t0 = time()
    rc = DD.music_conv(dir; backend=be, T=Float32, wait=false, noise, dc_fix=false, tabs=[tab])
    g = DD.music_conv_finish(rc.meta, rc.data[1]); meta = rc.meta
    @printf("  [%s %s] f in %.1f s\n", def, cfg, time() - t0); return g, meta
end
smooth(n) = (while true; m = n; for p in (2, 3, 5, 7); while m % p == 0; m ÷= p; end; end; m == 1 && return n; n -= 1; end)
hann(n) = [sin(π * (i - 0.5) / n)^2 for i in 1:n]
function bandrms(A, lo, hi)      # rms of the A components with lambda in [lo, hi] cells (cube-cropped, Hann-tapered)
    n = size(A, 1); w = hann(n); W = reshape(w, :, 1, 1) .* reshape(w, 1, :, 1) .* reshape(w, 1, 1, :)
    F = rfft(Float64.(A) .* W); s = 0.0; c = 0
    for i in 1:size(F, 3), j in 1:size(F, 2), k in 1:size(F, 1)
        kx = i - 1 > n ÷ 2 ? i - 1 - n : i - 1; ky = j - 1 > n ÷ 2 ? j - 1 - n : j - 1; kz = k - 1; kk = sqrt(kx^2 + ky^2 + kz^2)
        (kk >= n / hi && kk <= n / lo) && (s += abs2(F[k, j, i]); c += 1)
    end
    return sqrt(s)
end
function cmp(gA, mA, gB, mB, l)
    # particle-equivalent region: the whole common Poisson box of level l minus the footprint of the child's Poisson box (the cells that carry level-l particles); the finest level: its whole box.
    # Reported: rel rms (level mean removed) over all those cells, over the outer shell (<= 8 cells from the candidate box edge) and over d in (8, 24]  [d = distance to the box edge]
    pa = mA.lev[l]; pb = mB.lev[l]
    lo = ntuple(a -> max(pa.p_abs[a], pb.p_abs[a]), 3); hi = ntuple(a -> min(pa.p_abs[a] + pa.p_n[a], pb.p_abs[a] + pb.p_n[a]) - 1, 3)
    n = ntuple(a -> hi[a] - lo[a] + 1, 3)
    ia(a) = lo[a] - pa.p_abs[a] + 1; ib(a) = lo[a] - pb.p_abs[a] + 1
    A = gA[l][ia(3):ia(3)+n[3]-1, ia(2):ia(2)+n[2]-1, ia(1):ia(1)+n[1]-1]; B = gB[l][ib(3):ib(3)+n[3]-1, ib(2):ib(2)+n[2]-1, ib(1):ib(1)+n[1]-1]
    lm = mA.levelmax; ch = l < lm ? mB.lev[l+1] : nothing
    clo = ch === nothing ? nothing : ntuple(a -> ch.p_abs[a] ÷ 2, 3); chi = ch === nothing ? nothing : ntuple(a -> (ch.p_abs[a] + ch.p_n[a]) ÷ 2 - 1, 3)
    num = zeros(3); den = zeros(3); cnt = zeros(Int, 3); sa = zeros(3); sd = zeros(3)
    for i in 1:n[1], j in 1:n[2], k in 1:n[3]
        x = lo[1] + i - 1; y = lo[2] + j - 1; z = lo[3] + k - 1
        (ch !== nothing && clo[1] <= x <= chi[1] && clo[2] <= y <= chi[2] && clo[3] <= z <= chi[3]) && continue
        d = min(x - pb.p_abs[1], y - pb.p_abs[2], z - pb.p_abs[3], pb.p_abs[1] + pb.p_n[1] - 1 - x, pb.p_abs[2] + pb.p_n[2] - 1 - y, pb.p_abs[3] + pb.p_n[3] - 1 - z)
        c = d <= 7 ? 2 : (d <= 23 ? 3 : 1); a = Float64(A[k, j, i]); df = Float64(B[k, j, i]) - a
        for q in (1, c); (q == 1 && c != 1) || q == c ? (sa[q] += a; sd[q] += df; num[q] += df^2; den[q] += a^2; cnt[q] += 1) : nothing; end
        c != 1 && (sa[1] += a; sd[1] += df; num[1] += df^2; den[1] += a^2; cnt[1] += 1)
    end
    r(q) = cnt[q] == 0 ? NaN : sqrt(max(num[q] / cnt[q] - (sd[q] / cnt[q])^2, 0) / max(den[q] / cnt[q] - (sa[q] / cnt[q])^2, eps()))
    return r(1), r(2), r(3), cnt[1]
end
for def in (:meyer, :cinf)
    gR, mR = fields(refcfg, def)
    for cfg in cfgs
        g, m = fields(cfg, def)
        for l in mR.levelmin:mR.levelmax
            l == mR.levelmin && continue
            t, e1, e2, nc = cmp(gR, mR, g, m, l)
            @printf("RES %-5s %-9s L%02d cells %9d  all %.3e  d<=7 %.3e  d8-23 %.3e\n", def, cfg, l, nc, t, e1, e2)
        end
        flush(stdout)
    end
end
println("===== EXIT 0 =====")
