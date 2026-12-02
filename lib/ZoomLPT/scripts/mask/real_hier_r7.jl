# R7 (real spliced PANPHASIA hierarchy, CPU): (1) what the u0 taper removes from psi1 and the velocities, per level; (2) block-local psi1 / velocity error, sharp noise vs taper, h = 32, 48.
# Reference: DeepDisp.music_conv levels 9..LV (stage 1c); fields psi = i k/k^2 delta, velocity = psi x Bv(k), Bv = Gc(k)/dc(k) of CLASS normalised to its k -> inf value (species table), spectral on the padded patch.
# usage: julia -t 32 --project=../p10 real_hier_r7.jl <meta25 dir> [levels e.g. 18,20,22,24,25] [B=64] [nblocks=2]
using Panphasia, ZoomLPT, KernelAbstractions, FFTW, Random, Statistics, Printf
const P = Panphasia; const DD = ZoomLPT.DeepDisp; const ZL = ZoomLPT; const SP = ZL.Species
include(joinpath(@__DIR__, "..", "p13b", "lin13.jl"))
dn = ARGS[1]; levs = parse.(Int, split(length(ARGS) >= 2 ? ARGS[2] : "18,20,22,24,25", ",")); B = length(ARGS) >= 3 ? parse(Int, ARGS[3]) : 64; nbl = length(ARGS) >= 4 ? parse(Int, ARGS[4]) : 2
FFTW.set_num_threads(8); Random.seed!(5)
pm = P.music_meta(dn); e = P.Engine(KernelAbstractions.CPU()); L = 16384.0; m = 4; LV = pm.levelmax; a0 = 0.004975124378109453
bg, lt = load_lin13(); rc = k -> SP.class_ratio(lt, :Gc, :dc, min(k, 2.6e4), a0); rinf = rc(2.6e4); BV_LK = collect(range(log(1e-3), log(2.6e4); length=3000)); BV_V = [rc(exp(x)) / rinf for x in BV_LK]
Bv(k) = (u = (log(clamp(k, 1e-3, 2.6e4)) - BV_LK[1]) / (BV_LK[2] - BV_LK[1]); i = clamp(floor(Int, u) + 1, 1, length(BV_LK) - 1); f = u - (i - 1); (1 - f) * BV_V[i] + f * BV_V[i+1])
noise(l, np) = (g = P.level_geom(pm, l); Tuple(g.n) == Tuple(np) || error("geom $l"); P.level_noise(e, g))
t0 = time(); r = DD.music_conv(dn; backend=KernelAbstractions.CPU(), T=Float64, wait=false, noise, tabs=[DD.read_tf_table(joinpath(dn, "tf1.bin"))]); @printf("music_conv levels 9..%d on CPU: %.0f s\n", LV, time() - t0)
mt = DD.noise_meta(dn); tf = DD.read_tf_table(joinpath(dn, "tf1.bin"))
Tk(k) = (u = (log(k) - tf.u0) / tf.du; i = clamp(floor(Int, u), 0, tf.n - 2); f = u - i; exp((1 - f) * tf.lt[i+1] + f * tf.lt[i+2]))
meyer(k, kmax) = (x = abs(k) / kmax * 2π; x < 2π/3 ? 1.0 : x < 4π/3 ? cos(0.5π * clamp(3x / (2π) - 1, 0.0, 1.0)) : 0.0)
mode(n) = [i <= n ÷ 2 ? i : i - n for i in 0:n-1]
sf(t) = t <= 0 ? 0.0 : exp(-1 / t); stp(t) = (a = sf(1 - t); a / (a + sf(t))); taper(u, u0) = (u0 >= 1 || u <= u0) ? 1.0 : stp((u - u0) / (1 - u0))
nrm(x) = sqrt(mean(abs2, x))
# spectral field of a noise array: kind = :delta | :psi | :vel, window = (1-b) HP, taper u0; returns array (z,y,x) [psi: 3 arrays]
function hpfield(R, kind, u0, dx, kmax; hp=true)
    n = size(R, 1); mm = mode(n); k1 = 2π .* mm ./ (n * dx); fn = (2π)^1.5 / ((n * dx)^1.5 * n^1.5); X = fft(R); tau = [taper(abs(x) / (n / 2), u0) for x in mm]
    nc = kind == :delta ? 1 : 3; outs = [similar(X) for _ in 1:nc]
    Threads.@threads for c in 1:n; for b in 1:n, a in 1:n
        kz, ky, kx = k1[a], k1[b], k1[c]; kq = sqrt(kz^2 + ky^2 + kx^2)
        if kq == 0; for o in outs; o[a, b, c] = 0; end; continue; end
        w = X[a, b, c] * Tk(kq) * fn * tau[a] * tau[b] * tau[c]; hp && (w *= 1 - meyer(kz, kmax) * meyer(ky, kmax) * meyer(kx, kmax))
        if kind == :delta; outs[1][a, b, c] = w
        else; f = kind == :vel ? Bv(kq) : 1.0
            for (d, (kd, md)) in enumerate(((kz, mm[a]), (ky, mm[b]), (kx, mm[c]))); outs[d][a, b, c] = abs(md) == n ÷ 2 ? 0.0im : im * kd / kq^2 * f * w; end
        end
    end; end
    [real(bfft(o)) for o in outs]
end
function opfield(D, kind, dx)       # psi / vel of a real delta array D (n^3) on its own periodic box
    n = size(D, 1); mm = mode(n); k1 = 2π .* mm ./ (n * dx); X = fft(D); outs = [similar(X) for _ in 1:3]
    Threads.@threads for c in 1:n; for b in 1:n, a in 1:n
        kz, ky, kx = k1[a], k1[b], k1[c]; kq = sqrt(kz^2 + ky^2 + kx^2); f = kq == 0 ? 0.0 : (kind == :vel ? Bv(kq) : 1.0)
        for (d, (kd, md)) in enumerate(((kz, mm[a]), (ky, mm[b]), (kx, mm[c]))); outs[d][a, b, c] = (kq == 0 || abs(md) == n ÷ 2) ? 0.0im : im * kd / kq^2 * f * X[a, b, c]; end
    end; end
    [real(bfft(o)) for o in outs]
end
kmaxl(l) = (nc = (mt.lev[l].tf_n[1] + 2m) ÷ 2; (nc ÷ 4) * 2π / (nc * 2 * L / 2.0^l))
# ======= (1) what the taper removes, per level
println("== (1) fraction of the level's psi1 / velocity rms in the 0.75-1 Nyquist band removed by the taper (interior core, padded patch periodic):")
for l in levs
    dxl = L / 2.0^l; g = P.level_geom(pm, l); R = P.level_noise(e, g); km = kmaxl(l); ref = r.data[1][l]; n = size(R, 1); c0 = 40
    core(A) = A[c0:end-c0, c0:end-c0, c0:end-c0]; crop(A) = A[m+1:end-m, m+1:end-m, m+1:end-m]
    res = String[]
    for kind in (:psi, :vel)
        pt = opfield(ref, kind, dxl)                                    # total of the level (interior delta, periodic wrap)
        h1 = hpfield(R, kind, 1.0, dxl, km); h75 = hpfield(R, kind, 0.75, dxl, km); h50 = hpfield(R, kind, 0.5, dxl, km)
        rt = sqrt(sum(nrm(core(pt[d]))^2 for d in 1:3))
        f75 = sqrt(sum(nrm(core(crop(h1[d] .- h75[d])))^2 for d in 1:3)) / rt
        f50 = sqrt(sum(nrm(core(crop(h1[d] .- h50[d])))^2 for d in 1:3)) / rt
        push!(res, @sprintf("%s: taper 0.75 removes %.2e (u0 = 0.5: %.2e) of the %s rms", kind, f75, f50, kind == :psi ? "psi1" : "velocity"))
    end
    dh = hpfield(R, :delta, 1.0, dxl, km)[1]; dh75 = hpfield(R, :delta, 0.75, dxl, km)[1]; dtot = nrm(core(ref))
    @printf("  L%d (patch %d^3): %s ; delta: %.2e of the delta rms\n", l, n, join(res, " ; "), nrm(core(crop(dh .- dh75))) / dtot)
end

# ======= (2) block-local psi1 / velocity error on the finest level, sharp vs taper
println("== (2) block-local error at L$LV (B = $B, halo h, coarse path exact + 8-tap interpolation), rms(est - truth)/rms(truth total), mean removed per block:")
dxl = L / 2.0^LV; km = kmaxl(LV); lvF = mt.lev[LV]; nF = lvF.tf_n .+ 2m; nc = nF .÷ 2; o = lvF.tf_off .+ m ÷ 2; par = r.data[1][LV-1]
cb = par[o[3]-m+1:o[3]-m+nc[3], o[2]-m+1:o[2]-m+nc[2], o[1]-m+1:o[1]-m+nc[1]]; C = fft(cb); mc = mode(nc[1]); k1c = 2π .* mc ./ (nc[1] * 2dxl)
function lp_arrays(kind)           # coarse psi_LP / vel_LP (3 arrays nc^3) and the exact fine-lattice versions
    cs = [zeros(ComplexF64, nc...) for _ in 1:3]; Fh = [zeros(ComplexF64, nF...) for _ in 1:3]
    for cz in 1:nc[1], by in 1:nc[1], ax in 1:nc[1]
        bw = meyer(k1c[ax], km) * meyer(k1c[by], km) * meyer(k1c[cz], km); bw > 0 || continue
        kq = sqrt(k1c[ax]^2 + k1c[by]^2 + k1c[cz]^2); kq == 0 && continue; f = kind == :vel ? Bv(kq) : 1.0
        ph = exp(-0.5π * im * (mc[ax] + mc[by] + mc[cz]) / nc[1])
        for (d, (kd, md)) in enumerate(((k1c[ax], mc[ax]), (k1c[by], mc[by]), (k1c[cz], mc[cz])))
            abs(md) == nc[1] ÷ 2 && continue; v = im * kd / kq^2 * f * bw * C[ax, by, cz]
            cs[d][ax, by, cz] = v; Fh[d][mod(mc[ax], nF[1]) + 1, mod(mc[by], nF[1]) + 1, mod(mc[cz], nF[1]) + 1] = v * ph * 8
        end
    end
    ([real(ifft(c)) for c in cs], [real(ifft(f)) for f in Fh])
end
lag8() = (W = zeros(2, 8); for (r_, t) in enumerate((-0.25, 0.25)), a in 1:8; W[r_, a] = prod((t - (-3:4)[b]) / ((-3:4)[a] - (-3:4)[b]) for b in 1:8 if b != a); end; W)
const W8 = lag8()
function lp_from_coarse(lpc, f0, nbx)      # f0 = fine padded index of the block corner (0-based, x,y,z); coarse block index jb = f0 ÷ 2
    out = zeros(nbx, nbx, nbx)
    Threads.@threads for kz in 0:nbx-1; for ky in 0:nbx-1, kx in 0:nbx-1
        f = (f0[1] + kx, f0[2] + ky, f0[3] + kz); j = ntuple(a -> f[a] ÷ 2 + 1, 3); pa = ntuple(a -> f[a] % 2 + 1, 3); s_ = 0.0
        for c in 1:8, b in 1:8, a in 1:8; s_ += W8[pa[1], a] * W8[pa[2], b] * W8[pa[3], c] * lpc[j[3]+c-4, j[2]+b-4, j[1]+a-4]; end
        out[kz+1, ky+1, kx+1] = s_
    end; end
    out
end
gF = P.level_geom(pm, LV); R = P.level_noise(e, gF)
rows = String[]
for kind in (:psi, :vel)
    lpc, lpf = lp_arrays(kind); hfs = Dict(u0 => hpfield(R, kind, u0, dxl, km) for u0 in (1.0, 0.75))
    for b_ in 1:nbl
        ctr = nF[1] ÷ 2; h = 48; nbmax = B + 2h; nbmax += mod(-nbmax, 4)
        for u0 in (1.0, 0.75), h in (32, 48)
            nb = B + 2h; nb += mod(-nb, 4); c = (nb - B) ÷ 2
            oo = ntuple(_ -> ctr - nb ÷ 2 + rand(-30:30), 3); f0 = ntuple(k -> oo[k] + c, 3)
            gb = P.LevelGeom(gF.level, gF.level_p, (nb, nb, nb), ntuple(k -> gF.rel[k] + oo[k], 3), gF.abs0, gF.per)
            Rb = P.level_noise(e, gb); hb = hpfield(Rb, kind, u0, dxl, km)
            J = (f0[3]+1:f0[3]+B, f0[2]+1:f0[2]+B, f0[1]+1:f0[1]+B); I = (c+1:c+B, c+1:c+B, c+1:c+B)
            est = Vector{Array{Float64,3}}(); trT = Vector{Array{Float64,3}}(); trS = Vector{Array{Float64,3}}()
            for d in 1:3
                lpi = lp_from_coarse(lpc[d], f0, B); push!(est, lpi .+ hb[d][I...]); push!(trT, lpf[d][J...] .+ hfs[u0][d][J...]); push!(trS, lpf[d][J...] .+ hfs[1.0][d][J...])
            end
            mrm(x) = x .- mean(x)
            relf(a, b_) = sqrt(sum(nrm(mrm(x) .- mrm(y))^2 for (x, y) in zip(a, b_)) / sum(nrm(mrm(y))^2 for y in b_))
            push!(rows, @sprintf("%s taper %.2f h=%2d (box %d^3, %.1fx at B=128: %.1fx): vs same-taper truth %.2e ; vs sharp (untapered) truth %.2e", kind, u0, h, nb, 0.0, ((128 + 2h) / 128)^3, relf(est, trT), relf(est, trS)))
        end
    end
end
foreach(println, rows)
