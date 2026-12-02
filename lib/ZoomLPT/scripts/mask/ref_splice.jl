# Stage 2a (R7): the TRUE spliced MUSIC hierarchy as reference (DeepDisp.music_conv on CPU Float64, PANPHASIA noise, levels 9..25) vs the block-local evaluation of the
# finest level:  delta_l = (1-b) conv(noise_l block + halo h)  +  b-lowpass(delta_{l-1}) interpolated (8-tap, half-cell offset)   [MUSIC's fft_interpolate splice, local].
# Error split: HP part vs the full-level HP, LP part vs (reference - full HP), total vs MUSIC.  Optional smooth taper of the sharp Brillouin-zone cut of the noise (TAPER=u0:
# per-axis factor 1 below u0 x Nyquist, C-infinity step to 0 at Nyquist).
# usage: julia -t 16 --project=../p10 ref_splice.jl <meta25 dir> [B=64] [nblocks=2] [u0 list e.g. 1,0.75,0.5]
using Panphasia, ZoomLPT, KernelAbstractions, FFTW, Random, Statistics, Printf
const P = Panphasia; const DD = ZoomLPT.DeepDisp; const ZL = ZoomLPT
dn = ARGS[1]; B = length(ARGS) >= 2 ? parse(Int, ARGS[2]) : 64; nbl = length(ARGS) >= 3 ? parse(Int, ARGS[3]) : 2
u0s = length(ARGS) >= 4 ? parse.(Float64, split(ARGS[4], ",")) : [1.0, 0.75, 0.5]
FFTW.set_num_threads(16); Random.seed!(5)
pm = P.music_meta(dn); e = P.Engine(KernelAbstractions.CPU()); L = 16384.0; m = 4; LV = pm.levelmax; PL = LV - 1
noise(l, np) = (g = P.level_geom(pm, l); Tuple(g.n) == Tuple(np) || error("geom $l"); P.level_noise(e, g))
t0 = time(); r = DD.music_conv(dn; backend=KernelAbstractions.CPU(), T=Float64, wait=false, noise, tabs=[DD.read_tf_table(joinpath(dn, "tf1.bin"))]); @printf("music_conv levels 9..%d on CPU: %.0f s\n", LV, time() - t0)
ref = r.data[1][LV]; par = r.data[1][PL]; mt = DD.noise_meta(dn); lvF = mt.lev[LV]; lvP = mt.lev[PL]
tf = DD.read_tf_table(joinpath(dn, "tf1.bin")); dx = L / 2.0^LV; kmaxp = (get(ENV, "EXACTB", "1") == "1" ? (r.meta.lev[LV].tf_n[1] + 2m) ÷ 2 ÷ 4 : (r.meta.lev[LV].tf_n[1] + 2m) / 8) * 2π / (((r.meta.lev[LV].tf_n[1] + 2m) ÷ 2) * 2dx)
Tk(k) = (u = (log(k) - tf.u0) / tf.du; i = clamp(floor(Int, u), 0, tf.n - 2); f = u - i; exp((1 - f) * tf.lt[i+1] + f * tf.lt[i+2]))
meyer(k, kmax) = (x = abs(k) / kmax * 2π; x < 2π/3 ? 1.0 : x < 4π/3 ? cos(0.5π * clamp(3x / (2π) - 1, 0.0, 1.0)) : 0.0)
mode(n) = [i <= n ÷ 2 ? i : i - n for i in 0:n-1]
sf(t) = t <= 0 ? 0.0 : exp(-1 / t); step(t) = (a = sf(1 - t); a / (a + sf(t)))      # C-infinity 1 -> 0
taper(u, u0) = u0 >= 1 ? 1.0 : u <= u0 ? 1.0 : step((u - u0) / (1 - u0))
function hp(R, u0)      # (1-b) T conv of a noise array (z,y,x) of size n^3 on its own periodic box, optional per-axis taper
    n = size(R, 1); mm = mode(n); k1 = 2π .* mm ./ (n * dx); fn = (2π)^1.5 / ((n * dx)^1.5 * n^1.5); X = fft(R); tau = [taper(abs(x) / (n / 2), u0) for x in mm]
    Threads.@threads for c in 1:n; for b in 1:n, a in 1:n
        kk = sqrt(k1[a]^2 + k1[b]^2 + k1[c]^2); X[a, b, c] = kk == 0 ? 0.0im : X[a, b, c] * Tk(kk) * fn * (1 - meyer(k1[a], kmaxp) * meyer(k1[b], kmaxp) * meyer(k1[c], kmaxp)) * tau[a] * tau[b] * tau[c]
    end; end
    real(bfft(X))
end
function lag8(f1)   # 8-tap Lagrange weights at u = j + t (t = -0.25 for even fine index, +0.25 odd): nodes j-3..j+4
    nodes = -3:4; W = zeros(2, 8)
    for (r_, t) in enumerate((-0.25, 0.25)), a in 1:8; W[r_, a] = prod((t - nodes[b]) / (nodes[a] - nodes[b]) for b in 1:8 if b != a); end
    W
end
const W8 = get(ENV, "LPSIGN", "1") == "-1" ? lag8(0)[[2, 1], :] : lag8(0)
function lp_block(f0, nbx)   # fine PADDED-patch index corner f0 (0-based, (x,y,z)), size nbx^3 -> coarse b-filter + interpolation; returns (z,y,x) array
    # lattice index of padded fine cell i: tf_abs_F - m + i ; coarse lattice = floor(/2) ; coarse padded index jp = that - (tf_abs_P - m); interior array index (1-based) jp - m + 1
    lat = ntuple(a -> lvF.tf_abs[a] - m + f0[a], 3); jc0 = ntuple(a -> fld(lat[a], 2) - (lvP.tf_abs[a] - m) - m + 1, 3)   # coarse interior index of the first fine cell
    s = parse(Int, get(ENV, "S", "6")); ncb = nbx ÷ 2 + 2s; ncb += mod(-ncb, 2); cc0 = jc0 .- s
    cb = par[cc0[3]:cc0[3]+ncb-1, cc0[2]:cc0[2]+ncb-1, cc0[1]:cc0[1]+ncb-1]
    mm = mode(ncb); k1 = 2π .* mm ./ (ncb * 2dx); Xc = fft(cb)
    Threads.@threads for c in 1:ncb; for b in 1:ncb, a in 1:ncb; Xc[a, b, c] *= meyer(k1[a], kmaxp) * meyer(k1[b], kmaxp) * meyer(k1[c], kmaxp); end; end
    lpc = real(ifft(Xc)); out = zeros(nbx, nbx, nbx)
    Threads.@threads for kz in 0:nbx-1; for ky in 0:nbx-1, kx in 0:nbx-1
        fi = (kx, ky, kz); lf = ntuple(a -> lat[a] + fi[a], 3); idx = ntuple(a -> fld(lf[a], 2) - (lvP.tf_abs[a] - m) - m + 1 - cc0[a] + 1, 3); par_ = ntuple(a -> mod(lf[a], 2) + 1, 3)
        sacc = 0.0
        for c in 1:8, b in 1:8, a in 1:8
            sacc += W8[par_[1], a] * W8[par_[2], b] * W8[par_[3], c] * lpc[idx[3]+c-4, idx[2]+b-4, idx[1]+a-4]
        end
        out[kz+1, ky+1, kx+1] = sacc
    end; end
    out
end
nF = lvF.tf_n .+ 2m; gF = P.level_geom(pm, LV); R = P.level_noise(e, gF); nrm(x) = sqrt(mean(abs2, x))
@printf("L%d padded patch %s; reference rms delta %.4e\n", LV, string(nF), nrm(ref))
for u0 in u0s
    HPf = hp(R, u0); HPf1 = u0 < 1 ? hp(R, 1.0) : HPf
    @printf("== taper u0 = %.2f: full-level HP rms %.4e (untapered %.4e; variance removed by the taper in HP: %.2e of HP, %.2e of total delta)\n", u0, nrm(HPf), nrm(HPf1), 1 - nrm(HPf)^2 / nrm(HPf1)^2, (nrm(HPf1)^2 - nrm(HPf)^2) / nrm(ref)^2)
    for h in (haskey(ENV, "HLIST") ? parse.(Int, split(ENV["HLIST"], ",")) : (8, 16, 24, 32, 48))
        nb = B + 2h; nb += mod(-nb, 4); c = (nb - B) ÷ 2; eh = Float64[]; el = Float64[]; et = Float64[]; et1 = Float64[]
        for b in 1:nbl
            o = haskey(ENV, "CENTRE") ? ntuple(_ -> nF[1] ÷ 2 - nb ÷ 2 + rand(-40:40), 3) : ntuple(_ -> rand(m+h+16:nF[1]-nb-m-h-16), 3)       # padded index corner of the box (x,y,z)
            gb = P.LevelGeom(gF.level, gF.level_p, (nb, nb, nb), ntuple(k -> gF.rel[k] + o[k], 3), gF.abs0, gF.per)
            HPb = hp(P.level_noise(e, gb; storage=:device), u0)[c+1:c+B, c+1:c+B, c+1:c+B]
            f0 = ntuple(k -> o[k] + c, 3); LPb = lp_block(f0, B)
            J = (f0[3]+1:f0[3]+B, f0[2]+1:f0[2]+B, f0[1]+1:f0[1]+B); Ji = (f0[3]-m+1:f0[3]-m+B, f0[2]-m+1:f0[2]-m+B, f0[1]-m+1:f0[1]-m+B)   # interior arrays start at padded index m
            rf = ref[Ji...]; hpf = HPf[J...]
            push!(eh, nrm(HPb .- hpf) / nrm(hpf)); push!(el, nrm(LPb .- (rf .- HPf1[J...])) / nrm(rf)); push!(et, nrm(HPb .+ LPb .- rf) / nrm(rf)); push!(et1, nrm(HPb .+ LPb .- (rf .- HPf1[J...] .+ HPf[J...])) / nrm(rf))
        end
        @printf("  halo %2d: HP trunc err/HP %s | LP-path err/total %s | block - MUSIC /total %s (vs tapered-full: %s)\n", h, join([@sprintf("%.2e", x) for x in eh], " "), join([@sprintf("%.2e", x) for x in el], " "), join([@sprintf("%.2e", x) for x in et], " "), join([@sprintf("%.2e", x) for x in et1], " "))
    end
end
if get(ENV, "DIAG", "0") == "1"
    # exact MUSIC splice of the LP on the full padded patch: coarse block = the interior of the parent (cut at o), FFT, b, phase, zero-pad, inverse -> compare with ref - HP_full
    nc = nF .÷ 2; o = lvF.tf_off .+ m ÷ 2                       # (x,y,z) offsets in the coarse PADDED grid
    # parent padded array is not kept; use the interior and require o >= m
    all(o .>= m) || error("coarse block reaches the margin")
    cb = par[o[3]-m+1:o[3]-m+nc[3], o[2]-m+1:o[2]-m+nc[2], o[1]-m+1:o[1]-m+nc[1]]
    C = fft(cb); mc = mode(nc[1]); k1c = 2π .* mc ./ (nc[1] * 2dx); Fh = zeros(ComplexF64, nF...)
    mf = mode(nF[1])
    for cz in 1:nc[1], by in 1:nc[1], ax in 1:nc[1]
        bw = meyer(k1c[ax], kmaxp) * meyer(k1c[by], kmaxp) * meyer(k1c[cz], kmaxp); bw > 0 || continue
        ph = exp(-0.5π * im * (mc[ax] + mc[by] + mc[cz]) / nc[1])
        Fh[mod(mc[ax], nF[1]) + 1, mod(mc[by], nF[1]) + 1, mod(mc[cz], nF[1]) + 1] = bw * C[ax, by, cz] * ph
    end
    lp = real(ifft(Fh)) .* 8                                      # (8 nc^3 / N = 1 gain)
    HPf1 = hp(R, 1.0); I = (m+1:nF[1]-m, m+1:nF[1]-m, m+1:nF[1]-m); c0 = 40; sub = (c0:size(ref,1)-c0, c0:size(ref,1)-c0, c0:size(ref,1)-c0)
    d = (lp[I...] .+ HPf1[I...] .- ref)[sub...]
    @printf("DIAG exact splice reconstruction vs MUSIC raw level: rms diff/rms %.3e (max %.3e)\n", nrm(d) / nrm(ref[sub...]), maximum(abs.(d)) / nrm(ref))
end
