# R7 stage 2 gate: multi-level block-local psi1 (recursion down to a dense base level) against the EXISTING generator (DeepDisp chain, `dd_chain.jl`) on the real spliced hierarchy.
#   psi_l(R) = I8[ b (x) psi_{l-1} ](R)  +  HP_l(R) ;  b separable (MUSIC's Meyer window, three 1-D real-space kernels truncated at +-S coarse cells), HP_l = (1-b) T i k/k^2 on the noise block + halo h.
# usage: julia -t 16 --project=../p10 recursive_psi.jl <meta dir> <dd_chain dir> <l0> [B=64] [S list] [h]
using Panphasia, ZoomLPT, KernelAbstractions, FFTW, Random, Statistics, Printf, Serialization
const P = Panphasia; const DD = ZoomLPT.DeepDisp
dn = ARGS[1]; ddir = ARGS[2]; l0 = parse(Int, ARGS[3]); B = length(ARGS) >= 4 ? parse(Int, ARGS[4]) : 64
Slist = length(ARGS) >= 5 ? parse.(Int, split(ARGS[5], ",")) : [16, 32]; hH = length(ARGS) >= 6 ? parse(Int, ARGS[6]) : 32
FFTW.set_num_threads(8); Random.seed!(2)
pm = P.music_meta(dn); e = P.Engine(KernelAbstractions.CPU()); L = 16384.0; m = 4; LV = haskey(ENV, "LVT") ? parse(Int, ENV["LVT"]) : pm.levelmax; mt = DD.noise_meta(dn); tf = DD.read_tf_table(joinpath(dn, "tf1.bin"))
VEL = get(ENV, "VEL", "0") == "1"
if VEL
    include(joinpath(@__DIR__, "..", "p13b", "lin13.jl")); const SPm = ZoomLPT.Species; bgl, ltl = load_lin13(); a0 = 0.004975124378109453
    rcv = k -> SPm.class_ratio(ltl, :Gc, :dc, min(k, 2.6e4), a0); rinfv = rcv(2.6e4); LKS = collect(range(log(1e-3), log(2.6e4); length=3000)); VAL = [rcv(exp(x)) / rinfv for x in LKS]
end
Bvf(k) = VEL ? (u = (log(clamp(k, 1e-3, 2.6e4)) - LKS[1]) / (LKS[2] - LKS[1]); i = clamp(floor(Int, u) + 1, 1, length(LKS) - 1); f = u - (i - 1); (1 - f) * VAL[i] + f * VAL[i+1]) : 1.0
Tk(k) = (u = (log(k) - tf.u0) / tf.du; i = clamp(floor(Int, u), 0, tf.n - 2); f = u - i; exp((1 - f) * tf.lt[i+1] + f * tf.lt[i+2]))
meyer(k, kmax) = (x = abs(k) / kmax * 2π; x < 2π/3 ? 1.0 : x < 4π/3 ? cos(0.5π * clamp(3x / (2π) - 1, 0.0, 1.0)) : 0.0)
mode(n) = [i <= n ÷ 2 ? i : i - n for i in 0:n-1]; nrm(x) = sqrt(mean(abs2, x))
dxl(l) = L / 2.0^l; kmaxl(l) = (nc = (mt.lev[l].tf_n[1] + 2m) ÷ 2; (nc ÷ 4) * 2π / (nc * 2 * dxl(l)))
base(l) = mt.lev[l].tf_abs .- m                                             # lattice index (x,y,z) of padded noise-patch cell 0
function hp_psi(Rb, dx, km)         # (1-b) T i k/k^2 on a noise box, sharp; 3 arrays (z,y,x)
    n = size(Rb, 1); mm = mode(n); k1 = 2π .* mm ./ (n * dx); fn = (2π)^1.5 / ((n * dx)^1.5 * n^1.5); X = fft(Rb); outs = [similar(X) for _ in 1:3]
    Threads.@threads for c in 1:n; for b in 1:n, a in 1:n
        kz, ky, kx = k1[a], k1[b], k1[c]; kq = sqrt(kz^2 + ky^2 + kx^2); if kq == 0; for o in outs; o[a, b, c] = 0; end; continue; end
        w = X[a, b, c] * Tk(kq) * fn * (1 - meyer(kz, km) * meyer(ky, km) * meyer(kx, km)) * Bvf(kq)
        for (d, (kd, md)) in enumerate(((kz, mm[a]), (ky, mm[b]), (kx, mm[c]))); outs[d][a, b, c] = abs(md) == n ÷ 2 ? 0.0im : im * kd / kq^2 * w; end
    end; end
    [real(bfft(o)) for o in reverse(outs)]          # components (x, y, z) = DeepDisp's order (outs are (z, y, x))
end
function kern1(l, S)                # 1-D real-space kernel of the Meyer window on the parent lattice (spacing 2 dx_l), taps -S..S
    N = 8192; dxc = 2dxl(l); mm = mode(N); k = 2π .* mm ./ (N * dxc); w = [meyer(x, kmaxl(l)) for x in k]; kr = real(ifft(w)); [kr[mod(j, N)+1] for j in -S:S]
end
function conv1(A, ax, ker)          # valid convolution along array axis ax (kernel length 2S+1)
    S = (length(ker) - 1) ÷ 2; n = size(A, ax); out = zeros(ntuple(d -> d == ax ? n - 2S : size(A, d), 3))
    for (j, kv) in enumerate(ker); off = j - 1; kv == 0 && continue
        out .+= kv .* view(A, ntuple(d -> d == ax ? (off+1:off+n-2S) : (1:size(A, d)), 3)...); end
    out
end
const TAPS = parse(Int, get(ENV, "TAPS", "8")); const TLO = TAPS ÷ 2 - 1; const THI = TAPS ÷ 2
const W8 = (W = zeros(2, TAPS); nd = -TLO:THI; for (r, t) in enumerate((-0.25, 0.25)), a in 1:TAPS; W[r, a] = prod((t - nd[b]) / (nd[a] - nd[b]) for b in 1:TAPS if b != a); end; W)
function interp8(C, clo, flo, fn_)    # C: coarse array (z,y,x) with first element = coarse lattice index clo (x,y,z tuple); fine region lattice [flo, flo+fn_-1] per axis (x,y,z)
    out = zeros(fn_[3], fn_[2], fn_[1])
    Threads.@threads for kz in 0:fn_[3]-1; for ky in 0:fn_[2]-1, kx in 0:fn_[1]-1
        f = (flo[1] + kx, flo[2] + ky, flo[3] + kz); j = ntuple(a -> fld(f[a], 2) - clo[a] + 1, 3); pa = ntuple(a -> mod(f[a], 2) + 1, 3); s_ = 0.0
        for c in 1:TAPS, b in 1:TAPS, a in 1:TAPS; s_ += W8[pa[1], a] * W8[pa[2], b] * W8[pa[3], c] * C[j[3]+c-TLO-1, j[2]+b-TLO-1, j[1]+a-TLO-1]; end
        out[kz+1, ky+1, kx+1] = s_
    end; end
    out
end
DDL = Dict{Int,Any}(); for l in l0:LV; DDL[l] = deserialize(joinpath(ddir, @sprintf("L%02d%s.jls", l, VEL ? "_vel" : ""))); end
ddabs(l) = (d = DDL[l]; [Float64.(permutedims(d.psi[:, :, :, c] .+ Float32(d.V[c]), (3, 2, 1))) for c in 1:3])        # absolute psi, arrays (z,y,x)
pabs(l) = mt.lev[l].p_abs
function psi_region(l, lo, hi, S)       # lattice box [lo, hi] (x,y,z tuples, inclusive) at level l -> 3 arrays (z,y,x)
    n = hi .- lo .+ 1
    if l == l0
        A = ddabs(l); ix = ntuple(a -> lo[a] - pabs(l)[a] + 1, 3); all(1 .<= ix) && all(ix .+ n .- 1 .<= (size(DDL[l].psi, 1), size(DDL[l].psi, 2), size(DDL[l].psi, 3))) || error("base region outside the dense patch at L$l: $ix $n")
        return [a[ix[3]:ix[3]+n[3]-1, ix[2]:ix[2]+n[2]-1, ix[1]:ix[1]+n[1]-1] for a in A]
    end
    plo = ntuple(a -> fld(lo[a], 2) - TLO - S, 3); phi = ntuple(a -> fld(hi[a], 2) + THI + S, 3)
    ψp = psi_region(l - 1, plo, phi, S); ker = kern1(l, S)
    ψb = [conv1(conv1(conv1(a, 1, ker), 2, ker), 3, ker) for a in ψp]          # b (x) psi_parent on [plo+S, phi-S]
    clo = ntuple(a -> plo[a] + S, 3)
    lp = [interp8(a, clo, lo, n) for a in ψb]
    # HP: noise box [lo-h, hi+h] (cubic, multiple of 4)
    nb = maximum(n) + 2hH; nb += mod(-nb, 4); gl = P.level_geom(pm, l); bs = base(l); cen = ntuple(a -> lo[a] - (nb - n[a]) ÷ 2, 3)
    gb = P.LevelGeom(gl.level, gl.level_p, (nb, nb, nb), ntuple(a -> gl.rel[a] + (cen[a] - bs[a]), 3), gl.abs0, gl.per)
    hb = hp_psi(P.level_noise(e, gb), dxl(l), kmaxl(l)); o = ntuple(a -> lo[a] - cen[a], 3)
    return [lp[d] .+ hb[d][o[3]+1:o[3]+n[3], o[2]+1:o[2]+n[2], o[1]+1:o[1]+n[1]] for d in 1:3]
end
if abspath(PROGRAM_FILE) == @__FILE__
ctr = ntuple(a -> pabs(LV)[a] + mt.lev[LV].p_n[a] ÷ 2, 3)
lo = ntuple(a -> ctr[a] - B ÷ 2 + rand(-20:20), 3); hi = lo .+ (B - 1)
A = ddabs(LV); ix = ntuple(a -> lo[a] - pabs(LV)[a] + 1, 3); dd = [a[ix[3]:ix[3]+B-1, ix[2]:ix[2]+B-1, ix[1]:ix[1]+B-1] for a in A]
mrm(x) = x .- mean(x)
for S in Slist
    t0 = time(); est = psi_region(LV, lo, hi, S); haskey(ENV, "DUMP") && serialize(ENV["DUMP"] * "_S$S.jls", (; est, dd)); e_ = sqrt(sum(nrm(mrm(a) .- mrm(b))^2 for (a, b) in zip(est, dd)) / sum(nrm(mrm(b))^2 for b in dd))
    @printf("recursion L%d -> L%d (base DeepDisp at L%d), B=%d, h=%d, b-kernel half-width S=%d coarse cells: rms(local - DeepDisp)/rms(DeepDisp) = %.3e  (%.0f s; rms psi in block %.3e)\n", l0, LV, l0, B, hH, S, e_, time() - t0, sqrt(sum(nrm(mrm(b))^2 for b in dd)))
end
if get(ENV, "DIAG", "0") == "1"
    S = 32; n = (B, B, B); plo = ntuple(a -> fld(lo[a], 2) - 3 - S, 3); phi = ntuple(a -> fld(hi[a], 2) + 4 + S, 3)
    Ap = ddabs(LV - 1); ixp = ntuple(a -> plo[a] - pabs(LV - 1)[a] + 1, 3); npp = phi .- plo .+ 1
    ψp = [a[ixp[3]:ixp[3]+npp[3]-1, ixp[2]:ixp[2]+npp[2]-1, ixp[1]:ixp[1]+npp[1]-1] for a in Ap]; ker = kern1(LV, S)
    ψb = [conv1(conv1(conv1(a, 1, ker), 2, ker), 3, ker) for a in ψp]; lp = [interp8(a, ntuple(a -> plo[a] + S, 3), lo, n) for a in ψb]
    nb = B + 2hH; nb += mod(-nb, 4); gl = P.level_geom(pm, LV); bs = base(LV); c0 = (nb - B) ÷ 2; cen = ntuple(a -> lo[a] - c0, 3)
    for sh in ((0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1), (-1, 0, 0), (0, -1, 0), (0, 0, -1))
        cen2 = cen .+ sh; gb = P.LevelGeom(gl.level, gl.level_p, (nb, nb, nb), ntuple(a -> gl.rel[a] + (cen2[a] - bs[a]), 3), gl.abs0, gl.per)
        hb = hp_psi(P.level_noise(e, gb), dxl(LV), kmaxl(LV)); hbc = [h[c0+1:c0+B, c0+1:c0+B, c0+1:c0+B] for h in hb]
        Rdd = [mrm(dd[d]) .- mrm(lp[d]) for d in 1:3]
        @printf("DIAG shift %s: rms(dd - LP) %.3e  rms(HP block) %.3e  rms(diff)/rms(dd-LP) %.3e   corr %.4f\n", string(sh), sqrt(sum(nrm(r_)^2 for r_ in Rdd)), sqrt(sum(nrm(mrm(h))^2 for h in hbc)),
                sqrt(sum(nrm(Rdd[d] .- mrm(hbc[d]))^2 for d in 1:3) / sum(nrm(r_)^2 for r_ in Rdd)), cor(vec(Rdd[1]), vec(hbc[1])))
    end
end
end
