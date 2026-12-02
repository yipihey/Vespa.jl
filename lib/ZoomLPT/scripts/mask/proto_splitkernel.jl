# Prototype (CPU, seconds): is a block-local, compact-kernel evaluation of the fine level possible, and how accurate is it?
# Scale split (Ewald/PM style) of the level-l field:  psi_l = Interp_{l-1->l}[ LP psi on the PARENT lattice ] + K_hp * noise,
#   LP: W(k) = exp(-k^2 sigma^2), sigma = c h_parent (resolved by the parent lattice to exp(-pi^2 c^2));
#   HP: kernel i k/k^2 sqrt(P) (1-W) is analytic in k -> compact in real space (truncated at +-R fine cells).
# Reference 1: exact periodic spectral solve on the fine lattice (what DeepDisp converges to).  Reference 2: DeepDisp.solve_deep on a
# 3-level hierarchy (root 32^3, 64-grid patch 40^3, 128-grid patch 48^3) built from the SAME noise.
# usage: julia -t 8 --project=../p10 proto_splitkernel.jl [Nf=128] [slope=2.9]
using FFTW, Random, Statistics, Printf, LinearAlgebra
import ZoomLPT
const DD = ZoomLPT.DeepDisp
FFTW.set_num_threads(min(8, Threads.nthreads()))
Nf = length(ARGS) >= 1 ? parse(Int, ARGS[1]) : 128
slope = length(ARGS) >= 2 ? parse(Float64, ARGS[2]) : 2.9
L = 1.0; hf = L / Nf; Random.seed!(20261202)
fr(N) = [i <= N ÷ 2 ? i : i - N for i in 0:N-1]            # integer mode numbers
kv(N) = 2π / L .* fr(N)
kx = kv(Nf); isny(m, N) = abs(m) == N ÷ 2
# spectra as arrays over (i,j,k)
function spec(f)      # f(kx,ky,kz,ix,iy,iz) -> array
    A = Array{ComplexF64}(undef, Nf, Nf, Nf)
    fm = fr(Nf)
    @inbounds for c in 1:Nf, b in 1:Nf, a in 1:Nf
        A[a, b, c] = f(kx[a], kx[b], kx[c], fm[a], fm[b], fm[c])
    end
    A
end
amp(k2) = k2 == 0 ? 0.0 : k2^(-slope / 4) * (Nf / 2π)^(slope / 2) / Nf^1.5     # amplitude = sqrt(P), P ~ k^-slope
n = randn(Nf, Nf, Nf); nh = fft(n)
# amplitude on the fine lattice (cube band limit by the lattice); Nyquist planes zeroed for odd factors (DeepDisp convention :zero)
ampA = [amp(kx[a]^2 + kx[b]^2 + kx[c]^2) for a in 1:Nf, b in 1:Nf, c in 1:Nf]
nyq(a, m) = (m == 1 ? isny(fr(Nf)[a], Nf) : false)
gfac(d, a, b, c) = begin
    idx = (a, b, c); m = fr(Nf)[idx[d]]; (isny(m, Nf) ? 0.0 : kx[idx[d]])
end
k2A = [kx[a]^2 + kx[b]^2 + kx[c]^2 for a in 1:Nf, b in 1:Nf, c in 1:Nf]
function gradfac(d)       # i k_d / k^2 with Nyquist plane zero, times -1 so that div psi = -delta ... psi_k = + i k delta_k/k^2 (DeepDisp)
    G = Array{ComplexF64}(undef, Nf, Nf, Nf)
    @inbounds for c in 1:Nf, b in 1:Nf, a in 1:Nf
        k2 = k2A[a, b, c]; G[a, b, c] = k2 == 0 ? 0.0im : im * gfac(d, a, b, c) / k2
    end
    G
end
GF = [gradfac(d) for d in 1:3]
delta = real(ifft(ampA .* nh))                            # delta on the fine lattice
psi_true = [real(ifft(GF[d] .* ampA .* nh)) for d in 1:3]
rms(x) = sqrt(mean(abs2, x))
@printf("Nf=%d slope=%.2f: rms delta %.4e, rms psi %.4e (units of L)\n", Nf, slope, rms(delta), sqrt(sum(rms(p)^2 for p in psi_true)))
# 1D Lagrange interpolation weights, m taps, fine centres at +-1/4 coarse cell (periodic)
function lag(m)
    s = m ÷ 2; nodes = collect(-s+1:s); W = zeros(2, m)
    for (r, t) in enumerate((-0.25, 0.25)), a in 1:m
        w = 1.0; for b in 1:m; b == a && continue; w *= (t - nodes[b]) / (nodes[a] - nodes[b]); end; W[r, a] = w
    end
    W, nodes
end
function interp3(B, m)    # B coarse (Nc^3) -> fine (2Nc)^3, periodic Lagrange
    W, nodes = lag(m); Nc = size(B, 1)
    for ax in 1:3
        sz = collect(size(B)); sz[ax] *= 2; O = zeros(sz...)
        for r in 1:2, a in 1:m
            sh = ntuple(d -> d == ax ? -nodes[a] : 0, 3)
            Bs = circshift(B, sh)       # Bs[j] = B[j + nodes[a]]
            idx = ntuple(d -> d == ax ? (r:2:2Nc) : (1:size(B, d)), 3)
            view(O, idx...) .+= W[r, a] .* Bs
        end
        B = O
    end
    B
end
# coarse lattice samples of a spectrum A (given on the fine lattice as an array filter): modes |m|<Nc/2, phase e^{ik(h_c-h_f)/2}
function coarse_samples(Ah, Nc)
    hc = L / Nc; fm = fr(Nf); B = zeros(ComplexF64, Nc, Nc, Nc); fc = fr(Nc)
    sel(N) = [i for i in 1:Nf if abs(fm[i]) < Nc ÷ 2]
    ia = sel(Nc); pos(m) = mod(m, Nc) + 1
    for c in ia, b in ia, a in ia
        ph = exp(im * (kx[a] + kx[b] + kx[c]) * (hc - hf) / 2)
        B[pos(fm[a]), pos(fm[b]), pos(fm[c])] = Ah[a, b, c] * ph
    end
    real(ifft(B)) .* (Nc / Nf)^3
end
Wsp(sig) = [exp(-k2A[a, b, c] * sig^2) for a in 1:Nf, b in 1:Nf, c in 1:Nf]
# MUSIC's own splice window (musicconv.jl _meyer): product over axes, kmax = nc/4 (nc = coarse cells of the block): 1 below kmax/3, cosine ramp to 0 at 2 kmax/3 (C^0 at the outer end)
function meyer1(m, kmax); x = abs(m) / kmax * 2π; x < 2π/3 ? 1.0 : x < 4π/3 ? cos(0.5π * clamp(3x / (2π) - 1, 0.0, 1.0)) : 0.0; end
function Wmeyer(Nc); fm = fr(Nf); kmax = Nc ÷ 4; [meyer1(fm[a], kmax) * meyer1(fm[b], kmax) * meyer1(fm[c], kmax) for a in 1:Nf, b in 1:Nf, c in 1:Nf]; end
# quantities per field type: F in (:psi, :delta); returns truth (list of arrays) and function making the pieces
function pieces(c, Nc, field)
    W = c == :meyer ? Wmeyer(Nc) : Wsp(c * L / Nc)
    facs = field == :psi ? GF : [ones(ComplexF64, Nf, Nf, Nf)]
    nf = length(facs)
    lp_fine = [real(ifft(facs[d] .* ampA .* W .* nh)) for d in 1:nf]                       # exact LP on the fine lattice
    lp_c = [coarse_samples(facs[d] .* ampA .* W .* nh, Nc) for d in 1:nf]                   # LP samples on the parent lattice
    Khat = [facs[d] .* ampA .* (1 .- W) for d in 1:nf]
    Kreal = [real(ifft(Khat[d])) for d in 1:nf]                                               # real-space HP kernel (noise -> HP field); this is ifft of the full-lattice kernel
    hp_exact = [real(ifft(Khat[d] .* nh)) for d in 1:nf]
    return (lp_fine = lp_fine, lp_c = lp_c, Kreal = Kreal, hp_exact = hp_exact, W = W)
end
trunc_kernel(K, R) = (T = zeros(Nf, Nf, Nf); fm = fr(Nf);
    for c in 1:Nf, b in 1:Nf, a in 1:Nf; (abs(fm[a]) <= R && abs(fm[b]) <= R && abs(fm[c]) <= R) && (T[a, b, c] = K[a, b, c]); end; T)
conv_noise(K) = real(ifft(fft(K) .* nh))
relerr(est, tru) = sqrt(sum(sum(abs2, e .- t) for (e, t) in zip(est, tru)) / sum(sum(abs2, t) for t in tru))
for field in (:psi, :delta)
    tru = field == :psi ? psi_true : [delta]
    println("\n=== field: $field   (error = rms(est - exact periodic spectral) / rms(exact), all lattice points) ===")
    for c in (1.0, 1.5, :meyer)
        P = pieces(c, Nf ÷ 2, field)
        hp_frac = sum(rms(x)^2 for x in P.hp_exact) / sum(rms(x)^2 for x in tru)
        e_lp = relerr([P.lp_fine[d] .+ P.hp_exact[d] for d in eachindex(tru)], tru)     # identity check
        @printf("window %s: HP variance fraction %.3f; split identity %.1e\n", string(c), hp_frac, e_lp)
        for mtap in (6, 8)
            lpi = [interp3(P.lp_c[d], mtap) for d in eachindex(tru)]
            eLP = relerr([lpi[d] .+ P.hp_exact[d] for d in eachindex(tru)], tru); hpn = sqrt(hp_frac)   # HP exact, LP via parent lattice + interpolation
            @printf("   interp %d taps: LP-path error alone %.2e |", mtap, eLP)
            for R in (8, 12, 16, 24, 32)
                Kt = [trunc_kernel(P.Kreal[d], R) for d in eachindex(tru)]
                hp = [conv_noise(Kt[d]) for d in eachindex(tru)]
                eK = relerr([P.lp_fine[d] .+ hp[d] for d in eachindex(tru)], tru)      # kernel truncation alone (LP exact)
                eT = relerr([lpi[d] .+ hp[d] for d in eachindex(tru)], tru)           # both
                mtap == 8 ? @printf(" R=%d trunc %.1e total %.1e (%.1e of HP) |", R, eK, eT, eT / hpn) : @printf(" R=%d total %.1e |", R, eT)
            end
            println()
        end
    end
end
# ---------------------------------------------------------------- reference 2: DeepDisp on a 3-level hierarchy from the same noise
println("\n=== DeepDisp (existing generator) vs exact, same noise, 3 levels (root 32^3, 64-grid patch 40^3 @12, 128-grid patch 48^3 @40) ===")
function sampled(N)    # delta of the level lattice N^3 (band limited to its Nyquist, cell centred)
    hc = L / N; Ah = ampA .* nh; fm = fr(Nf); B = zeros(ComplexF64, N, N, N)
    ia = [i for i in 1:Nf if abs(fm[i]) < N ÷ 2 || N == Nf && abs(fm[i]) <= N ÷ 2]
    for c in ia, b in ia, a in ia
        ph = exp(im * (kx[a] + kx[b] + kx[c]) * (hc - hf) / 2); B[mod(fm[a], N)+1, mod(fm[b], N)+1, mod(fm[c], N)+1] = Ah[a, b, c] * ph
    end
    real(ifft(B)) .* (N / Nf)^3
end
d32 = sampled(32); d64 = sampled(64); d128 = delta
@printf("check: delta128 vs sampled(128): %.1e\n", maximum(abs.(d128 .- sampled(128))))
sc = Nf ÷ 128
if Nf == 128
    lv = [DD.DLevel(5, (0, 0, 0), (32, 32, 32), d32),
          DD.DLevel(6, (12, 12, 12), (40, 40, 40), d64[13:52, 13:52, 13:52]),
          DD.DLevel(7, (40, 40, 40), (48, 48, 48), d128[41:88, 41:88, 41:88])]
    xstar = (63, 63, 63)
    res = DD.solve_deep(lv, L, xstar)
    r = res[3]; c0 = (24, 24, 24)
    ψdd = [r.ψ[:, :, :, d] for d in 1:3]                                    # frame-relative (psi - psi at the reference cell)
    ψtr = [psi_true[d][41:88, 41:88, 41:88] .- psi_true[d][40+24, 40+24, 40+24] for d in 1:3]
    # note: reference cell xstar=(63,..) 0-based -> index 64 (1-based) -> patch index 24
    ψtr = [psi_true[d][41:88, 41:88, 41:88] .- psi_true[d][64, 64, 64] for d in 1:3]
    ψdd = [r.ψ[:, :, :, d] for d in 1:3]
    # local split estimates: MUSIC's own Meyer window (R = 16, 24, 32) and Gaussian c = 1 (R = 32), 8-tap parent interpolation
    for (win, Rs) in ((:meyer, (16, 24, 32)), (1.0, (32,)))
        P = pieces(win, 64, :psi); lpi = [interp3(P.lp_c[d], 8) for d in 1:3]
        for R in Rs
            hp = [conv_noise(trunc_kernel(P.Kreal[d], R)) for d in 1:3]
            est = [(lpi[d] .+ hp[d])[41:88, 41:88, 41:88] .- (lpi[d] .+ hp[d])[64, 64, 64] for d in 1:3]
            for (rad, lab) in ((8, "r<=8 (0.33 of inscribed)"), (12, "r<=12 (0.50)"), (16, "r<=16 (0.67)"))
                mask = [(i - 24.5)^2 + (j - 24.5)^2 + (k - 24.5)^2 <= rad^2 for i in 1:48, j in 1:48, k in 1:48]
                e(a, b) = sqrt(sum(sum(abs2, (x[mask] .- y[mask])) for (x, y) in zip(a, b)) / sum(sum(abs2, y[mask]) for y in b))
                @printf("  %-26s  DeepDisp %.2e   split(%s, 8 taps, R=%d) %.2e   [rms psi' in region %.3e]\n", lab, e(ψdd, ψtr), string(win), R, e(est, ψtr), sqrt(sum(sum(abs2, y[mask]) for y in ψtr) / sum(mask)))
            end
        end
    end
end
