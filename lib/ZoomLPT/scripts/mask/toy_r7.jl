# R7 stage 2 (toy, CPU): baselines of the dense generator (DeepDisp.solve_deep on a 3-level nested hierarchy) and of the block-local scheme (Meyer splice from the parent,
# HP block build with halo h and taper u0, local 2LPT source) against the EXACT periodic spectral solve of the same lattice field.  psi1, velocity (psi1 with a smooth
# filter B(k)), psi2.  Errors = rms(est - truth)/rms(truth) over a 24^3 region, mean removed.  Periodic box Nf^3 (default 192), parent Nc = Nf/2, P ~ k^-2.9 (lattice white noise).
# usage: julia -t 16 --project=../p10 toy_r7.jl [Nf=192] [u0 list]
using FFTW, Random, Statistics, Printf, ZoomLPT
const DD = ZoomLPT.DeepDisp
FFTW.set_num_threads(16); Random.seed!(3)
Nf = length(ARGS) >= 1 ? parse(Int, ARGS[1]) : 128; Nc = Nf ÷ 2; L = 1.0; hf = L / Nf; slope = 2.9
u0s = length(ARGS) >= 2 ? parse.(Float64, split(ARGS[2], ",")) : [1.0, 0.75]
fr(N) = [i <= N ÷ 2 ? i : i - N for i in 0:N-1]; mf = fr(Nf); kx = 2π .* mf
k2 = [kx[a]^2 + kx[b]^2 + kx[c]^2 for a in 1:Nf, b in 1:Nf, c in 1:Nf]; kk = sqrt.(k2)
ny(i) = abs(mf[i]) == Nf ÷ 2
amp = [k2[a, b, c] == 0 ? 0.0 : k2[a, b, c]^(-slope / 4) / Nf^1.5 * (Nf / 2π)^(slope / 2) for a in 1:Nf, b in 1:Nf, c in 1:Nf]
n = randn(Nf, Nf, Nf); nh = fft(n)
Bf(k) = 0.9 + 0.1 / (1 + (k / (2π * Nf / 20))^2)                    # smooth velocity/delta ratio (proxy for G(k)/delta(k): varies at k < Nyquist/10 only)
kpr(d, a, b, c) = (d == 1 ? kx[a] : d == 2 ? kx[b] : kx[c]); mpr(d, a, b, c) = (d == 1 ? mf[a] : d == 2 ? mf[b] : mf[c])
# linear operators A(k) acting on delta: psi1 (3), velocity (3), tidal T_ij (6)
ops = Dict{Symbol,Function}()
for d in 1:3
    ops[Symbol("psi$d")] = (a, b, c) -> (k2[a, b, c] == 0 || abs(mpr(d, a, b, c)) == Nf ÷ 2) ? 0.0im : im * kpr(d, a, b, c) / k2[a, b, c]
    ops[Symbol("vel$d")] = (a, b, c) -> (k2[a, b, c] == 0 || abs(mpr(d, a, b, c)) == Nf ÷ 2) ? 0.0im : im * kpr(d, a, b, c) / k2[a, b, c] * Bf(kk[a, b, c])
end
TIJ = ((1, 1), (2, 2), (3, 3), (1, 2), (1, 3), (2, 3))
for (q, (i, j)) in enumerate(TIJ); ops[Symbol("T$q")] = (a, b, c) -> k2[a, b, c] == 0 ? 0.0im : kpr(i, a, b, c) * kpr(j, a, b, c) / k2[a, b, c] + 0im; end
opA(s) = (f = ops[s]; [f(a, b, c) for a in 1:Nf, b in 1:Nf, c in 1:Nf])
meyer1(m, kmax) = (x = abs(m) / kmax * 2π; x < 2π/3 ? 1.0 : x < 4π/3 ? cos(0.5π * clamp(3x / (2π) - 1, 0.0, 1.0)) : 0.0)
bwin = [meyer1(mf[a], Nc ÷ 4) * meyer1(mf[b], Nc ÷ 4) * meyer1(mf[c], Nc ÷ 4) for a in 1:Nf, b in 1:Nf, c in 1:Nf]
sf(t) = t <= 0 ? 0.0 : exp(-1 / t); stp(t) = (a = sf(1 - t); a / (a + sf(t))); taper(u, u0) = (u0 >= 1 || u <= u0) ? 1.0 : stp((u - u0) / (1 - u0))
tau1(u0) = [taper(abs(m) / (Nf / 2), u0) for m in mf]
function lag(m); s = m ÷ 2; nodes = collect(-s+1:s); W = zeros(2, m)
    for (r, t) in enumerate((-0.25, 0.25)), a in 1:m; W[r, a] = prod((t - nodes[b]) / (nodes[a] - nodes[b]) for b in 1:m if b != a); end; (W, nodes); end
function interp3(Bc, m=8); W, nodes = lag(m); N = size(Bc, 1)
    for ax in 1:3; sz = collect(size(Bc)); sz[ax] *= 2; O = zeros(sz...)
        for r in 1:2, a in 1:m; Bs = circshift(Bc, ntuple(d -> d == ax ? -nodes[a] : 0, 3)); view(O, ntuple(d -> d == ax ? (r:2:2N) : (1:size(Bc, d)), 3)...) .+= W[r, a] .* Bs; end
        Bc = O; end; Bc; end
function coarse_samples(Ah)                                              # fine-lattice spectrum (modes |m| < Nc/2 kept) -> coarse lattice samples (phase e^{ik(hc-hf)/2})
    hc = L / Nc; B = zeros(ComplexF64, Nc, Nc, Nc); ia = [i for i in 1:Nf if abs(mf[i]) < Nc ÷ 2]; pos(m) = mod(m, Nc) + 1
    for c in ia, b in ia, a in ia; B[pos(mf[a]), pos(mf[b]), pos(mf[c])] = Ah[a, b, c] * exp(im * (kx[a] + kx[b] + kx[c]) * (hc - hf) / 2); end
    real(ifft(B)) .* (Nc / Nf)^3; end
# ---- truth (exact periodic spectral solve on the fine lattice) via DeepDisp.solve_periodic
delta = real(ifft(amp .* nh)); psiT, TT, psi2T, ST = DD.solve_periodic(delta, L)
velT = DD.solve_periodic(delta, L; filter=Bf)[1]
nrm(x) = sqrt(mean(abs2, x)); R0 = (Nf ÷ 2 - 11):(Nf ÷ 2 + 12)          # 24^3 evaluation region (0-based fine index 100..123 for Nf = 192)
reg(A) = (v = A[R0, R0, R0]; v .- mean(v))
rel(est, tru) = sqrt(sum(nrm(e .- t)^2 for (e, t) in zip(est, tru)) / sum(nrm(t)^2 for t in tru))
@printf("toy Nf=%d (L=1), rms delta %.3e, psi1 %.3e, psi2 %.3e (region mean removed: psi1 %.3e psi2 %.3e)\n", Nf, nrm(delta), sqrt(sum(nrm(psiT[:, :, :, d])^2 for d in 1:3)), sqrt(sum(nrm(psi2T[:, :, :, d])^2 for d in 1:3)),
        sqrt(sum(nrm(reg(psiT[:, :, :, d]))^2 for d in 1:3)), sqrt(sum(nrm(reg(psi2T[:, :, :, d]))^2 for d in 1:3)))
# ---- baseline: DeepDisp nested (root Nf/4, patch Nf/2 grid n=64 at 16 (x2 scale), finest n=96)
function sampled(N)
    hc = L / N; B = zeros(ComplexF64, N, N, N); Ah = amp .* nh; ia = [i for i in 1:Nf if abs(mf[i]) < N ÷ 2 || (N == Nf && abs(mf[i]) <= N ÷ 2)]
    for c in ia, b in ia, a in ia; B[mod(mf[a], N)+1, mod(mf[b], N)+1, mod(mf[c], N)+1] = Ah[a, b, c] * exp(im * (kx[a] + kx[b] + kx[c]) * (hc - hf) / 2); end
    real(ifft(B)) .* (N / Nf)^3; end
s = Nf ÷ 192 == 1 ? 1 : 1
d4 = sampled(Nf ÷ 4); d2 = sampled(Nf ÷ 2); d1 = delta
lvs = [DD.DLevel(5, (0, 0, 0), (32, 32, 32), d4), DD.DLevel(6, (8, 8, 8), (48, 48, 48), d2[9:56, 9:56, 9:56]), DD.DLevel(7, (32, 32, 32), (64, 64, 64), d1[33:96, 33:96, 33:96])]
xs = (Nf ÷ 2, Nf ÷ 2, Nf ÷ 2)
function nested(filter)
    lmax = 7; cidx(lv) = Tuple(Int((xs[d] >> (lmax - lv.l)) - lv.start[d]) + 1 for d in 1:3)
    res = [DD.deep_root(lvs[1], L, cidx(lvs[1]); filter)]
    for k in 2:3; push!(res, DD.deep_step(res[k-1], lvs[k-1], lvs[k], L, cidx(lvs[k]); filter, filter_B0=(filter === nothing ? 1.0 : Float64(filter(0.0))))); end
    res[3]
end
rd = nested(nothing); rv = nested(Bf)
J = (R0 .- 32, R0 .- 32, R0 .- 32); dd(A) = (v = A[J...]; v .- mean(v))
e1 = rel([dd(rd.ψ[:, :, :, d]) for d in 1:3], [reg(psiT[:, :, :, d]) for d in 1:3]); e2 = rel([dd(rd.ψ2[:, :, :, d]) for d in 1:3], [reg(psi2T[:, :, :, d]) for d in 1:3])
ev = rel([dd(rv.ψ[:, :, :, d]) for d in 1:3], [reg(velT[:, :, :, d]) for d in 1:3])
@printf("BASELINE DeepDisp (nested, finest patch 96^3, region 24^3): psi1 %.2e   velocity %.2e   psi2 %.2e   (vs exact periodic, rms of the mean-removed field)\n", e1, ev, e2)
# ---- block-local scheme
dc = coarse_samples(amp .* nh); psi2c, Sc = (r = DD.solve_periodic(dc, L); (r[3], r[4]))      # parent: delta, psi2, S at the coarse lattice (exact periodic at its own resolution)
psi2c = psi2c; Si = interp3(Sc); psi2i = [interp3(psi2c[:, :, :, d]) for d in 1:3]
function hp_block(Aop, o, E, h, u0, tau)       # (1-b) tau A amp * noise on the box E+2h at fine corner o (0-based, wraps), returns the centre E^3
    nb = E + 2h; idx = [mod.(o[d]-h:o[d]+E+h-1, Nf) .+ 1 for d in 1:3]; R = n[idx[1], idx[2], idx[3]]
    mm = fr(nb); k1 = 2π .* mm ./ (nb * hf); X = fft(R); fnorm = 1.0     # lattice noise: amplitude law amp(k) of the full box evaluated at the physical k
    for c in 1:nb, b in 1:nb, a in 1:nb
        kq = sqrt(k1[a]^2 + k1[b]^2 + k1[c]^2); kq == 0 && (X[a, b, c] = 0; continue)
        ia = kq * (Nf / (2π)); amp_k = ia^(-slope / 2) / Nf^1.5 * (Nf / 2π)^(slope / 2) * (2π / 1)^(0) ; amp_k = (kq^(-slope / 2)) / Nf^1.5 * (Nf / 2π)^(slope / 2)
        bw = meyer1(mm[a] * Nf / nb, Nc ÷ 4) * meyer1(mm[b] * Nf / nb, Nc ÷ 4) * meyer1(mm[c] * Nf / nb, Nc ÷ 4)
        tu = taper(abs(mm[a]) / (nb / 2), u0) * taper(abs(mm[b]) / (nb / 2), u0) * taper(abs(mm[c]) / (nb / 2), u0)
        X[a, b, c] *= amp_k * (1 - bw) * tu * Aop(k1[a], k1[b], k1[c], mm[a], mm[b], mm[c], nb)
    end
    v = real(ifft(X)); v[h+1:h+E, h+1:h+E, h+1:h+E]
end
opf = Dict{Symbol,Function}()
for d in 1:3
    opf[Symbol("psi$d")] = (kx_, ky_, kz_, mx, my, mz, nb) -> (q = (kx_, ky_, kz_)[d]; m_ = (mx, my, mz)[d]; (abs(m_) == nb ÷ 2) ? 0.0im : im * q / (kx_^2 + ky_^2 + kz_^2))
    opf[Symbol("vel$d")] = (kx_, ky_, kz_, mx, my, mz, nb) -> (q = (kx_, ky_, kz_)[d]; m_ = (mx, my, mz)[d]; (abs(m_) == nb ÷ 2) ? 0.0im : im * q / (kx_^2 + ky_^2 + kz_^2) * Bf(sqrt(kx_^2 + ky_^2 + kz_^2)))
end
for (q, (i, j)) in enumerate(TIJ); opf[Symbol("T$q")] = (kx_, ky_, kz_, mx, my, mz, nb) -> (a_ = (kx_, ky_, kz_); a_[i] * a_[j] / (kx_^2 + ky_^2 + kz_^2) + 0im); end
for u0 in u0s
    tau = tau1(u0); lp = Dict{Symbol,Array{Float64,3}}()
    lpf(s) = get!(lp, s) do; interp3(coarse_samples(opA(s) .* amp .* bwin .* nh)); end
    for h in (16, 32)
        H2 = 24; E = 24 + 2H2; o0 = ntuple(_ -> R0[1] - 1, 3)                              # region of 24^3 (0-based corner)
        oE = o0 .- H2
        # psi1 and velocity on the 24^3 region
        est1 = [(lpf(Symbol("psi$d"))[R0, R0, R0] .+ hp_block(opf[Symbol("psi$d")], o0, 24, h, u0, tau)) for d in 1:3]
        estv = [(lpf(Symbol("vel$d"))[R0, R0, R0] .+ hp_block(opf[Symbol("vel$d")], o0, 24, h, u0, tau)) for d in 1:3]
        # psi2: T on the E^3 region (halo H2 for the Poisson solve), S, difference to the prolonged parent source, local Poisson, + prolonged parent psi2
        RE = (R0[1]-H2):(R0[end]+H2)
        Tl = [lpf(Symbol("T$q"))[RE, RE, RE] .+ hp_block(opf[Symbol("T$q")], oE, E, h, u0, tau) for q in 1:6]
        Sl = (Tl[1] .+ Tl[2] .+ Tl[3]) .^ 2 .- (Tl[1] .^ 2 .+ Tl[2] .^ 2 .+ Tl[3] .^ 2 .+ 2 .* (Tl[4] .^ 2 .+ Tl[5] .^ 2 .+ Tl[6] .^ 2))
        D = Sl .- Si[RE, RE, RE]; w = [taper(abs(i - (E + 1) / 2) / (E / 2), 0.5) for i in 1:E]; D .*= w .* reshape(w, 1, :) .* reshape(reshape(w, 1, 1, :), 1, 1, :)
        D = D .* ones(E, E, E)
        p2 = DD.poisson_all(D, hf; pad=0, scale=3 / 14)[1]
        est2 = [(psi2i[d][R0, R0, R0] .+ p2[H2+1:H2+24, H2+1:H2+24, H2+1:H2+24, d]) for d in 1:3]
        m(a) = a .- mean(a)
        @printf("   norms: est psi1 %.3e truth %.3e | LP part %.3e HP part %.3e\n", sqrt(sum(nrm(m(x))^2 for x in est1)), sqrt(sum(nrm(reg(psiT[:, :, :, d]))^2 for d in 1:3)), sqrt(sum(nrm(m(lpf(Symbol("psi$d"))[R0, R0, R0]))^2 for d in 1:3)), sqrt(sum(nrm(m(hp_block(opf[Symbol("psi$d")], o0, 24, h, u0, tau)))^2 for d in 1:3)))
        @printf("BLOCK-LOCAL taper u0=%.2f halo h=%2d (HP box %d^3; psi2 halo %d): psi1 %.2e   velocity %.2e   psi2 %.2e\n", u0, h, 24 + 2h, H2,
                rel([m(x) for x in est1], [reg(psiT[:, :, :, d]) for d in 1:3]), rel([m(x) for x in estv], [reg(velT[:, :, :, d]) for d in 1:3]), rel([m(x) for x in est2], [reg(psi2T[:, :, :, d]) for d in 1:3]))
    end
end
