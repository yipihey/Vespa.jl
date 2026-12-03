# R7: local psi2 variants in the periodic toy (exact T input, so only the psi2 construction is tested).  truth = DeepDisp.solve_periodic psi2 (3/2-dealiased S).
# A: undealiased S_local - prolonged parent S, window, Poisson;  B: dealiased S (DD.S_dealiased on the local box);  C: B + compact split of the difference D = S_l - I(S_{l-1}):
#    D_HP = (1-b) D (local, window E) and D_LP = b D (smooth, Poisson on the larger window E2);  E <= lattice always.
using FFTW, Statistics, Printf, Random, ZoomLPT
const DD = ZoomLPT.DeepDisp; FFTW.set_num_threads(8); Random.seed!(3)
Nf = 128; Nc = 64; L = 1.0; hf = L / Nf; slope = 2.9
fr(N) = [i <= N ÷ 2 ? i : i - N for i in 0:N-1]; mf = fr(Nf); kx = 2π .* mf
k2 = [kx[a]^2 + kx[b]^2 + kx[c]^2 for a in 1:Nf, b in 1:Nf, c in 1:Nf]
amp = [k2[a, b, c] == 0 ? 0.0 : k2[a, b, c]^(-slope / 4) / Nf^1.5 * (Nf / 2π)^(slope / 2) for a in 1:Nf, b in 1:Nf, c in 1:Nf]
nh = fft(randn(Nf, Nf, Nf)); delta = real(ifft(amp .* nh)); psiT, TT, psi2T, ST = DD.solve_periodic(delta, L)
meyer1(m, kmax) = (x = abs(m) / kmax * 2π; x < 2π/3 ? 1.0 : x < 4π/3 ? cos(0.5π * clamp(3x / (2π) - 1, 0.0, 1.0)) : 0.0)
function lag(m); s = m ÷ 2; nodes = collect(-s+1:s); W = zeros(2, m)
    for (r, t) in enumerate((-0.25, 0.25)), a in 1:m; W[r, a] = prod((t - nodes[b]) / (nodes[a] - nodes[b]) for b in 1:m if b != a); end; (W, nodes); end
function interp3(Bc, m=8); W, nodes = lag(m); N = size(Bc, 1)
    for ax in 1:3; sz = collect(size(Bc)); sz[ax] *= 2; O = zeros(sz...)
        for r in 1:2, a in 1:m; Bs = circshift(Bc, ntuple(d -> d == ax ? -nodes[a] : 0, 3)); view(O, ntuple(d -> d == ax ? (r:2:2N) : (1:size(Bc, d)), 3)...) .+= W[r, a] .* Bs; end
        Bc = O; end; Bc; end
function coarse_samples(Ah)
    hc = L / Nc; B = zeros(ComplexF64, Nc, Nc, Nc); ia = [i for i in 1:Nf if abs(mf[i]) < Nc ÷ 2]; pos(m) = mod(m, Nc) + 1
    for c in ia, b in ia, a in ia; B[pos(mf[a]), pos(mf[b]), pos(mf[c])] = Ah[a, b, c] * exp(im * (kx[a] + kx[b] + kx[c]) * (hc - hf) / 2); end
    real(ifft(B)) .* (Nc / Nf)^3; end
dc = coarse_samples(amp .* nh); (_, _, psi2c, Sc) = DD.solve_periodic(dc, L); Si = interp3(Sc); psi2i = [interp3(psi2c[:, :, :, d]) for d in 1:3]
nrm(x) = sqrt(mean(abs2, x)); R0 = (Nf ÷ 2 - 11):(Nf ÷ 2 + 12); reg(A) = (v = A[R0, R0, R0]; v .- mean(v))
rel(est, tru) = (est = [e .- mean(e) for e in est]; sqrt(sum(nrm(e .- t)^2 for (e, t) in zip(est, tru)) / sum(nrm(t)^2 for t in tru)))
tru = [reg(psi2T[:, :, :, d]) for d in 1:3]
Tarr(RE) = cat((TT[RE, RE, RE, q] for q in 1:6)...; dims=4)
function bfilter(D, hp::Bool)       # (1-b) or b applied on the box of D (periodic box E)
    n = size(D, 1); mm = fr(n); X = fft(D)
    for c in 1:n, b in 1:n, a in 1:n; bw = meyer1(mm[a] * Nf / n, Nc ÷ 4) * meyer1(mm[b] * Nf / n, Nc ÷ 4) * meyer1(mm[c] * Nf / n, Nc ÷ 4); X[a, b, c] *= hp ? 1 - bw : bw; end
    real(ifft(X)); end
win(E, f=0.5) = (sf(t) = t <= 0 ? 0.0 : exp(-1 / t); stp(t) = (a = sf(1 - t); a / (a + sf(t))); w = [(u = abs(i - (E + 1) / 2) / (E / 2); u <= f ? 1.0 : stp((u - f) / (1 - f))) for i in 1:E]; w .* reshape(w, 1, :) .* reshape(w, 1, 1, :))
ctr = Nf ÷ 2
println("norms: tru ", nrm(tru[1]), " parent ", nrm(psi2i[1][R0,R0,R0] .- mean(psi2i[1][R0,R0,R0])), " Sd ", nrm(DD.S_dealiased(Tarr(1:Nf))), " Si ", nrm(Si), " ST ", nrm(ST), " psi2T ", nrm(psi2T), " psi2c ", nrm(psi2c))
for H2 in (16, 24, 32, 40)
    E = 24 + 2H2; E <= Nf || continue; RE = (R0[1]-H2):(R0[end]+H2); T6 = Tarr(RE)
    Su = (T6[:, :, :, 1] .+ T6[:, :, :, 2] .+ T6[:, :, :, 3]) .^ 2 .- (T6[:, :, :, 1] .^ 2 .+ T6[:, :, :, 2] .^ 2 .+ T6[:, :, :, 3] .^ 2 .+ 2 .* (T6[:, :, :, 4] .^ 2 .+ T6[:, :, :, 5] .^ 2 .+ T6[:, :, :, 6] .^ 2))
    Sd = DD.S_dealiased(T6); w = win(E); cut(p) = [p[d][H2+1:H2+24, H2+1:H2+24, H2+1:H2+24] for d in 1:3]
    P2(D) = (p = DD.poisson_all(D, hf; pad=0, scale=3 / 14)[1]; [p[:, :, :, d] for d in 1:3])
    estA = [psi2i[d][R0, R0, R0] .+ x for (d, x) in enumerate(cut(P2((Su .- Si[RE, RE, RE]) .* w)))]
    estB = [psi2i[d][R0, R0, R0] .+ x for (d, x) in enumerate(cut(P2((Sd .- Si[RE, RE, RE]) .* w)))]
    D = Sd .- Si[RE, RE, RE]; Dhp = bfilter(D, true) .* w
    estC1 = [psi2i[d][R0, R0, R0] .+ x for (d, x) in enumerate(cut(P2(Dhp)))]                      # HP part only (LP difference dropped)
    # LP part of the difference: Poisson on the whole box with the exact difference outside E replaced by 0 (what a local scheme can know): window E2 = full lattice, D_LP from the exact S
    Dlp_full = bfilter(DD.S_dealiased(Tarr(1:Nf)) .- Si, false)
    estC2 = [psi2i[d][R0, R0, R0] .+ x[R0, R0, R0] for (d, x) in enumerate(P2(Dlp_full))]
    # D: compact source split  psi2 = I[b * psi2_c] + Poisson[(1-b) S_l  (local, window)]  (+ optional LP-difference Poisson[b (S_l - I S_c)] on the whole lattice)
    psi2cb = [interp3(real(ifft(fft(psi2c[:, :, :, d]) .* [meyer1(fr(Nc)[a] , Nc ÷ 4) * meyer1(fr(Nc)[b] , Nc ÷ 4) * meyer1(fr(Nc)[c] , Nc ÷ 4) for a in 1:Nc, b in 1:Nc, c in 1:Nc]))) for d in 1:3]
    Shp = bfilter(Sd, true) .* w
    estD = [psi2cb[d][R0, R0, R0] .+ x for (d, x) in enumerate(cut(P2(Shp)))]
    Dlp2 = bfilter(DD.S_dealiased(Tarr(1:Nf)) .- Si, false); estD2 = [estD[d] .+ x[R0, R0, R0] for (d, x) in enumerate(P2(Dlp2))]
    @printf("   D (I[b psi2_c] + local Poisson[(1-b) S_l]) %.2e | D + exact LP difference %.2e | I[b psi2_c] alone %.2e\n", rel(estD, tru), rel(estD2, tru), rel([psi2cb[d][R0, R0, R0] for d in 1:3], tru))
    @printf("H2=%2d (box %3d^3): A %.2e | B (dealiased) %.2e | C1 (HP part only) %.2e | LP part only, exact difference over the whole lattice %.2e | psi2 parent-prolonged alone %.2e\n", H2, E, rel(estA, tru), rel(estB, tru), rel(estC1, tru), rel(estC2, tru), rel([psi2i[d][R0, R0, R0] for d in 1:3], tru))
end
