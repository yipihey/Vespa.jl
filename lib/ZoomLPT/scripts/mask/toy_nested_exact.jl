# R7: error growth with recursion depth, in a periodic toy with nested lattices N_1 < N_2 < ... (powers of two) where EVERY level's psi1, velocity, T and psi2 are known exactly (Float64, full periodic solves
# of the band-limited level field).  Local scheme per level l (global arrays, no windows):   F_l = I[ b (x) F_{l-1} ] + HP_l ,   HP_l = (1-b) op amp (x) noise_l  (kernel truncated at +-R cells, op = psi / velocity / T),
#   psi2_l = I[ b (x) psi2_{l-1} ] + Poisson[(1-b)(x) Sd(T_l)]  (3/2-dealiased source of the local T).
# Reported per level: error with the LOCAL parent (accumulated) and with the EXACT parent (added at this level), variants: 8-tap vs exact (spectral) prolongation, truncated vs exact HP kernel,
# plus the norm of the LP update  b (x) (psi2_l - I psi2_{l-1})  that the scheme drops.
# usage: julia -t 16 --project=../p10 toy_nested_exact.jl 32,64,128,256 [R=32]
using FFTW, Statistics, Printf, Random, ZoomLPT
const DD = ZoomLPT.DeepDisp; FFTW.set_num_threads(8); Random.seed!(11)
Ns = parse.(Int, split(ARGS[1], ",")); R = length(ARGS) >= 2 ? parse(Int, ARGS[2]) : 32; L = 1.0; slope = 2.9; Nf = Ns[end]
fr(N) = [i <= N ÷ 2 ? i : i - N for i in 0:N-1]
amp_k(k) = k == 0 ? 0.0 : k^(-slope / 2) * (Nf / (2π))^(slope / 2) / Nf^1.5
meyer1(m, kmax) = (x = abs(m) / kmax * 2π; x < 2π/3 ? 1.0 : x < 4π/3 ? cos(0.5π * clamp(3x / (2π) - 1, 0.0, 1.0)) : 0.0)
const BKC = parse(Float64, get(ENV, "BKC", string(Nf / 20)))
Bf(k) = 0.9 + 0.1 / (1 + (k / (2π * BKC))^2)
nh = fft(randn(Nf, Nf, Nf)); mf = fr(Nf)
TIJ = ((1, 1), (2, 2), (3, 3), (1, 2), (1, 3), (2, 3))
struct Lev; N::Int; m::Vector{Int}; k1::Vector{Float64}; inb::Vector{Bool}; k2::Array{Float64,3}; kk::Array{Float64,3}; mask::Array{Bool,3}; end
function mklev(N); m = fr(N); k1 = 2π .* m; inb = abs.(m) .< N ÷ 2
    kz = reshape(k1, N, 1, 1); ky = reshape(k1, 1, N, 1); kx = reshape(k1, 1, 1, N); k2 = kz .^ 2 .+ ky .^ 2 .+ kx .^ 2
    mask = reshape(inb, N, 1, 1) .& reshape(inb, 1, N, 1) .& reshape(inb, 1, 1, N); Lev(N, m, k1, inb, k2, sqrt.(k2), mask); end
levs = [mklev(N) for N in Ns]
function opfac(lv, kind, c)        # operator array (complex, N^3) incl. mask; kind :psi (comp c = 1..3 along array axes), :vel, :T (c = 1..6), :one
    N = lv.N; k1 = lv.k1; ka = (reshape(k1, N, 1, 1), reshape(k1, 1, N, 1), reshape(k1, 1, 1, N)); k2 = lv.k2; kk = lv.kk
    if kind == :one; f = ComplexF64.(lv.mask)
    elseif kind == :psi; f = im .* ka[c] ./ max.(k2, 1e-300) .* lv.mask
    elseif kind == :vel; f = im .* ka[c] ./ max.(k2, 1e-300) .* Bf.(kk) .* lv.mask
    else; (i, j) = TIJ[c]; f = ComplexF64.(ka[i] .* ka[j] ./ max.(k2, 1e-300) .* lv.mask); end
    f .* (kind == :one ? 1.0 : 1.0); f[1, 1, 1] = 0; f
end
ampa(lv) = amp_k.(lv.kk)
function restrict_nh(lv)           # noise spectrum restricted to the level lattice (cell-centred samples, scale (N/Nf)^3)
    N = lv.N; B = zeros(ComplexF64, N, N, N); ia = findall(lv.inb); hs = 1.0 / Nf; hl = 1.0 / N
    for c in ia, b in ia, a in ia
        B[a, b, c] = nh[mod(lv.m[a], Nf) + 1, mod(lv.m[b], Nf) + 1, mod(lv.m[c], Nf) + 1] * exp(im * (lv.k1[a] + lv.k1[b] + lv.k1[c]) * (hl - hs) / 2) * (N / Nf)^3
    end
    B
end
bwin(lv) = (N = lv.N; b1 = [meyer1(m, N ÷ 8) for m in lv.m]; reshape(b1, N, 1, 1) .* reshape(b1, 1, N, 1) .* reshape(b1, 1, 1, N))
bwin_par(lvp, N) = (b1 = [meyer1(m, N ÷ 8) for m in lvp.m]; reshape(b1, lvp.N, 1, 1) .* reshape(b1, 1, lvp.N, 1) .* reshape(b1, 1, 1, lvp.N))     # parent modes, kmax = N_fine/8 = N_parent/4
function lag8(); W = zeros(2, 8); for (r, t) in enumerate((-0.25, 0.25)), a in 1:8; W[r, a] = prod((t - (-3:4)[b]) / ((-3:4)[a] - (-3:4)[b]) for b in 1:8 if b != a); end; W; end
const W8 = lag8()
function interp8(Bc); Nc = size(Bc, 1)
    for ax in 1:3; sz = collect(size(Bc)); sz[ax] *= 2; O = zeros(sz...)
        for r in 1:2, a in 1:8; Bs = circshift(Bc, ntuple(d -> d == ax ? -((-3:4)[a]) : 0, 3)); view(O, ntuple(d -> d == ax ? (r:2:2Nc) : (1:size(Bc, d)), 3)...) .+= W8[r, a] .* Bs; end
        Bc = O; end; Bc; end
function interp_spec(Ac, lvc, lvf)  # exact band-limited prolongation (half-cell shift), parent lattice -> fine lattice
    Nf_ = lvf.N; Nc = lvc.N; X = fft(Ac); B = zeros(ComplexF64, Nf_, Nf_, Nf_); hf = 1.0 / Nf_; hc = 1.0 / Nc; ia = findall(lvc.inb)
    for c in ia, b in ia, a in ia
        mm = (lvc.m[a], lvc.m[b], lvc.m[c]); B[mod(mm[1], Nf_) + 1, mod(mm[2], Nf_) + 1, mod(mm[3], Nf_) + 1] = X[a, b, c] * (Nf_ / Nc)^3 * exp(im * 2π * (mm[1] + mm[2] + mm[3]) * (hf - hc) / 2)
    end
    real(ifft(B))
end
lpstep(A, lvp, lvf, spec) = (X = real(ifft(fft(A) .* bwin_par(lvp, lvf.N))); spec ? interp_spec(X, lvp, lvf) : interp8(X))
function rmask(N, R); m = fr(N); v = abs.(m) .<= R; reshape(v, N, 1, 1) .& reshape(v, 1, N, 1) .& reshape(v, 1, 1, N); end
nrm(x) = sqrt(mean(abs2, x)); mrm(x) = x .- mean(x)
relf(a, b) = sqrt(sum(nrm(mrm(x) .- mrm(y))^2 for (x, y) in zip(a, b)) / sum(nrm(mrm(y))^2 for y in b))
function hpfield(lv, Nhat, kind, c, trunc)
    F = opfac(lv, kind, c) .* ampa(lv) .* (1 .- bwin(lv))
    if trunc < lv.N; kr = real(ifft(F)); kr .*= rmask(lv.N, trunc); F = fft(kr); end
    real(ifft(Nhat .* F))
end
exactfield(lv, Nhat, kind, c) = real(ifft(Nhat .* opfac(lv, kind, c) .* ampa(lv)))
# exact quantities per level
Nh = [restrict_nh(lv) for lv in levs]
E1 = [[exactfield(lv, Nh[i], :psi, c) for c in 1:3] for (i, lv) in enumerate(levs)]; Ev = [[exactfield(lv, Nh[i], :vel, c) for c in 1:3] for (i, lv) in enumerate(levs)]
Ed = [exactfield(lv, Nh[i], :one, 1) for (i, lv) in enumerate(levs)]
E2 = Any[]; ET = Any[]
for (i, lv) in enumerate(levs); (psi, T, psi2, S) = DD.solve_periodic(Ed[i], 1.0); push!(E2, [psi2[:, :, :, c] for c in 1:3]); push!(ET, [T[:, :, :, q] for q in 1:6]); end
@printf("toy nested: levels %s, R = %d, rms psi1 %s psi2 %s\n", string(Ns), R, join([@sprintf("%.2e", sqrt(sum(nrm(mrm(c))^2 for c in e))) for e in E1], " "), join([@sprintf("%.2e", sqrt(sum(nrm(mrm(c))^2 for c in e))) for e in E2], " "))
function step(i, par, spec, trunc)   # par = (psi1, vel, T, psi2) of level i-1 (any source); returns (psi1, vel, T, psi2) of level i
    lvp = levs[i-1]; lv = levs[i]
    p1 = [lpstep(par[1][c], lvp, lv, spec) .+ hpfield(lv, Nh[i], :psi, c, trunc) for c in 1:3]
    pv = [lpstep(par[2][c], lvp, lv, spec) .+ hpfield(lv, Nh[i], :vel, c, trunc) for c in 1:3]
    pT = [lpstep(par[3][q], lvp, lv, spec) .+ hpfield(lv, Nh[i], :T, q, trunc) for q in 1:6]
    T4 = cat(pT...; dims=4); Sd = DD.S_dealiased(T4); Shp = real(ifft(fft(Sd) .* (1 .- bwin(lv))))
    p2l = DD.poisson_all(Shp, 1.0 / lv.N; pad=0, scale=3 / 14)[1]
    p2 = [lpstep(par[4][c], lvp, lv, spec) .+ p2l[:, :, :, c] for c in 1:3]
    (p1, pv, pT, p2)
end
exact(i) = (E1[i], Ev[i], ET[i], E2[i])
VARS = [((false, R, "8-tap, R=$R")), ((true, R, "spectral prolongation, R=$R")), ((false, 10^6, "8-tap, exact HP kernel")), ((true, 10^6, "spectral prolongation, exact HP kernel"))][parse.(Int, split(get(ENV, "VARS", "1,2,3,4"), ","))]
for (spec, trunc, tag) in VARS
    println("== variant: $tag")
    cur = exact(1)
    for i in 2:length(levs)
        added = step(i, exact(i - 1), spec, trunc); cur = step(i, cur, spec, trunc)
        # dropped LP update of psi2:  b (x) (psi2_i - I psi2_{i-1}) exact
        lpd = [real(ifft(fft(E2[i][c] .- (spec ? interp_spec(E2[i-1][c], levs[i-1], levs[i]) : interp8(E2[i-1][c]))) .* bwin(levs[i]))) for c in 1:3]
        @printf("  level N=%4d: accumulated psi1 %.2e vel %.2e psi2 %.2e | added (exact parent) psi1 %.2e vel %.2e psi2 %.2e | |b(psi2_l - I psi2_(l-1))| / |psi2_l| = %.2e\n", Ns[i], relf(cur[1], E1[i]), relf(cur[2], Ev[i]), relf(cur[4], E2[i]),
                relf(added[1], E1[i]), relf(added[2], Ev[i]), relf(added[4], E2[i]), sqrt(sum(nrm(mrm(x))^2 for x in lpd)) / sqrt(sum(nrm(mrm(x))^2 for x in E2[i])))
    end
end

# ---- the dense chain (DeepDisp nested patches, FFTW reference path) on the same hierarchy: its psi1 / velocity / psi2 error against the exact periodic level fields, in the central region of each level
if get(ENV, "DDCHAIN", "0") == "1"
    println("== dense chain DeepDisp (root = level 1 periodic; patches n = 48, 64, 64 centred) vs exact periodic level fields; region = central 24^3 of each level, mean removed")
    nL = length(Ns); lvl0 = Int(log2(Ns[1])); pn = [Ns[1], 48, 64, 64][1:nL]; pstart = [0, 8, 32, 96][1:nL]     # patch size / start (cells of the level) ; nested-centred for Ns = 32, 64, 128, 256
    function ddchain(filter)
        dl = [DD.DLevel(lvl0, (0, 0, 0), (Ns[1], Ns[1], Ns[1]), Ed[1])]
        for i in 2:nL; s_ = pstart[i]; n_ = pn[i]; push!(dl, DD.DLevel(lvl0 + i - 1, (s_, s_, s_), (n_, n_, n_), Ed[i][s_+1:s_+n_, s_+1:s_+n_, s_+1:s_+n_])); end
        xs = (Ns[end] ÷ 2, Ns[end] ÷ 2, Ns[end] ÷ 2); lmax = lvl0 + nL - 1; cidx(lv) = Tuple(Int((xs[d] >> (lmax - lv.l)) - lv.start[d]) + 1 for d in 1:3)
        res = [DD.deep_root(dl[1], 1.0, cidx(dl[1]); filter)]
        for k in 2:nL; push!(res, DD.deep_step(res[k-1], dl[k-1], dl[k], 1.0, cidx(dl[k]); filter, filter_B0=(filter === nothing ? 1.0 : Float64(filter(0.0))))); end
        res
    end
    rd = ddchain(nothing); rv = ddchain(k -> Bf(k))
    for i in 2:nL
        N = Ns[i]; s_ = pstart[i]; c0 = N ÷ 2 - 12; reg = c0+1:c0+24; loc = reg .- s_
        cut(A) = A[reg, reg, reg]; cutd(A) = A[loc, loc, loc]
        e1 = relf([cutd(rd[i].ψ[:, :, :, c]) for c in 1:3], [cut(E1[i][c]) for c in 1:3]); e2 = relf([cutd(rd[i].ψ2[:, :, :, c]) for c in 1:3], [cut(E2[i][c]) for c in 1:3]); ev = relf([cutd(rv[i].ψ[:, :, :, c]) for c in 1:3], [cut(Ev[i][c]) for c in 1:3])
        @printf("  level N=%4d (depth %d): dense chain psi1 %.2e  velocity %.2e  psi2 %.2e\n", N, i - 1, e1, ev, e2)
    end
end
