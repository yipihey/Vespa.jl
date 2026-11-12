# P1d: nested solver on an analytic band-limited field (exact point samples at every level, exact psi1/psi2 truth) = the solver alone, no representation error.
#   julia --project=.. -t 8 p1d_smooth.jl [K=5] [hdeg=16] [pad=8] [lmin=5] [lmax=9] [n_fine=48]
include(joinpath(@__DIR__, "..", "..", "src", "deepdisp.jl")); using .DeepDisp, FFTW, Random, Statistics, Printf, LinearAlgebra
FFTW.set_num_threads(1); BLAS.set_num_threads(8)
K = length(ARGS) >= 1 ? parse(Int, ARGS[1]) : 5; hdeg = length(ARGS) >= 2 ? parse(Int, ARGS[2]) : 16; padc = length(ARGS) >= 3 ? parse(Int, ARGS[3]) : 8
lmin = length(ARGS) >= 4 ? parse(Int, ARGS[4]) : 5; lmax = length(ARGS) >= 5 ? parse(Int, ARGS[5]) : 9; nfine = length(ARGS) >= 6 ? parse(Int, ARGS[6]) : 48; padfrac = length(ARGS) >= 7 ? parse(Float64, ARGS[7]) : 0.5; restrict = length(ARGS) >= 8 && ARGS[8] == "restrict"
L = 100.0; Random.seed!(11)
# random Gaussian field with modes |n_i| <= K (cycles per box), P ~ k^-3 (scale-free-like), delta rms 0.15
M = 2K + 1; Nn = 4K + 4                                   # exact FFT grid for products (N >= 4K+1)
c = zeros(ComplexF64, Nn, Nn, Nn)
kf(i) = i <= Nn ÷ 2 + 1 ? i - 1 : i - 1 - Nn
for i in 1:Nn, j in 1:Nn, k in 1:Nn
    a, b, d = kf(i), kf(j), kf(k); q2 = a^2 + b^2 + d^2
    (q2 == 0 || abs(a) > K || abs(b) > K || abs(d) > K) && continue
    c[i, j, k] = (randn() + im * randn()) * q2^(-1.5 / 2 * 1.0)
end
δg = real(ifft(c)) * Nn^3; c ./= (std(δg) / 0.15); δg = real(ifft(c)) * Nn^3          # coefficient array of delta (FFT normalisation: delta(x) = sum c e^{...})
# make c Hermitian-consistent by taking the real part of the field and refft
cd_ = fft(δg) ./ Nn^3
kvec = [kf(i) * 2π / L for i in 1:Nn]
k2 = [kvec[i]^2 + kvec[j]^2 + kvec[k]^2 for i in 1:Nn, j in 1:Nn, k in 1:Nn]; k2[1] = Inf
# exact spectral fields on the Nn grid
T = [real(ifft(cd_ .* (kvec[[1:Nn;]]' .* 0 .+ 0) )) for _ in 1:0]                       # placeholder (not used)
kx = reshape(kvec, :, 1, 1); ky = reshape(kvec, 1, :, 1); kz = reshape(kvec, 1, 1, :)
Tij(f, a, b) = real(ifft(cd_ .* f(a, b) ./ k2)) * Nn^3
Tc = [Tij((a, b) -> a, kx, kx) for _ in 1:0]
T11 = real(ifft(cd_ .* kx .* kx ./ k2)) * Nn^3; T22 = real(ifft(cd_ .* ky .* ky ./ k2)) * Nn^3; T33 = real(ifft(cd_ .* kz .* kz ./ k2)) * Nn^3
T12 = real(ifft(cd_ .* kx .* ky ./ k2)) * Nn^3; T13 = real(ifft(cd_ .* kx .* kz ./ k2)) * Nn^3; T23 = real(ifft(cd_ .* ky .* kz ./ k2)) * Nn^3
S = (T11 .+ T22 .+ T33) .^ 2 .- (T11 .^ 2 .+ T22 .^ 2 .+ T33 .^ 2 .+ 2 .* (T12 .^ 2 .+ T13 .^ 2 .+ T23 .^ 2))
cs_ = fft(S) ./ Nn^3
# truth evaluation at arbitrary (separable) points: field(x) = sum_k coef_k e^{i k x}, restricted to |n|<=2K
function evalfield(coef, xs, ys, zs; nmax)
    idx = [mod(n, Nn) + 1 for n in -nmax:nmax]; ns = collect(-nmax:nmax)
    Cs = coef[idx, idx, idx]
    Ex = exp.(im .* 2π .* xs ./ L .* ns'); Ey = exp.(im .* 2π .* ys ./ L .* ns'); Ez = exp.(im .* 2π .* zs ./ L .* ns')
    A = reshape(Ex * reshape(Cs, length(ns), :), length(xs), length(ns), length(ns))
    A = permutedims(A, (2, 1, 3)); A = reshape(Ey * reshape(A, length(ns), :), length(ys), length(xs), length(ns)); A = permutedims(A, (3, 2, 1))
    A = reshape(Ez * reshape(A, length(ns), :), length(zs), length(xs), length(ys))
    return real(permutedims(A, (2, 3, 1)))
end
kc = [kvec[mod(n, Nn) + 1] for n in -2K:2K]
function truth_psi(coef_src, scale, xs, ys, zs, dir, nmax)           # psi_dir = scale * i k_dir coef/k2
    mult = [(a == 0 && b == 0 && d == 0) ? 0.0im : scale * im * (dir == 1 ? 2π * a / L : dir == 2 ? 2π * b / L : 2π * d / L) / ((2π / L)^2 * (a^2 + b^2 + d^2)) for a in -nmax:nmax, b in -nmax:nmax, d in -nmax:nmax]
    idx = [mod(n, Nn) + 1 for n in -nmax:nmax]
    Cs = coef_src[idx, idx, idx] .* mult
    ns = collect(-nmax:nmax)
    Ex = exp.(im .* 2π .* xs ./ L .* ns'); Ey = exp.(im .* 2π .* ys ./ L .* ns'); Ez = exp.(im .* 2π .* zs ./ L .* ns')
    A = reshape(Ex * reshape(Cs, length(ns), :), length(xs), length(ns), length(ns))
    A = permutedims(A, (2, 1, 3)); A = reshape(Ey * reshape(A, length(ns), :), length(ys), length(xs), length(ns)); A = permutedims(A, (3, 2, 1))
    A = reshape(Ez * reshape(A, length(ns), :), length(zs), length(xs), length(ys))
    return real(permutedims(A, (2, 3, 1)))
end
# hierarchy: target cell at lmax, patches by pad
xs9 = Int64.((2^lmax) ÷ 2 .* (1, 1, 1)) .+ (4, -6, 8)
st = Dict(lmax => collect(xs9) .- nfine ÷ 2); nn = Dict(lmax => (nfine, nfine, nfine))
for l in lmax-1:-1:lmin+1
    fs, fn = st[l+1], nn[l+1]; lo = fs .÷ 2 .- padc; hi = (fs .+ fn) .÷ 2 .+ padc; lo = 2 .* fld.(lo, 2); hi = 2 .* cld.(hi, 2); st[l] = lo; nn[l] = Tuple(hi .- lo)
end
cellc(l, s, n) = [(s + i + 0.5) * L / 2^l for i in 0:n-1]
levels = DLevel[]; truth = Dict{Int,Any}()
for l in lmin:lmax
    s = l == lmin ? [0, 0, 0] : st[l]; n = l == lmin ? (2^lmin, 2^lmin, 2^lmin) : nn[l]
    xs, ys, zs = cellc(l, s[1], n[1]), cellc(l, s[2], n[2]), cellc(l, s[3], n[3])
    dl = evalfield(cd_, xs, ys, zs; nmax=K)
    push!(levels, DLevel(l, Tuple(Int64.(s)), n, dl))
    ψ1 = cat([truth_psi(cd_, 1.0, xs, ys, zs, d, K) for d in 1:3]...; dims=4)
    ψ2 = cat([truth_psi(cs_, 3 / 14, xs, ys, zs, d, 2K) for d in 1:3]...; dims=4)
    truth[l] = (ψ1, ψ2)
end
if restrict     # unigrid-restricted hierarchy: delta_l = block mean of the level-lmax SAMPLES (what the real-field test does), truth unchanged
    full = cellc(lmax, 0, 2^lmax); d9 = evalfield(cd_, full, full, full; nmax=K)
    bm(A, b) = (n = size(A) .÷ b; reshape(sum(reshape(A, b, n[1], b, n[2], b, n[3]); dims=(1, 3, 5)), n...) ./ b^3)
    for (k, lv) in enumerate(levels)
        b = 2^(lmax - lv.l); b == 1 && (rr = ntuple(d -> lv.start[d]+1:lv.start[d]+lv.n[d], 3); lv.δ .= d9[rr...]; continue)
        rr = ntuple(d -> lv.start[d]*b+1:(lv.start[d]+lv.n[d])*b, 3); lv.δ .= bm(d9[rr...], b)
    end
end
# MUSIC convention (coarsen_density): the coarse delta inside the footprint of the finer patch is the block mean of the fine one
for k in length(levels):-1:2
    fl, cl = levels[k], levels[k-1]
    lo = ntuple(d -> Int(fl.start[d] ÷ 2 - cl.start[d]), 3); fp = ntuple(d -> lo[d]+1:lo[d]+fl.n[d]÷2, 3)
    cl.δ[fp...] .= DeepDisp.blockavg(fl.δ)
end
@printf("K=%d hdeg=%d pad=%d: layout %s ; delta rms (root) %.3f\n", K, hdeg, padc, join(["L$(x.l):$(x.n[1])" for x in levels], " "), std(levels[1].δ))

# --- diagnostic of step 1 (root -> L6): outside field B_true = psi_true - iso_6(delta_6)
begin
    lv2 = levels[2]; h6 = L / 2.0^lv2.l; p = maximum(lv2.n) ÷ 2
    iso6 = DeepDisp.poisson_all(lv2.δ, h6; pad=2 * (p ÷ 2), want=:psi)[1]
    res1 = solve_deep(levels[1:2], L, Tuple(xs9 .>> (lmax - lmin - 1)); hdeg, padfrac)
    r = res1[2]; cidx = Tuple(Int((xs9[d] >> (lmax - 6))) - lv2.start[d] + 1 for d in 1:3)
    ref = truth[6][1]; Btrue = ref .- iso6
    println("step1: |ψ_true(rel) - ψ_solver(rel)| / |ψ_true(rel)|:")
    rel = copy(ref); for d in 1:3; rel[:, :, :, d] .-= ref[cidx..., d]; end
    @printf("   total %.2e\n", sqrt(mean((r.ψ .- rel) .^ 2)) / sqrt(mean(rel .^ 2)))
    Btr_rel = copy(Btrue); for d in 1:3; Btr_rel[:, :, :, d] .-= Btrue[cidx..., d]; end
    Bsv = r.ψ .- (iso6 .- reshape([iso6[cidx..., d] for d in 1:3], 1, 1, 1, 3))
    @printf("   outside-field B: rms true %.3e  rms solver %.3e  rms diff %.3e  (%.2e)\n", sqrt(mean(Btr_rel .^ 2)), sqrt(mean(Bsv .^ 2)), sqrt(mean((Bsv .- Btr_rel) .^ 2)), sqrt(mean((Bsv .- Btr_rel) .^ 2)) / sqrt(mean(Btr_rel .^ 2)))
    # iso6 vs truth of inside sources is unknown; test pad dependence of iso6 itself
    for pp in (8, 16, 36, 72)
        a = DeepDisp.poisson_all(lv2.δ, h6; pad=pp, want=:psi)[1]; d = a .- iso6
        @printf("   iso_6 pad=%d vs pad=%d: rel diff %.2e of rms(rel psi)\n", pp, 2 * (p ÷ 2), sqrt(mean((d .- reshape([d[cidx..., q] for q in 1:3], 1, 1, 1, 3)) .^ 2)) / sqrt(mean(rel .^ 2)))
    end
end
t = @elapsed res = solve_deep(levels, L, Tuple(xs9); hdeg, padfrac)
@printf("solve %.0f s\n", t)
for (k, r) in enumerate(res)
    k == 1 && continue
    l = r.l; cidx = Tuple(Int(xs9[d] >> (lmax - l)) - r.start[d] + 1 for d in 1:3)
    half = minimum(r.n) / 2
    ii = [sqrt(sum(((i, j, kk) .- cidx) .^ 2)) for i in 1:r.n[1], j in 1:r.n[2], kk in 1:r.n[3]]
    line = String[]
    for (nm, ref, mine) in (("psi1", truth[l][1], r.ψ), ("psi2", truth[l][2], r.ψ2))
        rel = copy(ref); for d in 1:3; rel[:, :, :, d] .-= ref[cidx..., d]; end
        bins = String[]
        for (lo, hi) in ((0, 0.25), (0.25, 0.5), (0.5, 0.7), (0.7, 0.9), (0.9, 5.0))
            m = (ii .>= lo * half) .& (ii .< hi * half); count(m) == 0 && continue
            mm = repeat(m, 1, 1, 1, 3)
            push!(bins, @sprintf("%.1e", sqrt(sum(abs2, (mine .- rel)[mm]) / count(m)) / sqrt(sum(abs2, rel[mm]) / count(m))))
        end
        push!(line, nm * " r<.25,.5,.7,.9,rest: " * join(bins, " "))
    end
    @printf("  L%d n=%s  %s\n", l, r.n, join(line, "  ||  "))
    if l >= lmax - 1
        dist = [min(i - 1, r.n[1] - i, j - 1, r.n[2] - j, kk - 1, r.n[3] - kk) for i in 1:r.n[1], j in 1:r.n[2], kk in 1:r.n[3]]
        for (nm, ref, mine) in (("psi1", truth[l][1], r.ψ), ("psi2", truth[l][2], r.ψ2))
            rel = copy(ref); for d in 1:3; rel[:, :, :, d] .-= ref[cidx..., d]; end
            eb = String[]
            for (lo, hi) in ((0, 2), (2, 4), (4, 8), (8, 16), (16, 1000))
                m = (dist .>= lo) .& (dist .< hi); count(m) == 0 && continue; mm = repeat(m, 1, 1, 1, 3)
                push!(eb, @sprintf("%d-%d:%.1e", lo, hi - 1, sqrt(sum(abs2, (mine .- rel)[mm]) / count(m)) / sqrt(sum(abs2, rel[mm]) / count(m))))
            end
            @printf("     edge-dist L%d %s: %s\n", l, nm, join(eb, " "))
        end
    end
end
