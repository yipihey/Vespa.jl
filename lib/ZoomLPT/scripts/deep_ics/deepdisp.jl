# DeepDisp: nested displacement solver in CORRECTION form for MUSIC2-deep generic output (P1c, ADR-0008).
#
# MUSIC2's own displacement is differentiated from the absolute potential and is roundoff beyond level ~27 (P1b).
# Here only delta per level is taken from MUSIC (exact to level 48) and the displacement is built level by level:
#
#   root (periodic FFT):          psi_1 = i k delta_k / k^2,   T_ij = k_i k_j delta_k / k^2   (T = d_i d_j phi, lap phi = delta, psi_1 = -grad phi)
#   level l > lmin:               dd_l = delta_l - I[delta_{l-1}]                      (short-range)
#                                 (dpsi, dT)_l = zero-padded FFT Poisson solve of dd_l on the patch
#                                 psi_l = I[psi_{l-1}] + dpsi,   T_l = I[T_{l-1}] + dT        (I = Lagrange interpolation of order `order`)
#   2LPT (DiscoDJ convention  div psi_2 = -(3/14) S,  S = (tr T)^2 - tr T^2):
#                                 S_l from the FULL T_l,  dS = S_l - I[S_{l-1}],  psi_2,l = I[psi_2,l-1] + (3/14) i k dS_k / k^2
# Frame-relative storage: psi_l' = psi_l - V_l with V_l = psi_l(cell containing x*); V_l kept in Float64 (V_l = V_{l-1} + increment).
# All lengths in Mpc/h; delta at z_start, so psi is the z_start displacement (= MUSIC dx * boxlength).
module DeepDisp
using HDF5, FFTW, LinearAlgebra, Statistics, Printf
export polyfit_eval, DLevel, DRes, read_deep, solve_deep, solve_periodic, interp_mats, apply3, deepdisp_provider, deep_root, deep_step

struct DLevel
    l::Int; start::NTuple{3,Int64}; n::NTuple{3,Int}; δ::Array{Float64,3}
end
struct DRes
    l::Int; start::NTuple{3,Int64}; n::NTuple{3,Int}
    ψ::Array{Float64,4}; V::Vector{Float64}          # frame-relative psi_1 (n,3) and uniform part
    T::Array{Float64,4}                              # (n,6): 11 22 33 12 13 23
    ψ2::Array{Float64,4}; V2::Vector{Float64}
    S::Array{Float64,3}
end

"Read MUSIC2 generic output: delta of levels lmin..lmax with TRUE (un-shifted) start indices. nb ghost layers stripped."
function read_deep(h5path, shift, lmin; nb=4)
    h5open(h5path) do f
        lmax = Int(read_attribute(f["header"], "levelmax"))
        offs = [Int64.(read(f["header/grid_off_$d"])) for d in "xyz"]
        lens = [Int64.(read(f["header/grid_len_$d"])) for d in "xyz"]
        out = DLevel[]; cur = zeros(Int64, 3)
        for (ii, l) in enumerate(lmin:lmax)
            for d in 1:3; cur[d] = l == lmin ? 0 : 2 * (cur[d] + offs[d][ii]); end
            a = permutedims(read(f[@sprintf("level_%03d_DM_rho", l)]), (3, 2, 1))
            a = a[nb+1:end-nb, nb+1:end-nb, nb+1:end-nb]
            if l == lmin   # root: stored = true + shift  =>  true[t] = stored[t+shift]
                N = size(a, 1); a = circshift(a, (-shift[1], -shift[2], -shift[3])); st = (0, 0, 0)
            else
                st = Tuple(mod(cur[d] - shift[d] * Int64(2)^(l - lmin), Int64(2)^l) for d in 1:3)
            end
            push!(out, DLevel(l, st, size(a), Array{Float64,3}(a)))
        end
        return out
    end
end

# ---------------------------------------------------------------- interpolation (fine cell centres at +-1/4 coarse cell)
"1-D Lagrange matrix (nf x nc): value at the centre of fine cell (global index fstart+i) from coarse cell values (global start cstart)."
function interp_mat(nf, nc, fstart, cstart, m)
    W = zeros(nf, nc)
    for i in 0:nf-1
        g = fstart + i; J = fld(g, 2); t = iseven(g) ? -0.25 : 0.25
        jc = Int(J - cstart)
        lo = t < 0 ? jc - m ÷ 2 : jc - m ÷ 2 + 1
        lo = clamp(lo, 0, nc - m)                       # one-sided near the patch edge
        xs = jc + t
        for a in 0:m-1
            w = 1.0
            for b in 0:m-1
                b == a && continue
                w *= (xs - (lo + b)) / (a - b)
            end
            W[i+1, lo+a+1] = w
        end
    end
    return W
end
interp_mats(fine, coarse, m) = ntuple(d -> interp_mat(fine.n[d], coarse.n[d], fine.start[d], coarse.start[d], m), 3)
function apply3(W, F)
    nc1, nc2, nc3 = size(F); nf1, nf2, nf3 = size(W[1], 1), size(W[2], 1), size(W[3], 1)
    A = reshape(W[1] * reshape(F, nc1, :), nf1, nc2, nc3)
    B = permutedims(A, (2, 1, 3)); B = reshape(W[2] * reshape(B, nc2, :), nf2, nf1, nc3)
    C = permutedims(B, (3, 2, 1)); C = reshape(W[3] * reshape(C, nc3, :), nf3, nf1, nf2)
    return permutedims(C, (2, 3, 1))
end

# ---------------------------------------------------------------- Poisson (padded FFT); lengths in Mpc/h
"""
    poisson_all(src, h; pad, taper, want=:psiT|:psi)
Zero-padded (isolated-like) spectral solve of lap phi = src on a patch with cell size h; returns
(psi (n,3), T (n,6)) for :psiT or (psi,) for :psi, where psi_k = i k src_k/k^2, T_ij,k = k_i k_j src_k/k^2.
pad=0 with a periodic full box is the root solve.
"""
function poisson_all(src, h; pad=0, taper=0, want=:psiT, scale=1.0)
    n = size(src); N = n .+ 2pad
    s = copy(src)
    if taper > 0
        for d in 1:3
            w = ones(n[d]); for i in 1:taper
                v = sin(π / 2 * (i - 0.5) / taper)^2; w[i] = v; w[n[d]-i+1] = v
            end
            s .*= reshape(w, ntuple(k -> k == d ? n[d] : 1, 3))
        end
    end
    P = zeros(N...); P[pad+1:pad+n[1], pad+1:pad+n[2], pad+1:pad+n[3]] .= s
    F = rfft(P, [3, 1, 2])
    kx = 2π .* [i <= N[1] ÷ 2 + 1 ? i - 1 : i - 1 - N[1] for i in 1:N[1]] ./ (N[1] * h)
    ky = 2π .* [i <= N[2] ÷ 2 + 1 ? i - 1 : i - 1 - N[2] for i in 1:N[2]] ./ (N[2] * h)
    kz = 2π .* (0:N[3]÷2) ./ (N[3] * h)
    crop(X) = X[pad+1:pad+n[1], pad+1:pad+n[2], pad+1:pad+n[3]]
    KX = reshape(kx, :, 1, 1); KY = reshape(ky, 1, :, 1); KZ = reshape(kz, 1, 1, :)
    K2 = KX .^ 2 .+ KY .^ 2 .+ KZ .^ 2
    G0 = F ./ ifelse.(K2 .== 0, Inf, K2)                       # F/k^2 with the k=0 mode removed
    back(G) = crop(irfft(G, N[3], [3, 1, 2]))
    ψ = zeros(n..., 3)
    ψ[:, :, :, 1] .= scale .* back(im .* KX .* G0); ψ[:, :, :, 2] .= scale .* back(im .* KY .* G0); ψ[:, :, :, 3] .= scale .* back(im .* KZ .* G0)
    want == :psi && return (ψ,)
    T = zeros(n..., 6)
    T[:, :, :, 1] .= back(KX .* KX .* G0); T[:, :, :, 2] .= back(KY .* KY .* G0); T[:, :, :, 3] .= back(KZ .* KZ .* G0)
    T[:, :, :, 4] .= back(KX .* KY .* G0); T[:, :, :, 5] .= back(KX .* KZ .* G0); T[:, :, :, 6] .= back(KY .* KZ .* G0)
    return (ψ, T)
end

function edgewin(n, ring)
    w = ones(n...); ring <= 0 && return w
    for d in 1:3
        v = [sin(π / 2 * min(1.0, (min(i, n[d] - 1 - i) + 0.5) / ring))^2 for i in 0:n[d]-1]
        w .*= reshape(v, ntuple(k -> k == d ? n[d] : 1, 3))
    end
    return w
end
blockavg(A) = (A[1:2:end, 1:2:end, 1:2:end] .+ A[2:2:end, 1:2:end, 1:2:end] .+ A[1:2:end, 2:2:end, 1:2:end] .+ A[1:2:end, 1:2:end, 2:2:end] .+
                A[2:2:end, 2:2:end, 1:2:end] .+ A[2:2:end, 1:2:end, 2:2:end] .+ A[1:2:end, 2:2:end, 2:2:end] .+ A[2:2:end, 2:2:end, 2:2:end]) ./ 8
trT(T) = T[:, :, :, 1] .+ T[:, :, :, 2] .+ T[:, :, :, 3]
Sfun(T) = (t = trT(T); t .^ 2 .- (T[:, :, :, 1] .^ 2 .+ T[:, :, :, 2] .^ 2 .+ T[:, :, :, 3] .^ 2 .+ 2 .* (T[:, :, :, 4] .^ 2 .+ T[:, :, :, 5] .^ 2 .+ T[:, :, :, 6] .^ 2)))

"""
S = (tr T)^2 - tr T^2 on a periodic grid with the 3/2 rule (exact product of band-limited fields; matches DiscoDJNative).
"""
function S_dealiased(T)
    N = size(T, 1); M = 3N ÷ 2
    function up(A)                                   # real N^3 -> real M^3 by spectral zero padding
        F = fft(A); G = zeros(ComplexF64, M, M, M)
        idx = [i <= N ÷ 2 ? i : M - (N - i)  for i in 1:N]    # positive freqs 0..N/2-1 first, negatives after
        for k in 1:N, j in 1:N, i in 1:N
            (i == N ÷ 2 + 1 || j == N ÷ 2 + 1 || k == N ÷ 2 + 1) && continue     # drop Nyquist planes
            G[idx[i], idx[j], idx[k]] = F[i, j, k]
        end
        return real(ifft(G)) .* (M / N)^3
    end
    U = [up(T[:, :, :, q]) for q in 1:6]
    tr = U[1] .+ U[2] .+ U[3]
    S = tr .^ 2 .- (U[1] .^ 2 .+ U[2] .^ 2 .+ U[3] .^ 2 .+ 2 .* (U[4] .^ 2 .+ U[5] .^ 2 .+ U[6] .^ 2))
    G = fft(S) ./ M^3 .* N^3; out = zeros(ComplexF64, N, N, N)
    idx = [i <= N ÷ 2 ? i : M - (N - i)  for i in 1:N]
    for k in 1:N, j in 1:N, i in 1:N
        (i == N ÷ 2 + 1 || j == N ÷ 2 + 1 || k == N ÷ 2 + 1) && continue
        out[i, j, k] = G[idx[i], idx[j], idx[k]]
    end
    return real(ifft(out))
end

"Periodic root solve: psi_1, T, psi_2 (3/2-rule product) from delta on a full periodic box of side L."
function solve_periodic(δ, L)
    N = size(δ, 1); h = L / N
    ψ, T = poisson_all(δ, h; pad=0)
    S = S_dealiased(T)
    ψ2 = poisson_all(S, h; pad=0, scale=3 / 14)[1]
    return ψ, T, ψ2, S
end


# ---------------------------------------------------------------- smooth (harmonic-like) outside-source field: Legendre polynomial fit
legmat(u, N) = (P = zeros(length(u), N + 1); P[:, 1] .= 1; N >= 1 && (P[:, 2] .= u); for m in 2:N; P[:, m+1] .= ((2m - 1) .* u .* P[:, m] .- (m - 1) .* P[:, m-1]) ./ m; end; P)
"""
    polyfit_eval(Bs, fplo, fphi, wring, fine_start, fine_n, deg)
Fit a total-degree-`deg` tensor-Legendre polynomial to the arrays Bs (each (nc..)-sized coarse array, indexed by LOCAL 0-based fp range fplo:fphi-1,
excluding a ring of `wring` coarse cells) and evaluate it at the fine cell centres. Coordinates: u = (coarse position - fp centre)/half-width.
"""
function polyfit_eval(Bs::Vector{<:AbstractArray{Float64,3}}, fplo, fphi, cstart, wring, fstart, fn, deg)
    cen = ntuple(d -> (fplo[d] + fphi[d]) / 2, 3); half = ntuple(d -> (fphi[d] - fplo[d]) / 2, 3)     # local coarse index units (edges at lo, hi)
    wring = min(wring, max(0, (fphi[1] - fplo[1]) ÷ 2 - 6))                                            # keep a usable fit box on small footprints
    rng = ntuple(d -> fplo[d]+wring:fphi[d]-wring-1, 3)                                               # 0-based local cells used in the fit
    npts = prod(length.(rng)); while deg > 2 && (deg + 1) * (deg + 2) * (deg + 3) ÷ 6 > npts ÷ 3; deg -= 1; end   # overdetermined fit
    Ls = ntuple(d -> legmat([((j + 0.5) - cen[d]) / half[d] for j in rng[d]], deg), 3)
    Lf = ntuple(d -> legmat([(((fstart[d] + i + 0.5) / 2 - cstart[d]) - cen[d]) / half[d] for i in 0:fn[d]-1], deg), 3)
    idx = [(i, j, k) for i in 0:deg for j in 0:deg-i for k in 0:deg-i-j]
    n1, n2, n3 = length(rng[1]), length(rng[2]), length(rng[3])
    X = Matrix{Float64}(undef, n1 * n2 * n3, length(idx))
    for (c, (i, j, k)) in enumerate(idx)
        X[:, c] = vec(reshape(Ls[1][:, i+1], n1, 1, 1) .* reshape(Ls[2][:, j+1], 1, n2, 1) .* reshape(Ls[3][:, k+1], 1, 1, n3))
    end
    Y = hcat([vec(B[(rng[1] .+ 1), (rng[2] .+ 1), (rng[3] .+ 1)]) for B in Bs]...)
    coef = qr(X) \ Y                                   # one factorisation for all fields
    out = Array{Float64,3}[]
    for q in 1:length(Bs)
        C = zeros(deg + 1, deg + 1, deg + 1); for (c, (i, j, k)) in enumerate(idx); C[i+1, j+1, k+1] = coef[c, q]; end
        A = reshape(Lf[1] * reshape(C, deg + 1, :), fn[1], deg + 1, deg + 1)
        A = permutedims(A, (2, 1, 3)); A = reshape(Lf[2] * reshape(A, deg + 1, :), fn[2], fn[1], deg + 1); A = permutedims(A, (3, 2, 1))
        A = reshape(Lf[3] * reshape(A, deg + 1, :), fn[3], fn[1], fn[2])
        push!(out, permutedims(A, (2, 3, 1)))
    end
    return out
end

"""
Nested solution, domain-decomposition form with a smooth (Legendre-polynomial) outside field (default and only form kept; the alternatives measured in
P1c, report Sec. P1c.2, were: literal correction form psi_l = I[psi_{l-1}] + iso(delta_l - I[delta_{l-1}]) -> 1-C ~ 1e-2 in the shells above 0.5 coarse Nyquist
(interpolation images do not cancel); same with exact outside-field subtraction and Lagrange I[B] -> 2e-4..4e-3; here -> 4e-8..2e-6):

    psi_l   = iso_l(delta_l)        + Poly[ psi_{l-1} - iso_{l-1}(delta_{l-1} 1_fp) ]          (1_fp = footprint of the level-l patch on level l-1)
    T_l     = iso_l(delta_l)_T      + Poly[ T_{l-1}   - iso_{l-1}(delta_{l-1} 1_fp)_T ]
    psi2_l  = iso_l(S_l w)          + Poly[ psi2_{l-1} - iso_{l-1}(S_{l-1} 1_fp w_c) ]         (S_l = (tr T_l)^2 - tr T_l^2 from the FULL T_l; w = edge taper)

iso = zero-padded spectral solve whose padded domain is physically identical on both levels (neutralising k=0 background and periodic images cancel);
Poly = total-degree-`bdeg` tensor-Legendre fit on the footprint minus a ring (the outside-source field is harmonic: smooth), evaluated on the fine cell centres.
"""
function deep_root(r::DLevel, L, c)
    ψ, T, ψ2, S = solve_periodic(r.δ, L)
    V = [ψ[c..., d] for d in 1:3]; V2 = [ψ2[c..., d] for d in 1:3]
    for d in 1:3; ψ[:, :, :, d] .-= V[d]; ψ2[:, :, :, d] .-= V2[d]; end
    return DRes(r.l, r.start, r.n, ψ, V, T, ψ2, V2, S)
end

function deep_step(pr::DRes, plv::DLevel, lv::DLevel, L, c; pad=nothing, taper=0, bdeg=10, bring=0, sring_max=12)
    h = L / 2.0^lv.l; p = pad === nothing ? maximum(lv.n) ÷ 2 : pad
    lo = ntuple(d -> Int(lv.start[d] ÷ 2 - plv.start[d]), 3); hi = ntuple(d -> lo[d] + lv.n[d] ÷ 2, 3)
    (all(lo .>= 0) && all(hi .<= plv.n) && all(iseven.(lv.start)) && all(iseven.(lv.n))) || error("level $(lv.l): footprint outside parent or odd start/size")
    fp = ntuple(d -> lo[d]+1:hi[d], 3); fpn = ntuple(d -> lv.n[d] ÷ 2, 3); cs = ntuple(d -> lv.start[d] ÷ 2, 3)
    p2 = 2 * (p ÷ 2)
    hc = 2h
    ψc, Tc = poisson_all(plv.δ[fp...], hc; pad=p2 ÷ 2)
    ψi, Ti = poisson_all(lv.δ, h; pad=p2, taper)
    Bs = Array{Float64,3}[pr.T[fp..., q] .- Tc[:, :, :, q] for q in 1:6]
    append!(Bs, [pr.ψ[fp..., d] .- ψc[:, :, :, d] for d in 1:3])
    sring = clamp(round(Int, minimum(lv.n) / 8), 2, sring_max)
    ring = bring        # fit over the whole footprint: any extrapolation ring blows up at the patch edge (degree-10 polynomial)
    Ev = polyfit_eval(Bs, (0, 0, 0), fpn, cs, bring, lv.start, lv.n, bdeg)
    Tf = similar(Ti); ψn = similar(ψi)
    for q in 1:6; Tf[:, :, :, q] .= Ti[:, :, :, q] .+ Ev[q]; end
    S = Sfun(Tf)
    # 2LPT: the source is tapered over `sring` fine cells at the patch edge (T_f is unreliable there and the footprint integral of S is a boundary term);
    # the coarse level is subtracted with the identically tapered (block-averaged) window
    wf = edgewin(lv.n, sring); wc = blockavg(wf)
    ψ2i = poisson_all(S .* wf, h; pad=p2, taper, want=:psi, scale=3 / 14)[1]
    ψ2c = poisson_all(pr.S[fp...] .* wc, hc; pad=p2 ÷ 2, want=:psi, scale=3 / 14)[1]
    B2 = Array{Float64,3}[pr.ψ2[fp..., d] .- ψ2c[:, :, :, d] for d in 1:3]
    Ev2 = polyfit_eval(B2, (0, 0, 0), fpn, cs, ring, lv.start, lv.n, bdeg)
    ψ2n = similar(ψ2i)
    for d in 1:3
        ψn[:, :, :, d] .= ψi[:, :, :, d] .+ Ev[6+d]
        ψ2n[:, :, :, d] .= ψ2i[:, :, :, d] .+ Ev2[d]
    end
    all(1 .<= c .<= lv.n) || error("reference cell outside level $(lv.l)")
    Vn = [ψn[c..., d] for d in 1:3]; V2n = [ψ2n[c..., d] for d in 1:3]
    for d in 1:3; ψn[:, :, :, d] .-= Vn[d]; ψ2n[:, :, :, d] .-= V2n[d]; end
    return DRes(lv.l, lv.start, lv.n, ψn, pr.V .+ Vn, Tf, ψ2n, pr.V2 .+ V2n, S)
end

"xstar: Int64 triple = lattice index of the reference cell at the FINEST level. Returns Vector{DRes}; root level must have start (0,0,0) (see read_deep)."
function solve_deep(levels::Vector{DLevel}, L, xstar; verbose=false, kw...)
    lmax = levels[end].l
    cidx(lv) = Tuple(Int((xstar[d] >> (lmax - lv.l)) - lv.start[d]) + 1 for d in 1:3)
    res = DRes[deep_root(levels[1], L, cidx(levels[1]))]
    for k in 2:length(levels)
        push!(res, deep_step(res[k-1], levels[k-1], levels[k], L, cidx(levels[k]); kw...))
        verbose && @printf("  level %2d n=%s rms(psi')=%.3e rms(psi2')=%.3e\n", levels[k].l, levels[k].n, std(res[k].ψ), std(res[k].ψ2))
    end
    return res
end

"""
    deepdisp_provider(; order=2, kw...) -> f
Stateful displacement provider for `ZoomLPT.nested_sources(m1, m2; q_ref, D, provider = f)` (P5 interface): `f(ld) -> (psi1, psi2, V1, V2)` is called once per level in
increasing order. `ld.delta` (linear delta at D=1, in MUSIC's stored layout; the root array is rolled to the true frame internally and rolled back) drives the solver;
psi1, psi2 (nx,ny,nz,3), Mpc/h at D=1, frame-relative with psi_abs = psi + V, V = level value at the cell containing `ld.q_ref`. psi2 = nothing for order 1.
kw are passed to `deep_step` (pad, bdeg, bring, sring_max, taper).
"""
function deepdisp_provider(; order=2, kw...)
    state = Ref{Any}(nothing)
    return function (ld)
        lv_true = ld.first ? DLevel(ld.level, (0, 0, 0), ld.n, circshift(Array{Float64,3}(ld.delta), Tuple(Int.(ld.start)))) :
                             DLevel(ld.level, Tuple(Int64.(ld.start)), ld.n, Array{Float64,3}(ld.delta))
        nl = Int64(2)^ld.level
        g = ntuple(d -> mod(Int64(floor(ld.q_ref[d] / ld.dx)), nl), 3)           # lattice cell containing q_ref
        c = ntuple(d -> Int(mod(g[d] - lv_true.start[d], nl)) + 1, 3)
        if ld.first
            res = deep_root(lv_true, ld.boxlength, c)
        else
            plv, pr = state[]
            res = deep_step(pr, plv, lv_true, ld.boxlength, c; kw...)
        end
        state[] = (lv_true, res)
        back(A) = ld.first ? circshift(A, (-Int(ld.start[1]), -Int(ld.start[2]), -Int(ld.start[3]), 0)) : A
        return (back(res.ψ), order >= 2 ? back(res.ψ2) : nothing, copy(res.V), copy(res.V2))
    end
end
end # module
