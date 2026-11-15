# peakpatch.jl — ADR-0008 P13a: LPT peak-patch target finder (report docs/zoomlpt/reports/P13a_peakpatch.md).
#
# Selects zoom targets (halo mass, peak height nu, collapse redshift, isolation, Lagrangian region) from the LINEAR field alone, no N-body pilot.
#
#   1. SMOOTHING.  delta_R and the tidal tensor T_ij,R = (k_i k_j / k^2) W(kR) delta_k for spherical top-hat radii R on a logarithmic ladder.  ONE forward
#      transform per batch of radii; every (radius, component) is a StreamFFT `Mult(:tide, a, b; win = R)` output on a coarsened inverse grid Q (spacing <= R/sf):
#      the spectrum is truncated, never re-transformed at full size.  GPU (StreamFFT Path A + CUDA kernels in ext/peakpatch_gpu.jl) or CPU (same code, FFTW).
#   2. COLLAPSE.  Eigenvalues l1>=l2>=l3 of T_R -> ellipsoidal collapse (Bond & Myers 1996 homogeneous ellipsoid in EdS, linear external tide,
#      per-axis freeze-out at a_i/a = 0.178 of the initial comoving radius, collapse = freeze of the THIRD axis) tabulated once as
#      g(r2, r3) = D_c l1 (r_i = l_i/l1); then D_c(q,R) = g / l1 and the collapse redshift by inverting the all-matter, radiation-aware growth D(z)
#      (GrowthTable on `lincosmo.jl`).  The field is the linear delta extrapolated to D = 1 (z = 0); a patch has collapsed by z iff h = l1/g >= 1/D(z).
#   3. PATCHES.  Candidates = local maxima (26 neighbours on the Q grid) of the collapse height h at each radius with h >= 1/D(z_end).  Bond–Myers EXCLUSION:
#      candidates are taken in order of decreasing R (then h); a candidate whose centre lies within `excl` x R of an accepted larger patch is dropped.
#      R_p is thus the largest ladder radius that has collapsed by z_end (quantised to the ladder step); M = rho_m 4 pi R_p^3 / 3.
#   4. INFALL REGION.  `predict_infall`: truncated (Gaussian R_s) 2LPT displacement x = q + D psi1 + D^2 psi2 of the lattice; the predicted Lagrangian region is the
#      set whose x lies within `region_factor` x 0.178 R_p of the displaced patch centre.
#
# API:  GrowthTable, growth_at, z_of_D, CollapseTable, ellipsoid_collapse, collapse_table, smt_barrier, ec_fit, ladder, scan_peaks, find_patches, predict_infall, sphere_pyramid, sphere_mean
module PeakPatch
using LinearAlgebra, Statistics, Printf
using StreamFFT
import ..LinBackground, ..growth_ode, ..src_omega, ..growth_D
import ..DeepDisp

export GrowthTable, growth_at, z_of_D, CollapseTable, ellipsoid_collapse, collapse_table, default_table, smt_barrier, ec_fit, ladder, scan_peaks, find_patches,
       predict_infall, sphere_pyramid, sphere_mean, eig3sym, collapse_h, Patches, PatchScan, DELTA_SC, RHO_CRIT

const DELTA_SC = 1.686470          # spherical collapse threshold (EdS)
const RHO_CRIT = 2.77536627e11     # h^2 Msun / Mpc^3  ->  Msun/h per (Mpc/h)^3
const FREEZE = 0.178               # 178^(-1/3)

# ----------------------------------------------------------------------------------------------------------------------------------------------------
# growth
# ----------------------------------------------------------------------------------------------------------------------------------------------------
"""
    GrowthTable(bg::LinBackground; mode=:all)      all-matter (:all) or CDM-only (:smooth_baryon) growth on the radiation-aware background, D(a = 1) = 1
    GrowthTable(Ωm)                                  flat ΛCDM, no radiation: the legacy `growth_D` (the N-body parents)
"""
struct GrowthTable
    lna::Vector{Float64}; lnD::Vector{Float64}
end
function GrowthTable(bg::LinBackground; mode::Symbol=:all, n::Int=1600)
    lnas = collect(range(log(bg.amin * 1.001), 0.0; length=n))
    y1, _ = growth_ode(bg, src_omega(bg, mode), lnas, 1.0, 0.0)
    return GrowthTable(lnas, log.(y1 ./ y1[end]))
end
function GrowthTable(Ωm::Real; n::Int=500)
    lnas = collect(range(log(1e-3), 0.0; length=n))
    return GrowthTable(lnas, [log(growth_D(exp(l); Ωm)) for l in lnas])
end
function _interp(x::Vector{Float64}, y::Vector{Float64}, t)
    t <= x[1] && return y[1] + (t - x[1]) * (y[2] - y[1]) / (x[2] - x[1])
    i = min(searchsortedlast(x, t), length(x) - 1)
    return y[i] + (t - x[i]) * (y[i+1] - y[i]) / (x[i+1] - x[i])
end
"D(z), D(z = 0) = 1"
growth_at(g::GrowthTable, z::Real) = exp(_interp(g.lna, g.lnD, -log1p(z)))
"redshift at which the growth factor is D (inverse of `growth_at`; z = Inf if D is below the table, negative z above D(0) = 1)"
function z_of_D(g::GrowthTable, D::Real)
    D <= 0 && return Inf
    t = log(D)
    t < g.lnD[1] && return Inf
    i = clamp(searchsortedlast(g.lnD, t), 1, length(g.lnD) - 1)
    lna = g.lna[i] + (t - g.lnD[i]) * (g.lna[i+1] - g.lna[i]) / (g.lnD[i+1] - g.lnD[i])
    return exp(-lna) - 1
end

# ----------------------------------------------------------------------------------------------------------------------------------------------------
# homogeneous-ellipsoid collapse (Bond & Myers 1996), EdS
# ----------------------------------------------------------------------------------------------------------------------------------------------------
"Carlson's symmetric elliptic integral R_D(x, y, z) (duplication algorithm)."
function carlson_rd(x, y, z)
    sigma = 0.0; fac = 1.0
    local ave, dx, dy, dz
    for _ in 1:60
        sx, sy, sz = sqrt(x), sqrt(y), sqrt(z)
        lam = sx * (sy + sz) + sy * sz
        sigma += fac / (sz * (z + lam)); fac *= 0.25
        x = 0.25 * (x + lam); y = 0.25 * (y + lam); z = 0.25 * (z + lam)
        ave = 0.2 * (x + y + 3z)
        dx = (ave - x) / ave; dy = (ave - y) / ave; dz = (ave - z) / ave
        max(abs(dx), abs(dy), abs(dz)) < 2e-4 && break
    end
    ea = dx * dy; eb = dz * dz; ec = ea - eb; ed = ea - 6eb; ee = ed + ec + ec
    return 3sigma + fac * (1 + ed * (-3 / 14 + 9 / 88 * ed - 9 / 52 * dz * ee) + dz * (ee / 6 + dz * (-9 / 22 * ec + dz * 3 / 26 * ea))) / (ave * sqrt(ave))
end
# b_i = x1 x2 x3 int_0^inf dtau / ((x_i^2 + tau) prod_j sqrt(x_j^2 + tau)) = (2/3) x1 x2 x3 R_D(x_j^2, x_k^2, x_i^2);  sum b_i = 2, sphere: 2/3
@inline function _bcoef(x1, x2, x3)
    p = x1 * x2 * x3; a1, a2, a3 = x1^2, x2^2, x3^2
    return (2 / 3) * p * carlson_rd(a2, a3, a1), (2 / 3) * p * carlson_rd(a1, a3, a2), (2 / 3) * p * carlson_rd(a1, a2, a3)
end
# state y = (x1,x2,x3,v1,v2,v3), x_i = a_i / a (comoving axis ratio, 1 initially), v = dx/du, u = ln s with s = a * l1 (l1 = 1 normalised).  Frozen axes: x = f, v = 0.
function _ell_rhs(y, s, lam, frozen)
    x1, x2, x3 = y[1], y[2], y[3]
    δ = 1 / (x1 * x2 * x3) - 1
    b1, b2, b3 = _bcoef(x1, x2, x3)
    d0 = lam[1] + lam[2] + lam[3]
    out = ntuple(6) do m
        if m <= 3
            frozen[m] ? 0.0 : y[m+3]
        else
            i = m - 3
            frozen[i] && return 0.0
            b = i == 1 ? b1 : i == 2 ? b2 : b3
            F = (1 + δ) / 3 + 0.5 * δ * (b - 2 / 3) + s * (lam[i] - d0 / 3)
            xi = y[i]
            -0.5 * y[m] + 0.5 * xi - 1.5 * xi * F
        end
    end
    return out
end
const _DP_C = (0.0, 1 / 5, 3 / 10, 4 / 5, 8 / 9, 1.0, 1.0)
const _DP_A = ((), (1 / 5,), (3 / 40, 9 / 40), (44 / 45, -56 / 15, 32 / 9), (19372 / 6561, -25360 / 2187, 64448 / 6561, -212 / 729),
               (9017 / 3168, -355 / 33, 46732 / 5247, 49 / 176, -5103 / 18656), (35 / 384, 0.0, 500 / 1113, 125 / 192, -2187 / 6784, 11 / 84))
const _DP_B5 = (35 / 384, 0.0, 500 / 1113, 125 / 192, -2187 / 6784, 11 / 84, 0.0)
const _DP_B4 = (5179 / 57600, 0.0, 7571 / 16695, 393 / 640, -92097 / 339200, 187 / 2100, 1 / 40)
function _dp_step(y, u, h, lam, frozen)
    k = Vector{NTuple{6,Float64}}(undef, 7)
    for st in 1:7
        yy = ntuple(m -> y[m] + h * sum(_DP_A[st][j] * k[j][m] for j in 1:st-1; init=0.0), 6)
        k[st] = _ell_rhs(yy, exp(u + _DP_C[st] * h), lam, frozen)
    end
    y5 = ntuple(m -> y[m] + h * sum(_DP_B5[j] * k[j][m] for j in 1:7), 6)
    y4 = ntuple(m -> y[m] + h * sum(_DP_B4[j] * k[j][m] for j in 1:7), 6)
    return y5, maximum(abs(y5[m] - y4[m]) for m in 1:6)
end
"""
    ellipsoid_collapse(r2, r3; f=0.178, smax=60.0, s0=1e-5, tol=1e-9) -> s_c

Collapse of the third axis of a homogeneous ellipsoid in an EdS background with linear external tide, for linear eigenvalues (1, r2, r3) (r_i = l_i / l1, l1 the largest).
Returns s_c = D_c l1 (growth factor at collapse x l1), Inf if no axis set collapses before s = smax.  Each axis freezes when a_i/a = f; collapse = third freeze.
Equation: x_i'' + x_i'/2 = x_i/2 - (3/2) x_i F_i,  F_i = (1+δ)/3 + δ (b_i - 2/3)/2 + s (l_i - δ0/3)   (' = d/d ln s, δ = 1/(x1 x2 x3) - 1).
"""
function ellipsoid_collapse(r2::Real, r3::Real; f::Real=FREEZE, smax::Real=60.0, s0::Real=1e-5, tol::Real=1e-9)
    lam = (1.0, Float64(r2), Float64(r3))
    y = (ntuple(i -> 1 - s0 * lam[i], 3)..., ntuple(i -> -s0 * lam[i], 3)...)
    frozen = [false, false, false]; u = log(s0); h = 0.05; ume = log(smax)
    while u < ume
        h = min(h, ume - u)
        y5, err = _dp_step(y, u, h, lam, frozen)
        if !all(isfinite, y5) || err > tol * (1 + maximum(abs, y5))
            h *= max(0.2, 0.9 * (tol * (1 + maximum(abs, y)) / max(err, 1e-300))^0.2); h < 1e-14 && return Inf; continue
        end
        # crossing of f by an unfrozen axis inside the step?
        cross = [!frozen[i] && y5[i] <= f for i in 1:3]
        if any(cross)
            lo = 0.0; hi = h
            for _ in 1:60
                mid = 0.5 * (lo + hi); ym, _ = _dp_step(y, u, mid, lam, frozen)
                any(!frozen[i] && ym[i] <= f for i in 1:3) ? (hi = mid) : (lo = mid)
            end
            yc, _ = _dp_step(y, u, hi, lam, frozen); u += hi
            yv = collect(yc)
            for i in 1:3
                if !frozen[i] && yv[i] <= f + 1e-12
                    frozen[i] = true; yv[i] = f; yv[i+3] = 0.0
                end
            end
            y = Tuple(yv); all(frozen) && return exp(u)
            h = max(h, 1e-3); continue
        end
        y = y5; u += h
        h *= min(5.0, max(0.2, 0.9 * (tol * (1 + maximum(abs, y)) / max(err, 1e-300))^0.2))
    end
    return Inf
end

"""
    CollapseTable

ln g(r2, r3) on a uniform grid r ∈ [-1, 1] (n × n; entries with no collapse = Inf32), g = D_c l1, scaled by `calib` so that the sphere gives δ_c = 1.686470
(the f = 0.178 freeze-out fires a fraction of a percent before the singularity).  r3 < -1 is treated as non-collapsing.
"""
struct CollapseTable
    n::Int; lg::Matrix{Float32}; f::Float64; calib::Float64
end
function collapse_table(; n::Int=41, f::Real=FREEZE, calibrate::Bool=true, smax::Real=60.0)
    calib = calibrate ? DELTA_SC / (3 * ellipsoid_collapse(1.0, 1.0; f, smax)) : 1.0
    rs = range(-1, 1; length=n); lg = fill(Inf32, n, n)
    Threads.@threads for idx in 1:n*n
        i3, i2 = fldmod1(idx, n)                     # linear index -> (r3 index fastest? no: i2 = remainder).  lg[r3 index, r2 index]
        g = ellipsoid_collapse(rs[i2], rs[i3]; f, smax)
        isfinite(g) && (lg[i3, i2] = Float32(log(g * calib)))
    end
    return CollapseTable(n, lg, Float64(f), calib)
end
const _TABLE = Ref{Union{Nothing,CollapseTable}}(nothing)
"process-wide default table (n = 41, f = 0.178, sphere-calibrated), built on first use (~tens of seconds on 16 threads)"
default_table() = (_TABLE[] === nothing && (_TABLE[] = collapse_table()); _TABLE[])

# eigenvalues of a symmetric 3x3 (analytic, sorted descending)
@inline function eig3sym(a11, a22, a33, a12, a13, a23)
    q = (a11 + a22 + a33) / 3
    p1 = a12 * a12 + a13 * a13 + a23 * a23
    p2 = (a11 - q)^2 + (a22 - q)^2 + (a33 - q)^2 + 2p1
    p = sqrt(p2 / 6)
    p < 1e-300 && return q, q, q
    b11 = (a11 - q) / p; b22 = (a22 - q) / p; b33 = (a33 - q) / p; b12 = a12 / p; b13 = a13 / p; b23 = a23 / p
    det = b11 * (b22 * b33 - b23 * b23) - b12 * (b12 * b33 - b23 * b13) + b13 * (b12 * b23 - b22 * b13)
    r = clamp(det / 2, -1.0, 1.0); phi = acos(r) / 3
    e1 = q + 2p * cos(phi); e3 = q + 2p * cos(phi + 2π / 3)
    return e1, 3q - e1 - e3, e3
end
"""
    collapse_h(lg, n, T...) -> h

Collapse height h = l1 / g (collapsed by z iff h D(z) >= 1) for the tensor components (xx, yy, zz, xy, xz, yz); 0 when the point does not collapse
(l1 <= 0, r3 < -1, or no collapse for the bilinear cell in the table).  `lg` is the n×n Float32 table (device or host array).
"""
@inline function collapse_h(lg, n::Int, txx, tyy, tzz, txy, txz, tyz)
    l1, l2, l3 = eig3sym(Float64(txx), Float64(tyy), Float64(tzz), Float64(txy), Float64(txz), Float64(tyz))
    l1 <= 0 && return 0.0
    r2 = l2 / l1; r3 = l3 / l1
    r3 < -1 && return 0.0
    fx = (r2 + 1) * 0.5 * (n - 1); fy = (r3 + 1) * 0.5 * (n - 1)
    i = min(floor(Int, fx), n - 2); j = min(floor(Int, fy), n - 2); ax = fx - i; ay = fy - j
    g00 = lg[j+1, i+1]; g10 = lg[j+1, i+2]; g01 = lg[j+2, i+1]; g11 = lg[j+2, i+2]       # lg[r3 index, r2 index]
    (isinf(g00) || isinf(g10) || isinf(g01) || isinf(g11)) && return 0.0
    v = (1 - ax) * (1 - ay) * g00 + ax * (1 - ay) * g10 + (1 - ax) * ay * g01 + ax * ay * g11
    return l1 * exp(-Float64(v))
end

# ----------------------------------------------------------------------------------------------------------------------------------------------------
# literature barriers (cross-check option)
# ----------------------------------------------------------------------------------------------------------------------------------------------------
"Sheth, Mo & Tormen (2001) moving barrier B(σ) = sqrt(a) δ_sc [1 + β (a δ_sc²/σ²)^-γ], a = 0.707, β = 0.47, γ = 0.615 (σ at the same epoch as δ_sc)."
smt_barrier(σ; δc=DELTA_SC, a=0.707, β=0.47, γ=0.615) = sqrt(a) * δc * (1 + β * (a * (δc / σ)^2)^(-γ))
"Bond–Myers/SMT fit δ_ec(e,p) = δ_sc {1 + β [5 (e² + p²) (δ_ec/δ_sc)²]^γ}, solved by fixed-point iteration (β = 0.47, γ = 0.615)."
function ec_fit(e, p; δc=DELTA_SC, β=0.47, γ=0.615)
    r = 1.0
    for _ in 1:200; r = 1 + β * (5 * (e^2 + p^2) * r^2)^γ; end
    return δc * r
end

# ----------------------------------------------------------------------------------------------------------------------------------------------------
# smoothing ladder + scan
# ----------------------------------------------------------------------------------------------------------------------------------------------------
"geometric radii from Rmin to Rmax (inclusive of Rmin, last <= Rmax), `per_decade` per decade"
ladder(Rmin, Rmax; per_decade::Real=30) = [Rmin * 10^(k / per_decade) for k in 0:floor(Int, per_decade * log10(Rmax / Rmin) + 1e-9)]
function _Qof(R, N, L, sf, minQ)
    Q = N
    while iseven(Q) && Q ÷ 2 >= minQ && L / (Q ÷ 2) <= R / sf; Q ÷= 2; end
    return Q
end

"candidates and σ(R) of a ladder scan"
mutable struct PatchScan
    L::Float64; N::Int; radii::Vector{Float64}; sigma::Vector{Float64}; Qs::Vector{Int}
    kidx::Vector{Int}; pos::Vector{NTuple{3,Float64}}; h::Vector{Float32}; T::Vector{NTuple{6,Float32}}
    hthr::Float64; stats::Dict{String,Float64}
end

function collapse_scan_gpu end           # methods in ext/peakpatch_gpu.jl
const GPU_OK = Ref(false)                # set by the CUDA extension __init__-free probe: `hasmethod`

"CPU scan of one radius: returns (Σ δ_R², linear indices, h, T6 (6×n)) of the local maxima of h with h >= hthr."
function collapse_scan_cpu(Ts, tab::CollapseTable, hthr::Real)
    Q = size(Ts[1], 1); lg = tab.lg; n = tab.n
    H = Array{Float32}(undef, Q, Q, Q); part = zeros(Float64, Q)
    Threads.@threads for k in 1:Q
        s = 0.0
        @inbounds for j in 1:Q, i in 1:Q
            t = (Ts[1][i, j, k], Ts[2][i, j, k], Ts[3][i, j, k], Ts[4][i, j, k], Ts[5][i, j, k], Ts[6][i, j, k])
            s += (Float64(t[1]) + t[2] + t[3])^2
            H[i, j, k] = Float32(collapse_h(lg, n, t...))
        end
        part[k] = s
    end
    lists = [Int[] for _ in 1:Q]
    Threads.@threads for k in 1:Q
        km = k == 1 ? Q : k - 1; kp = k == Q ? 1 : k + 1
        @inbounds for j in 1:Q
            jm = j == 1 ? Q : j - 1; jp = j == Q ? 1 : j + 1
            for i in 1:Q
                v = H[i, j, k]; v >= hthr || continue
                im = i == 1 ? Q : i - 1; ip = i == Q ? 1 : i + 1
                ok = true
                for kk in (km, k, kp), jj in (jm, j, jp), ii in (im, i, ip)
                    (ii == i && jj == j && kk == k) && continue
                    H[ii, jj, kk] > v && (ok = false; break)
                end
                ok && push!(lists[k], i + Q * (j - 1) + Q * Q * (k - 1))
            end
        end
    end
    idx = reduce(vcat, lists)
    T6 = Matrix{Float32}(undef, 6, length(idx))
    for (m, ix) in enumerate(idx), c in 1:6; T6[c, m] = Ts[c][ix]; end
    return sum(part), idx, H[idx], T6
end

"""
    scan_peaks(δ, L, radii; growth, zmin=20.0, table=default_table(), engine=nothing, gpu=nothing, sf=2.5, nbatch=4, minQ=16, verbose=false) -> PatchScan

δ: periodic linear overdensity on an N³ lattice (cell-centred), extrapolated to D = 1; L in h⁻¹Mpc.  Candidates are kept with h >= 1/D(zmin) (so patches for any z_end >= zmin
can be extracted with `find_patches`).  engine: a `StreamFFT.Engine{Float32}` (default: CPU engine); gpu: use the CUDA kernels (default: iff the engine is a GPU engine and the extension is loaded).
Each radius R is inverted on the coarsest Q = N/2^m grid with L/Q <= R/sf (sf = 2.5), so the cost per radius scales as (R/h)^-3.
"""
function scan_peaks(δ::AbstractArray{<:Real,3}, L::Real, radii::AbstractVector; growth::GrowthTable, zmin::Real=20.0, table::CollapseTable=default_table(),
                    engine=nothing, gpu=nothing, sf::Real=2.5, nbatch::Int=4, minQ::Int=16, verbose::Bool=false)
    N = size(δ, 1); size(δ) == (N, N, N) || error("cubic lattice required")
    eng = engine === nothing ? StreamFFT.Engine(Float32; path=:cpu) : engine
    usegpu = gpu === nothing ? (eng.path != :cpu && StreamFFT.gpu_available() && hasmethod(collapse_scan_gpu, Tuple{Any,Any,Any})) : gpu
    δf = δ isa Array{Float32,3} ? δ : Float32.(δ)
    hthr = 1 / growth_at(growth, zmin); h0 = L / N
    radii = sort(Float64.(radii)); nR = length(radii)
    Qs = [_Qof(R, N, L, sf, minQ) for R in radii]
    scan = PatchScan(Float64(L), N, radii, zeros(nR), Qs, Int[], NTuple{3,Float64}[], Float32[], NTuple{6,Float32}[], hthr, Dict{String,Float64}("t_fft" => 0.0, "t_scan" => 0.0, "n_forward" => 0.0))
    tab = table
    # batches of consecutive radii with the same Q (descending R: big radii first)
    order = sortperm(radii; rev=true)
    b = 1
    while b <= nR
        Q = Qs[order[b]]; e = b
        while e < nR && e - b + 1 < nbatch && Qs[order[e+1]] == Q; e += 1; end
        ids = order[b:e]; b = e + 1
        Ts = [ntuple(_ -> Array{Float32}(undef, Q, Q, Q), 6) for _ in ids]
        outs = Any[]
        for (m, r) in enumerate(ids), (c, (a1, a2)) in enumerate(((1, 1), (2, 2), (3, 3), (1, 2), (1, 3), (2, 3)))
            push!(outs, StreamFFT.Out(Ts[m][c]; mult=StreamFFT.Mult(:tide, a1, a2; win=radii[r]), Q=(Q, Q, Q)))
        end
        t0 = time_ns()
        StreamFFT.spectral_apply!(eng, δf, outs; P=(N, N, N), h=h0)
        scan.stats["t_fft"] += (time_ns() - t0) * 1e-9; scan.stats["n_forward"] += 1
        for (m, r) in enumerate(ids)
            t1 = time_ns()
            s2, idx, hv, T6 = usegpu ? collapse_scan_gpu(Ts[m], tab, hthr) : collapse_scan_cpu(Ts[m], tab, hthr)
            scan.stats["t_scan"] += (time_ns() - t1) * 1e-9
            scan.sigma[r] = sqrt(s2 / Q^3)
            st = N ÷ Q
            for (n1, ix) in enumerate(idx)
                i0 = (ix - 1) % Q; j0 = ((ix - 1) ÷ Q) % Q; k0 = (ix - 1) ÷ (Q * Q)
                push!(scan.kidx, r); push!(scan.pos, (((i0 * st) + 0.5) * h0, ((j0 * st) + 0.5) * h0, ((k0 * st) + 0.5) * h0))
                push!(scan.h, hv[n1]); push!(scan.T, ntuple(c -> T6[c, n1], 6))
            end
            verbose && @printf("  R = %.5g (%.1f cells)  Q = %d  sigma = %.4g  cand = %d\n", radii[r], radii[r] / h0, Q, scan.sigma[r], length(idx))
        end
    end
    return scan
end

# ----------------------------------------------------------------------------------------------------------------------------------------------------
# catalogue: collapse redshift, exclusion, isolation, environment, shape
# ----------------------------------------------------------------------------------------------------------------------------------------------------
"""
    Patches

Peak-patch catalogue for one z_end.  Columns (n halos): q (3×n, Lagrangian centre, h⁻¹Mpc), R (R_p), M (Msun/h), zc (collapse redshift of the ellipsoid at R_p, from its own h),
nu = δ_R/σ_R (= δ_ec/σ at collapse; `nusc` = δ_sc/(D(z_c) σ_R)), delta (linear δ_R at D = 1), lam (3×n, l1>=l2>=l3 of T_R), evec (3×3×n, columns = eigenvectors),
isolated (no larger accepted patch overlaps: distance >= R_a + R_p), dlarger (distance to the nearest larger accepted patch / its R), env5/env20 (mean linear δ in spheres of 5 R_p, 20 R_p; NaN if radius > L/2).
"""
struct Patches
    z_end::Float64; L::Float64
    q::Matrix{Float64}; R::Vector{Float64}; M::Vector{Float64}; zc::Vector{Float64}; nu::Vector{Float64}; nusc::Vector{Float64}; delta::Vector{Float64}
    lam::Matrix{Float64}; evec::Array{Float64,3}; isolated::Vector{Bool}; dlarger::Vector{Float64}; env5::Vector{Float64}; env20::Vector{Float64}
    nrejected::Int
end
Base.length(p::Patches) = length(p.R)

@inline _wrap(d, L) = d - L * round(d / L)
function _hash(pos, L, cs)
    nc = max(1, floor(Int, L / cs)); cell(x) = clamp(floor(Int, mod(x, L) / L * nc), 0, nc - 1)
    return nc, cell
end

"""
    sphere_pyramid(δ) -> Vector of block-averaged (×2 per level) Float32 lattices; sphere_mean(pyr, L, c, s)

mean linear δ of the lattice cells whose centres lie within s of c (periodic), on the coarsest level whose block is <= s/5 (NaN if s > L/2).
"""
function sphere_pyramid(δ::AbstractArray{<:Real,3})
    pyr = Array{Float32,3}[Float32.(δ)]
    while size(pyr[end], 1) >= 16 && iseven(size(pyr[end], 1))
        A = pyr[end]
        push!(pyr, (A[1:2:end, 1:2:end, 1:2:end] .+ A[2:2:end, 1:2:end, 1:2:end] .+ A[1:2:end, 2:2:end, 1:2:end] .+ A[1:2:end, 1:2:end, 2:2:end] .+
                    A[2:2:end, 2:2:end, 1:2:end] .+ A[2:2:end, 1:2:end, 2:2:end] .+ A[1:2:end, 2:2:end, 2:2:end] .+ A[2:2:end, 2:2:end, 2:2:end]) ./ 8)
    end
    return pyr
end
function sphere_mean(pyr, L, c, s)
    s > L / 2 && return NaN
    N0 = size(pyr[1], 1); lev = 1
    while lev < length(pyr) && (L / size(pyr[lev+1], 1)) <= s / 5; lev += 1; end
    A = pyr[lev]; n = size(A, 1); hh = L / n; r = ceil(Int, s / hh) + 1
    ci = ntuple(d -> floor(Int, c[d] / hh), 3)
    tot = 0.0; cnt = 0
    for dk in -r:r, dj in -r:r, di in -r:r
        x = (di + 0.5 - (c[1] / hh - ci[1])) * hh; y = (dj + 0.5 - (c[2] / hh - ci[2])) * hh; z = (dk + 0.5 - (c[3] / hh - ci[3])) * hh
        x * x + y * y + z * z <= s * s || continue
        tot += A[mod(ci[1] + di, n)+1, mod(ci[2] + dj, n)+1, mod(ci[3] + dk, n)+1]; cnt += 1
    end
    return cnt == 0 ? NaN : tot / cnt
end

"""
    find_patches(scan, z_end; growth, Ωm, excl=1.0, pyr=nothing) -> Patches

Bond–Myers exclusion at redshift z_end: candidates with h >= 1/D(z_end), taken by decreasing R (then h); dropped when the centre lies within `excl` R_a of an accepted patch a.
`pyr` (from `sphere_pyramid(δ)`) enables the environment columns.  `barrier_scale` (default 1 = the frozen method) multiplies the collapse threshold: a patch has
collapsed iff h D(z) >= barrier_scale (post-hoc calibration knob, see the P13a report; needs a scan with a correspondingly lower `zmin`).
"""
function find_patches(scan::PatchScan, z_end::Real; growth::GrowthTable, Ωm::Real, excl::Real=1.0, pyr=nothing, barrier_scale::Real=1.0)
    L = scan.L; hthr = barrier_scale / growth_at(growth, z_end)
    hthr >= scan.hthr - 1e-12 || error("z_end below the scan's zmin")
    sel = findall(h -> h >= hthr, scan.h)
    Rs = scan.radii[scan.kidx[sel]]
    ord = sel[sortperm(collect(zip(-Rs, -Float64.(scan.h[sel]))))]
    n = length(ord); Rmax = n == 0 ? 1.0 : maximum(scan.radii[scan.kidx[ord]])
    nc, cell = _hash(nothing, L, 2 * max(excl, 1.0) * Rmax)
    grid = Dict{Int,Vector{Int}}()
    key(a, b, c) = a + nc * (b + nc * c)
    acc = Int[]; nrej = 0; dlarger = Float64[]; isol = Bool[]
    nbrs(p) = unique([key(mod(cell(p[1]) + a, nc), mod(cell(p[2]) + b, nc), mod(cell(p[3]) + c, nc)) for a in -1:1, b in -1:1, c in -1:1])
    for ci in ord
        p = scan.pos[ci]; R = scan.radii[scan.kidx[ci]]; inside = false; dmin = Inf; overl = false
        for kk in nbrs(p), j in get(grid, kk, Int[])
            q = scan.pos[acc[j]]; Ra = scan.radii[scan.kidx[acc[j]]]
            d = sqrt(_wrap(p[1] - q[1], L)^2 + _wrap(p[2] - q[2], L)^2 + _wrap(p[3] - q[3], L)^2)
            d < excl * Ra && (inside = true; break)
            dmin = min(dmin, d / Ra); d < Ra + R && (overl = true)
        end
        if inside; nrej += 1; continue; end
        push!(acc, ci); push!(get!(grid, key(cell(p[1]), cell(p[2]), cell(p[3])), Int[]), length(acc))
        push!(dlarger, dmin); push!(isol, !overl)
    end
    m = length(acc)
    q = zeros(3, m); R = zeros(m); M = zeros(m); zc = zeros(m); nu = zeros(m); nusc = zeros(m); dl = zeros(m); lam = zeros(3, m); ev = zeros(3, 3, m); e5 = fill(NaN, m); e20 = fill(NaN, m)
    ρm = RHO_CRIT * Ωm
    for (a, ci) in enumerate(acc)
        k = scan.kidx[ci]; q[:, a] .= scan.pos[ci]; R[a] = scan.radii[k]; M[a] = ρm * 4π / 3 * R[a]^3
        T = scan.T[ci]; Tm = [T[1] T[4] T[5]; T[4] T[2] T[6]; T[5] T[6] T[3]]
        F = eigen(Symmetric(Float64.(Tm))); o = sortperm(F.values; rev=true)
        lam[:, a] .= F.values[o]; ev[:, :, a] .= F.vectors[:, o]
        dl[a] = lam[1, a] + lam[2, a] + lam[3, a]
        zc[a] = z_of_D(growth, barrier_scale / scan.h[ci]); nu[a] = dl[a] / scan.sigma[k]
        Dc = barrier_scale / scan.h[ci]; nusc[a] = DELTA_SC / (Dc * scan.sigma[k])
        if pyr !== nothing
            e5[a] = sphere_mean(pyr, L, q[:, a], 5R[a]); e20[a] = sphere_mean(pyr, L, q[:, a], 20R[a])
        end
    end
    return Patches(Float64(z_end), L, q, R, M, zc, nu, nusc, dl, lam, ev, isol, dlarger, e5, e20, nrej)
end

# ----------------------------------------------------------------------------------------------------------------------------------------------------
# infall-region predictor
# ----------------------------------------------------------------------------------------------------------------------------------------------------
"""
    predict_infall(δ, L, qc, Rp, z_end; growth, order=2, Rs_frac=0.1, region_factor=3.0, rE_frac=0.178, coarsen=0, engine=nothing, core_frac=0.5)

Lagrangian region predicted to end inside the halo of the patch (qc, Rp) by z_end.  Displacement of every lattice point (lattice optionally spectrally coarsened to `coarsen`³)
by truncated 2LPT, x = q + D ψ1 + D² ψ2 (ψ from the Gaussian-truncated field, R_s = Rs_frac R_p; order=1: ZA), D = D(z_end) from `growth`.  The patch centre in Eulerian space
is the mean displaced position of the lattice points within core_frac R_p of qc; the region = points with |x - x_c| < region_factor rE_frac R_p (min-image).
Returns a NamedTuple: idx (CartesianIndices of selected coarse cells), qrel (3×n min-image q - qc, h⁻¹Mpc), xc, hcell, n (coarse N), nsel.
"""
function predict_infall(δ::AbstractArray{<:Real,3}, L::Real, qc, Rp::Real, z_end::Real; growth::GrowthTable, order::Int=2, Rs_frac::Real=0.1, region_factor::Real=3.0,
                        rE_frac::Real=FREEZE, coarsen::Int=0, engine=nothing, core_frac::Real=0.5)
    N0 = size(δ, 1); eng = engine === nothing ? StreamFFT.Engine(Float32; path=:cpu) : engine
    δc = if coarsen > 0 && coarsen < N0
        out = zeros(Float32, coarsen, coarsen, coarsen)
        StreamFFT.spectral_apply!(eng, Float32.(δ), [StreamFFT.Out(out; Q=(coarsen, coarsen, coarsen))]; P=(N0, N0, N0), h=L / N0); out
    else
        Float32.(δ)
    end
    n = size(δc, 1); hc = L / n; Rs = Rs_frac * Rp
    filt = k -> exp(-0.5 * (k * Rs)^2)
    D = growth_at(growth, z_end)
    ψ, _, ψ2, _ = DeepDisp.with_engine(eng) do
        order >= 2 ? DeepDisp.solve_periodic(δc, L; filter=filt) : (let (p, T) = DeepDisp.poisson_all(δc, hc; pad=0, filter=filt); (p, T, nothing, nothing); end)
    end
    qc = collect(Float64, qc); xc = zeros(3); ncore = 0
    disp(i, j, k) = ntuple(d -> D * ψ[i, j, k, d] + (order >= 2 ? D^2 * ψ2[i, j, k, d] : 0.0), 3)
    # core
    rc = ceil(Int, core_frac * Rp / hc) + 1; c0 = ntuple(d -> floor(Int, qc[d] / hc), 3)
    for dk in -rc:rc, dj in -rc:rc, di in -rc:rc
        i = mod(c0[1] + di, n) + 1; j = mod(c0[2] + dj, n) + 1; k = mod(c0[3] + dk, n) + 1
        qq = ((c0[1] + di + 0.5) * hc - qc[1], (c0[2] + dj + 0.5) * hc - qc[2], (c0[3] + dk + 0.5) * hc - qc[3])
        qq[1]^2 + qq[2]^2 + qq[3]^2 <= (core_frac * Rp)^2 || continue
        dsp = disp(i, j, k); for d in 1:3; xc[d] += qq[d] + dsp[d]; end; ncore += 1
    end
    xc ./= max(ncore, 1)                                     # Eulerian centre relative to qc
    rsel = region_factor * rE_frac * Rp
    sel = CartesianIndex{3}[]; qrel = Vector{NTuple{3,Float64}}()
    locks = [(CartesianIndex{3}[], NTuple{3,Float64}[]) for _ in 1:n]
    Threads.@threads for k in 1:n
        lc = locks[k]
        for j in 1:n, i in 1:n
            q1 = _wrap((i - 0.5) * hc - qc[1], L); q2 = _wrap((j - 0.5) * hc - qc[2], L); q3 = _wrap((k - 0.5) * hc - qc[3], L)
            dsp = disp(i, j, k)
            x1 = _wrap(q1 + dsp[1] - xc[1], L); x2 = _wrap(q2 + dsp[2] - xc[2], L); x3 = _wrap(q3 + dsp[3] - xc[3], L)
            if x1 * x1 + x2 * x2 + x3 * x3 < rsel^2
                push!(lc[1], CartesianIndex(i, j, k)); push!(lc[2], (q1, q2, q3))
            end
        end
    end
    for lc in locks; append!(sel, lc[1]); append!(qrel, lc[2]); end
    return (idx=sel, qrel=reduce(hcat, [collect(v) for v in qrel]; init=zeros(3, 0)), xc=xc, hcell=hc, n=n, nsel=length(sel), rsel=rsel)
end

end # module PeakPatch
