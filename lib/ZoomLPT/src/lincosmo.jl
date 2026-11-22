# lincosmo.jl — ADR-0008 P7a: radiation-aware background and scale-dependent linear growth tables from CLASS.
#
# API (stable; P7b may rely on it).  Lengths h⁻¹Mpc, k in h/Mpc, H0 = 1 time units as everywhere in ZoomLPT.
#
#   bg = LinBackground(background_file; Ωc, Ωb, zmax=3000)   E(a) = H/H0 from a CLASS `write background` table (photons, massless ν_ur, massive ν_ncdm, Λ all as CLASS has them)
#   bg = LinBackground(; Ωc, Ωb, Ωr, ΩΛ)                      analytic radiation + matter + Λ (tests, no CLASS needed)
#   lin_E(bg, a), lin_dlnE(bg, a)                             E(a), dlnE/dlna
#   kick_factor(a1, a2, bg), drift_factor(a1, a2, bg)         ∫da/(a²E), ∫da/(a³E) with the SAME E table (10-point Gauss–Legendre; same methods as the Ωm versions)
#   src_omega(bg, mode)                                       Poisson-source coefficient Ω: mode = :smooth_baryon -> Ω_c;  :all -> Ω_c+Ω_b.  The PM kick is 1.5·Ω·kick_factor.
#
#   lt = LinTransfer(class_dir, root; kmax_ext, Ωc, Ωb)       tables from the CLASS `<root>z<i>_tk.dat` (synchronous gauge) files
#     species (Symbol): :c (CDM), :b (baryons), :g (photons), :m (CDM+baryons, Ω-weighted)
#     lin_T(lt, sp, k, a)       δ_x(k,a)  (CLASS normalisation: curvature = 1, sign flipped so that growing CDM modes are > 0), bicubic in (ln k, ln a)
#     lin_dlnT(lt, sp, k, a)    dln δ_x/dln a   (for sp = :c this IS the θ_c-based growth rate: θ_c = −dδ_c/dτ in N-body gauge, see below)
#     lin_theta(lt, sp, k, a)   θ_x = velocity divergence [1/Mpc, conformal]:
#          :c   N-body gauge  θ_c = −𝓗 dδ_c/dln a     (CLASS' synchronous gauge has θ_c ≡ 0; N-body gauge = synchronous δ with the CDM velocity restored)
#          :b,:g  θ_x(N-body) = θ_x(CLASS sync) + θ_c  (the sync-gauge value is the velocity RELATIVE to the CDM — what P7b needs for v_bc directly: lin_theta_rel)
#     lin_theta_rel(lt, sp, k, a)  CLASS synchronous θ_x (relative to CDM)
#     lin_vel(lt, sp, k, a)     θ_x/k converted to km/s per unit (k-space normalisation δ): v = −i k̂ θ/k, magnitude θ/k·(c) is returned in units of c (θ[1/Mpc]/(k[h/Mpc]·h)·... see code)
#   CDM beyond the CLASS k range (microhalos, k up to 1e7 h/Mpc): MESZAROS EXTENSION IN SPACE AND TIME (see `_extend_cdm!`):
#     for k > k_CLASS,max the CDM obeys the sub-horizon smooth-baryon equation on the radiation+matter background, δ'' + (2+dlnE/dlna) δ' = (3/2) Ω_c a⁻³E⁻² δ  (' = d/dlna) at all a ≥ a_ref=1/1501
#     (photons and ν smooth, baryons smooth since k ≫ k_Jeans,b).  Its two solutions G1, G2 (Mészáros growing/decaying modes) are integrated numerically on the CLASS background; at every k
#     δ_c(k,a) = C1(k)G1(a) + C2(k)G2(a) with C_i(k) k² = α_i + β_i ln k fitted (value-continuous at k_max) over the last CLASS decade (the P1 log extension, now applied to the two time modes).
#   Only :c is extended; asking for :b/:g/:m above k_max is an error.
#
#   law = separable(lt, sp; kband, arange, rank | tol)        g(k,a) = δ(k,a)/δ(k,a0) ≈ Σ_i c_i(a) B_i(k)  (weighted ALS-refined SVD, relative error); a GrowthLaw
#     lin_c(law, a), lin_dc(law, a)   components c_i(a), dc_i/da  (dc from the LS projection of ∂g/∂a on B_i: the θ-based velocity; NOT the derivative of the c_i spline)
#     lin_B(law, k)                   B_i(k), i = 1..r
#     svd_rank_table(lt, sp; ...)     ranks needed for given tolerances
#   growth_law_D(Ωm, a0)             the legacy r = 1 law c_1(a) = D(a) (bit-identical to `growth_D`, B_1 = 1)

export LinBackground, LinTransfer, GrowthLaw, lin_E, lin_dlnE, src_omega, lin_T, lin_dlnT, lin_theta, lin_theta_rel,
       separable, ode_law, lin_c, lin_dc, lin_B, svd_rank_table, growth_law_D, lin_zrange, lin_kmax, LawTime, lt_weights, lt_dweights, lt_d2weights, lt_dWda, lt_dDda, lt_a, lt_D, lt_E,
       order_weights, order_dweights, order_d2weights, lin_Bfun, lin_option, tier_dominant_k, tier_law_kind, law_for_band

# ----------------------------------------------------------------------------------------------------------------------
# cubic spline with clamped ends (end derivatives from a 4-point cubic fit): value and first derivative
# ----------------------------------------------------------------------------------------------------------------------
struct Spl
    x::Vector{Float64}; y::Vector{Float64}; m::Vector{Float64}      # m = second derivatives
end
function _end_deriv(x, y, i0, dir)
    idx = dir > 0 ? (i0:i0+3) : (i0:-1:i0-3)
    xs = x[idx]; ys = y[idx]; x0 = xs[1]
    A = [(xs[j] - x0)^p for j in 1:4, p in 0:3]
    c = A \ ys
    return c[2]
end
function Spl(x::AbstractVector, y::AbstractVector)
    n = length(x); xs = Float64.(x); ys = Float64.(y)
    n >= 4 || error("Spl needs >= 4 points")
    d1 = _end_deriv(xs, ys, 1, 1); d2 = _end_deriv(xs, ys, n, -1)
    h = diff(xs); dy = diff(ys) ./ h
    A = zeros(n, n); r = zeros(n)
    A[1, 1] = 2h[1]; A[1, 2] = h[1]; r[1] = 6 * (dy[1] - d1)
    A[n, n-1] = h[end]; A[n, n] = 2h[end]; r[n] = 6 * (d2 - dy[end])
    for i in 2:n-1
        A[i, i-1] = h[i-1]; A[i, i] = 2 * (h[i-1] + h[i]); A[i, i+1] = h[i]
        r[i] = 6 * (dy[i] - dy[i-1])
    end
    m = _tridiag(A, r)
    return Spl(xs, ys, m)
end
function _tridiag(A, r)
    n = length(r); a = [A[i, i-1] for i in 2:n]; b = [A[i, i] for i in 1:n]; c = [A[i, i+1] for i in 1:n-1]
    d = copy(r); bb = copy(b)
    for i in 2:n
        w = a[i-1] / bb[i-1]; bb[i] -= w * c[i-1]; d[i] -= w * d[i-1]
    end
    x = zeros(n); x[n] = d[n] / bb[n]
    for i in n-1:-1:1; x[i] = (d[i] - c[i] * x[i+1]) / bb[i]; end
    return x
end
function _seg(s::Spl, t)
    n = length(s.x)
    i = clamp(searchsortedlast(s.x, t), 1, n - 1)
    return i
end
function (s::Spl)(t)
    i = _seg(s, t); h = s.x[i+1] - s.x[i]
    A = (s.x[i+1] - t) / h; B = (t - s.x[i]) / h
    return A * s.y[i] + B * s.y[i+1] + ((A^3 - A) * s.m[i] + (B^3 - B) * s.m[i+1]) * h^2 / 6
end
function spl_d(s::Spl, t)
    i = _seg(s, t); h = s.x[i+1] - s.x[i]
    A = (s.x[i+1] - t) / h; B = (t - s.x[i]) / h
    return (s.y[i+1] - s.y[i]) / h - (3A^2 - 1) / 6 * h * s.m[i] + (3B^2 - 1) / 6 * h * s.m[i+1]
end

# ----------------------------------------------------------------------------------------------------------------------
# background
# ----------------------------------------------------------------------------------------------------------------------
"""
    LinBackground

E(a) = H(a)/H0 on a ln a grid (spline of ln E).  Outside the tabulated range E extrapolates matter + radiation scaling at the early end
(error for a < a_min is not checked: build the table from z ≥ the largest z used) and is clamped at a = 1 to the table end.
"""
struct LinBackground
    lnE::Spl                 # as a function of ln a
    Ωc::Float64; Ωb::Float64
    amin::Float64; amax::Float64
    source::String
end
function LinBackground(file::AbstractString; Ωc::Real, Ωb::Real, zmax::Real=3000.0)
    rows = Vector{Vector{Float64}}()
    for l in eachline(file)
        (isempty(strip(l)) || startswith(l, "#")) && continue
        v = parse.(Float64, split(l)); v[1] <= zmax && push!(rows, v[[1, 4]])
    end
    z = [r[1] for r in rows]; H = [r[2] for r in rows]
    o = sortperm(z; rev=true)                               # ascending a
    z = z[o]; H = H[o]; H0 = H[end]
    abs(z[end]) < 1e-12 || error("background table does not reach z = 0")
    lna = -log.(1 .+ z); lnE = log.(H ./ H0)
    return LinBackground(Spl(lna, lnE), Float64(Ωc), Float64(Ωb), exp(lna[1]), 1.0, basename(file))
end
function LinBackground(; Ωc::Real, Ωb::Real, Ωr::Real, ΩΛ::Real=1 - Ωc - Ωb - Ωr, amin::Real=1e-4, n::Int=1500)
    lna = collect(range(log(amin), 0; length=n))
    lnE = [0.5 * log((Ωc + Ωb) * exp(-3l) + Ωr * exp(-4l) + ΩΛ) for l in lna]
    return LinBackground(Spl(lna, lnE), Float64(Ωc), Float64(Ωb), Float64(amin), 1.0, "analytic")
end
lin_E(bg::LinBackground, a::Real) = exp(bg.lnE(log(a)))
lin_dlnE(bg::LinBackground, a::Real) = spl_d(bg.lnE, log(a))
"Poisson-source coefficient Ω: `:smooth_baryon` -> Ω_c (source ρ_c − ρ̄_c), `:all` -> Ω_c + Ω_b."
src_omega(bg::LinBackground, mode::Symbol=:smooth_baryon) = mode === :smooth_baryon ? bg.Ωc : mode === :all ? bg.Ωc + bg.Ωb : error("mode must be :smooth_baryon or :all")

drift_factor(a1, a2, bg::LinBackground) = _gl_integrate(a -> 1 / (a^3 * lin_E(bg, a)), a1, a2)
kick_factor(a1, a2, bg::LinBackground) = _gl_integrate(a -> 1 / (a^2 * lin_E(bg, a)), a1, a2)

# smooth-baryon sub-horizon growth ODE in ln a for (δ, dδ/dlna): δ'' + (2 + dlnE) δ' = 1.5 Ω a⁻³ E⁻² δ
function _growth_rhs(bg::LinBackground, Ω, lna, y1, y2)
    a = exp(lna); E = lin_E(bg, a)
    return y2, 1.5 * Ω / (a^3 * E^2) * y1 - (2 + lin_dlnE(bg, a)) * y2
end
"RK4 integration of the linear growth equation from ln a0 to the nodes `lnas` (ascending, first = start); returns (δ, dδ/dlna) vectors for initial (y1, y2)."
function growth_ode(bg::LinBackground, Ω, lnas, y10, y20; nper=40)
    n = length(lnas); out1 = zeros(n); out2 = zeros(n); out1[1] = y10; out2[1] = y20
    y1, y2 = y10, y20
    for j in 2:n
        L = lnas[j] - lnas[j-1]; ns = max(4, ceil(Int, nper * abs(L) / 0.1)); dl = L / ns; l = lnas[j-1]
        for _ in 1:ns
            k1 = _growth_rhs(bg, Ω, l, y1, y2)
            k2 = _growth_rhs(bg, Ω, l + dl / 2, y1 + dl / 2 * k1[1], y2 + dl / 2 * k1[2])
            k3 = _growth_rhs(bg, Ω, l + dl / 2, y1 + dl / 2 * k2[1], y2 + dl / 2 * k2[2])
            k4 = _growth_rhs(bg, Ω, l + dl, y1 + dl * k3[1], y2 + dl * k3[2])
            y1 += dl / 6 * (k1[1] + 2k2[1] + 2k3[1] + k4[1]); y2 += dl / 6 * (k1[2] + 2k2[2] + 2k3[2] + k4[2]); l += dl
        end
        out1[j] = y1; out2[j] = y2
    end
    return out1, out2
end

# ----------------------------------------------------------------------------------------------------------------------
# transfer tables
# ----------------------------------------------------------------------------------------------------------------------
"""
    LinTransfer

Per-species tables on a common ln a grid (ascending a) and a ln k grid: values `δ` and their ln a derivatives `dδ` (nk × na), plus the sync-gauge θ_b, θ_γ.
`kmax_class[sp]` = last k of the CLASS tables; the :c table continues to `kmax_ext` through the Mészáros extension.
"""
struct LinTransfer
    lnk::Dict{Symbol,Vector{Float64}}
    lna::Vector{Float64}
    δ::Dict{Symbol,Matrix{Float64}}
    dδ::Dict{Symbol,Matrix{Float64}}            # dδ/dln a
    θrel::Dict{Symbol,Matrix{Float64}}          # CLASS sync-gauge θ (b, g) [1/Mpc]
    calH::Spl                                   # 𝓗 = aH [1/Mpc] vs ln a (from the CLASS background)
    bg::LinBackground
    kmax_class::Float64
    ext::NamedTuple                             # extension fit parameters (αi, βi, k range)
    h::Float64
    cache::Dict{Any,Spl}                        # per-(table,species,k node) splines in ln a (lazy)
end
lin_zrange(lt::LinTransfer) = (1 / exp(lt.lna[1]) - 1, 1 / exp(lt.lna[end]) - 1)
lin_kmax(lt::LinTransfer, sp::Symbol) = exp(lt.lnk[sp][end])

const _TK_COLS = Dict{Tuple{String,String},Int}()      # (file, "t_b") -> column, from the header (the extra-metric run has 4 more columns before t_g)
function _read_tk(path)
    z = NaN
    rows = Vector{Vector{Float64}}()
    for l in eachline(path)
        if startswith(l, "#") && occursin(r"\b1:k\b", l)         # column header: "1:k (h/Mpc)  2:d_g ..." -> remember where t_g / t_b are
            for m in eachmatch(r"(\d+):(t_g|t_b)\b", l); _TK_COLS[(path, m.captures[2])] = parse(Int, m.captures[1]); end
        end
        if startswith(l, "# Transfer") && occursin("redshift z=", l)
            z = parse(Float64, split(l, "z=")[end])
        end
        (isempty(strip(l)) || startswith(l, "#")) && continue
        push!(rows, parse.(Float64, split(l)))
    end
    return z, reduce(hcat, rows)'          # columns: k d_g d_b d_cdm d_ur d_ncdm d_tot phi psi t_g t_b t_ur ... (no extra metric columns) or ... psi h h_prime eta eta_prime t_g t_b ... (`extra metric transfer functions`)
end

"""
    LinTransfer(class_dir, root, bg; kmax_ext=1e7, h=0.677, nper_dec=12, zmax=Inf)

Read `root*z<i>_tk.dat` (all i), sort by a, build the species tables and the CDM Mészáros extension to `kmax_ext` (h/Mpc).  `bg` must carry Ω_c, Ω_b of the CLASS run.
"""
function LinTransfer(class_dir::AbstractString, root::AbstractString, bg::LinBackground; kmax_ext::Real=1e7, h::Real=0.677, nper_dec::Int=12, zmax::Real=Inf, bgfile::AbstractString="")
    files = filter(f -> startswith(basename(f), root) && endswith(f, "_tk.dat") && occursin(r"z\d+_tk", basename(f)), readdir(class_dir; join=true))
    data = [_read_tk(f) for f in files]
    keep = [d[1] <= zmax for d in data]; data = data[keep]; files = files[keep]
    o = sortperm([d[1] for d in data]; rev=true); data = data[o]; files = files[o]          # descending z = ascending a
    zs = [d[1] for d in data]; na = length(zs)
    k = data[1][2][:, 1]; nk = length(k)
    all(size(d[2], 1) == nk for d in data) || error("k grids differ between redshifts")
    lna = -log.(1 .+ zs)
    col(d, c) = -d[2][:, c]
    δc = hcat([col(d, 4) for d in data]...); δb = hcat([col(d, 3) for d in data]...); δg = hcat([col(d, 2) for d in data]...)
    # (a header-less file keeps the legacy columns t_g = 10, t_b = 11; BUG FIXED (species ICs): the `extra metric transfer functions` files (p13_*) have t_g = 14, t_b = 15, and column 11 is h_prime)
    θb = hcat([d[2][:, get(_TK_COLS, (f, "t_b"), 11)] for (d, f) in zip(data, files)]...); θg = hcat([d[2][:, get(_TK_COLS, (f, "t_g"), 10)] for (d, f) in zip(data, files)]...)
    fb = bg.Ωb / (bg.Ωb + bg.Ωc)
    δm = (1 - fb) .* δc .+ fb .* δb
    # a-derivatives by spline per k
    der(M) = hcat([[spl_d(Spl(lna, M[j, :]), l) for l in lna] for j in 1:size(M, 1)]...)'
    dδc = Matrix{Float64}(der(δc)); dδb = Matrix{Float64}(der(δb)); dδg = Matrix{Float64}(der(δg)); dδm = Matrix{Float64}(der(δm))
    # 𝓗 [1/Mpc]: E·H0·a, H0 from the CLASS background (H(z=0) in 1/Mpc), `bgfile` or from h: H0 = 100 h km/s/Mpc / c
    H0 = h * 100 / 299792.458
    calH = Spl(lna, [exp(l) * lin_E(bg, exp(l)) * H0 for l in lna])
    lnk = log.(k)
    # ---- CDM Meszaros extension
    kmax = k[end]
    nex = kmax_ext > kmax * 1.0001 ? ceil(Int, nper_dec * log10(kmax_ext / kmax)) : 0
    kext = nex == 0 ? Float64[] : exp.(range(log(kmax) + log(kmax_ext / kmax) / nex, log(kmax_ext); length=nex))
    G1, dG1 = growth_ode(bg, bg.Ωc, lna, 1.0, 0.0); G2, dG2 = growth_ode(bg, bg.Ωc, lna, 0.0, 1.0)
    # modes C1,C2 at the CLASS k of the last decade from (δ, dδ/dlna) at a_ref = first node (G1=1,G1'=0; G2=0,G2'=1  =>  C1=δ, C2=δ')
    sel = findall(kk -> kk >= kmax / 10, k)
    C1 = δc[sel, 1]; C2 = dδc[sel, 1]
    lk = log.(k[sel])
    # value-continuous at kmax:  C_i k² = (C_i k²)(kmax) + β_i ln(k/kmax),  β_i = least-squares slope of the window
    sl(C) = (y = C .* k[sel] .^ 2; Xs = [ones(length(sel)) lk .- log(kmax)]; c = Xs \ y; c[2])
    β1 = sl(C1); β2 = sl(C2); v1 = C1[end] * kmax^2; v2 = C2[end] * kmax^2
    ke = Float64.(kext)
    Cext1 = (v1 .+ β1 .* log.(ke ./ kmax)) ./ ke .^ 2; Cext2 = (v2 .+ β2 .* log.(ke ./ kmax)) ./ ke .^ 2
    δe = Cext1 * G1' .+ Cext2 * G2'
    dδe = Cext1 * dG1' .+ Cext2 * dG2'
    # C2 mode: second solution (0,1)
    δc_full = vcat(δc, δe); dδc_full = vcat(dδc, dδe)
    lnk_c = vcat(lnk, log.(ke))
    ext = (; kmax, kext_max=isempty(ke) ? kmax : ke[end], β1, β2, v1, v2, nmodes=2, note="CDM: C1(k)G1(a)+C2(k)G2(a), Ck² linear in ln k over the last CLASS decade")
    return LinTransfer(Dict(:c => lnk_c, :b => lnk, :g => lnk, :m => lnk), lna,
                       Dict(:c => δc_full, :b => δb, :g => δg, :m => δm), Dict(:c => dδc_full, :b => dδb, :g => dδg, :m => dδm),
                       Dict(:b => θb, :g => θg), calH, bg, kmax, ext, Float64(h), Dict{Any,Spl}())
end
kext_ratio(kmax, kext) = max(kext / kmax, 1.0000001)

function _bicubic(lt::LinTransfer, M::Matrix{Float64}, lnk::Vector{Float64}, k, a, key)
    la = log(a)
    (lt.lna[1] - 1e-9 <= la <= lt.lna[end] + 1e-9) || error("a = $a outside the table [$(exp(lt.lna[1])), $(exp(lt.lna[end]))]")
    lk = log(k)
    (lnk[1] - 1e-9 <= lk <= lnk[end] + 1e-9) || error("k = $k outside the table [$(exp(lnk[1])), $(exp(lnk[end]))]")
    j = clamp(searchsortedlast(lnk, lk), 2, length(lnk) - 2)
    ys = zeros(4)
    for (q, jj) in enumerate(j-1:j+2)
        ys[q] = get!(() -> Spl(lt.lna, M[jj, :]), lt.cache, (key, jj))(la)
    end
    # cubic Lagrange in ln k through 4 nodes
    xs = lnk[j-1:j+2]; r = 0.0
    for q in 1:4
        w = 1.0
        for p in 1:4; p == q && continue; w *= (lk - xs[p]) / (xs[q] - xs[p]); end
        r += w * ys[q]
    end
    return r
end
"δ_x(k,a) (CLASS normalisation, sign flipped; see header)."
lin_T(lt::LinTransfer, sp::Symbol, k, a) = _bicubic(lt, lt.δ[sp], lt.lnk[sp], k, a, (:δ, sp))
"dln δ_x/dln a."
lin_dlnT(lt::LinTransfer, sp::Symbol, k, a) = _bicubic(lt, lt.dδ[sp], lt.lnk[sp], k, a, (:dδ, sp)) / lin_T(lt, sp, k, a)
"CLASS synchronous-gauge velocity divergence (relative to the CDM) for :b, :g, [1/Mpc]. Sign: positive = same sign convention as −d/dτ of growing δ."
lin_theta_rel(lt::LinTransfer, sp::Symbol, k, a) = -_bicubic(lt, lt.θrel[sp], lt.lnk[sp], k, a, (:θ, sp))
"θ in N-body gauge [1/Mpc] (θ_c = −𝓗 dδ_c/dln a;  θ_b = θ_b^sync + θ_c)."
function lin_theta(lt::LinTransfer, sp::Symbol, k, a)
    θc = -lt.calH(log(a)) * _bicubic(lt, lt.dδ[:c], lt.lnk[:c], k, a, (:dδ, :c))
    sp === :c && return θc
    sp === :m && return -lt.calH(log(a)) * _bicubic(lt, lt.dδ[:m], lt.lnk[:m], k, a, (:dδ, :m))
    return lin_theta_rel(lt, sp, k, a) + θc
end

# ----------------------------------------------------------------------------------------------------------------------
# separable approximation
# ----------------------------------------------------------------------------------------------------------------------
"""
    GrowthLaw

g(k,a) = δ_sp(k,a)/δ_sp(k,a0) ≈ Σ_{i=1}^r c_i(a) B_i(k) over `kband`, `arange`.  `c` (r × na) at the table nodes `lna`; `dc` = dc_i/dln a (r × na) from the projection of ∂g/∂ln a
on B_i (the θ-based velocity law).  `B` (nk × r) on `lnk`.  `err` = max relative error |ĝ/g − 1| (entries with |g| above `floor`·rms), `err_dg` same for ∂g/∂ln a.
`scale` multiplies c and dc (legacy normalisation: c_i(a0)·B_i summed gives `scale`, e.g. D(a0) of the old growth so that ψ̂ keeps its "δ at D = 1" meaning).
"""
struct GrowthLaw
    sp::Symbol
    lna::Vector{Float64}
    c::Matrix{Float64}; dc::Matrix{Float64}
    lnk::Vector{Float64}; B::Matrix{Float64}
    kband::NTuple{2,Float64}
    err::Float64; err_dg::Float64
    scale::Float64
    cs::Vector{Spl}; dcs::Vector{Spl}; Bs::Vector{Spl}
end
rank_of(l::GrowthLaw) = size(l.c, 1)
lin_c(l::GrowthLaw, a) = [s(log(a)) * l.scale for s in l.cs]
"dc_i/da"
lin_dc(l::GrowthLaw, a) = [s(log(a)) * l.scale / a for s in l.dcs]
lin_B(l::GrowthLaw, k) = [s(log(k)) for s in l.Bs]

function _wls_cols(B, G, W)          # for each column l: argmin_c Σ_j ((B c − G_jl)/W_jl)²
    r = size(B, 2); na = size(G, 2); C = zeros(r, na)
    for l in 1:na
        A = B ./ W[:, l]; C[:, l] = A \ (G[:, l] ./ W[:, l])
    end
    return C
end
function _wls_rows(C, G, W)          # for each row j: argmin_b Σ_l ((C' b − G_jl)/W_jl)²
    r = size(C, 1); nk = size(G, 1); B = zeros(nk, r)
    for j in 1:nk
        A = C' ./ W[j, :]; B[j, :] = A \ (G[j, :] ./ W[j, :])
    end
    return B
end
"""
    separable(lt, sp; kband=(1e-3, 1e4), arange=(a0, a1), rank=1, ks=nothing, floor=0.02, nals=8, scale=1.0) -> GrowthLaw

Rank-`rank` separable fit of g(k,a), a0 = arange[1], over the table nodes inside `arange` and the table k nodes inside `kband`.  Start: truncated SVD of the column-normalised g;
refine: `nals` alternating weighted-least-squares sweeps that minimise the RELATIVE error with weights max(|g|, floor·rms_k(g(·,a))).
"""
function separable(lt::LinTransfer, sp::Symbol; kband=(1e-3, 1e4), arange=(exp(lt.lna[1]), 1.0), rank::Int=1, floor::Real=0.02, nals::Int=8, scale::Real=1.0)
    ia = findall(l -> exp(l) >= arange[1] * (1 - 1e-9) && exp(l) <= arange[2] * (1 + 1e-9), lt.lna)
    lk = lt.lnk[sp]; ik = findall(l -> exp(l) >= kband[1] * (1 - 1e-9) && exp(l) <= kband[2] * (1 + 1e-9), lk)
    isempty(ia) && error("no a nodes"); isempty(ik) && error("no k nodes in band")
    M = lt.δ[sp][ik, ia]; dM = lt.dδ[sp][ik, ia]
    G = M ./ M[:, 1]; dG = dM ./ M[:, 1]
    rms = [sqrt(sum(abs2, G[:, l]) / size(G, 1)) for l in 1:size(G, 2)]
    W = max.(abs.(G), floor .* rms')
    F = svd(G ./ rms'; full=false)
    r = min(rank, length(F.S))
    B = F.U[:, 1:r] .* F.S[1:r]'; C = F.Vt[1:r, :] .* rms'
    C = _wls_cols(B, G, W)
    for _ in 1:nals
        B = _wls_rows(C, G, W); C = _wls_cols(B, G, W)
    end
    # normalise: B_i unit max
    nb = vec(maximum(abs.(B); dims=1)); B ./= nb'; C .*= nb
    # final column solve and derivative projection
    C = _wls_cols(B, G, W)
    dW = max.(abs.(dG), floor .* [sqrt(sum(abs2, dG[:, l]) / size(dG, 1)) for l in 1:size(dG, 2)]')
    dC = _wls_cols(B, dG, dW)
    Ĝ = B * C; err = maximum(abs.(Ĝ .- G) ./ W); errd = maximum(abs.(B * dC .- dG) ./ dW)
    lnas = lt.lna[ia]; lkk = lk[ik]
    return GrowthLaw(sp, lnas, C, dC, lkk, B, (kband[1], kband[2]), err, errd, Float64(scale),
                     [Spl(lnas, C[i, :]) for i in 1:r], [Spl(lnas, dC[i, :]) for i in 1:r], [Spl(lkk, B[:, i]) for i in 1:r])
end

"""
    ode_law(lt, sp=:c; kband, arange, nodes=0, scale=1.0, nper=40) -> GrowthLaw

P8: the DYNAMICALLY CONSISTENT growth law of the integrators.  The PM / BlockAMR dynamics with the smooth-baryon source solves, for every k,
δ'' + (2 + dlnE/dlna) δ' = 1.5 Ω_c a⁻³E⁻² δ  (' = d/dln a),  a linear 2nd-order ODE with k-independent coefficients.  Its solution from the CLASS
initial data (δ0(k), δ0'(k)) at a0 is EXACTLY separable with rank 2:  g(k,a) = δ/δ0 = G1(a) + f0(k) G2(a),  f0(k) = δ0'/δ0 (CLASS θ_c-based initial
growth rate), G1 (G2) the solution with (1,0) ((0,1)).  Hence c_1 = G1, B_1 ≡ 1, c_2 = G2, B_2 = f0(k) (no SVD, valid for any band, rank 2 for any
accuracy), and dc_i/dln a are the exact derivatives of the same functions: positions, θ-based momenta, frame force and the table's D-derivatives all
come from one solution of the equation that is integrated, so the mean-force identity <g'> = g_f holds by construction.  The difference to CLASS' own
g(k,a) (baryons partly clustering at k ≲ 1e4) is physics, not fit error, and is returned as `err` (max relative difference, weights as in `separable`).
`nodes > 0` resamples the a grid to that many nodes (uniform in ln a) for a smoother stored law.
"""
function ode_law(lt::LinTransfer, sp::Symbol=:c; kband=(1e-3, 1e4), arange=(exp(lt.lna[1]), 1.0), nodes::Int=0, floor::Real=0.02, scale::Real=1.0, nper::Int=40)
    sp === :c || error("ode_law: only the CDM (smooth-baryon equation) has an ODE law")
    ia = findall(l -> exp(l) >= arange[1] * (1 - 1e-9) && exp(l) <= arange[2] * (1 + 1e-9), lt.lna)
    lk = lt.lnk[sp]; ik = findall(l -> exp(l) >= kband[1] * (1 - 1e-9) && exp(l) <= kband[2] * (1 + 1e-9), lk)
    isempty(ia) && error("no a nodes"); isempty(ik) && error("no k nodes in band")
    lnas = nodes > 0 ? collect(range(lt.lna[ia[1]], lt.lna[ia[end]]; length=nodes)) : lt.lna[ia]
    bg = lt.bg
    G1, dG1 = growth_ode(bg, bg.Ωc, lnas, 1.0, 0.0; nper); G2, dG2 = growth_ode(bg, bg.Ωc, lnas, 0.0, 1.0; nper)
    M0 = lt.δ[sp][ik, ia[1]]; dM0 = lt.dδ[sp][ik, ia[1]]
    f0 = dM0 ./ M0
    C = vcat(G1', G2'); dC = vcat(dG1', dG2'); B = hcat(ones(length(ik)), f0)
    # difference to CLASS' own g on the table nodes (informational)
    Gc = lt.δ[sp][ik, ia] ./ M0; Wt = max.(abs.(Gc), floor .* [sqrt(sum(abs2, Gc[:, l]) / size(Gc, 1)) for l in 1:size(Gc, 2)]')
    tl = lt.lna[ia]; s1 = Spl(lnas, G1); s2 = Spl(lnas, G2); d1 = Spl(lnas, dG1); d2 = Spl(lnas, dG2)
    Go = [s1(l) + f * s2(l) for f in f0, l in tl]; err = maximum(abs.(Go .- Gc) ./ Wt)
    dGc = lt.dδ[sp][ik, ia] ./ M0; dW = max.(abs.(dGc), floor .* [sqrt(sum(abs2, dGc[:, l]) / size(dGc, 1)) for l in 1:size(dGc, 2)]')
    dGo = [d1(l) + f * d2(l) for f in f0, l in tl]; errd = maximum(abs.(dGo .- dGc) ./ dW)
    lkk = lk[ik]
    return GrowthLaw(sp, lnas, C, dC, lkk, B, (kband[1], kband[2]), err, errd, Float64(scale),
                     [Spl(lnas, C[i, :]) for i in 1:2], [Spl(lnas, dC[i, :]) for i in 1:2], [Spl(lkk, B[:, i]) for i in 1:2])
end

"""
    svd_rank_table(lt, sp; kbands, aranges, tols=(1e-3, 1e-4), rmax=8) -> Vector{NamedTuple}

For each (k band, a range) the smallest rank whose max relative error (weighted ALS fit) is below each tolerance.
"""
function svd_rank_table(lt::LinTransfer, sp::Symbol; kbands, aranges, tols=(1e-3, 1e-4), rmax::Int=8, kw...)
    out = NamedTuple[]
    for kb in kbands, ar in aranges
        errs = Float64[]; rk = Dict(t => 0 for t in tols)
        for r in 1:rmax
            law = separable(lt, sp; kband=kb, arange=ar, rank=r, kw...)
            push!(errs, law.err)
            for t in tols; rk[t] == 0 && law.err <= t && (rk[t] = r); end
            all(>(0), values(rk)) && break
        end
        push!(out, (; sp, kband=kb, arange=ar, ranks=[rk[t] for t in tols], tols=collect(tols), errs))
    end
    return out
end

"""
    growth_law_D(Ωm, a0=nothing) -> GrowthLaw-like legacy law

Not a table: the legacy r = 1 law c_1(a) = D(a) of `growth_D` (B_1 ≡ 1).  Used to state that the old single-D path is the r = 1 member of the interface.
"""
struct LegacyLaw
    Ωm::Float64
end
growth_law_D(Ωm::Real) = LegacyLaw(Float64(Ωm))
rank_of(::LegacyLaw) = 1
lin_c(l::LegacyLaw, a) = [growth_D(a; Ωm=l.Ωm)]
lin_dc(l::LegacyLaw, a) = [growth_dDda(a; Ωm=l.Ωm)]
lin_B(::LegacyLaw, k) = [1.0]

# ----------------------------------------------------------------------------------------------------------------------
# D-time form of a law (what the table generator, nested sources, hybrid ICs and BlockAMR consume)
# ----------------------------------------------------------------------------------------------------------------------
"second derivative of the spline"
function spl_d2(s::Spl, t)
    i = _seg(s, t); h = s.x[i+1] - s.x[i]; A = (s.x[i+1] - t) / h; B = (t - s.x[i]) / h
    return A * s.m[i] + B * s.m[i+1]
end

"""
    LawTime(law::GrowthLaw, bg; order2=true, kref=law.kband[2], Ω2lpt_scale=1.0)

Positions are x = q + Σ_o W_o(D) ψ_o with the time variable D := D_eff(a) = Σ_i W_i(a) B_i(kref) (the effective growth at the reference wavenumber, monotone in a; for r = 1 and B_1 ≡ 1 it is the growth factor).  Orders o = 1..r are the
components c_i(a)·scale; if `order2` an extra order r+1 carries the 2LPT displacement with weight D_eff(a)², D_eff(a) = Σ_i c_i(a) scale B_i(kref) (valid only where g is scale-independent: see
the report; the default `kref` is the top of the fit band).  `dWda` are the θ-based dW_o/da (projection of ∂g/∂a, and 2 D_eff D_eff′ for the 2LPT order): momenta use these, never f·H·ψ.
Interfaces: `lt_weights`, `lt_dweights` (d/dD), `lt_d2weights` (d²/dD²), `lt_dWda(L, D)`, `lt_a(L, D)`, `lt_D(L, a)`, `lt_E(L, a)`.
"""
struct LawTime
    nord::Int; ncomp::Int
    a::Vector{Float64}; D::Vector{Float64}
    W::Matrix{Float64}; dWda::Matrix{Float64}        # nord × na
    Ws::Vector{Spl}; dWdas::Vector{Spl}               # splines vs D
    dDda::Spl                                         # dD/da vs D (θ-based)
    lnaD::Spl; Dlna::Spl
    bg::LinBackground
    kref::Float64; order2::Bool
    scale::Float64
end
function LawTime(law::GrowthLaw, bg::LinBackground; order2::Bool=true, kref::Real=law.kband[2])
    r = size(law.c, 1); na = length(law.lna); a = exp.(law.lna)
    nord = r + (order2 ? 1 : 0)
    W = zeros(nord, na); dW = zeros(nord, na)
    for i in 1:r; W[i, :] = law.c[i, :] .* law.scale; dW[i, :] = law.dc[i, :] .* law.scale ./ a; end
    Bk = [Spl_clamped(law, i, kref) for i in 1:r]
    De = vec(sum(W[1:r, :] .* Bk; dims=1)); dDe = vec(sum(dW[1:r, :] .* Bk; dims=1))      # D_eff(a): the effective growth at k_ref (monotone), the table time variable
    if order2
        W[r+1, :] = De .^ 2; dW[r+1, :] = 2 .* De .* dDe
    end
    D = De
    all(diff(D) .> 0) || error("LawTime: D_eff(kref) is not monotone in a")
    return LawTime(nord, r, a, D, W, dW, [Spl(D, W[o, :]) for o in 1:nord], [Spl(D, dW[o, :]) for o in 1:nord], Spl(D, dDe),
                   Spl(D, law.lna), Spl(law.lna, D), bg, Float64(kref), order2, law.scale)
end
Spl_clamped(law::GrowthLaw, i, k) = law.Bs[i](log(clamp(k, exp(law.lnk[1]), exp(law.lnk[end]))))
lt_weights(L::LawTime, D) = (D = clamp(D, L.D[1], L.D[end]); [s(D) for s in L.Ws])
lt_dweights(L::LawTime, D) = (D = clamp(D, L.D[1], L.D[end]); [spl_d(s, D) for s in L.Ws])
lt_d2weights(L::LawTime, D) = (D = clamp(D, L.D[1], L.D[end]); [spl_d2(s, D) for s in L.Ws])
lt_dWda(L::LawTime, D) = (D = clamp(D, L.D[1], L.D[end]); [s(D) for s in L.dWdas])
lt_dDda(L::LawTime, D) = L.dDda(clamp(D, L.D[1], L.D[end]))
lt_a(L::LawTime, D) = exp(L.lnaD(clamp(D, L.D[1], L.D[end])))
lt_D(L::LawTime, a) = L.Dlna(log(a))
lt_E(L::LawTime, a) = lin_E(L.bg, a)

_padw(w, n) = [o <= length(w) ? w[o] : 0.0 for o in 1:n]
# order weights for the D-power legacy path (law === nothing) or a LawTime
order_weights(::Nothing, D, order) = [D^n for n in 1:order]
order_weights(L::LawTime, D, order) = _padw(lt_weights(L, D), order)
order_dweights(::Nothing, D, order) = [n * D^(n - 1) for n in 1:order]
order_dweights(L::LawTime, D, order) = _padw(lt_dweights(L, D), order)
order_d2weights(::Nothing, D, order) = [n > 1 ? n * (n - 1) * D^(n - 2) : 0.0 for n in 1:order]
order_d2weights(L::LawTime, D, order) = _padw(lt_d2weights(L, D), order)

"k -> B_i(k) as a plain function (clamped to the fit band; k = 0 uses the band minimum)."
function lin_Bfun(law::GrowthLaw, i::Int)
    kl, kh = exp(law.lnk[1]), exp(law.lnk[end]); s = law.Bs[i]
    return k -> s(log(clamp(k, kl, kh)))
end

# ----------------------------------------------------------------------------------------------------------------------
# storage (schema `/growth` group): a LawTime as plain arrays + scalars, and back
# ----------------------------------------------------------------------------------------------------------------------
"""
    law_dict(L::LawTime, law::GrowthLaw; nE=400) -> Dict{String,Any}

Arrays: `a`, `D`, `W` (nord × na), `dWda`, `aE`/`E` (E(a) on a log grid: the table is self-contained), `Bk` (k nodes), `B` (nk × r); scalars: ncomp, nord, order2, kref, scale, species,
kband, err, err_dg, Omega_c, Omega_b.  This is what `ZoomTable.growth` holds; `LawTime(dict)` rebuilds the D-time law (E and the θ-based momentum weights included).
"""
function law_dict(L::LawTime, law::GrowthLaw; nE::Int=400)
    aE = exp.(range(log(L.a[1]), 0; length=nE))
    return Dict{String,Any}("a" => copy(L.a), "D" => copy(L.D), "W" => copy(L.W), "dWda" => copy(L.dWda), "dDda" => [lt_dDda(L, d) for d in L.D], "aE" => aE, "E" => [lin_E(L.bg, x) for x in aE],
                            "Bk" => exp.(law.lnk), "B" => copy(law.B), "ncomp" => L.ncomp, "nord" => L.nord, "order2" => Int(L.order2), "kref" => L.kref, "scale" => L.scale,
                            "species" => String(law.sp), "kband" => collect(law.kband), "err" => law.err, "err_dg" => law.err_dg,
                            "Omega_c" => L.bg.Ωc, "Omega_b" => L.bg.Ωb)
end
function LawTime(d::AbstractDict)
    a = Float64.(d["a"]); D = Float64.(d["D"]); W = Matrix{Float64}(d["W"]); dW = Matrix{Float64}(d["dWda"])
    nord = Int(d["nord"]); lna = log.(a)
    aE = Float64.(d["aE"]); bg = LinBackground(Spl(log.(aE), log.(Float64.(d["E"]))), Float64(d["Omega_c"]), Float64(d["Omega_b"]), aE[1], 1.0, "table")
    return LawTime(nord, Int(d["ncomp"]), a, D, W, dW, [Spl(D, W[o, :]) for o in 1:nord], [Spl(D, dW[o, :]) for o in 1:nord], Spl(D, Float64.(d["dDda"])),
                   Spl(D, lna), Spl(lna, D), bg, Float64(d["kref"]), Int(d["order2"]) == 1, Float64(d["scale"]))
end

# ----------------------------------------------------------------------------------------------------------------------
# P9: which growth law for which tier / k band (inside = smooth-baryon dynamics, outside = CLASS)
# ----------------------------------------------------------------------------------------------------------------------
"""
    tier_dominant_k(d; kfac = 0.5) -> k [h/Mpc]

Wavenumber that dominates the content of a tier of particle spacing `d` (h⁻¹Mpc): the tier resolves k up to its Nyquist π/d, and for the cut-off CDM spectrum (log-flat, n_eff → −3) its
variance sits within a factor ~2 of Nyquist, so k_dom = `kfac`·π/d.
"""
tier_dominant_k(d::Real; kfac::Real=0.5) = kfac * π / d

"""
    tier_law_kind(d; k_ode = 1e4, kfac = 0.5) -> :ode | :class

The inside growth law of a tier (ADR-0008 P9): `:ode` (the rank-2 ODE of the smooth-baryon Ω_c-source dynamics, ⟨g′⟩ = g_f by construction, 5.6e-4 against CLASS for k ≥ 1e4) for tiers whose
dominant wavenumber is ≥ `k_ode`, else `:class` (a CLASS per-band SVD law: baryons cluster there, 4 % at 1e3–1e4, 12 % at 10–1e3, 14 % at 0.1–10).
"""
tier_law_kind(d::Real; k_ode::Real=1e4, kfac::Real=0.5) = tier_dominant_k(d; kfac) >= k_ode ? :ode : :class

"""
    law_for_band(lt, kband, arange; k_ode = 1e4, tol = 1e-3, rmax = 6) -> (; kind, law, err, err_dg)

Growth law for one k band: the ODE law if `kband[1] ≥ k_ode` (its error against CLASS in the band is returned in `err`/`err_dg`), else the lowest-rank CLASS SVD law whose max relative error
is ≤ `tol` (or the rank-`rmax` law and its error if none reaches it).  Used for the per-band outside table (CLASS laws) and for the inside tiers (`tier_law_kind`).
"""
function law_for_band(lt::LinTransfer, kband, arange=(exp(lt.lna[1]), 1.0); k_ode::Real=1e4, tol::Real=1e-3, rmax::Int=6)
    if kband[1] >= k_ode
        law = ode_law(lt, :c; kband, arange)
        return (; kind=:ode, law, err=law.err, err_dg=law.err_dg)
    end
    best = nothing
    for r in 1:rmax
        law = separable(lt, :c; kband, arange, rank=r)
        best = law
        law.err <= tol && break
    end
    return (; kind=:class, law=best, err=best.err, err_dg=best.err_dg)
end
