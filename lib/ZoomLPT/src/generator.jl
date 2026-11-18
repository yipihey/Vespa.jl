# generator.jl — WP-D of ADR-0007: table generator for the periodic-parent setup.
#
# From a linear density field δ(x) at D = 1 on a periodic Np³ grid (box L) and a zoom target
# (q_c, R_N, R_S, taper t) it produces
#   (1) the zone split (N / S / F, Lagrangian distance s = |q − q_c|, minimum image),
#   (2) LPT shape fields ψ_1..ψ_n from DiscoDJNative (package extension; optional spectral
#       super-Gaussian filter W(k) = exp(−(k/k_c)^n) applied to δ BEFORE the nLPT),
#   (3) the far-field table a_lm(D) at Chebyshev–Lobatto nodes in D,
#   (4) the frame x_c(D) (and dx_c/dD, d²x_c/dD²),
#   (5) a `ZoomTable` (schema.jl), plus the matching parent / zone-N initial conditions.
#
# ---------------------------------------------------------------------------
# Conventions (all stated here; tests in test/test_generator.jl)
# ---------------------------------------------------------------------------
# * Lattice: element (i,j,k), i,j,k = 1..Np, sits at q = (idx − 1 + offset/2)·h, h = L/Np,
#   offset = 1 (default) = half-cell (cell-centred) lattice; V = h³ per element.  The field
#   value δ[i,j,k] is taken at that same point (a pure relabelling of the FFT origin).
#   Linear element index  e = i + Np(j−1) + Np²(k−1)  (i fastest).
# * nLPT (D-time): Ψ(q; D) = Σ_n Dⁿ ψ_n(q), D the exact growth factor (D(a=1) = 1), ψ_n the
#   EdS-recursion shapes of DiscoDJNative's `compute_core`: ∇·ψ_1 = −δ and
#   ∇·ψ_2 = −(3/14)[(tr ∇ψ_1)² − tr(∇ψ_1)²]  (i.e. standard 2LPT with D_2 = −(3/7)D², the
#   factor −3/7 is inside ψ_2).  Momentum p = a³E dx/da (pm.jl) = a³E(a) D′(a) Σ_n n D^{n−1} ψ_n
#   (D′ = dD/da of the exact ΛCDM growth): every order grows ∝ Dⁿ in D-time, so for n = 2 the
#   second-order growth rate is d ln D_2/d ln a = 2 f (the EdS-exact value is also 2f).
# * Zones: N: s < R_N (N-body, weight 1; the N/S boundary is SHARP in Lagrangian space);
#   S: s ≥ R_N, weight W_S(s) = taper_weight(s; R=R_S, t);  F: weight 1 − W_S(s).  Requires
#   R_N ≤ R_S − t/2.  Positions of the lattice are stored unwrapped about q_c (minimum image),
#   so x_j(D) = q_j + Ψ_j(D) and x_c(D) live in one (non-wrapped) frame.
# * Frame: x_c(D) = q_c + Σ_n Dⁿ m_n with m_n = V-weighted mean over zone N of the FILTERED ψ_n.
# * Far field: Φ̂_F(x) = Σ_lm a_lm(D) R_lm(x − x_c(D)) for the (zone-F elements − their uniform
#   profile) of the periodic parent; (i) direct for s < R_out, (ii) periodic mesh remainder
#   (CIC on an M³ mesh, analytic profile 1 − T_out(|x − x_c|), FFT Poisson ∇²Φ̂ = source,
#   6-point Lagrange interpolation on the sphere r = R_proj, `project_sphere`).
# * Optional image correction (`image_correction=true`): the periodic images of the inner
#   (direct) part — the only part of the parent field the plain (i)+(ii) split drops — by the
#   difference of a periodic-L and a periodic-3L (zero-padded) coarse mesh solve of the inner
#   source.
# ---------------------------------------------------------------------------

"""
    nlpt_shapes(delta; L, order) -> Vector{Array{Float64,4}}

Real-space nLPT shape fields ψ_1..ψ_order (each N×N×N×3, units of `L`) of the linear field
`delta` (N³, at D = 1) in a periodic box of side `L`.  Methods are provided by the package
extension `ZoomLPTDiscoDJExt` (load `DiscoDJNative`).
"""
function nlpt_shapes end

# GPU table generator (WP-K): implemented by the package extension ZoomLPTCUDAExt (`using CUDA`).
# `gpu_far_fields(S, D; mesh)` -> (alm::Matrix, R_valid::Vector, info) for a host `ZoomSetup`;
# `gpu_generate_table(f; ...)` builds the whole table on the device from a `LinearField` (no O(Np³) host arrays).
function gpu_far_fields end
const GPU_LAST = Ref{Any}(nothing)     # diagnostics of the last device-resident generation (engine, M, timers)
function gpu_generator end
function gpu_nlpt_shapes end   # ZoomLPTGPUShapesExt (CUDA + DiscoDJNative): Float32 nLPT shapes on the device
function gpu_generate_table end

# ---------------------------------------------------------------------------
# linear fields
# ---------------------------------------------------------------------------
"""
    LinearField(delta, L, offset)

Linear density contrast δ at D = 1 on a periodic Np³ cell-centred lattice (see file header),
box side `L` (h⁻¹Mpc).  Build with `linear_field(delta; L)` (e.g. from `music_delta`) or
`linear_field_from_seed(Np, L, pk; seed)`.
"""
struct LinearField
    delta::Array{Float64,3}
    L::Float64
    offset::Float64
end
linear_field(delta::AbstractArray{<:Real,3}; L::Real, offset::Real=1.0) =
    (n = size(delta, 1); size(delta) == (n, n, n) || throw(ArgumentError("δ must be an N³ cube"));
     LinearField(Array{Float64}(delta), Float64(L), Float64(offset)))
npart(f::LinearField) = size(f.delta, 1)

# |k| components for the standard (first-axis-half) rfft layout of an N³ real array
function _kaxes(N::Int, L::Real)
    kf = 2π / L .* [i <= N ÷ 2 ? i : i - N for i in 0:N-1]
    kh = 2π / L .* collect(0:N÷2)
    return kh, kf, kf          # (x: half axis, y, z)
end
function _kmag(N::Int, L::Real)
    kx, ky, kz = _kaxes(N, L)
    return [sqrt(kx[i]^2 + ky[j]^2 + kz[k]^2) for i in eachindex(kx), j in eachindex(ky), k in eachindex(kz)]
end

"""
    linear_field_from_seed(Np, L, pk; seed=1, offset=1.0) -> LinearField

Gaussian δ(x) at D = 1 with power spectrum `pk(k)` (volume units (h⁻¹Mpc)³, k in h/Mpc):
δ̂(k) = ω̂(k) √(P(k)(Np/L)³) for unit-variance real white noise ω (MersenneTwister(seed)); no DC.
"""
function linear_field_from_seed(Np::Int, L::Real, pk; seed::Int=1, offset::Real=1.0)
    w = randn(MersenneTwister(seed), Np, Np, Np)
    km = _kmag(Np, L)
    amp = [k == 0 ? 0.0 : sqrt(pk(k) * (Np / L)^3) for k in km]
    δ = irfft(rfft(w) .* amp, Np)
    return LinearField(δ, Float64(L), Float64(offset))
end

"""
    supergauss_filter(delta; L, k_c, n=4) -> filtered δ

Multiply δ̂(k) by W(k) = exp(−(k/k_c)^n) (`k_c = Inf` → returns `delta` unchanged).
"""
function supergauss_filter(delta::AbstractArray{Float64,3}; L::Real, k_c::Real, n::Real=4.0)
    isinf(k_c) && return delta
    N = size(delta, 1)
    W = exp.(-(_kmag(N, L) ./ k_c) .^ n)
    return irfft(rfft(delta) .* W, N)
end

# ---------------------------------------------------------------------------
# LPT shapes
# ---------------------------------------------------------------------------
"""
    LPTShapes(psi, L, order, k_c, n)

ψ_1..ψ_order (each Np×Np×Np×3), computed from δ filtered with W(k)=exp(−(k/k_c)^n) (k_c=Inf: none).
Displacement Ψ(D) = Σ_n Dⁿ psi[n].
"""
struct LPTShapes
    psi::Vector{Array{Float64,4}}
    L::Float64
    order::Int
    k_c::Float64
    n::Float64
end

"""
    lpt_shapes(f::LinearField; order=3, k_c=Inf, n=4.0) -> LPTShapes

nLPT (DiscoDJNative extension) of the (optionally spectrally filtered) linear field.
"""
function lpt_shapes(f::LinearField; order::Int=3, k_c::Real=Inf, n::Real=4.0)
    hasmethod(nlpt_shapes, Tuple{Array{Float64,3}}) ||
        error("ZoomLPT.nlpt_shapes has no method: `using DiscoDJNative` to load the ZoomLPTDiscoDJExt extension")
    δ = supergauss_filter(f.delta; L=f.L, k_c, n)
    return LPTShapes(nlpt_shapes(δ; L=f.L, order), f.L, order, Float64(k_c), Float64(n))
end

# Σ_n Dⁿ ψ_n on a list of element indices -> 3×m
function _displacement(P::Vector{<:AbstractMatrix}, idx::AbstractVector{Int}, D::Real)
    out = zeros(3, length(idx))
    Dn = 1.0
    for ψ in P
        Dn *= D
        @inbounds for (a, e) in enumerate(idx), c in 1:3
            out[c, a] += Dn * ψ[e, c]
        end
    end
    return out
end
_flat(sh::LPTShapes) = [reshape(p, :, 3) for p in sh.psi]
"Displacement Ψ(D) = Σ Dⁿψ_n of elements `idx` (3×m)."
displacement(sh::LPTShapes, idx::AbstractVector{Int}, D::Real) = _displacement(_flat(sh), idx, D)

# ---------------------------------------------------------------------------
# lattice and zone split
# ---------------------------------------------------------------------------
"3×Np³ Lagrangian lattice q = (i−1+offset/2)h, linear index e = i + Np(j−1) + Np²(k−1), wrapped in [0,L)."
function lattice(Np::Int, L::Real; offset::Real=1.0)
    h = L / Np; q = zeros(3, Np^3); e = 0
    for k in 0:Np-1, j in 0:Np-1, i in 0:Np-1
        e += 1
        q[1, e] = (i + offset / 2) * h; q[2, e] = (j + offset / 2) * h; q[3, e] = (k + offset / 2) * h
    end
    return q
end

"""
    ZoneSplit

Zone split of the Np³ lattice about `q_c` (fields: `q` = lattice unwrapped about q_c (3×Np³),
`s` Lagrangian distances, `idxN/idxS/idxF` element indices, `wS`/`wF` the taper weights aligned with
`idxS`/`idxF`, `V = h³`, `nshift` = integer box shifts (3×Np³) with q = q_lattice + L·nshift).
"""
struct ZoneSplit
    Np::Int
    L::Float64
    h::Float64
    V::Float64
    q_c::Vector{Float64}
    R_N::Float64
    R_S::Float64
    t::Float64
    q::Matrix{Float64}
    nshift::Matrix{Int}
    s::Vector{Float64}
    idxN::Vector{Int}
    idxS::Vector{Int}
    wS::Vector{Float64}
    idxF::Vector{Int}
    wF::Vector{Float64}
end

"""
    zone_split(Np, L; q_c, R_N, R_S, t, offset=1.0) -> ZoneSplit

N: s < R_N.  S: R_N ≤ s < R_S + t/2 with weight `taper_weight(s; R=R_S, t)`.  F: s > R_S − t/2 with
weight `1 − taper_weight`.  Throws unless R_N ≤ R_S − t/2 and R_S + t/2 < L/2.
"""
function zone_split(Np::Int, L::Real; q_c, R_N::Real, R_S::Real, t::Real, offset::Real=1.0)
    R_N <= R_S - t / 2 + 1e-12 || throw(ArgumentError("need R_N ≤ R_S − t/2 (sharp N/S edge inside the S/F taper)"))
    h = L / Np
    ql = lattice(Np, L; offset)
    qc = Float64[q_c[1], q_c[2], q_c[3]]
    nshift = zeros(Int, 3, Np^3); q = similar(ql); s = zeros(Np^3)
    for e in 1:Np^3
        r2 = 0.0
        for c in 1:3
            d = ql[c, e] - qc[c]
            n = -round(Int, d / L)
            nshift[c, e] = n
            q[c, e] = ql[c, e] + n * L
            r2 += (q[c, e] - qc[c])^2
        end
        s[e] = sqrt(r2)
    end
    idxN = findall(<(R_N), s)
    idxS = findall(x -> x >= R_N && x < R_S + t / 2, s)
    wS = [taper_weight(s[e]; R=R_S, t) for e in idxS]
    idxF0 = findall(>(R_S - t / 2), s)
    wF = [1 - taper_weight(s[e]; R=R_S, t) for e in idxF0]
    keep = wF .> 0
    return ZoneSplit(Np, Float64(L), h, h^3, qc, Float64(R_N), Float64(R_S), Float64(t), q, nshift, s,
                     idxN, idxS, wS, idxF0[keep], wF[keep])
end

"Element indices of zone N (the N-body particles of the zoom): `zone_indices(zs)` = `zs.idxN`."
zone_indices(zs::ZoneSplit) = zs.idxN
zone_indices(Np::Int, L::Real; q_c, R_N::Real, offset::Real=1.0) =
    zone_split(Np, L; q_c, R_N, R_S=R_N, t=0.0, offset).idxN

# ---------------------------------------------------------------------------
# initial conditions
# ---------------------------------------------------------------------------
"""
    parent_ics(f::LinearField; a_start, Omega_m, order=2, shapes=nothing) -> (x, p, V)

Parent-run initial conditions for all Np³ particles from the UNFILTERED linear field:
`x = q + Σ_{n≤order} Dⁿψ_n` (3×Np³, NOT wrapped into the box), `p = a³E(a) D′(a) Σ n D^{n−1}ψ_n`
(the `p` of pm.jl, `dx/da = p/(a³E)`), `V = h³` each; D = D(a_start) of the exact flat ΛCDM
growth (`growth_D`), D′ = `growth_dDda`.  Particle order = lattice order (`e = i + Np(j−1) + Np²(k−1)`).
2LPT: ψ_2 carries the −3/7 factor (standard 2LPT with D_2 = −(3/7)D²), time dependence Dⁿ (D-time).
Pass `shapes` (an unfiltered `LPTShapes` of ≥ `order`) to reuse a computation.
"""
function parent_ics(f::LinearField; a_start::Real, Omega_m::Real, order::Int=2, shapes=nothing)
    sh = shapes === nothing ? lpt_shapes(f; order, k_c=Inf) : shapes
    isinf(sh.k_c) || throw(ArgumentError("parent ICs need the unfiltered shapes"))
    sh.order >= order || throw(ArgumentError("shapes have order $(sh.order) < $order"))
    Np = npart(f); Nel = Np^3
    D = growth_D(a_start; Ωm=Omega_m); Dp = growth_dDda(a_start; Ωm=Omega_m)
    q = lattice(Np, f.L; offset=f.offset)
    x = copy(q); p = zeros(3, Nel)
    pref = a_start^3 * pm_E(a_start, Omega_m) * Dp
    for n in 1:order
        P = reshape(sh.psi[n], :, 3)
        for c in 1:3, e in 1:Nel
            x[c, e] += D^n * P[e, c]
            p[c, e] += pref * n * D^(n - 1) * P[e, c]
        end
    end
    return x, p, fill((f.L / Np)^3, Nel)
end

"""
    zone_subset(ics, zs::ZoneSplit) -> (x, p, V, idx)

The zone-N particles of the parent ICs `ics = (x, p, V)` (same `x`, `p`), with `x` shifted by the
integer box vectors that unwrap the lattice about q_c (`x_zoom = x_parent + L·nshift`, so the frame
agrees with `zs.q`, the table's x_c and `ShellData`; n = 0 for most particles → bit-identical).
"""
function zone_subset(ics, zs::ZoneSplit)
    x, p, V = ics
    idx = zs.idxN
    xs = x[:, idx] .+ zs.L .* zs.nshift[:, idx]
    return xs, p[:, idx], V[idx], idx
end

# ---------------------------------------------------------------------------
# setup
# ---------------------------------------------------------------------------
"""
    ZoomSetup

Everything needed to evaluate the far field at any D: zone split, FILTERED shapes (flattened), frame
coefficients and far-field parameters.  Construct with `ZoomSetup(f::LinearField; q_c, R_N, w=…, …)`.
"""
struct ZoomSetup
    L::Float64
    Np::Int
    h::Float64
    zs::ZoneSplit
    shapes::LPTShapes
    P::Vector{Matrix{Float64}}        # flattened (Np³×3) shapes
    mean_psi::Matrix{Float64}         # 3×order: V-mean of ψ_n over zone N (filtered)
    l_max::Int
    R_out::Float64
    t_out::Float64
    R_proj::Float64                   # 0 → chosen per D
    mesh_factor::Real                 # remainder mesh M = round(Int, mesh_factor·Np) (Int ≥ 1; non-integers allowed)
    deconv::Bool
    assign_order::Int                 # 2 CIC, 3 TSC, 4 PCS
    image_correction::Bool
    image_mesh::Int                   # coarse mesh size of the image correction
    inner_idx::Vector{Int}            # indices into zs.idxF (positions of weight>0 inner elements)
    inner_w::Vector{Float64}          # V-free weights (1−W_S)·T_out
    rem_idx::Vector{Int}
    rem_w::Vector{Float64}            # (1−W_S)(1−T_out)
end

# ---------------------------------------------------------------------------
# automatic shell width (T2a-auto, ADR-0007 "T2a parent results ... declared variant")
# ---------------------------------------------------------------------------
"""
    auto_shell_width(zs, P, mp; rho=0.7, Drange=(0.02,1.0), nD=49, cap=0.35L, s_scan=cap+t, step=h/4) -> NamedTuple

Smallest zone-S outer radius `R_S ≥ zs.R_S` (the starting value; in multiples of `step` above it) such that, at every D of a
uniform grid of `nD` values in `Drange`, `R_valid(D) ≥ max_N |x − x_c|(D) / rho`.  Here `x(D) = q + Σ Dⁿψₙ` is the (filtered)
LPT position of the lattice elements (shapes `P`, zone-N means `mp`, as in `ZoomSetup`), `max_N` runs over the zone-N elements,
and `R_valid(D)` is `min |x − x_c|` over the zone-F elements of weight `1 − W_S > 1e-3`, exactly as `far_field_core` defines it.
An element `j ∉ N` is *bad* if `|x_j − x_c|(D) < max_N|x − x_c|(D)/rho` for some grid D; R_S is the smallest value for which no bad
element has F weight > 1e-3 (the taper is solved exactly).  `R_S` is capped at `cap − t/2` (default `cap = 0.35 L`, so that
R_S + t/2 ≤ 0.35 L); `capped` reports whether the cap binds.  Only elements with s ≤ `s_scan` are examined.
Returns `(R_S, w, capped, R_S_uncapped, s_bad, rN, Rneed, Dg, ratio_min)`; `ratio_min` = min_D R_valid(D)/max_N|x−x_c|(D) for the
returned R_S over the scanned elements (≥ 1/rho unless capped).
"""
function _auto_shell_width(zs::ZoneSplit, P::Vector{<:AbstractMatrix}, mp::AbstractMatrix; rho::Real=0.7,
                          Drange=(0.02, 1.0), nD::Int=49, cap::Real=0.35 * zs.L, s_scan::Real=cap + zs.t, step::Real=zs.h / 4)
    t = zs.t; R_N = zs.R_N; order = size(mp, 2)
    Dg = collect(range(Drange[1], Drange[2]; length=nD))
    idxN = zs.idxN
    scan = findall(s -> s >= R_N && s <= s_scan, zs.s)
    # relative position of element e at D: (q−q_c) + Σ Dⁿψₙ − Σ Dⁿ mₙ  (= x_e(D) − x_c(D))
    function relpos!(out, idx, D)
        pw = ntuple(n -> D^n, order)
        @inbounds for (a, e) in enumerate(idx), c in 1:3
            v = zs.q[c, e] - zs.q_c[c]
            for n in 1:order
                v += pw[n] * (P[n][e, c] - mp[c, n])
            end
            out[c, a] = v
        end
        return out
    end
    function pfor(f, n)
        nxt = Threads.Atomic{Int}(1)
        ws = [Threads.@spawn begin
                  while (k = Threads.atomic_add!(nxt, 1)) <= n
                      f(k)
                  end
              end for _ in 1:Threads.nthreads()]
        foreach(wait, ws)
    end
    rN = zeros(nD)
    pfor(nD) do k
        buf = Matrix{Float64}(undef, 3, length(idxN)); relpos!(buf, idxN, Dg[k])
        rN[k] = sqrt(maximum(sum(abs2, buf; dims=1)))
    end
    Rneed = rN ./ rho
    ns = length(scan); bad = fill(false, ns)  # Vector{Bool}: threads write distinct elements
    nch = max(1, cld(ns, 20000)); chunk = cld(ns, nch)
    pfor(nch) do ci
        rng = ((ci - 1) * chunk + 1):min(ns, ci * chunk)
        isempty(rng) && return
        buf = Matrix{Float64}(undef, 3, length(rng)); idx = scan[rng]
        for k in 1:nD
            relpos!(buf, idx, Dg[k])
            for (a, j) in enumerate(rng)
                buf[1, a]^2 + buf[2, a]^2 + buf[3, a]^2 < Rneed[k]^2 && (bad[j] = true)
            end
        end
    end
    s_bad = any(bad) ? maximum(zs.s[scan[bad]]) : -Inf
    R0 = zs.R_S
    # smallest R with W_S(s_bad; R, t) ≥ 1 − 1e-3 (the element is then not in zone F)
    Rneeded = R0
    if isfinite(s_bad)
        lo, hi = s_bad - t, s_bad + t
        for _ in 1:80
            mid = (lo + hi) / 2
            taper_weight(s_bad; R=mid, t=t) >= 1 - 1e-3 ? (hi = mid) : (lo = mid)
        end
        Rneeded = max(R0, hi)
    end
    Ru = R0 + ceil((Rneeded - R0) / step - 1e-9) * step
    Rcap = cap - t / 2
    capped = Ru > Rcap
    RS = capped ? max(R0, Rcap) : Ru
    # diagnostic: ratio_min for the returned R_S (F elements = weight 1 − W_S > 1e-3 among the scanned ones)
    Fidx = [e for e in scan if 1 - taper_weight(zs.s[e]; R=RS, t=t) > 1e-3]
    ratio = Inf
    if !isempty(Fidx)
        rmin = fill(Inf, nD)
        pfor(nD) do k
            buf = Matrix{Float64}(undef, 3, length(Fidx)); relpos!(buf, Fidx, Dg[k])
            rmin[k] = sqrt(minimum(sum(abs2, buf; dims=1)))
        end
        ratio = minimum(rmin ./ rN)
    end
    return (; R_S=RS, w=RS - R_N, capped, R_S_uncapped=Ru, s_bad, rN, Rneed, Dg, ratio_min=ratio)
end

"""
    auto_shell_width(f::LinearField; q_c, R_N, w0, t=4h, order=3, k_c=Inf, n=4.0, shapes=nothing, rho=0.7,
                     Drange=(0.02, 1.0), cap=0.35) -> NamedTuple

Stand-alone form of the `auto_shell_width=true` option of `ZoomSetup` (same algorithm, see `_auto_shell_width`): starting from
`w0` (zone-S width, `R_S = R_N + w0`) grow `R_S` until `R_valid(D) ≥ max_N|x−x_c|(D)/rho` for all D in `Drange` with the filtered LPT of
`f`; `cap` is a fraction of L (R_S + t/2 ≤ cap·L).  Returns `(R_S, w, capped, R_S_uncapped, s_bad, rN, Rneed, Dg, ratio_min)`.
"""
function auto_shell_width(f::LinearField; q_c, R_N::Real, w0::Real, t=nothing, order::Int=3, k_c::Real=Inf, n::Real=4.0,
                          shapes=nothing, rho::Real=0.7, Drange=(0.02, 1.0), cap::Real=0.35, kw...)
    Np = npart(f); L = f.L; h = L / Np
    tt = t === nothing ? 4h : Float64(t)
    zs = zone_split(Np, L; q_c, R_N, R_S=R_N + w0, t=tt, offset=f.offset)
    sh = shapes === nothing ? lpt_shapes(f; order, k_c, n) : shapes
    P = _flat(sh); mp = zeros(3, order)
    for nn in 1:order, c in 1:3
        mp[c, nn] = sum(@view P[nn][zs.idxN, c]) / length(zs.idxN)
    end
    return _auto_shell_width(zs, P, mp; rho, Drange, cap=cap * L, kw...)
end

"""
    ZoomSetup(f::LinearField; q_c, R_N, w=nothing, R_S=nothing, t=4h, order=3, k_c=Inf, n=4.0,
              l_max=24, R_out=0.4L, t_out=0.05L, R_proj=0.0, mesh_factor=3, deconv=false,
              image_correction=true, shapes=nothing)

`R_S = R_N + w` (give either).  `shapes` may supply precomputed FILTERED shapes (same `order`,
`k_c`, `n`).  `R_proj = 0` selects a D-independent R_proj = min(½(R_S+R_zero), R_zero − ¼(R_zero−R_N)), i.e. inside the radius inside which the
remainder source vanishes (`info.R_zero`, estimated at D = 0.5 and 1).
"""
function ZoomSetup(f::LinearField; q_c, R_N::Real, w=nothing, R_S=nothing, t=nothing, order::Int=3,
                   k_c::Real=Inf, n::Real=4.0, l_max::Int=24, R_out=nothing, t_out=nothing,
                   R_proj::Real=0.0, mesh_factor::Real=3, deconv::Bool=false,
                   assign::Symbol=:pcs, image_correction::Bool=true, image_mesh::Int=48, shapes=nothing,
                   auto_shell_width::Bool=false, auto_rho::Real=0.7, auto_Drange=(0.02, 1.0), auto_cap::Real=0.35)
    Np = npart(f); L = f.L; h = L / Np
    RS = R_S === nothing ? (w === nothing ? throw(ArgumentError("give w or R_S")) : R_N + w) : Float64(R_S)
    tt = t === nothing ? 4h : Float64(t)
    Ro = R_out === nothing ? 0.4L : Float64(R_out)
    to = t_out === nothing ? 0.05L : Float64(t_out)
    RS + tt / 2 < Ro - to / 2 || @warn "R_out − t_out/2 ≤ R_S + t/2: the inner part is empty/thin" RS tt Ro to
    Ro + to / 2 < L / 2 || throw(ArgumentError("R_out + t_out/2 must be < L/2 (profile ball must fit the box)"))
    (f.offset == 1.0 && mesh_factor isa Integer && iseven(mesh_factor)) &&
        @warn "mesh_factor is even with the cell-centred lattice: the elements sit exactly on mesh nodes and the assignment comb gives l = 4, 6, 8 errors (~1e-3 of rms g_N); use an odd mesh_factor (default 3)" mesh_factor
    zs = zone_split(Np, L; q_c, R_N, R_S=RS, t=tt, offset=f.offset)
    sh = shapes === nothing ? lpt_shapes(f; order, k_c, n) : shapes
    P = _flat(sh)
    mp = zeros(3, order)
    for nn in 1:order, c in 1:3
        mp[c, nn] = sum(@view P[nn][zs.idxN, c]) / length(zs.idxN)
    end
    if auto_shell_width
        # T2a-auto: grow R_S from its starting value until R_valid(D) ≥ max_N|x−x_c|(D)/auto_rho at all D (see `auto_shell_width`)
        res = _auto_shell_width(zs, P, mp; rho=auto_rho, Drange=auto_Drange, cap=auto_cap * L)
        res.capped && @warn "auto_shell_width: the cap R_S + t/2 ≤ $(auto_cap) L binds" R_S_uncapped = res.R_S_uncapped R_S = res.R_S
        if res.R_S != zs.R_S
            RS = res.R_S
            zs = zone_split(Np, L; q_c, R_N, R_S=RS, t=tt, offset=f.offset)
            RS + tt / 2 < Ro - to / 2 || @warn "R_out − t_out/2 ≤ R_S + t/2 after auto_shell_width" RS tt Ro to
        end
    end
    sF = zs.s[zs.idxF]
    Tout = [taper_weight(s; R=Ro, t=to) for s in sF]
    win = zs.wF .* Tout; wrm = zs.wF .* (1 .- Tout)
    ii = findall(>(0), win); ir = findall(>(0), wrm)
    Rp = Float64(R_proj)
    if Rp <= 0
        # D-independent projection radius (keeps a_lm(D) smooth for the Chebyshev table):
        # ½(R_S + R_zero), R_zero = min(R_out − t_out/2, min remainder |x_j − x_c| over D ∈ {0.5, 1}) − √3 (order/2) h_mesh
        rmin = Ro - to / 2
        for Dt in (0.5, 1.0)
            Ψt = _displacement(P, zs.idxF[ir], Dt)
            shiftt = sum(mp[:, n] .* Dt^n for n in 1:size(mp, 2))
            Xt = zs.q[:, zs.idxF[ir]] .- zs.q_c .+ Ψt .- shiftt
            rmin = min(rmin, minimum(sqrt.(sum(abs2, Xt; dims=1)); init=Inf))
        end
        Rz = rmin - sqrt(3.0) * (_assign_order(assign) / 2) * h / mesh_factor
        Rp = min(0.5 * (zs.R_S + Rz), Rz - 0.25 * (Rz - zs.R_N))
    end
    return ZoomSetup(L, Np, h, zs, sh, P, mp, l_max, Ro, to, Rp, mesh_factor, deconv,
                     _assign_order(assign), image_correction, image_mesh, ii, win[ii], ir, wrm[ir])
end

# ---------------------------------------------------------------------------
# frame
# ---------------------------------------------------------------------------
"""
    frame_center(S::ZoomSetup, D) -> (x_c, dx_c/dD, d²x_c/dD²)   (3-vectors)

x_c(D) = q_c + Σ_n Dⁿ m_n, m_n the V-weighted zone-N mean of the filtered ψ_n (all elements of N have
equal V, so the plain mean).
"""
function frame_center(S::ZoomSetup, D::Real)
    xc = copy(S.zs.q_c); d1 = zeros(3); d2 = zeros(3)
    for n in 1:size(S.mean_psi, 2), c in 1:3
        m = S.mean_psi[c, n]
        xc[c] += D^n * m
        d1[c] += n * D^(n - 1) * m
        d2[c] += n > 1 ? n * (n - 1) * D^(n - 2) * m : 0.0
    end
    return xc, d1, d2
end

# ---------------------------------------------------------------------------
# mesh pieces
# ---------------------------------------------------------------------------
# Mass assignment onto an M³ node mesh (nodes at (i−1)·hm), periodic.  `order` = 2 (CIC, C⁰),
# 3 (TSC, C¹), 4 (PCS = cubic B-spline, C²).  Returns the density in units of the mean
# (weight V/hm³ per element).  Stencils: first node index and the weights.
@inline _stencil(::Val{2}, u) = (i = floor(Int, u); f = u - i; (i, (1 - f, f)))
@inline function _stencil(::Val{3}, u)
    j = round(Int, u); d = u - j
    return (j - 1, (0.5 * (0.5 - d)^2, 0.75 - d^2, 0.5 * (0.5 + d)^2))
end
@inline function _stencil(::Val{4}, u)
    i = floor(Int, u); f = u - i
    return (i - 1, ((1 - f)^3 / 6, (4 - 6f^2 + 3f^3) / 6, (1 + 3f + 3f^2 - 3f^3) / 6, f^3 / 6))
end
function _assign_periodic(X::AbstractMatrix, w::AbstractVector, L::Real, M::Int, V::Real, order::Int=2)
    order in (2, 3, 4) || throw(ArgumentError("assignment order must be 2 (CIC), 3 (TSC) or 4 (PCS)"))
    return _assign_val(X, w, L, M, V, Val(order))
end
function _assign_val(X, w, L, M, V, ::Val{P}) where {P}
    hm = L / M; ihm = 1 / hm; rho = zeros(M, M, M); fac = V / hm^3
    @inbounds for e in axes(X, 2)
        i1, w1 = _stencil(Val(P), X[1, e] * ihm)
        i2, w2 = _stencil(Val(P), X[2, e] * ihm)
        i3, w3 = _stencil(Val(P), X[3, e] * ihm)
        ww = w[e] * fac
        for c in 1:P
            k = mod(i3 + c - 1, M) + 1; wc = ww * w3[c]
            for b in 1:P
                j = mod(i2 + b - 1, M) + 1; wb = wc * w2[b]
                for a in 1:P
                    rho[mod(i1 + a - 1, M)+1, j, k] += wb * w1[a]
                end
            end
        end
    end
    return rho
end
_cic_periodic(X, w, L, M, V) = _assign_periodic(X, w, L, M, V, 2)
_assign_order(sym::Symbol) = sym === :cic ? 2 : sym === :tsc ? 3 : sym === :pcs ? 4 :
    throw(ArgumentError("assign must be :cic, :tsc or :pcs"))

# B-spline assignment kernels K_P(u) (unit mesh spacing; ∫K = 1), P = 2, 3, 4
@inline function _bspline(u, ::Val{P}) where {P}
    a = abs(u)
    P == 2 && return a < 1 ? 1 - a : 0.0
    P == 3 && return a < 0.5 ? 0.75 - a * a : a < 1.5 ? 0.5 * (1.5 - a)^2 : 0.0
    return a < 1 ? (4 - 6a * a + 3a^3) / 6 : a < 2 ? (2 - a)^3 / 6 : 0.0
end

"""
    _profile_smooth(M, Lbox, c, pf, tapers, order; sub=2) -> M³ array

K_P * pf sampled on the nodes (i−1)·Lbox/M of an M³ mesh, where `pf(r)` is the radial profile about `c`
(minimum image in the box) and K_P is the SAME separable B-spline used to assign the elements.  Subtracting this
instead of the point-sampled profile makes the (cubic-anisotropic) assignment smoothing cancel between elements and
profile; with the point-sampled profile the D → 0 residual was an l = 4, 8 floor.  Only nodes within
`tapers`' layers (list of (R, t)) are convolved (midpoint rule, `sub` samples per mesh cell and axis); the rest is
`pf` itself (locally constant).
"""
function _profile_smooth(M::Int, Lbox::Real, c, pf, tapers, order::Int; sub::Int=2)
    hm = Lbox / M; P = order; hw = P / 2
    ns = P * sub
    u = [-hw + (m - 0.5) / sub for m in 1:ns]
    wk = [_bspline(x, Val(P)) / sub for x in u]
    wk3(a, b, d) = wk[a] * wk[b] * wk[d]
    prof = zeros(M, M, M)
    pad = sqrt(3.0) * hw * hm
    Threads.@threads for k in 1:M
        z = (k - 1) * hm
        for j in 1:M, i in 1:M
            x = (i - 1) * hm; y = (j - 1) * hm
            d1 = x - c[1]; d1 -= Lbox * round(d1 / Lbox)
            d2 = y - c[2]; d2 -= Lbox * round(d2 / Lbox)
            d3 = z - c[3]; d3 -= Lbox * round(d3 / Lbox)
            r = sqrt(d1^2 + d2^2 + d3^2)
            near = false
            for (R, t) in tapers
                abs(r - R) < t / 2 + pad && (near = true; break)
            end
            if !near
                prof[i, j, k] = pf(r)
            else
                acc = 0.0
                for c3 in 1:ns
                    e3 = d3 + u[c3] * hm
                    for c2 in 1:ns
                        e2 = d2 + u[c2] * hm; w23 = wk[c2] * wk[c3]
                        for c1 in 1:ns
                            e1 = d1 + u[c1] * hm
                            acc += w23 * wk[c1] * pf(sqrt(e1 * e1 + e2 * e2 + e3 * e3))
                        end
                    end
                end
                prof[i, j, k] = acc
            end
        end
    end
    return prof
end

# radial remainder profile (1 − W_S(r))(1 − T_out(r)) about xc (assignment-smoothed)
_rem_profile(r, R_out, t_out, R_S, t) = (1 - taper_weight(r; R=R_out, t=t_out)) * (1 - taper_weight(r; R=R_S, t))
_inner_profile(r, R_out, t_out, R_S, t) = taper_weight(r; R=R_out, t=t_out) * (1 - taper_weight(r; R=R_S, t))
function _profile_mesh(M::Int, L::Real, xc, R_out::Real, t_out::Real; R_S::Real, t::Real, order::Int=4)
    return _profile_smooth(M, L, xc, r -> _rem_profile(r, R_out, t_out, R_S, t), ((R_out, t_out), (R_S, t)), order)
end

# periodic Poisson ∇²Φ = src (continuous −1/k², k=0 dropped); optional CIC deconvolution of
# the part of the source flagged by `rho_hat_scale` (applied to ρ̂ only)
function _poisson_periodic(rho::Array{Float64,3}, prof::Array{Float64,3}, L::Real; deconv::Bool, order::Int=2)
    M = size(rho, 1); hm = L / M
    rh = rfft(rho)
    kx, ky, kz = _kaxes(M, L)
    ph = rfft(prof)
    out = similar(rh)
    @inbounds for k in eachindex(kz), j in eachindex(ky), i in eachindex(kx)
        k2 = kx[i]^2 + ky[j]^2 + kz[k]^2
        if k2 == 0
            out[i, j, k] = 0
        else
            wc = 1.0
            if deconv
                sx = kx[i] * hm / 2; sy = ky[j] * hm / 2; sz = kz[k] * hm / 2
                wc = (sx == 0 ? 1.0 : (sin(sx) / sx)^order) * (sy == 0 ? 1.0 : (sin(sy) / sy)^order) *
                     (sz == 0 ? 1.0 : (sin(sz) / sz)^order)
            end
            out[i, j, k] = -(rh[i, j, k] - ph[i, j, k]) / (wc * k2)
        end
    end
    return irfft(out, M)
end

# 6-point Lagrange weights for nodes −2..3 at fractional position t ∈ [0,1)
@inline function _lag6(t)
    xs = (-2.0, -1.0, 0.0, 1.0, 2.0, 3.0)
    w = ntuple(6) do a
        v = 1.0
        for b in 1:6
            b == a && continue
            v *= (t - xs[b]) / (xs[a] - xs[b])
        end
        v
    end
    return w
end

# periodic 6-point Lagrange interpolation of the node-mesh field Φ at absolute positions X (3×m)
function _interp6(Φ::Array{Float64,3}, X::AbstractMatrix, L::Real)
    M = size(Φ, 1); ih = M / L; out = zeros(size(X, 2))
    @inbounds for e in axes(X, 2)
        u1 = X[1, e] * ih; u2 = X[2, e] * ih; u3 = X[3, e] * ih
        i1 = floor(Int, u1); i2 = floor(Int, u2); i3 = floor(Int, u3)
        w1 = _lag6(u1 - i1); w2 = _lag6(u2 - i2); w3 = _lag6(u3 - i3)
        s = 0.0
        for c in 1:6
            k = mod(i3 + c - 3, M) + 1
            for b in 1:6
                j = mod(i2 + b - 3, M) + 1
                t = 0.0
                for a in 1:6
                    t += w1[a] * Φ[mod(i1 + a - 3, M)+1, j, k]
                end
                s += w3[c] * w2[b] * t
            end
        end
        out[e] = s
    end
    return out
end

# ---------------------------------------------------------------------------
# far field
# ---------------------------------------------------------------------------
"""
    far_field(S::ZoomSetup, D) -> (alm, R_valid, info)

Interior coefficients a_lm(D) (length (l_max+1)², real Racah basis, expansion centre x_c(D)) of the
potential of (zone-F elements − their uniform profile), plus R_valid(D) = min |x_j − x_c| over F
elements with weight > 1e-3.  `info` (NamedTuple): `R_zero` (radius inside which the remainder source
vanishes), `R_proj`, `a_direct`, `a_rem`, `a_img` (the three contributions).
"""
function far_field(S::ZoomSetup, D::Real; lattice::Bool=false)
    zs = S.zs
    xc, _, _ = frame_center(S, D)
    shift = xc .- zs.q_c                               # x_c − q_c
    Ψ = _displacement(S.P, zs.idxF, D)
    Xrel = zs.q[:, zs.idxF] .- zs.q_c .+ Ψ .- shift    # x_j − x_c (unwrapped frame)
    lattice && (Xrel = zs.q[:, zs.idxF] .- zs.q_c)       # P6b: the unperturbed lattice (Ψ = 0) at the same frame position x_c(D) (same mesh alignment)
    return far_field_core(S, Xrel, xc)
end
"far field of the unperturbed lattice (Ψ = 0) at the frame position x_c(D) of `far_field(S, D)` (ADR-0008 P6b)"
far_field_lattice(S::ZoomSetup, D::Real) = far_field(S, D; lattice=true)

"""
    far_field_core(S, Xrel, xc) -> (alm, R_valid, info)

The far-field evaluation for GIVEN positions of the zone-F elements `Xrel[:, e]` = x_e − x_c (unwrapped about
the centre, e indexing `S.zs.idxF`) and expansion centre `xc`.  `S` is a `ZoomSetup` or any object with the
properties `zs, L, l_max, R_out, t_out, R_proj, mesh_factor, deconv, assign_order, image_correction, image_mesh,
inner_idx, inner_w, rem_idx, rem_w, Np`.  Used by `far_field` (LPT positions) and by the oracle zoom (parent
N-body positions).
"""
# `profile_norm` property (nested sources): normalise the analytic profile to the discrete weight sum; ZoomSetup has none (unchanged behaviour)
_profile_norm(S) = hasproperty(S, :profile_norm) ? S.profile_norm : false

function far_field_core(S, Xrel::AbstractMatrix, xc::AbstractVector)
    zs = S.zs; L = S.L; V = zs.V
    # R_valid
    Rv = Inf
    for e in axes(Xrel, 2)
        zs.wF[e] > 1e-3 || continue
        Rv = min(Rv, sqrt(Xrel[1, e]^2 + Xrel[2, e]^2 + Xrel[3, e]^2))
    end
    # (i) inner part: exact direct interior multipoles
    a_dir = isempty(S.inner_idx) ? zeros(nlm(S.l_max)) :
            interior_coeffs(Xrel[:, S.inner_idx], V .* S.inner_w; lmax=S.l_max)
    # (ii) periodic remainder on the mesh
    M = round(Int, S.mesh_factor * S.Np); hm = L / M
    Xr = Xrel[:, S.rem_idx]
    rmin = Inf
    for e in axes(Xr, 2)
        rmin = min(rmin, sqrt(Xr[1, e]^2 + Xr[2, e]^2 + Xr[3, e]^2))
    end
    R_zero = min(S.R_out - S.t_out / 2, rmin) - sqrt(3.0) * (S.assign_order / 2) * hm
    R_proj = S.R_proj
    R_proj < R_zero || error("R_proj = $R_proj must be < R_zero = $R_zero")
    nθ = 2S.l_max + 2; nφ = 4S.l_max + 4
    Xs, _ = sphere_quadrature(R_proj, nθ, nφ)
    Xabs = Xs .+ xc
    Xabs .-= L .* floor.(Xabs ./ L)
    rho = _assign_periodic(mod.(Xr .+ xc, L), S.rem_w, L, M, V, S.assign_order)
    prof = _profile_mesh(M, L, xc, S.R_out, S.t_out; R_S=zs.R_S, t=zs.t, order=S.assign_order)
    _profile_norm(S) && (prof .*= sum(rho) / sum(prof))      # ADR-0007 production rule: analytic profile normalised to the discrete weight sum
    Φ = _poisson_periodic(rho, prof, L; deconv=S.deconv, order=S.assign_order)
    vals = _interp6(Φ, Xabs, L)
    a_rem = project_sphere(reshape(vals, nθ, nφ), R_proj; lmax=S.l_max)
    a_img = zeros(nlm(S.l_max))
    if S.image_correction && !isempty(S.inner_idx)
        a_img = _image_correction(S, Xrel, xc, Xs, R_proj, nθ, nφ)
    end
    alm = a_dir .+ a_rem .+ a_img
    return alm, Rv, (; R_zero, R_proj, a_direct=a_dir, a_rem, a_img, rmin_rem=rmin)
end

# WP-K (l = 1 fix).  Φ_per,3L is used as a stand-in for the isolated potential of the compact set (the direct sum is isolated).  The k = 0-dropped
# (tin-foil) 3L-periodic potential of a set with dipole p about the (spherical-profile) centre carries the uniform field p/(3 (3L)³) that the
# isolated potential does not have; Φ_per,L − Φ_per,3L therefore had a spurious uniform field −p/(3(3L)³) (2.7e-3 g_N in the wide-annulus
# T2a-like geometry, verified against Ewald and a brute-force PM).  Remove it: a_{1,m} += c_m (g = −∇Φ, R_{1,−1,0,1} = y, z, x).
const IMAGE_DIPOLE_FIX = Ref(true)
function _add_image_dipole!(a::AbstractVector, p::AbstractVector, L::Real)
    c = p ./ (3 * (3L)^3)
    a[lm_index(1, -1)] += c[2]; a[lm_index(1, 0)] += c[3]; a[lm_index(1, 1)] += c[1]
    return a
end

function _image_correction(S, Xrel, xc, Xs, R_proj, nθ, nφ)
    L = S.L; V = S.zs.V
    M = S.image_mesh; hm = L / M; M3 = 3M
    X3 = Xrel[:, S.inner_idx] .+ xc .+ L                 # absolute position + L, in the [0,3L) box
    rho = _assign_periodic(X3, S.inner_w, 3L, M3, V, S.assign_order)
    c3 = xc .+ L
    prof = _profile_smooth(M3, 3L, c3, r -> _inner_profile(r, S.R_out, S.t_out, S.zs.R_S, S.zs.t),
                           ((S.R_out, S.t_out), (S.zs.R_S, S.zs.t)), S.assign_order)
    _profile_norm(S) && (prof .*= sum(rho) / sum(prof))
    Φ3 = _poisson_periodic(rho, prof, 3L; deconv=false, order=S.assign_order)
    rhoL = zeros(M, M, M); profL = zeros(M, M, M)
    for k in 1:M3, j in 1:M3, i in 1:M3
        rhoL[mod1(i, M), mod1(j, M), mod1(k, M)] += rho[i, j, k]
        profL[mod1(i, M), mod1(j, M), mod1(k, M)] += prof[i, j, k]
    end
    ΦL = _poisson_periodic(rhoL, profL, L; deconv=false, order=S.assign_order)
    Xa = Xs .+ xc
    v3 = _interp6(Φ3, Xa .+ L, 3L)
    vL = _interp6(ΦL, Xa .- L .* floor.(Xa ./ L), L)
    a = project_sphere(reshape(vL .- v3, nθ, nφ), R_proj; lmax=S.l_max)
    IMAGE_DIPOLE_FIX[] && _add_image_dipole!(a, Xrel[:, S.inner_idx] * (V .* S.inner_w), L)
    return a
end

# ---------------------------------------------------------------------------
# table assembly
# ---------------------------------------------------------------------------
# ln a(D) for flat ΛCDM by bisection on the exact growth factor (monotone)
function _lna_of_D(D::Real, Ωm::Real)
    lo, hi = log(1e-4), 0.0
    D >= 1 && return 0.0
    for _ in 1:60
        mid = (lo + hi) / 2
        growth_D(exp(mid); Ωm) < D ? (lo = mid) : (hi = mid)
    end
    return (lo + hi) / 2
end

"""
    generate_table(S::ZoomSetup; N_t=16, Drange=(0.02, 1.0), Omega_m=0.31, store_inside=false,
                   cosmology=Dict(), provenance=Dict()) -> ZoomTable
    generate_table(f::LinearField; q_c, R_N, w, ..., N_t, Drange, Omega_m, ...)

`device = :cpu` (default, Float64, unchanged) or `device = :gpu` (WP-K; Float32 CUDA, needs `using CUDA`): the far-field loop runs on the
device — direct interior sum, PCS remainder + profile + CUFFT Poisson, image correction, same algorithm and same table as the CPU path
(agreement ≤ 2e-5 rms g_N, see `reports/zoomlpt/T0_generator_gpu.md`).  `mesh` (GPU only) is the remainder-mesh size: `:auto` (default, the
margin rule `(R_zero − R_proj)/hm ≥ 8`, no node-aligned M), `:cpu` (M = mesh_factor·Np as on the CPU), or an Int M.  With `lean = true`
(LinearField method, GPU only) the LPT shapes (DiscoDJNative CUDA, Float32), the zone split and the far field are all computed on the device
without O(Np³) host arrays; this is the path for Np = 512.

Evaluate `far_field` and the frame at the `N_t` Chebyshev–Lobatto nodes of `Drange` (D-time, ADR D-time)
and assemble the `ZoomTable`: `/shell` = zone-S elements (V·W_S, filtered ψ_1..ψ_order; ψ_2 = 0 for
order 1), optional `/inside_lpt` = zone-N elements, frame arrays (`frame_accel` = d²x_c/dD²), etc.
Extra `criterion` attributes record R_out, t_out, l_max, mesh/image settings and `dQ_F` = Σ_F V w_F − (L³ − Q_b),
the lattice-vs-analytic mass mismatch whose uniform-background field (dQ_F x/(3L³), linear, non-harmonic) is
deliberately NOT in the table (it cancels against the equal and opposite N∪S term, which the isolated zoom solve also omits).
"""
function generate_table(S::ZoomSetup; N_t::Int=16, Drange=(0.02, 1.0), Omega_m::Real=0.31,
                        store_inside::Bool=false, cosmology=Dict{String,Any}(), provenance=Dict{String,Any}(),
                        device::Symbol=:cpu, mesh=:auto, lattice_subtract::Bool=true)
    zs = S.zs; Dn = table_nodes(Drange[1], Drange[2], N_t)
    alm = zeros(nlm(S.l_max), N_t); Rv = zeros(N_t); alm_lat = nothing
    xc = zeros(3, N_t); d1 = zeros(3, N_t); d2 = zeros(3, N_t); lna = zeros(N_t)
    mesh_used = 0
    if device === :gpu
        hasmethod(gpu_far_fields, Tuple{ZoomSetup,Vector{Float64}}) ||
            error("ZoomLPT.gpu_far_fields has no method: `using CUDA` to load the ZoomLPTCUDAExt extension")
        # P6b: at every node the unperturbed lattice (Ψ = 0, same elements/weights/taper, same frame position on the same mesh) is evaluated and subtracted
        alm, Rv, ginfo = gpu_far_fields(S, Dn; mesh, lattice=lattice_subtract)
        mesh_used = ginfo.M
        lattice_subtract && (alm_lat = ginfo.alm_lattice)
        for (k, D) in enumerate(Dn)
            xc[:, k], d1[:, k], d2[:, k] = frame_center(S, D)
            lna[k] = _lna_of_D(D, Omega_m)
        end
    elseif device === :cpu
        for (k, D) in enumerate(Dn)
            a, r, _ = far_field(S, D)
            alm[:, k] = a; Rv[k] = r
            xc[:, k], d1[:, k], d2[:, k] = frame_center(S, D)
            lna[k] = _lna_of_D(D, Omega_m)
        end
        if lattice_subtract
            alm_lat = zeros(nlm(S.l_max), N_t)
            for (k, D) in enumerate(Dn); alm_lat[:, k] = far_field_lattice(S, D)[1]; end
        end
    else
        throw(ArgumentError("device must be :cpu or :gpu"))
    end
    alm_lat === nothing || (alm = alm .- alm_lat)
    order = S.shapes.order
    function shell(idx, V)
        P = S.P
        ShellData(zs.q[:, idx], V, collect(P[1][idx, :]'),
                  order >= 2 ? collect(P[2][idx, :]') : zeros(3, length(idx)),
                  [collect(P[n][idx, :]') for n in 3:order])
    end
    sh = shell(zs.idxS, zs.V .* zs.wS)
    inside = store_inside ? shell(zs.idxN, fill(zs.V, length(zs.idxN))) : nothing
    cosmo = Dict{String,Any}("Omega_m" => Float64(Omega_m), "boxsize" => S.L, "Np" => S.Np)
    merge!(cosmo, Dict{String,Any}(string(k) => v for (k, v) in cosmology))
    prov = Dict{String,Any}("generator" => "ZoomLPT.generate_table (WP-D)", "lpt" => "DiscoDJNative nLPT, D-time")
    merge!(prov, Dict{String,Any}(string(k) => v for (k, v) in provenance))
    Qb = 4π * TaperProfile(zs.R_S, zs.t).Q
    crit = Dict{String,Any}("dQ_F" => sum(zs.V .* zs.wF) - (S.L^3 - Qb), "R_out" => S.R_out, "t_out" => S.t_out, "l_max" => S.l_max,
                            "mesh_factor" => S.mesh_factor, "image_correction" => Int(S.image_correction),
                            "deconv" => Int(S.deconv), "assign_order" => S.assign_order, "R_proj_fixed" => S.R_proj)
    if device === :gpu
        crit["mesh_factor"] = mesh_used / S.Np; crit["mesh_M"] = mesh_used; crit["device"] = "gpu"
        prov["generator"] = "ZoomLPT.generate_table (WP-D) on the GPU (WP-K, Float32)"
    end
    return ZoomTable(; cosmology=cosmo, provenance=prov, q_c=zs.q_c, R_N=zs.R_N, R_S=zs.R_S, criterion=crit,
                     taper_t=zs.t, filter_kind="supergauss", filter_n=S.shapes.n, filter_kc=S.shapes.k_c,
                     lpt_order=order, level_offsets=[0], level_sizes=[length(zs.idxS)], level_dx=[zs.h],
                     D=Dn, lna=lna, interp="chebyshev", time_var="D", domain=[Drange[1], Drange[2]],
                     x_c=xc, dx_c_dD=d1, frame_accel=d2, alm=alm, alm_lattice=alm_lat, l_max=S.l_max, R_valid=Rv,
                     shell=sh, inside_lpt=inside)
end

function generate_table(f::LinearField; N_t::Int=16, Drange=(0.02, 1.0), Omega_m::Real=0.31,
                        store_inside::Bool=false, cosmology=Dict{String,Any}(), provenance=Dict{String,Any}(),
                        device::Symbol=:cpu, mesh=:auto, lattice_subtract::Bool=true, kw...)
    if device === :gpu && get(kw, :lean, false) == true
        # device-resident path: LPT shapes, zone split and far field on the GPU, no O(Np³) host arrays (Np = 512 / T4)
        hasmethod(gpu_generate_table, Tuple{LinearField}) ||
            error("ZoomLPT.gpu_generate_table has no method: `using CUDA` (and DiscoDJNative) to load the extensions")
        kw2 = Dict{Symbol,Any}(kw); delete!(kw2, :lean)
        return gpu_generate_table(f; N_t, Drange, Omega_m, store_inside, cosmology, provenance, mesh, lattice_subtract, kw2...)
    end
    generate_table(ZoomSetup(f; kw...); N_t, Drange, Omega_m, store_inside, cosmology, provenance, device, mesh, lattice_subtract)
end


# ---------------------------------------------------------------------------
# lean (device-resident) path helpers, WP-K
# ---------------------------------------------------------------------------
"""
    zone_split_subset(Np, L, e; q_c, R_N, R_S, t, offset=1.0) -> NamedTuple

The exact (Float64, same arithmetic as `zone_split`) zone data of the lattice elements with 1-based linear indices `e`
(a superset of zones N and S): `idxN`, `idxS`, `wS`, `qS` (3×nS unwrapped positions), `qN`, `s`, plus `nF1` = number of
listed elements in S with F weight in (0, 1] (those with s > R_S − t/2) and their `wF`.
"""
function zone_split_subset(Np::Int, L::Real, e::AbstractVector{<:Integer}; q_c, R_N::Real, R_S::Real, t::Real, offset::Real=1.0)
    h = L / Np
    qc = Float64[q_c[1], q_c[2], q_c[3]]
    n = length(e); q = zeros(3, n); s = zeros(n)
    for (a, ee) in enumerate(e)
        e0 = ee - 1
        i = e0 % Np; j = (e0 ÷ Np) % Np; k = e0 ÷ (Np * Np)
        r2 = 0.0
        for (c, ix) in enumerate((i, j, k))
            ql = (ix + offset / 2) * h
            d = ql - qc[c]
            nsh = -round(Int, d / L)
            q[c, a] = ql + nsh * L
            r2 += (q[c, a] - qc[c])^2
        end
        s[a] = sqrt(r2)
    end
    iN = findall(<(R_N), s)
    iS = findall(x -> x >= R_N && x < R_S + t / 2, s)
    wS = [taper_weight(s[a]; R=R_S, t) for a in iS]
    return (; idxN = e[iN], idxS = e[iS], wS, qN = q[:, iN], qS = q[:, iS], sN = s[iN], sS = s[iS])
end

# frame x_c(D), dx_c/dD, d²x_c/dD² from the zone-N mean shapes (3×order), as `frame_center`
function _frame_from_mean(q_c::AbstractVector, mean_psi::AbstractMatrix, D::Real, law)
    xc = Float64.(q_c); d1 = zeros(3); d2 = zeros(3)
    n = size(mean_psi, 2); w = order_weights(law, D, n); dw = order_dweights(law, D, n); d2w = order_d2weights(law, D, n)
    for o in 1:n, c in 1:3
        m = mean_psi[c, o]; xc[c] += w[o] * m; d1[c] += dw[o] * m; d2[c] += d2w[o] * m
    end
    return xc, d1, d2
end
function _frame_from_mean(q_c::AbstractVector, mean_psi::AbstractMatrix, D::Real)
    xc = Float64.(q_c); d1 = zeros(3); d2 = zeros(3)
    for n in 1:size(mean_psi, 2), c in 1:3
        m = mean_psi[c, n]
        xc[c] += D^n * m
        d1[c] += n * D^(n - 1) * m
        d2[c] += n > 1 ? n * (n - 1) * D^(n - 2) * m : 0.0
    end
    return xc, d1, d2
end

"""
    table_eval(t::ZoomTable, D) -> (alm, x_c, dx_c_dD, d2x_c_dD2)

Chebyshev (in D) interpolation of the tabulated far field and frame at any D in `t.domain`.
"""
function table_eval(t::ZoomTable, D::Real)
    Y = vcat(t.alm, table_xc_abs(t), t.dx_c_dD, t.frame_accel)      # absolute x_c (use table_xc_rel for the frame-relative form)
    tb = ChebTable(Y, t.domain[1], t.domain[2])
    v = tb(D); na = size(t.alm, 1)
    return v[1:na], v[na+1:na+3], v[na+4:na+6], v[na+7:na+9]
end


# ===========================================================================================================================
# P2 (ADR-0008): hierarchical outside table — sources on MUSIC2's NESTED levels
# ===========================================================================================================================
# Inputs: `NestedSources` (musicfields.jl) of the OUTSIDE realisation (filtered transfer T·W, 1LPT + 2LPT runs), same descriptor/box as the inside.
# Elements: the own cells of every level (cell volume V = dx_ℓ³, position q + Dψ₁ + D²ψ₂ at the cell centre), in Float64 coordinates RELATIVE to the
# target q_ref.  Zones (Lagrangian distance s of the cell centre to q_ref, as for the lattice generator):
#   N : s < R_N (= R_T of the hybrid; particles come from the inside run; no element in the table; its mean ψ_n give the frame),
#   S : R_N ≤ s < R_S + t/2, weight W_S(s) → `/shell` (V·W_S, level by level),
#   F : s > R_S − t/2, weight 1 − W_S.  Far field: direct interior multipole sum over all F elements with s < R_out (weights (1−W_S)·T_out, ALL levels),
#       + mesh remainder of the F elements with weight (1−W_S)(1−T_out) (root level in practice; any level that reaches R_out − t_out/2 is deposited
#       too and counted in `info.n_rem_nonroot`) and the image correction of the inner part, both on the periodic box L (PCS mesh, analytic profile
#       NORMALISED TO THE DISCRETE WEIGHT SUM by default, the ADR-0007 production rule, so the hole is exactly mass-neutral).
# Zone S must be covered by cells with dx ≤ h_top (the zoom's topgrid spacing): `nested_setup` errors otherwise (fix the MUSIC refinement region).

export NestedSetup, nested_setup, nested_valid_range, generate_table_nested, far_field_nested, nested_positions

"""
    NestedSetup

Everything needed to evaluate the nested far field at any D (the analogue of `ZoomSetup` for `NestedSources`).  Build with `nested_setup(src; ...)`.
"""
struct NestedSetup
    src::NestedSources
    L::Float64
    h_top::Float64
    R_N::Float64
    R_S::Float64
    t::Float64
    R_out::Float64
    t_out::Float64
    l_max::Int
    R_proj::Float64                    # 0 → chosen at generation (needs the mesh)
    image_mesh::Int
    normalize_profile::Bool
    mean_psi::Matrix{Float64}          # 3×order
    s::Vector{Float64}                 # Lagrangian distance of every element centre
    idxN::Vector{Int}
    idxS::Vector{Int}
    wS::Vector{Float64}
    idxF::Vector{Int}                  # elements with 1 − W_S > 0
    wF::Vector{Float64}
    inner_idx::Vector{Int}             # positions into idxF with (1−W_S) T_out > 0
    inner_w::Vector{Float64}           # V-free weights (1−W_S) T_out
    rem_idx::Vector{Int}
    rem_w::Vector{Float64}             # (1−W_S)(1−T_out)
    info::NamedTuple
    law::Any                           # P7a: nothing (legacy D^n weights) | LawTime (components c_i(a), θ-based; time variable D := W_1)
end

# smallest distance from the target to the cube of side dx about `q` (per-axis clamp)
@inline function _cell_dmin(q1, q2, q3, dx)
    h = dx / 2
    a = max(abs(q1) - h, 0.0); b = max(abs(q2) - h, 0.0); c = max(abs(q3) - h, 0.0)
    return sqrt(a * a + b * b + c * c)
end

"""
    nested_setup(src::NestedSources; R_N, w=nothing, R_S=nothing, h_top, t=4h_top, R_out=0.4L, t_out=0.05L, l_max=24, R_proj=0.0,
                 image_mesh=48, mean_psi=nothing, normalize_profile=true) -> NestedSetup

`R_S = R_N + w` (give either).  `h_top` = the zoom's topgrid spacing: every cell that touches zone S (distance to the target < R_S + t/2) must have
dx ≤ h_top, else this throws with the offending level and distance (extend the finest MUSIC region).  `mean_psi` (3×order) overrides the frame
(`nested_mean_psi` of the inside run); default = V-weighted mean over s < R_N of THIS (filtered) source.
"""
# IC-fast 3: threaded findall / map / per-level counts (results identical to findall, the comprehension and count; chunks in index order)
const _TCHUNK = Ref(65536)          # minimum elements per chunk (tests lower it to exercise the threaded paths)
function _tfindall(f::F, v::AbstractVector) where {F}
    n = length(v); nch = max(1, min(n ÷ _TCHUNK[], 8 * Threads.nthreads()))
    nch == 1 && return findall(f, v)
    parts = Vector{Vector{Int}}(undef, nch)
    Threads.@threads for c in 1:nch
        lo = div((c - 1) * n, nch) + 1; hi = div(c * n, nch); out = Int[]
        @inbounds for i in lo:hi; f(v[i]) && push!(out, i); end
        parts[c] = out
    end
    return reduce(vcat, parts)
end
function _tmap(f::F, idx::AbstractVector) where {F}
    out = Vector{Float64}(undef, length(idx))
    Threads.@threads for a in eachindex(idx); @inbounds out[a] = f(idx[a]); end
    return out
end
function _level_counts(li::AbstractVector, idx::AbstractVector{Int}, nlev::Int)
    nt = Threads.nthreads(); n = length(idx); nch = max(1, min(n ÷ _TCHUNK[], 4nt))
    parts = [zeros(Int, nlev) for _ in 1:nch]
    Threads.@threads for c in 1:nch
        lo = div((c - 1) * n, nch) + 1; hi = div(c * n, nch); h = parts[c]
        @inbounds for a in lo:hi; l = Int(li[idx[a]]); 1 <= l <= nlev && (h[l] += 1); end
    end
    return reduce(+, parts)
end

# IC-fast 3: the zone selections and weights of nested_setup in two threaded passes over s (count, then fill at the chunk offsets) without the
# intermediate index/weight vectors (idxF0, wF0, keep, Tout, win, wrm, idxF[ii], ...: ~25 GB of fresh pages at level 27, the real cost of round 2's
# serial version and of the first threaded one).  Same per-element expressions and index order: bit-identical.
function _nested_select(s::Vector{Float64}, li::AbstractVector, nlev::Int; R_N, RS, tt, Ro, to)
    n = length(s); nch = max(1, min(n ÷ _TCHUNK[], 8 * Threads.nthreads()))
    lo(c) = div((c - 1) * n, nch) + 1; hi(c) = div(c * n, nch)
    sS = RS + tt / 2; sF = RS - tt / 2
    @inline wFof(x) = 1 - taper_weight(x; R=RS, t=tt)
    cN = zeros(Int, nch); cS = zeros(Int, nch); cF = zeros(Int, nch); cI = zeros(Int, nch); cR = zeros(Int, nch)
    Threads.@threads for c in 1:nch
        a = 0; b = 0; f = 0; i_ = 0; r = 0
        @inbounds for e in lo(c):hi(c)
            x = s[e]
            x < R_N && (a += 1)
            (x >= R_N && x < sS) && (b += 1)
            if x > sF
                wf = wFof(x)
                if wf > 0
                    f += 1; T = taper_weight(x; R=Ro, t=to)
                    (wf * T > 0) && (i_ += 1); (wf * (1 - T) > 0) && (r += 1)
                end
            end
        end
        cN[c] = a; cS[c] = b; cF[c] = f; cI[c] = i_; cR[c] = r
    end
    off(v) = cumsum(vcat(0, v[1:end-1]))
    oN, oS, oF, oI, oR = off(cN), off(cS), off(cF), off(cI), off(cR)
    idxN = Vector{Int}(undef, sum(cN)); idxS = Vector{Int}(undef, sum(cS)); wS = Vector{Float64}(undef, sum(cS))
    idxF = Vector{Int}(undef, sum(cF)); wF = Vector{Float64}(undef, sum(cF))
    ii = Vector{Int}(undef, sum(cI)); win = Vector{Float64}(undef, sum(cI)); ir = Vector{Int}(undef, sum(cR)); wrm = Vector{Float64}(undef, sum(cR))
    hS = [zeros(Int, nlev) for _ in 1:nch]; hI = [zeros(Int, nlev) for _ in 1:nch]; hR = [zeros(Int, nlev) for _ in 1:nch]; nrr = zeros(Int, nch)
    Threads.@threads for c in 1:nch
        a = oN[c]; b = oS[c]; f = oF[c]; i_ = oI[c]; r = oR[c]
        @inbounds for e in lo(c):hi(c)
            x = s[e]; l = Int(li[e])
            x < R_N && (a += 1; idxN[a] = e)
            if x >= R_N && x < sS
                b += 1; idxS[b] = e; wS[b] = taper_weight(x; R=RS, t=tt); 1 <= l <= nlev && (hS[c][l] += 1)
            end
            if x > sF
                wf = wFof(x)
                if wf > 0
                    f += 1; idxF[f] = e; wF[f] = wf; T = taper_weight(x; R=Ro, t=to)
                    vi = wf * T; vr = wf * (1 - T)
                    vi > 0 && (i_ += 1; ii[i_] = f; win[i_] = vi; 1 <= l <= nlev && (hI[c][l] += 1))
                    vr > 0 && (r += 1; ir[r] = f; wrm[r] = vr; 1 <= l <= nlev && (hR[c][l] += 1); l != 1 && (nrr[c] += 1))
                end
            end
        end
    end
    return (; idxN, idxS, wS, idxF, wF, ii, win, ir, wrm, cS=reduce(+, hS), cI=reduce(+, hI), cR=reduce(+, hR), nrem_nonroot=sum(nrr))
end

function nested_setup(src::NestedSources; R_N::Real, w=nothing, R_S=nothing, h_top::Real, t=nothing, R_out=nothing, t_out=nothing,
                      l_max::Int=24, R_proj::Real=0.0, image_mesh::Int=48, mean_psi=nothing, normalize_profile::Bool=true, law=nothing)
    L = src.L
    RS = R_S === nothing ? (w === nothing ? throw(ArgumentError("give w or R_S")) : R_N + w) : Float64(R_S)
    tt = t === nothing ? 4 * Float64(h_top) : Float64(t)
    Ro = R_out === nothing ? 0.4L : Float64(R_out)
    to = t_out === nothing ? 0.05L : Float64(t_out)
    R_N <= RS - tt / 2 + 1e-12 || throw(ArgumentError("need R_N ≤ R_S − t/2"))
    Ro + to / 2 < L / 2 || throw(ArgumentError("R_out + t_out/2 must be < L/2"))
    RS + tt / 2 < Ro - to / 2 || @warn "R_out − t_out/2 ≤ R_S + t/2: the inner part is empty/thin" RS tt Ro to
    N = length(src)
    s = Vector{Float64}(undef, N)
    Threads.@threads for e in 1:N          # IC-fast 3: the heavy loops of nested_setup threaded (bit-identical: per-element arithmetic, same index order)
        @inbounds s[e] = sqrt(src.qrel[1, e]^2 + src.qrel[2, e]^2 + src.qrel[3, e]^2)
    end
    # ---- zone S coverage by cells of spacing ≤ h_top
    Rcov = RS + tt / 2
    for (il, dx) in enumerate(src.level_dx)
        dx <= h_top * (1 + 1e-9) && continue
        o = src.level_offsets[il]; ne = src.level_sizes[il]
        bad = Threads.Atomic{Bool}(false)
        Threads.@threads for e in o+1:o+ne
            @inbounds (_cell_dmin(src.qrel[1, e], src.qrel[2, e], src.qrel[3, e], dx) < Rcov) && (bad[] = true)
        end
        bad[] || continue
        for e in o+1:o+ne                  # (the first offending element, for the message)
            d = _cell_dmin(src.qrel[1, e], src.qrel[2, e], src.qrel[3, e], dx)
            d < Rcov && error("nested_setup: level $(src.levels[il]) (dx = $(round(dx, sigdigits=4)) > h_top = $(round(h_top, sigdigits=4))) has an own cell " *
                              "at distance $(round(d, sigdigits=4)) < R_S + t/2 = $(round(Rcov, sigdigits=4)) from the target: the finest outside level must cover zone S " *
                              "(extend the MUSIC refinement region or lower the zone-S radius)")
        end
    end
    nlev = length(src.levels)
    sel = _nested_select(s, src.li, nlev; R_N, RS, tt, Ro, to)
    idxN = sel.idxN; idxS = sel.idxS; wS = sel.wS; idxF = sel.idxF; wF = sel.wF; ii = sel.ii; ir = sel.ir
    isempty(idxN) && error("nested_setup: no element inside R_N = $R_N (the finest level does not resolve zone N)")
    mp = mean_psi === nothing ? nested_mean_psi(src, R_N) : Matrix{Float64}(mean_psi)
    size(mp) == (3, src.order) || throw(ArgumentError("mean_psi must be 3×$(src.order)"))
    info = (; n_total=N, n_N=length(idxN), n_S=length(idxS), n_inner=length(ii), n_rem=length(ir),
            per_level_own=copy(src.level_sizes), per_level_S=sel.cS, per_level_inner=sel.cI, per_level_rem=sel.cR,
            n_rem_nonroot=sel.nrem_nonroot, tiling_err=nested_check_tiling(src))
    return NestedSetup(src, L, Float64(h_top), Float64(R_N), RS, tt, Ro, to, l_max, Float64(R_proj), image_mesh, normalize_profile, mp, s,
                       idxN, idxS, wS, idxF, wF, ii, sel.win, ir, sel.wrm, info, law)
end

"Positions x_e(D) − x_c(D) (3×m, Float64) of the elements `idx`: qrel + Σ Dⁿ(ψ_n − m_n)."
function nested_positions(NS::NestedSetup, idx::AbstractVector{Int}, D::Real)
    src = NS.src; X = Matrix{Float64}(undef, 3, length(idx))
    if NS.law !== nothing                                                  # P7a: x = q + Σ_o W_o(D) ψ_o
        w = order_weights(NS.law, D, src.order)
        @inbounds for (a, e) in enumerate(idx), c in 1:3
            v = src.qrel[c, e]
            for o in 1:src.order
                v += w[o] * (src.psi[o][c, e] + (src.bulk[c, o] - NS.mean_psi[c, o]))
            end
            X[c, a] = v
        end
        return X
    end
    @inbounds for (a, e) in enumerate(idx), c in 1:3
        v = src.qrel[c, e]; Dn = 1.0
        for o in 1:src.order
            Dn *= D
            v += Dn * (src.psi[o][c, e] + (src.bulk[c, o] - NS.mean_psi[c, o]))      # small difference first (P6a)
        end
        X[c, a] = v
    end
    return X
end

"""
    nested_r2_extrema(NS, idx, Ds, op) -> Vector (length(Ds))

`op` (max or min) over the elements `idx` of |x_e(D) − x_c(D)|² for every D in `Ds`: the same arithmetic as `nested_positions` (bit-identical to
`op(sum(abs2, nested_positions(NS, idx, D); dims=1))`), fused and threaded over element chunks without the 3×n position matrices (IC-fast 2: the old
`nested_valid_range` built two such matrices per D, 120 D at once on 16 threads: 276 s and ~150 GB of transient memory at level 26).
"""
function nested_r2_extrema(NS::NestedSetup, idx::AbstractVector{Int}, Ds::AbstractVector{<:Real}, op::F) where {F}
    src = NS.src; order = src.order; nD = length(Ds)
    init = op === max ? -Inf : Inf
    isempty(idx) && return fill(init, nD)
    legacy = NS.law === nothing
    W = legacy ? zeros(order, nD) : reduce(hcat, [Float64.(order_weights(NS.law, D, order)) for D in Ds])
    bm = [src.bulk[c, o] - NS.mean_psi[c, o] for c in 1:3, o in 1:order]
    Dsf = Float64.(Ds)
    nch = min(length(idx), 4 * Threads.nthreads()); parts = [fill(init, nD) for _ in 1:nch]
    Threads.@threads for ch in 1:nch
        lo = div((ch - 1) * length(idx), nch) + 1; hi = div(ch * length(idx), nch)
        acc = parts[ch]; dp = zeros(3, order)
        @inbounds for a in lo:hi
            e = idx[a]
            for o in 1:order, c in 1:3; dp[c, o] = src.psi[o][c, e] + bm[c, o]; end
            q1 = src.qrel[1, e]; q2 = src.qrel[2, e]; q3 = src.qrel[3, e]
            for k in 1:nD
                v1 = q1; v2 = q2; v3 = q3
                if legacy
                    Dn = 1.0; D = Dsf[k]
                    for o in 1:order
                        Dn *= D
                        v1 += Dn * dp[1, o]; v2 += Dn * dp[2, o]; v3 += Dn * dp[3, o]
                    end
                else
                    for o in 1:order
                        w = W[o, k]
                        v1 += w * dp[1, o]; v2 += w * dp[2, o]; v3 += w * dp[3, o]
                    end
                end
                r2 = v1 * v1 + v2 * v2 + v3 * v3
                acc[k] = op(acc[k], r2)
            end
        end
    end
    return [op((p[k] for p in parts)...) for k in 1:nD]
end

# frame x_c(D), dx_c/dD, d²x_c/dD² (x_c = q_ref + Σ Dⁿ m_n)
nested_frame(NS::NestedSetup, D::Real) = NS.law === nothing ? _frame_from_mean(NS.src.q_ref, NS.mean_psi, D) : _frame_from_mean(NS.src.q_ref, NS.mean_psi, D, NS.law)

# nearest remainder element over a set of D (Float64): rmin for the R_zero / mesh rule
function _nested_rmin(NS::NestedSetup, Ds)
    rmin = NS.R_out - NS.t_out / 2
    isempty(NS.rem_idx) && return rmin
    ids = NS.idxF[NS.rem_idx]
    for r2 in nested_r2_extrema(NS, ids, collect(Float64, Ds), min)         # = minimum(sum(abs2, nested_positions(NS, ids, D); dims=1)) per D, fused
        rmin = min(rmin, sqrt(r2))
    end
    return rmin
end
_default_rproj_nested(Rz, R_S, R_N) = min(0.5 * (R_S + Rz), Rz - 0.25 * (Rz - R_N))

# view of a NestedSetup with the property names `far_field_core` expects (zs.V = 1: the cell volumes are folded into the weights)
struct _NestedCoreView
    zs::NamedTuple
    L::Float64; l_max::Int; R_out::Float64; t_out::Float64; R_proj::Float64
    mesh_factor::Int; Np::Int
    deconv::Bool; assign_order::Int; image_correction::Bool; image_mesh::Int
    inner_idx::Vector{Int}; inner_w::Vector{Float64}; rem_idx::Vector{Int}; rem_w::Vector{Float64}
    profile_norm::Bool
end
function _core_view(NS::NestedSetup, M::Int, R_proj::Real)
    V = NS.src.V[NS.idxF]
    zs = (; V=1.0, wF=NS.wF, R_S=NS.R_S, t=NS.t)
    _NestedCoreView(zs, NS.L, NS.l_max, NS.R_out, NS.t_out, Float64(R_proj), M, 1, false, 4, true, NS.image_mesh,
                    NS.inner_idx, V[NS.inner_idx] .* NS.inner_w, NS.rem_idx, V[NS.rem_idx] .* NS.rem_w, NS.normalize_profile)
end

"""
    far_field_nested(NS::NestedSetup, D; M, R_proj=0) -> (alm, R_valid, info)

CPU (Float64) far field of the nested sources at D, through `far_field_core` (same algorithm as the lattice generator): `M` = remainder-mesh nodes per side,
`R_proj` = 0 → default from R_zero.  Small validation problems only.
"""
function far_field_nested(NS::NestedSetup, D::Real; M::Int, R_proj::Real=NS.R_proj, lattice::Bool=false)
    hm = NS.L / M
    Rp = Float64(R_proj)
    if Rp <= 0
        Rz = _nested_rmin(NS, (0.5, 1.0, D)) - sqrt(3.0) * 2 * hm
        Rp = _default_rproj_nested(Rz, NS.R_S, NS.R_N)
    end
    cv = _core_view(NS, M, Rp)
    Xrel = lattice ? Matrix{Float64}(NS.src.qrel[:, NS.idxF]) : nested_positions(NS, NS.idxF, D)       # lattice: Ψ = 0 at the same x_c(D) (P6b)
    xc = nested_frame(NS, D)[1]
    return far_field_core(cv, Xrel, xc)
end

# GPU engine: implemented by ZoomLPTCUDAExt (`using CUDA`).  gpu_far_fields_nested(NS, Dn; mesh) -> (alm, Rv, info)
function gpu_far_fields_nested end

"""
    generate_table_nested(NS::NestedSetup; N_t=16, Drange=(0.02, 1.0), Omega_m=0.31, device=:gpu, mesh=:auto, store_inside=false,
                          cosmology=Dict(), provenance=Dict()) -> ZoomTable
    generate_table(NS::NestedSetup; ...)    (same)

The `zoomlpt-table/1` table of nested sources.  `/lpt` records the level layout of the shell (`level_offsets`, `level_sizes`, `level_dx` of zone-S elements per
nested level, levelmin first); `criterion` carries the full hierarchy (`nest_levels`, `nest_dx`, `nest_own`, `nest_inner`, `nest_rem`, ... as vectors).
`/shell/q` = q_ref + qrel (absolute, Float64); the Float64 relative positions are qrel = q − q_c, exact to ~1e-14 h⁻¹Mpc.
`device = :gpu` (Float32, compensated sums; needs `using CUDA`) is the production path; `:cpu` is Float64 and for small validation problems only
(mesh = M nodes per side, default 3·2^levelmin).
"""
function generate_table_nested(NS::NestedSetup; N_t::Int=16, Drange=(0.02, 1.0), Omega_m::Real=0.31, device::Symbol=:gpu, mesh=:auto,
                               store_inside::Bool=false, cosmology=Dict{String,Any}(), provenance=Dict{String,Any}(),
                               filter_kc::Real=Inf, filter_n::Real=0.0, q_frame::String="relative", rel_frame::Bool=false,
                               D_end=nothing, D_start::Real=0.02, valid_rho::Real=0.7, valid_margin::Real=0.9, lattice_subtract::Bool=true, growth=nothing)
    src = NS.src
    NS.law === nothing || growth !== nothing || @warn "generate_table_nested: NS.law is set but no `growth` dict (law_dict) given: the table will not record its growth law"
    vr = nothing
    if Drange === :auto || D_end !== nothing
        vr = nested_valid_range(NS; rho=valid_rho)
        isnan(vr.Dmax) && error("generate_table_nested: the expansion is invalid already at D = $(vr.D[1]) (R_valid < r_N/$valid_rho): enlarge the shell/zone S")
        if D_end !== nothing && D_end > vr.Dmax
            error("generate_table_nested: requested end time D_end = $D_end is beyond the validity range Dmax = $(round(vr.Dmax, sigdigits=4)) (R_valid(D) < r_N(D)/$valid_rho; " *
                  "r_N = $(round(vr.r_N[findlast(<=(D_end), vr.D)], sigdigits=4)), R_valid = $(round(vr.R_valid[findlast(<=(D_end), vr.D)], sigdigits=4)) there): widen zone S or stop earlier")
        end
        Dhi = D_end !== nothing ? D_end : valid_margin * vr.Dmax
        Drange === :auto && (Drange = (D_start, max(Dhi, 1.5 * D_start)))
    end
    Dn = table_nodes(Drange[1], Drange[2], N_t)
    xc = zeros(3, N_t); d1 = zeros(3, N_t); d2 = zeros(3, N_t); lna = zeros(N_t)
    for (k, D) in enumerate(Dn)
        xc[:, k], d1[:, k], d2[:, k] = rel_frame ? (NS.law === nothing ? _frame_from_mean(zeros(3), NS.mean_psi, D) : _frame_from_mean(zeros(3), NS.mean_psi, D, NS.law)) : nested_frame(NS, D)     # rel_frame: x_c − q_c, never adds the absolute q_ref
        lna[k] = NS.law === nothing ? _lna_of_D(D, Omega_m) : log(lt_a(NS.law, D))
    end
    alm = zeros(nlm(NS.l_max), N_t); Rv = zeros(N_t); mesh_used = 0; Rp_used = 0.0; alm_lat = nothing
    if device === :gpu
        hasmethod(gpu_far_fields_nested, Tuple{NestedSetup,Vector{Float64}}) ||
            error("ZoomLPT.gpu_far_fields_nested has no method: `using CUDA` to load the ZoomLPTCUDAExt extension")
        # P6b: at every node the unperturbed element lattice (Ψ = 0: positions qrel, the same frame position x_c(D) on the same mesh/projection) is evaluated and subtracted
        alm, Rv, ginfo = gpu_far_fields_nested(NS, Dn; mesh, lattice=lattice_subtract)
        GPU_LAST[] = ginfo                                                      # diagnostics (timers) of this generation
        mesh_used = ginfo.M; Rp_used = ginfo.R_proj
        lattice_subtract && (alm_lat = ginfo.alm_lattice)
    elseif device === :cpu
        M = mesh === :auto ? 3 * 2^src.levelmin : Int(mesh)
        hm = NS.L / M
        Rp = NS.R_proj
        if Rp <= 0
            Rz = _nested_rmin(NS, (Dn[1], Dn[cld(N_t, 2)], Dn[end])) - sqrt(3.0) * 2 * hm
            Rp = _default_rproj_nested(Rz, NS.R_S, NS.R_N)
        end
        for (k, D) in enumerate(Dn)
            a, r, _ = far_field_nested(NS, D; M, R_proj=Rp)
            alm[:, k] = a; Rv[k] = r
        end
        if lattice_subtract
            alm_lat = zeros(nlm(NS.l_max), N_t)
            for (k, D) in enumerate(Dn); alm_lat[:, k] = far_field_nested(NS, D; M, R_proj=Rp, lattice=true)[1]; end
        end
        mesh_used = M; Rp_used = Rp
    else
        throw(ArgumentError("device must be :cpu or :gpu"))
    end
    alm_lat === nothing || (alm = alm .- alm_lat)
    order = src.order
    # rel_frame: ψ_n − m_n = psi + (bulk − m_n), the small difference formed first (both are O(1) Mpc/h numbers that nearly cancel)
    bm = src.bulk .- NS.mean_psi
    function shell(idx, V)
        cs(o) = rel_frame ? bm[:, o] : src.bulk[:, o]
        psis = [src.psi[o][:, idx] .+ cs(o) for o in 1:order]
        ShellData(q_frame == "relative" ? src.qrel[:, idx] : src.q_ref .+ src.qrel[:, idx], V, psis[1],
                  order >= 2 ? psis[2] : zeros(3, length(idx)), order >= 3 ? psis[3:end] : Matrix{Float64}[])
    end
    sh = shell(NS.idxS, src.V[NS.idxS] .* NS.wS)
    inside = store_inside ? shell(NS.idxN, src.V[NS.idxN]) : nothing
    cosmo = Dict{String,Any}("Omega_m" => Float64(Omega_m), "boxsize" => NS.L, "Np" => 2^src.levelmin)
    merge!(cosmo, Dict{String,Any}(string(k) => v for (k, v) in cosmology))
    prov = Dict{String,Any}("generator" => "ZoomLPT.generate_table_nested (P2, ADR-0008)", "lpt" => "MUSIC2 nested levels, D-time",
                            "device" => String(device))
    merge!(prov, Dict{String,Any}(string(k) => v for (k, v) in provenance))
    Qb = 4π * TaperProfile(NS.R_S, NS.t).Q
    dQ_F = sum(src.V[NS.idxF] .* NS.wF) - (NS.L^3 - Qb)
    crit = Dict{String,Any}("dQ_F" => dQ_F, "R_out" => NS.R_out, "t_out" => NS.t_out, "l_max" => NS.l_max, "mesh_factor" => mesh_used / 2^src.levelmin,
                            "mesh_M" => mesh_used, "image_correction" => 1, "deconv" => 0, "assign_order" => 4, "R_proj_fixed" => Rp_used,
                            "nested" => 1, "D_valid_max" => (vr === nothing ? -1.0 : vr.Dmax), "normalize_profile" => Int(NS.normalize_profile), "h_top" => NS.h_top, "device" => String(device),
                            "nest_levels" => collect(src.levels), "nest_dx" => src.level_dx, "nest_own" => src.level_sizes,
                            "nest_shell" => NS.info.per_level_S, "nest_inner" => NS.info.per_level_inner, "nest_rem" => NS.info.per_level_rem,
                            "nest_n" => collect(Iterators.flatten(src.level_n)), "nest_start" => collect(Iterators.flatten(src.level_start)),
                            "n_rem_nonroot" => NS.info.n_rem_nonroot, "mean_psi" => vec(NS.mean_psi))
    shell_off = [0; cumsum(NS.info.per_level_S)[1:end-1]]
    return ZoomTable(; cosmology=cosmo, provenance=prov, q_c=copy(src.q_ref), R_N=NS.R_N, R_S=NS.R_S, criterion=crit,
                     taper_t=NS.t, filter_kind="supergauss", filter_n=Float64(filter_n), filter_kc=Float64(filter_kc),
                     lpt_order=order, level_offsets=shell_off, level_sizes=NS.info.per_level_S, level_dx=copy(src.level_dx),
                     D=Dn, lna=lna, interp="chebyshev", time_var="D", domain=[Drange[1], Drange[2]],
                     x_c=xc, dx_c_dD=d1, frame_accel=d2, alm=alm, alm_lattice=alm_lat, l_max=NS.l_max, R_valid=Rv, shell=sh, inside_lpt=inside,
                     shell_q_frame=q_frame, x_c_frame=rel_frame ? "relative" : "absolute", shell_psi_frame=rel_frame ? "relative" : "absolute",
                     growth = growth)
end
generate_table(NS::NestedSetup; kw...) = generate_table_nested(NS; kw...)

"""
    nested_valid_range(NS; rho=0.7, Dgrid=range(0.01, 1.0; length=100)) -> (; Dmax, D, R_valid, r_N)

Validity of the interior multipole expansion in D (ADR-0008 P5): `r_N(D)` = largest |x − x_c| over the zone-N elements (s < R_N) and `R_valid(D)` = smallest |x − x_c|
over the F elements with weight 1 − W_S > 1e-3 (the definition of the table's `R_valid`).  The table is valid while `R_valid(D) ≥ r_N(D)/rho` (the T2a/auto_shell_width rule,
rho = 0.7).  `Dmax` = the largest D of the grid up to which this holds at every smaller grid D (NaN if already violated at the first D).
"""
# GPU engine (ZoomLPTCUDAExt): gpu_r2_extrema(NS, idx, Ds, op) = nested_r2_extrema on the device (Float64, same per-element arithmetic)
function gpu_r2_extrema end

"""
    nested_r2_extrema_pruned(NS, idx, Ds, op) -> Vector (length(Ds))

IC-fast 3: `nested_r2_extrema` with an EXACT pre-selection.  Every element obeys | |x_e(D)| − s_e | <= A_e = Σ_o max_k |W_o(D_k)| |ψ_o(e) + b_o − m_o|
(s_e = |q_e| = NS.s).  For op = max, the exact r(D_k) of the 4096 elements of largest s give a lower bound L_k of the maximum at every D_k, and only
elements with s_e + A_e >= min_k L_k can attain it; for min, symmetrically (s_e − A_e <= max_k U_k).  The survivors (a thin shell, ~1 % at level 27)
go through `nested_r2_extrema`; the extremum is the same (the same per-element arithmetic, op is order-independent): bit-identical.
"""
const _PRUNE_MIN = Ref(1 << 16)     # below this many elements the full sweep is used (tests lower it)
function nested_r2_extrema_pruned(NS::NestedSetup, idx::AbstractVector{Int}, Ds::AbstractVector{<:Real}, op::F) where {F}
    n = length(idx); n <= _PRUNE_MIN[] && return nested_r2_extrema(NS, idx, Ds, op)
    src = NS.src; order = src.order; nD = length(Ds)
    W = NS.law === nothing ? reduce(hcat, [[Float64(D)^o for o in 1:order] for D in Ds]) : reduce(hcat, [Float64.(order_weights(NS.law, D, order)) for D in Ds])
    Wm = [maximum(abs, W[o, :]) for o in 1:order]
    bm = [src.bulk[c, o] - NS.mean_psi[c, o] for c in 1:3, o in 1:order]
    sv = Vector{Float64}(undef, n); Av = Vector{Float64}(undef, n)
    Threads.@threads for a in 1:n
        e = idx[a]; A = 0.0
        @inbounds for o in 1:order
            d1 = src.psi[o][1, e] + bm[1, o]; d2 = src.psi[o][2, e] + bm[2, o]; d3 = src.psi[o][3, e] + bm[3, o]
            A += Wm[o] * sqrt(d1 * d1 + d2 * d2 + d3 * d3)
        end
        @inbounds sv[a] = NS.s[e]; @inbounds Av[a] = A * (1 + 1e-9) + 1e-12 * (NS.s[e] + 1e-300)
    end
    ismax = op === max
    np = min(4096, max(1, n ÷ 16))
    ks = ismax ? partialsortperm(sv, 1:np; rev=true) : partialsortperm(sv, 1:np)
    ext = nested_r2_extrema(NS, idx[ks], Ds, op)                       # exact r^2 of the probes at every D
    thr = ismax ? sqrt(minimum(ext)) * (1 - 1e-9) : sqrt(maximum(ext)) * (1 + 1e-9)
    keep = ismax ? _tfindall(a -> sv[a] + Av[a] >= thr, 1:n) : _tfindall(a -> sv[a] - Av[a] <= thr, 1:n)
    return nested_r2_extrema(NS, idx[keep], Ds, op)
end
function nested_valid_range(NS::NestedSetup; rho::Real=0.7, Dgrid=range(0.01, 1.0; length=100), device::Symbol=:cpu)
    Ds = collect(Float64, Dgrid); nD = length(Ds)
    idF = NS.idxF[NS.wF .> 1e-3]; idN = NS.idxN
    ext = device === :gpu ? gpu_r2_extrema : device === :cpu_full ? nested_r2_extrema : nested_r2_extrema_pruned   # IC-fast 3: exact pruning (default)
    rN = sqrt.(ext(NS, idN, Ds, max))
    Rv = sqrt.(ext(NS, idF, Ds, min))
    ok = Rv .>= rN ./ rho
    kf = findfirst(!, ok)
    Dmax = kf === nothing ? Ds[end] : (kf == 1 ? NaN : Ds[kf-1])
    return (; Dmax, D=Ds, R_valid=Rv, r_N=rN)
end

"""
    nested_mask(NS::NestedSetup; s_lo=-Inf, s_hi=Inf, keep_rem=false) -> NestedSetup

Diagnostic copy of `NS` whose inner (direct-sum) set is restricted to elements with Lagrangian distance s_lo ≤ s < s_hi and whose remainder set is dropped
unless `keep_rem`.  The direct part `a_direct` of the far field is linear in the inner weights, so the table of a masked setup splits the far field by the
Lagrangian distance of its sources (near/far budget of the nested-vs-unigrid difference).
"""
function nested_mask(NS::NestedSetup; s_lo::Real=-Inf, s_hi::Real=Inf, keep_rem::Bool=false)
    keep = [s_lo <= NS.s[NS.idxF[ia]] < s_hi for ia in NS.inner_idx]
    return NestedSetup(NS.src, NS.L, NS.h_top, NS.R_N, NS.R_S, NS.t, NS.R_out, NS.t_out, NS.l_max, NS.R_proj, NS.image_mesh, NS.normalize_profile,
                       NS.mean_psi, NS.s, NS.idxN, NS.idxS, NS.wS, NS.idxF, NS.wF, NS.inner_idx[keep], NS.inner_w[keep],
                       keep_rem ? NS.rem_idx : Int[], keep_rem ? NS.rem_w : Float64[], NS.info, NS.law)
end
