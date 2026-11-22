# P7b (ADR-0008): two-fluid (CDM + baryon) deep initial conditions with location-dependent baryon-CDM streaming; report docs/zoomlpt/reports/P7b_twofluid_ics.md.
#
# Fields are built from MUSIC2-deep runs of the SAME PANPHASIA descriptor whose `camb_file` carries, in the DM_rho / BA_rho slots, the CLASS (Newtonian gauge) species transfer
# functions at z_start:
#   run A: DM_rho = F_dc = -d_cdm,  BA_rho = F_db = -d_b          (density; global phase flip so that F_dc > 0)
#   run B: DM_rho = G_c  =  t_cdm,  BA_rho = G_b  =  t_b          (velocity potentials: theta = div v in 1/Mpc, CLASS units, c = 1)
# and DeepDisp (nested correction-form solver, harmonic smooth part, frame-relative) turns any such level field g into  psi[g]  with  div psi = -g  (lengths Mpc/h).
#   v_x[km/s] = (c/h) psi[G_x]     (psi_k = i k G_k / k^2 ;  c = 299792.458 km/s ;  h from the cosmology)
# This uses velocity TRANSFER FUNCTIONS, not growth-rate relations (which fail at z ~ 1000 where CDM and baryons grow differently).
module TwoFluid
using HDF5, FFTW, LinearAlgebra, Statistics, Printf
using ..DeepDisp: DLevel, DRes, solve_deep
export CLIGHT_KMS, ClassTables, read_class_tables, load_species_levels, species_psi, ball_mean, abs_value,
       linear_velocity_history, cic_ratio_grid, cdm_split_amplitudes, topgrid_deconvolve, fd4_div, tf_ratio_filter, gas_ics_fields, TwoFluidICs, build_twofluid_ics, vgamma_of_a, drag_target_of_a, Tcmb_at, write_twofluid_h5, read_class_thermo

const CLIGHT_KMS = 299792.458
const RHO_CRIT_H2 = 2.77536627e11              # Msun / Mpc^3 / h^2  (= (Msun/h)/(Mpc/h)^3)

# ----------------------------------------------------------------------------------------------------------------------------
# CLASS tables
# ----------------------------------------------------------------------------------------------------------------------------
"""
    ClassTables

CLASS (Newtonian gauge, normalized to initial curvature R = 1) species transfers on `k` [h/Mpc] at the redshifts `z` (descending): matrices (nz, nk) `dc, db, dg` (density contrasts) and
`tc, tb, tg` (theta = div v, 1/Mpc; sign such that t_cdm > 0 where d_cdm < 0).  `h`, `As`, `ns`, `kpiv` [1/Mpc] define the primordial spectrum  P_R-dimensionless = As (k/kpiv)^(ns-1).
"""
struct ClassTables
    z::Vector{Float64}; k::Vector{Float64}
    dc::Matrix{Float64}; db::Matrix{Float64}; dg::Matrix{Float64}
    tc::Matrix{Float64}; tb::Matrix{Float64}; tg::Matrix{Float64}
    h::Float64; As::Float64; ns::Float64; kpiv::Float64
end

"Read `<prefix>z<i>_tk.dat` files written by CLASS (z_pk list `zlist` in file order)."
function read_class_tables(dir::AbstractString, zlist::AbstractVector; prefix="newt_", h=0.67742, As=2.108e-9, ns=0.96822, kpiv=0.05)
    cols = Dict(:k => 1, :dg => 2, :db => 3, :dc => 4, :tg => 10, :tb => 11, :tc => 12)
    data = map(eachindex(zlist)) do i
        rows = [parse.(Float64, split(l)) for l in eachline(joinpath(dir, "$(prefix)z$(i)_tk.dat")) if !startswith(l, "#") && !isempty(strip(l))]
        reduce(hcat, rows)'
    end
    k = data[1][:, 1]
    M(c) = reduce(vcat, [permutedims(d[:, cols[c]]) for d in data])
    ClassTables(Float64.(zlist), k, M(:dc), M(:db), M(:dg), M(:tc), M(:tb), M(:tg), h, As, ns, kpiv)
end

"CLASS thermodynamics table (`write thermodynamics = yes`): (z, x_e, T_b[K]) sorted by DEscending z."
function read_class_thermo(path)
    rows = [parse.(Float64, split(l)) for l in eachline(path) if !startswith(l, "#") && !isempty(strip(l))]
    A = reduce(hcat, rows)'; o = sortperm(A[:, 1]; rev=true)
    (; z=A[o, 1], xe=A[o, 3], Tb=A[o, 7])
end

Tcmb_at(z; Tcmb0=2.7255) = Tcmb0 * (1 + z)

# ----------------------------------------------------------------------------------------------------------------------------
# MUSIC species fields -> DeepDisp
# ----------------------------------------------------------------------------------------------------------------------------
"""
    load_species_levels(h5path, dset, lmin; nb=4) -> Vector{DLevel}

Level fields `level_LLL_<dset>` (dset = "DM_rho" or "BA_rho") of a MUSIC2 `generic` output in MUSIC's STORED (domain-shifted) frame, in which every nested patch is contiguous
(the root is periodic and its solve is translation invariant; this is the P6b rule of `deepdisp_provider`).  `start` is the stored lattice index of the first interior cell.
"""
function load_species_levels(h5path, dset, lmin; nb=4)
    h5open(h5path) do f
        lmax = Int(read_attribute(f["header"], "levelmax"))
        offs = [Int64.(read(f["header/grid_off_$d"])) for d in "xyz"]
        out = DLevel[]; cur = zeros(Int64, 3)
        for (ii, l) in enumerate(lmin:lmax)
            for d in 1:3; cur[d] = l == lmin ? 0 : 2 * (cur[d] + offs[d][ii]); end
            a = permutedims(read(f[@sprintf("level_%03d_%s", l, dset)]), (3, 2, 1))
            a = a[nb+1:end-nb, nb+1:end-nb, nb+1:end-nb]
            push!(out, DLevel(l, Tuple(cur), size(a), Array{Float64,3}(a)))
        end
        out
    end
end

"""
    species_psi(levels, L, xstar_stored; kw...) -> Vector{DRes}

`solve_deep` in the stored frame for one species field; `xstar_stored` = stored lattice index (Int64 triple) of the reference cell at the FINEST level.  `res[l].ψ` is frame-relative
(uniform part V removed), `res[l].V` the accumulated absolute value at the reference cell.  First order only is used here (ψ2 is not needed for the linear species fields).
"""
species_psi(levels, L, xstar; kw...) = solve_deep(levels, L, xstar; kw...)

"Absolute value of psi at the reference cell of the finest level (= accumulated V), 3-vector in the field units x Mpc/h."
abs_value(res::Vector{DRes}) = copy(res[end].V)

"""
    ball_mean(res, L, c, R) -> NTuple{3} (absolute psi averaged over the ball of radius `R` [Mpc/h] around the reference cell centre `c` (1-based index in the finest patch))

absolute = V + frame-relative psi'.  Cells whose centre is within R of the centre of cell c are averaged (finest level).
"""
function ball_mean(res::Vector{DRes}, L, c::NTuple{3,Int}, R)
    r = res[end]; dx = L / 2.0^r.l; m = ceil(Int, R / dx)
    s = zeros(3); n = 0
    for k in -m:m, j in -m:m, i in -m:m
        (i^2 + j^2 + k^2) * dx^2 <= R^2 || continue
        ii, jj, kk = c[1] + i, c[2] + j, c[3] + k
        (1 <= ii <= r.n[1] && 1 <= jj <= r.n[2] && 1 <= kk <= r.n[3]) || error("ball leaves the finest patch")
        for d in 1:3; s[d] += r.ψ[ii, jj, kk, d]; end
        n += 1
    end
    Tuple(r.V .+ s ./ n)
end

# ----------------------------------------------------------------------------------------------------------------------------
# linear-theory time history of the large-scale vectors at the target (separable per k: every mode evolves by its own transfer ratio)
# ----------------------------------------------------------------------------------------------------------------------------
"""
    linear_velocity_history(Groot, L, xt, tab, iz0; species=(:c,:b,:g)) -> NamedTuple (z, a, v_c, v_b, v_g)  [km/s, Newtonian gauge, peculiar, 3 x nz each]

`Groot` = periodic root-level cube (n^3, TRUE frame, index i <-> lattice cell i-1) of the run-B field G_c = t_cdm(k, z0) (z0 = tab.z[iz0]); `xt` = target position [Mpc/h, true frame].
Each Fourier mode is rescaled by t_x(k, z)/t_cdm(k, z0) (exact in linear theory, any species, any z in the table) and summed at the point `xt` (exact point evaluation,
no interpolation).  This is what gives v_gamma(target, a) for the Compton-drag reference without extra MUSIC runs.  Modes above the root Nyquist (3 h/Mpc for a 128 Mpc/h box at
levelmin 7) are not included; they carry < 1e-3 of the velocity variance of any of c, b, gamma at z <= 1500.
"""
function linear_velocity_history(Groot::Array{<:Real,3}, L, xt, tab::ClassTables, iz0::Int; species=(:c, :b, :g))
    n = size(Groot, 1); Gk = fft(Float64.(Groot)); kf = 2π / L
    kg = [i <= n ÷ 2 ? i : i - n for i in 0:n-1]
    kmag = [kf * sqrt(kg[i]^2 + kg[j]^2 + kg[l]^2) for i in 1:n, j in 1:n, l in 1:n]
    lk = log.(tab.k); ref = tab.tc[iz0, :]
    # phases at the target point:  psi(x) = (1/N^3) sum_k psi_k e^{i k x}, psi_k = i k G_k / k^2  (Gk is the unnormalised DFT of cell values)
    ph(d) = [cis(kf * kg[i] * xt[d]) for i in 1:n]
    px, py, pz = ph(1), ph(2), ph(3)
    # cell-centred sampling: cell i centre at (i-1/2)h  => extra phase e^{-i k h/2} on the DFT of cell values relative to index origin  (field defined at cell centres, DFT index origin at i=0 -> centre h/2)
    h = L / n; sh(d) = [cis(-kf * kg[i] * h / 2) for i in 1:n]
    sx, sy, sz = sh(1), sh(2), sh(3)
    nz = length(tab.z); out = Dict(sp => zeros(3, nz) for sp in species)
    idx = Vector{Int}(undef, length(kmag)); kv = vec(kmag)
    for (m, kk) in enumerate(kv)
        idx[m] = kk == 0 ? 1 : clamp(searchsortedlast(tab.k, kk), 1, length(tab.k) - 1)
    end
    for iz in 1:nz, sp in species
        T = sp === :c ? tab.tc : sp === :b ? tab.tb : tab.tg
        # per-mode weight w(k) = T(k, z) / T_c(k, z0) interpolated log-k (linear in log k between table points)
        row = T[iz, :]
        wtab = row ./ ref
        w = Vector{Float64}(undef, length(kv))
        for m in eachindex(kv)
            kk = kv[m]; kk == 0 && (w[m] = 0.0; continue)
            j = idx[m]; t = clamp((log(kk) - lk[j]) / (lk[j+1] - lk[j]), 0.0, 1.0); w[m] = wtab[j] * (1 - t) + wtab[j+1] * t
        end
        W = reshape(w, n, n, n)
        for d in 1:3
            acc = 0.0 + 0.0im
            @inbounds for l in 1:n, j in 1:n, i in 1:n
                k2 = kmag[i, j, l]^2; k2 == 0 && continue
                kd = d == 1 ? kg[i] : d == 2 ? kg[j] : kg[l]
                acc += im * (kf * kd) / k2 * W[i, j, l] * Gk[i, j, l] * px[i] * py[j] * pz[l] * sx[i] * sy[j] * sz[l]
            end
            out[sp][d, iz] = real(acc) / n^3 * CLIGHT_KMS / tab.h
        end
    end
    a = 1 ./ (1 .+ tab.z)
    (; z=copy(tab.z), a, v_c=out[:c], v_b=get(out, :b, nothing), v_g=get(out, :g, nothing))
end

# ----------------------------------------------------------------------------------------------------------------------------
# P7d+: baryon IC fields on a top grid from the CDM element fields (transfer-function ratios), for the tiered / table-frame deep zoom
# ----------------------------------------------------------------------------------------------------------------------------
"""
    cic_ratio_grid(u, fields, w, N) -> (grids::Vector{Array{Float64,3}}, wsum)

Value-weighted CIC of per-element vectors onto an N^3 grid: `grids[c] = Σ w W v_c / Σ w W` (cells with Σ w W below 1e-12 of the max are 0).  `u` is 3 x n box coordinates in [0, 1);
`fields[c]` is a length-n vector, `w` the n weights (volumes).  Because the weights cancel in the ratio, a smooth field sampled by tiers of different particle masses (whose mass deposit is
noisy at the tier interfaces) is transferred without that noise.  Elements within 2 cells of the edge are skipped.
"""
function cic_ratio_grid(u::AbstractMatrix, fields::AbstractVector, w::AbstractVector, N::Int)
    nf = length(fields); num = [zeros(N, N, N) for _ in 1:nf]; den = zeros(N, N, N)
    for e in axes(u, 2)
        gx = u[1, e] * N - 0.5; gy = u[2, e] * N - 0.5; gz = u[3, e] * N - 0.5
        i0 = floor(Int, gx); j0 = floor(Int, gy); k0 = floor(Int, gz)
        (i0 < 2 || j0 < 2 || k0 < 2 || i0 > N - 4 || j0 > N - 4 || k0 > N - 4) && continue
        fx = gx - i0; fy = gy - j0; fz = gz - k0
        for c3 in 0:1, c2 in 0:1, c1 in 0:1
            wt = w[e] * (c1 == 0 ? 1 - fx : fx) * (c2 == 0 ? 1 - fy : fy) * (c3 == 0 ? 1 - fz : fz)
            ii = i0 + c1 + 1; jj = j0 + c2 + 1; kk = k0 + c3 + 1
            den[ii, jj, kk] += wt
            for c in 1:nf; num[c][ii, jj, kk] += wt * fields[c][e]; end
        end
    end
    thr = 1e-12 * maximum(den)
    for c in 1:nf, i in eachindex(den); num[c][i] = den[i] > thr ? num[c][i] / den[i] : 0.0; end
    return num, den
end

"4th-order central divergence of (fx, fy, fz) on a grid of spacing h (non-periodic; the 2-cell rim is 0).  Local: no global ringing from a field that is cut off."
function fd4_div(fx, fy, fz, h)
    N = size(fx, 1); out = zeros(N, N, N)
    d(f, a, b, c, di, dj, dk) = (8 * (f[a+di, b+dj, c+dk] - f[a-di, b-dj, c-dk]) - (f[a+2di, b+2dj, c+2dk] - f[a-2di, b-2dj, c-2dk])) / (12h)
    for k in 3:N-2, j in 3:N-2, i in 3:N-2
        out[i, j, k] = d(fx, i, j, k, 1, 0, 0) + d(fy, i, j, k, 0, 1, 0) + d(fz, i, j, k, 0, 0, 1)
    end
    return out
end

"""
    tf_ratio_filter(f, L, k, R) -> Array

Multiply the Fourier transform of the real N^3 field `f` (periodic box `L` [Mpc/h]) by R(|k|) (linear in log k between the table points `k` [h/Mpc], clamped at both ends) and transform back.
"""
function tf_ratio_filter(f::AbstractArray{<:Real,3}, L, k::AbstractVector, R::AbstractVector)
    N = size(f, 1); F = rfft(Float64.(f)); kf = 2π / L; lk = log.(k)
    for kk in 1:N, jj in 1:N, ii in 1:(N ÷ 2 + 1)
        kx = ii - 1; ky = jj <= N ÷ 2 + 1 ? jj - 1 : jj - 1 - N; kz = kk <= N ÷ 2 + 1 ? kk - 1 : kk - 1 - N
        km = kf * sqrt(kx^2 + ky^2 + kz^2); km == 0 && continue
        x = log(km); j = clamp(searchsortedlast(lk, x), 1, length(k) - 1); t = clamp((x - lk[j]) / (lk[j+1] - lk[j]), 0.0, 1.0)
        F[ii, jj, kk] *= R[j] * (1 - t) + R[j+1] * t
    end
    return irfft(F, N)
end

"""
    cdm_split_amplitudes(tab, iz, fc, fb; k = 100.0) -> (ad, av)

LEGACY (superseded by the species-resolved ICs, `ZoomLPT.Species` + scripts/species/species_ics.jl; selectable only with GAS_IC=lpt GAS_ICAMP=1): a CONSTANT factor cannot be right
because delta_b/delta_c(k) and theta_b/theta_c(k) are scale dependent.  Factors by which a TOTAL-matter (CLASS δ_m) particle displacement / velocity field must be multiplied to give the CDM-only field of a two-fluid start:
δ_m = f_c δ_c + f_b δ_b = (f_c + f_b R_δ) δ_c  =>  ad = 1/(f_c + f_b R_δ), av = 1/(f_c + f_b R_θ) with the CLASS ratios R_δ = d_b/d_cdm, R_θ = t_b/t_cdm at wavenumber `k` [h/Mpc]
and table row `iz`.  (Without it the total matter starts ~8 % low at z = 200 and the DM halo lags the DM-only run.)
"""
function cdm_split_amplitudes(tab::ClassTables, iz::Int, fc::Real, fb::Real; k::Real = 100.0)
    lk = log.(tab.k); x = clamp(log(k), lk[1], lk[end]); j = clamp(searchsortedlast(lk, x), 1, length(lk) - 1); t = (x - lk[j]) / (lk[j+1] - lk[j])
    itp(v) = v[j] * (1 - t) + v[j+1] * t
    Rd = itp(tab.db[iz, :] ./ tab.dc[iz, :]); Rt = itp(tab.tb[iz, :] ./ tab.tc[iz, :])
    return 1 / (fc + fb * Rd), 1 / (fc + fb * Rt)
end

"""
    topgrid_deconvolve(f, L; kind, gmax = 4) -> Array

Undo the top-grid IC estimator's transfer on the real N^3 field `f` (periodic box `L`): `kind = :cic` divides by the CIC window ∏ sinc²(k_d h/2) (ratio-CIC of v), `kind = :div` by that window times the 4th-order
FD divergence response Σ_d g(k_d) k_d / |k|² with g(k) = (8 sin kh - sin 2kh)/(6 h) (δ_c = -fd4_div of the ratio-CIC displacement).  The gain is capped at `gmax` (the response → 0 at the grid Nyquist).
Without it the baryon IC at the core scale (k ~ 100-400 h/Mpc for h_top = 0.0078) is ~30-50 % too weak and the baryons collapse late.
"""
function topgrid_deconvolve(f::AbstractArray{<:Real,3}, L; kind::Symbol, gmax::Real = 4.0)
    N = size(f, 1); h = L / N; F = rfft(Float64.(f)); kf = 2π / L
    sinc2(x) = x == 0 ? 1.0 : (sin(x / 2) / (x / 2))^2
    gfd(k) = k == 0 ? 1.0 : (8 * sin(k * h) - sin(2 * k * h)) / (6 * h * k)          # FD4 derivative response / k
    for kk in 1:N, jj in 1:N, ii in 1:(N ÷ 2 + 1)
        kx = kf * (ii - 1); ky = kf * (jj <= N ÷ 2 + 1 ? jj - 1 : jj - 1 - N); kz = kf * (kk <= N ÷ 2 + 1 ? kk - 1 : kk - 1 - N)
        k2 = kx^2 + ky^2 + kz^2; k2 == 0 && continue
        W = sinc2(kx * h) * sinc2(ky * h) * sinc2(kz * h)
        R = kind === :cic ? W : W * (gfd(kx) * kx^2 + gfd(ky) * ky^2 + gfd(kz) * kz^2) / k2
        F[ii, jj, kk] *= min(1 / max(R, 1e-12), gmax)
    end
    return irfft(F, N)
end

"""
    gas_ics_fields(u, s, p, w, N, L, tab, iz) -> NamedTuple (δ_c, δ_b, vc, vb, cover)

LEGACY (GAS_IC=lpt only; the default is the species-resolved per-level gas of `ZoomLPT.Species`).  Baryon fields on the N^3 top grid from the CDM ELEMENT fields (particles and zone-S shell together): `u` 3 x n box coordinates, `s` 3 x n frame-relative displacement [Mpc/h] and `p` 3 x n
frame-relative momentum (a²dx/dt, H0 = 1, [Mpc/h]); `w` the volumes.  δ_c = -∇·s (first order, 4th-order FD on the ratio-CIC grid), v_c = p / L (code velocity); then
δ_b = δ_c + F⁻¹[(d_b/d_cdm - 1) δ_c] and v_b = F⁻¹[(t_b/t_cdm) v_c] with the CLASS (Newtonian gauge) transfer ratios at the table row `iz`.  The uniform streaming (k below the grid's fundamental) is NOT here:
the caller adds v_bc.  `cover` = Σ w W > 0 mask.
"""
function gas_ics_fields(u, s, p, w, N::Int, L::Real, tab::ClassTables, iz::Int; deconv::Bool = false)
    g, den = cic_ratio_grid(u, [view(s, 1, :), view(s, 2, :), view(s, 3, :), view(p, 1, :), view(p, 2, :), view(p, 3, :)], w, N)
    h = L / N
    δc = -fd4_div(g[1], g[2], g[3], h)
    deconv && (δc = topgrid_deconvolve(δc, L; kind = :div))
    Rd = tab.db[iz, :] ./ tab.dc[iz, :]; Rt = tab.tb[iz, :] ./ tab.tc[iz, :]
    δb = δc .+ tf_ratio_filter(δc, L, tab.k, Rd .- 1)
    vc = ntuple(c -> (deconv ? topgrid_deconvolve(g[3+c], L; kind = :cic) : g[3+c]) ./ L, 3)
    vb = ntuple(c -> tf_ratio_filter(vc[c], L, tab.k, Rt), 3)
    return (; δc, δb, vc, vb, cover = den .> 0)
end

# ----------------------------------------------------------------------------------------------------------------------------
# the output structure
# ----------------------------------------------------------------------------------------------------------------------------
"""
    TwoFluidICs

Two-fluid initial conditions at `zstart` for the P7c BlockAMR hybrid zoom.  Everything is FRAME-RELATIVE: positions [comoving Mpc/h] relative to the target's Lagrangian centre `target.q_ref`;
velocities [km/s proper peculiar, Newtonian gauge] relative to the CDM bulk velocity `frame.V_c` at the target (the CDM-centred frame of P7c).  Fields:
- `zstart, astart, cosmo`
- `target`  (q_ref [Mpc/h true frame], L, descriptor, levelmin/max, R_region)
- `frame`   (V_c, V_b, V_gamma, v_bc = V_b - V_c, v_gamma_c = V_gamma - V_c, dVc_highk = V_c(nested) - V_c(root-only linear history) = CDM velocity from modes above the root Nyquist (missing from `vgamma.v_c`; add it to `vgamma.v_c` for the CDM-frame drag target)  [km/s, absolute region means], disp_c = absolute CDM displacement of the frame [Mpc/h])
- `cdm`     (x 3xN, v 3xN, q 3xN lattice [rel. target], mass [Msun/h] per particle, dx lattice spacing [Mpc/h], level)
- `gas`     (n, dx, origin (rel. target, centre of cell 1), delta_b (n^3), v (3 x n^3 flattened, [km/s] relative to V_c, column-major i fastest), T [K], xe, delta_b_smooth_level)
- `vgamma`  (z, a, v_g, v_c, v_b: linear-theory absolute vectors [km/s] 3 x nz at the target; v_g_rel = v_g - v_c is the Compton-drag target in the CDM frame)
- `recomb`  (z, xe, Tb from the CLASS thermodynamics = the history that the transfer functions were computed with; source string)
- `provenance` (Dict)
"""
struct TwoFluidICs
    zstart::Float64; astart::Float64
    cosmo::NamedTuple; target::NamedTuple; frame::NamedTuple
    cdm::NamedTuple; gas::NamedTuple; vgamma::NamedTuple; recomb::NamedTuple
    provenance::Dict{String,Any}
end

"Linear-theory photon (drag reference) velocity relative to the CDM frame at scale factor `a` [km/s, 3-vector] (linear interpolation in a)."
function vgamma_of_a(ics::TwoFluidICs, a::Real)
    A = ics.vgamma.a; o = sortperm(A); A = A[o]; V = (ics.vgamma.v_g .- ics.vgamma.v_c)[:, o]
    (a < A[1] - 1e-12 || a > A[end] + 1e-12) && error("a=$a outside the tabulated range $(A[1])..$(A[end])")
    j = clamp(searchsortedlast(A, a), 1, length(A) - 1); t = (a - A[j]) / (A[j+1] - A[j])
    Tuple(V[:, j] .* (1 - t) .+ V[:, j+1] .* t)
end

"""
    drag_target_of_a(ics, a) -> NTuple{3}

P7c: the Compton-drag target velocity in the CDM-centred frame [km/s] = `vgamma_of_a(ics, a)` - `frame.dVc_highk`.  `vgamma_of_a` is the photon velocity relative to the ROOT-level
(k < Nyquist of the root) CDM velocity; the frame of the run is the nested region-mean CDM velocity V_c = v_c(root) + dVc_highk, so the frame-relative photon velocity subtracts the
offset (checked: equals `frame.v_gamma_c` at a_start; the sign "+ dVc_highk" in the P7b design note is the opposite convention).  dVc_highk is held constant in a (it is the CDM velocity from
modes above the root Nyquist; its growth with a is not modelled: the weak point of the target at z <~ 500, see the P7c report).
"""
function drag_target_of_a(ics::TwoFluidICs, a::Real)
    v = vgamma_of_a(ics, a)
    return ntuple(d -> v[d] - ics.frame.dVc_highk[d], 3)
end

"""
    build_twofluid_ics(; resdc, resdb, resGc, resGb, lev_dc, lev_db, L, c, R_region, R_ics, tab, iz0, vhist, thermo, descriptor, ...)

Assemble the structure from the DeepDisp results of the four species fields (finest patch, reference cell `c` = 1-based index in the finest patch).
- CDM particles: one per finest-level cell with centre within `R_ics` of the target; x = (q - q_ref) + psi'[F_dc](q), v = (c/h) psi'[G_c](q).
- Gas grid: the cube of finest-level cells within `n_gas` cells; delta_b = F_db at the cell (MUSIC value, includes the CLASS sub-Silk behaviour: δ_b/δ_c -> forced ~1e-3 at z_start),
  v = (c/h) (psi'[G_b](q) + V_b - V_c) with the uniform streaming included.
"""
function build_twofluid_ics(; resdc, resdb, resGc, resGb, lev_dc, lev_db, L, c, q_ref, R_region, R_ics, n_gas, tab::ClassTables, iz0::Int, vhist, thermo,
                            descriptor="", cosmo, provenance=Dict{String,Any}(), Tcmb0=2.7255)
    fin = resdc[end]; dx = L / 2.0^fin.l; zs = tab.z[iz0]; as = 1 / (1 + zs); cf = CLIGHT_KMS / tab.h
    Vc = cf .* abs_value(resGc); Vb = cf .* abs_value(resGb)
    mc = ball_mean(resGc, L, c, R_region); mb = ball_mean(resGb, L, c, R_region)
    Vc_reg = cf .* collect(mc); Vb_reg = cf .* collect(mb); vbc = Vb_reg .- Vc_reg
    # CDM particles
    m = ceil(Int, R_ics / dx); N = 0
    sel = Tuple{Int,Int,Int}[]
    for k in -m:m, j in -m:m, i in -m:m
        (i^2 + j^2 + k^2) * dx^2 <= R_ics^2 || continue
        ii, jj, kk = c[1] + i, c[2] + j, c[3] + k
        (1 <= ii <= fin.n[1] && 1 <= jj <= fin.n[2] && 1 <= kk <= fin.n[3]) || error("R_ics leaves the finest patch")
        push!(sel, (ii, jj, kk))
    end
    N = length(sel); x = zeros(3, N); v = zeros(3, N); q = zeros(3, N)
    Gc = resGc[end]; Dc = resdc[end]
    for (p, (ii, jj, kk)) in enumerate(sel)
        for d in 1:3
            q[d, p] = (([ii, jj, kk][d] - c[d])) * dx
            x[d, p] = q[d, p] + Dc.ψ[ii, jj, kk, d]
            v[d, p] = cf * (Gc.ψ[ii, jj, kk, d] + Gc.V[d]) - Vc_reg[d]          # velocity relative to the CDM frame (region mean)
        end
    end
    mass = RHO_CRIT_H2 * cosmo.Omega_c * dx^3
    # gas grid
    ng = n_gas; lo = ntuple(d -> c[d] - ng ÷ 2, 3)
    all(lo .>= 1) && all(lo .+ ng .- 1 .<= fin.n) || error("gas cube leaves the finest patch")
    Gb = resGb[end]; Db = lev_db[end]
    δb = zeros(Float32, ng, ng, ng); vg = zeros(Float32, 3, ng^3)
    for kz in 1:ng, jy in 1:ng, ix in 1:ng
        ii, jj, kk = lo[1] + ix - 1, lo[2] + jy - 1, lo[3] + kz - 1
        δb[ix, jy, kz] = Db.δ[ii, jj, kk]
        p = ix + ng * (jy - 1) + ng^2 * (kz - 1)
        for d in 1:3; vg[d, p] = cf * (Gb.ψ[ii, jj, kk, d] + Gb.V[d]) - Vc_reg[d]; end
    end
    # thermodynamics at z_start from the CLASS history
    j = clamp(searchsortedlast(-thermo.z, -zs), 1, length(thermo.z) - 1); t = (zs - thermo.z[j]) / (thermo.z[j+1] - thermo.z[j])
    xe = thermo.xe[j] * (1 - t) + thermo.xe[j+1] * t; Tb = thermo.Tb[j] * (1 - t) + thermo.Tb[j+1] * t
    frame = (; V_c=Vc_reg, V_b=Vb_reg, V_gamma=vhist.v_g[:, iz0], v_bc=vbc, v_gamma_c=vhist.v_g[:, iz0] .- Vc_reg, disp_c=abs_value(resdc), V_c_cell=Vc, V_b_cell=Vb, dVc_highk=Vc_reg .- vhist.v_c[:, iz0])
    tgt = (; q_ref=collect(q_ref), L, descriptor, levelmin=resdc[1].l, levelmax=fin.l, R_region, R_ics, dx_fine=dx, c)
    gas = (; n=ng, dx, origin=collect((lo .- c) .* dx), delta_b=δb, v=vg, T=Tcmb_at(zs; Tcmb0), T_class=Tb, xe, delta_b_rms=std(δb))
    vgam = (; z=vhist.z, a=vhist.a, v_g=vhist.v_g, v_c=vhist.v_c, v_b=vhist.v_b)
    TwoFluidICs(zs, as, cosmo, tgt, frame, (; x, v, q, mass, dx, level=fin.l, N), gas, vgam, (; z=thermo.z, xe=thermo.xe, Tb=thermo.Tb, source="CLASS thermodynamics (RECFAST/HyRec as configured in the same CLASS run as the transfer functions)"), provenance)
end

"Write the structure to HDF5 (all arrays + provenance strings)."
function write_twofluid_h5(path, ics::TwoFluidICs)
    h5open(path, "w") do f
        f["zstart"] = ics.zstart; f["astart"] = ics.astart
        for (g, nt) in (("cosmo", ics.cosmo), ("target", ics.target), ("frame", ics.frame), ("cdm", ics.cdm), ("gas", ics.gas), ("vgamma", ics.vgamma), ("recomb", ics.recomb))
            gg = create_group(f, g)
            for (k, v) in pairs(nt); gg[String(k)] = v isa Tuple ? collect(v) : v; end
        end
        pg = create_group(f, "provenance"); for (k, v) in ics.provenance; pg[k] = string(v); end
    end
end

end # module TwoFluid
