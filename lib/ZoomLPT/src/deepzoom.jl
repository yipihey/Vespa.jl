# deepzoom.jl — ADR-0008 P5 core (pure ZoomLPT: no MUSIC process handling, that lives in scripts/p5_driver/prepare_deep_zoom.jl).
#
#   DeepZoomSpec                      the whole recipe of one embedded zoom (universe, target, region criterion, levels, dark-matter model)
#   tophat_profile / crossing_radius  the T4 local criterion r_τ on a nested source (δ̄_lin(<r) at D(z_end), first crossing below τ; R_N = r_τ)
#   deep_zoom_levels                  levelmax and MUSIC refinement-region geometry from R_N, R_T = shell_factor·R_N
#   hybrid_particles                  multi-mass particle set (every INSIDE own cell with s < R_T: fine + 2³/4³ merged shells = MUSIC levels) in the ICs
#                                     format of BlockAMR's HybridZoom, stored RELATIVE to the target;  write_deep_zoom_ics / read_deep_zoom_ics
# Conventions as everywhere: x = q + Σ Dⁿψ_n (D-time, ψ₂ with −3/7 inside), p = a³E D′ Σ n Dⁿ⁻¹ψ_n, H0 = 1, V = cell volume (Mpc/h)³.

export DeepZoomSpec, tophat_profile, crossing_radius, deep_zoom_levels, hybrid_particles, write_deep_zoom_ics, read_deep_zoom_ics

"""
    DeepZoomSpec(; name, descriptor, boxlength=100, zstart=50, cosmology, transfer, wimp, levelmin=7, target, z_end=20, tau=0.4, shell_factor=2,
                   w_factor=0.64, fine_per_RN=37, levelmax=nothing, parent_level=9, filter_kc_fac=0.5, filter_n=6, l_max=24, psi_provider=:auto)

* universe: PANPHASIA `descriptor` (e.g. `"[Panph1,L9,(53,81,107),S1,CH-999,NAME]"`), `boxlength` (Mpc/h), `zstart`, `cosmology` = NamedTuple
  `(; Omega_m, Omega_L, Omega_b, H0, sigma_8, n_s)` (default Planck-like; the driver uses `ZeroRadiation = yes`), `transfer` = `""` (Eisenstein–Hu table
  from MUSIC) or the path of a `camb_file` table (CLASS / `scripts/deep_ics/make_tf.jl` WIMP table), `wimp` free text for provenance.
* target: `(; centre = (x,y,z))` in Mpc/h or `(; mass = M_☉/h, select = :peak)` = the highest top-hat(R_L) linear overdensity of the parent run
  (a Lagrangian peak catalogue of one), `z_end`, `tau` (T4 local criterion; R_N = r_τ(τ, D(z_end))), `R_N` may be forced.
* levels: R_T = `shell_factor`·R_N (merged shells 2³/4³ = the MUSIC levels inside R_T), zone-S width w = `w_factor`·R_T, `levelmax` = coarsest level with
  `dx ≤ R_N/fine_per_RN` (unless given), `parent_level` = unigrid level of the parent run, `levelmin`.
* outside filter: super-Gaussian k_c = `filter_kc_fac`·k_Nyq(levelmin), order `filter_n`.
* `psi_provider`: `:auto` (MUSIC displacements if levelmax ≤ 25, else error asking for a provider) or a function `f(ld) -> (psi1, psi2, V1, V2)`
  (see `nested_sources`).
"""
Base.@kwdef struct DeepZoomSpec
    name::String
    descriptor::String
    boxlength::Float64 = 100.0
    zstart::Float64 = 50.0
    cosmology::NamedTuple = (; Omega_m=0.3099, Omega_L=0.6901, Omega_b=0.0488, H0=67.74, sigma_8=0.8159, n_s=0.9667)
    transfer::String = ""
    wimp::String = ""
    levelmin::Int = 7
    target::NamedTuple
    z_end::Float64 = 20.0
    tau::Float64 = 0.4
    R_N::Union{Nothing,Float64} = nothing
    shell_factor::Float64 = 2.0
    w_factor::Float64 = 0.64
    fine_per_RN::Float64 = 37.0
    levelmax::Union{Nothing,Int} = nothing
    parent_level::Int = 9
    filter_kc_fac::Float64 = 0.5
    filter_n::Float64 = 6.0
    l_max::Int = 24
    psi_provider::Any = :auto
end

"""
    tophat_profile(qrel, delta, V, radii) -> y

δ̄(<r) = Σ_{s<r} V δ / Σ_{s<r} V for each r in `radii` (cells by centre distance `s = |qrel|` from the target; `delta` at D = 1).  Multiply by D(z_end).
"""
function tophat_profile(qrel::AbstractMatrix, delta::AbstractVector, V::AbstractVector, radii::AbstractVector)
    s = vec(sqrt.(sum(abs2, qrel; dims=1)))
    o = sortperm(s); ss = s[o]; cv = cumsum(V[o]); cd = cumsum(V[o] .* delta[o])
    y = similar(float.(radii))
    for (i, r) in enumerate(radii)
        k = searchsortedlast(ss, r)
        y[i] = k == 0 ? NaN : cd[k] / cv[k]
    end
    return y
end

"First crossing of `y` from ≥ τ to < τ (log-linear interpolation in r), starting at `rstart`; NaN if none (T4 `env_t4.jl`)."
function crossing_radius(r::AbstractVector, y::AbstractVector, τ::Real; rstart::Real=first(r))
    i0 = findfirst(>=(rstart), r)
    i0 === nothing && return NaN
    for i in i0:length(r)-1
        if y[i] >= τ && y[i+1] < τ
            f = (y[i] - τ) / (y[i] - y[i+1]); return exp(log(r[i]) + f * (log(r[i+1]) - log(r[i])))
        end
    end
    return NaN
end

"""
    deep_zoom_levels(spec, R_N) -> (; R_T, w, levelmax, dx_fine, ref_extent)

`levelmax` from `fine_per_RN`; `ref_extent` = full side of the finest MUSIC patch as a box fraction: 2(R_N + 8 dx_fine)/L.  MUSIC does not put the patch exactly on `ref_center`
(observed +0.3..0.45 h⁻¹Mpc in one axis at levelmin 7); the driver reads the actual centre back with `music_level_center` and re-centres `ref_center` once.
"""
function deep_zoom_levels(spec::DeepZoomSpec, R_N::Real)
    L = spec.boxlength
    lmax = spec.levelmax !== nothing ? spec.levelmax : max(spec.levelmin + 2, ceil(Int, log2(L * spec.fine_per_RN / R_N)))
    dx0 = L / 2^spec.levelmin
    return (; R_T=spec.shell_factor * R_N, w=spec.w_factor * spec.shell_factor * R_N, levelmax=lmax, dx_fine=L / 2^lmax,
            ref_extent=2 * (R_N + 8 * L / 2^lmax) / L)
end

"""
    hybrid_particles(src::NestedSources, R_T; a0, Omega_m, order=src.order) -> NamedTuple

The multi-mass N-body particle set of the hybrid zoom from the INSIDE nested sources: every own cell with centre distance s < R_T from the target is one particle of
mass V = dx_ℓ³ (single / 2³ / 4³ ... = MUSIC levels ℓ_max, ℓ_max−1, ...), at x = q + Σ Dⁿψ_n, p = a³E D′ Σ n Dⁿ⁻¹ψ_n (D = D(a0) of `growth_D`).  Positions are returned
RELATIVE to the frame centre `x_c0 = q_ref + Σ Dⁿ m_n` (m_n = V-weighted mean ψ_n of the set, = the table's frame when `mean_psi = nested_mean_psi(src, R_T)`):
`xrel` (3×n Float64, exact to 1e-16 of the distance), `p` (absolute canonical momentum), `V`, `level`, `qrel`.
"""
function hybrid_particles(src::NestedSources, R_T::Real; a0::Real, Omega_m::Real, order::Int=src.order)
    D0 = growth_D(a0; Ωm=Omega_m); Dp = growth_dDda(a0; Ωm=Omega_m)
    pref = a0^3 * pm_E(a0, Omega_m) * Dp
    ids = [e for e in 1:length(src) if sqrt(src.qrel[1, e]^2 + src.qrel[2, e]^2 + src.qrel[3, e]^2) < R_T]
    isempty(ids) && error("hybrid_particles: no cell inside R_T = $R_T")
    n = length(ids)
    m = nested_mean_psi(src, R_T)                                   # absolute, 3×order
    xrel = Matrix{Float64}(undef, 3, n); p = zeros(3, n); qrel = src.qrel[:, ids]
    for (a, e) in enumerate(ids), c in 1:3
        v = src.qrel[c, e]; Dn = 1.0
        for o in 1:order
            psi_abs = src.psi[o][c, e] + src.bulk[c, o]
            p[c, a] += pref * o * Dn * psi_abs
            Dn *= D0
            v += Dn * (psi_abs - m[c, o])
        end
        xrel[c, a] = v
    end
    xc0 = copy(src.q_ref); Dn = 1.0
    for o in 1:order
        Dn *= D0; xc0 .+= Dn .* m[:, o]
    end
    lev = [src.levels[Int(src.li[e])] for e in ids]
    return (; xrel, p, V=src.V[ids], level=lev, qrel, x_c0=xc0, a_start=Float64(a0), D0, mean_psi=m, q_ref=copy(src.q_ref), R_T=Float64(R_T))
end

"Write the hybrid IC file (`format = deepzoom-ics/1`): relative positions + frame centre; readable by `read_deep_zoom_ics` (and, via its `x`, by `HybridZoom`)."
function write_deep_zoom_ics(path::AbstractString, ic; attrs=Dict{String,Any}())
    HDF5.h5open(path, "w") do h
        a = HDF5.attributes(h)
        a["format"] = "deepzoom-ics/1"; a["a_start"] = ic.a_start; a["R_T"] = ic.R_T; a["q_ref"] = ic.q_ref; a["x_c0"] = ic.x_c0
        a["x_frame"] = "relative to x_c0 (xrel); world x = x_c0 + xrel"
        for (k, v) in attrs; HDF5.haskey(a, String(k)) || (a[String(k)] = v); end
        h["xrel"] = ic.xrel; h["p"] = ic.p; h["V"] = ic.V; h["level"] = Int64.(ic.level); h["qrel"] = ic.qrel; h["mean_psi"] = ic.mean_psi
    end
    return path
end

"""
    read_deep_zoom_ics(path) -> NamedTuple

The MUSIC2-nested IC reader for `BlockAMR.HybridZoom` (replaces the `read_music2_nested_ics` stub): fields `x` (3×n Float64 WORLD = x_c0 + xrel), `p`, `V`, `level`,
`q` (= qrel), `RT`, `a_start`, `q_c` (= q_ref), plus the exact relative `xrel` and `x_c0`.  Same names as `read_hybrid_ics` so the P3 run scripts take it unchanged.
World `x` is a Float64 sum, so it is exact only to ~1e-14 h⁻¹Mpc: fine for levels ≲ 35 (the HybridZoom domain coordinates themselves are Float32 box fractions).
"""
function read_deep_zoom_ics(path::AbstractString)
    HDF5.h5open(path, "r") do h
        a = HDF5.attributes(h)
        read(a["format"]) == "deepzoom-ics/1" || error("read_deep_zoom_ics($path): not a deepzoom-ics/1 file")
        xrel = read(h["xrel"]); xc0 = read(a["x_c0"])
        (; x=xrel .+ xc0, xrel, x_c0=xc0, p=read(h["p"]), V=read(h["V"]), level=Int.(read(h["level"])), q=read(h["qrel"]), RT=read(a["R_T"]),
           RN=haskey(a, "R_N") ? read(a["R_N"]) : NaN, a_start=read(a["a_start"]), q_c=read(a["q_ref"]), target="deepzoom")
    end
end
