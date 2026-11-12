# P6a (ADR-0008): target selection for DeepZoomSpec.  Three modes, all resolved to the Lagrangian centre q_c (Mpc/h) before the zoom is prepared:
#
#   (a) explicit centre            target = (; centre = (x, y, z))
#   (b) FoF halo of a parent PM    target = (; halo = (; mass_bin = (Mlo, Mhi), z = 0.0, pick = :most_massive | :most_isolated, level = 8, nsteps = 60, b = 0.2, minnp = 32, iso_frac = 0.3))
#   (c) peak of the smoothed field target = (; mass = M, select = :peak)                      (the P5 behaviour: `select_peak` in prepare_deep_zoom.jl)
#
# (b) runs a PERIODIC GPU PM (ZoomLPT `gpu_periodic`, CIC + FD4, Float32 with hi/lo positions) of the PARENT universe at modest resolution (unigrid MUSIC level `level`, 2LPT, 1 particle per cell),
# from zstart to z, then the grid-linked FoF of scripts/t2a/fof.jl.  Halos are therefore only selectable if the parent RESOLVES them (>= minnp particles, particle mass
# m_p = rho_m (L/2^level)^3); `select_halo_target` errors with the resolved mass range otherwise.  EXTREMELY DEEP targets (microhalos, 1e-6 Msun) are far below any parent: the selection
# must be HIERARCHICAL.  Select at each resolution, then re-zoom:  stage k selects a (sub-)halo in the output of stage k-1 (`select_subtarget`), whose Lagrangian centre is the
# `centre` of the next DeepZoomSpec; each stage's mass range is bounded below by minnp x (its own fine-tier particle mass).  A ~10^-6 Msun target from a 100 Mpc/h parent at level 8
# (m_p ~ 5e9 Msun/h) needs ~ log(5e9/1e-6)/log(~2e3 per stage) ~ 4-5 stages if every stage resolves 3 decades of halo mass; see docs/zoomlpt/reports/P6a_deep_integration.md.
using HDF5, Printf, Statistics, LinearAlgebra
include(joinpath(@__DIR__, "..", "t2a", "fof.jl"))          # fof_halos(X::Matrix{Float32}, L, N; b, minnp) -> (halos, npairs), sorted by size

const RHO_CRIT_H2 = 2.77536627e11          # h^2 Msun / Mpc^3

"Minimum-image wrap of a difference (periodic box `L`)."
mimg(d, L) = d - L * round(d / L)

"Periodic centre of a set of 3-vectors given as columns of `X`: the mean of the minimum-image offsets about the first column (valid when the set is smaller than L/2)."
function periodic_centre(X::AbstractMatrix, L::Real)
    x0 = X[:, 1]
    d = [mimg(X[c, j] - x0[c], L) for c in 1:3, j in 1:size(X, 2)]
    return mod.(x0 .+ vec(mean(d; dims=2)), L)
end

"""
    parent_pm_halos(psi1, psi2, L, Ωm, D_start, a_start; level, z, nsteps, b, minnp) -> (; halos, mass, xeul, qlag, Np, m_p, ...)

Run the periodic GPU PM of the parent from `a_start` to redshift `z` and find FoF halos.  `psi1`, `psi2`: (N^3 x 3) displacement fields at D = 1 (x = q + D psi1 + D^2 psi2,
lattice order x fastest, cell-centred q), N = 2^level.  `xeul` = periodic centre of the member positions at z (Eulerian), `qlag` = periodic centre of the members' LAGRANGIAN
positions (the zoom's `centre`), `mass` in Msun/h.  Needs `using CUDA` in the caller.
"""
function parent_pm_halos(ZL, psi1::Matrix{Float64}, psi2::Matrix{Float64}, L::Real, Ωm::Real, a_start::Real; level::Int, z::Real, nsteps::Int=60, b::Real=0.2, minnp::Int=32, log_=println)
    N = 2^level; n = N^3; h = L / N
    D0 = ZL.growth_D(a_start; Ωm); Dp = ZL.growth_dDda(a_start; Ωm); pref = a_start^3 * ZL.pm_E(a_start, Ωm) * Dp
    q = Matrix{Float64}(undef, 3, n)
    Threads.@threads for k in 1:N
        for j in 1:N, i in 1:N
            e = i + N * (j - 1) + N^2 * (k - 1)
            q[1, e] = (i - 0.5) * h; q[2, e] = (j - 0.5) * h; q[3, e] = (k - 0.5) * h
        end
    end
    x = q .+ D0 .* psi1' .+ D0^2 .* psi2'
    p = pref .* (psi1' .+ 2 * D0 .* psi2')
    V = fill(h^3, n)
    a_end = 1 / (1 + z)
    al = collect(exp.(range(log(a_start), log(a_end), length=nsteps + 1)))
    t0 = time()
    g = ZL.gpu_periodic(x, p, V; N, L, Ωm, a=a_start)
    x = p = nothing; GC.gc()
    ZL.gpu_periodic_run!(g, al[2:end])
    pos = Float32.(ZL.gpu_periodic_positions(g)); Lf = Float32(L); pos .= ifelse.(pos .>= Lf, 0f0, pos); pos .= ifelse.(pos .< 0f0, 0f0, pos)
    log_(@sprintf("parent PM: %d^3 particles, %d steps a %.4f -> %.4f, %.1f s", N, nsteps, a_start, a_end, time() - t0))
    halos, npairs = fof_halos(pos, L, N; b, minnp)
    m_p = RHO_CRIT_H2 * Ωm * h^3
    log_(@sprintf("FoF (b = %.2f, >= %d particles): %d halos, largest %d particles = %.3g Msun/h; particle mass %.3g Msun/h", b, minnp, length(halos), isempty(halos) ? 0 : length(halos[1]), isempty(halos) ? 0.0 : m_p * length(halos[1]), m_p))
    nh = length(halos)
    mass = Float64[m_p * length(hh) for hh in halos]
    xeul = zeros(3, nh); qlag = zeros(3, nh)
    for (ih, hh) in enumerate(halos)
        xeul[:, ih] = periodic_centre(Float64.(pos[:, hh]), L)
        e = hh .- 1
        ql = Matrix{Float64}(undef, 3, length(hh))
        for (a, ee) in enumerate(e)
            ql[1, a] = ((ee % N) + 0.5) * h; ql[2, a] = (((ee ÷ N) % N) + 0.5) * h; ql[3, a] = ((ee ÷ N^2) + 0.5) * h
        end
        qlag[:, ih] = periodic_centre(ql, L)
    end
    return (; halos, mass, xeul, qlag, N, m_p, L, z)
end

"""
    choose_halo(cat, Ωm; mass_bin, pick = :most_massive, iso_frac = 0.3) -> (; index, d_iso_R, candidates)

Choose a halo of the catalogue `cat` (from `parent_pm_halos`) with M in `mass_bin`.  `:most_massive`: the largest M.  `:most_isolated`: the largest d_iso / R_200m, d_iso =
periodic distance (Eulerian, at the catalogue redshift) to the nearest OTHER halo with mass >= iso_frac x M, R_200m = (3M / (4 pi 200 rho_m))^(1/3).
"""
function choose_halo(cat, Ωm::Real; mass_bin, pick::Symbol=:most_massive, iso_frac::Real=0.3)
    Mlo, Mhi = mass_bin
    cand = findall(m -> Mlo <= m <= Mhi, cat.mass)
    isempty(cand) && error("no FoF halo in the mass bin ($(Mlo), $(Mhi)) Msun/h: the parent (particle mass $(cat.m_p) Msun/h, >= minnp particles) resolves " *
                           "$(isempty(cat.mass) ? "no halos" : @sprintf("%.3g .. %.3g Msun/h", minimum(cat.mass), maximum(cat.mass)))." *
                           " Select hierarchically: pick the best resolved parent halo, zoom, and select the sub-target in the zoom output (select_subtarget).")
    rho_m = RHO_CRIT_H2 * Ωm
    diso = zeros(length(cand))
    for (a, ih) in enumerate(cand)
        M = cat.mass[ih]; R = cbrt(3M / (4π * 200 * rho_m)); dmin = Inf
        for jh in eachindex(cat.mass)
            jh == ih && continue
            cat.mass[jh] >= iso_frac * M || continue
            d = sqrt(sum(c -> mimg(cat.xeul[c, jh] - cat.xeul[c, ih], cat.L)^2, 1:3))
            dmin = min(dmin, d)
        end
        diso[a] = dmin / R
    end
    best = pick === :most_massive ? argmax(cat.mass[cand]) : pick === :most_isolated ? argmax(diso) : error("pick must be :most_massive or :most_isolated")
    return (; index=cand[best], d_iso_R=diso[best], candidates=(; index=cand, mass=cat.mass[cand], d_iso_R=diso))
end

"""
    select_halo_target(ZL, spec_target::NamedTuple, psi1, psi2, L, Ωm, a_start; log_) -> (; qc, mass, R_L, xeul, N_particles, d_iso_R, cat)

Mode (b).  `spec_target.halo` keys: `mass_bin`, `z` (default 0), `pick`, `level` (default 8; the caller read psi from that MUSIC level), `nsteps`, `b`, `minnp`, `iso_frac`.
"""
function select_halo_target(ZL, halo::NamedTuple, psi1, psi2, L, Ωm, a_start; log_=println)
    z = get(halo, :z, 0.0); level = get(halo, :level, 8)
    cat = parent_pm_halos(ZL, psi1, psi2, L, Ωm, a_start; level, z, nsteps=get(halo, :nsteps, 60), b=get(halo, :b, 0.2), minnp=get(halo, :minnp, 32), log_)
    ch = choose_halo(cat, Ωm; mass_bin=halo.mass_bin, pick=get(halo, :pick, :most_massive), iso_frac=get(halo, :iso_frac, 0.3))
    ih = ch.index; M = cat.mass[ih]
    RL = cbrt(3M / (4π * RHO_CRIT_H2 * Ωm))
    log_(@sprintf("halo target (%s, M in [%.3g, %.3g], %d candidates): M = %.4g Msun/h (%d particles), R_L = %.4f Mpc/h, Lagrangian centre %s, Eulerian %s at z = %g, d_iso/R200 = %.2f",
                  string(get(halo, :pick, :most_massive)), halo.mass_bin[1], halo.mass_bin[2], length(ch.candidates.index), M, length(cat.halos[ih]), RL,
                  string(round.(cat.qlag[:, ih], digits=4)), string(round.(cat.xeul[:, ih], digits=4)), z, ch.d_iso_R))
    return (; qc=cat.qlag[:, ih], mass=M, R_L=RL, xeul=cat.xeul[:, ih], N_particles=length(cat.halos[ih]), d_iso_R=ch.d_iso_R, candidates=ch.candidates, cat)
end

"""
    select_subtarget(xrel, qrel, m_particle; mass_bin, pick = :most_massive, b = 0.2, minnp = 32, spacing, iso_frac = 0.3) -> (; qc_rel, mass, ...)

Stage-k selection of a sub-target in a ZOOM OUTPUT: `xrel` (3 x n) positions of the FINE-TIER particles (all of one mass `m_particle`, Msun/h) relative to any common origin
(zoom frame; non-periodic), `qrel` (3 x n) their Lagrangian offsets from the zoom's `q_ref`, `spacing` the fine-tier lattice spacing (h^-1 Mpc, sets the FoF linking length b x spacing).
The FoF of scripts/t2a/fof.jl is reused by embedding the region in a periodic box with 3 linking lengths of vacuum on every side.  The returned `qc_rel` is the members'
mean Lagrangian offset: the next stage's `centre` is `q_ref + qc_rel`.
"""
function select_subtarget(xrel::AbstractMatrix, qrel::AbstractMatrix, m_particle::Real; mass_bin, pick::Symbol=:most_massive, b::Real=0.2, minnp::Int=32, spacing::Real,
                          iso_frac::Real=0.3, Ωm::Real=0.3099)
    n = size(xrel, 2)
    lo = vec(minimum(xrel; dims=2)); hi = vec(maximum(xrel; dims=2))
    Lb = maximum(hi .- lo) + 12 * b * spacing
    X = Float32.(xrel .- lo .+ 6 * b * spacing)
    N = max(8, round(Int, Lb / spacing))
    Lb_eff = N * spacing; X .*= Float32(Lb_eff / Lb); Lb = Lb_eff                # cell size = spacing exactly so that ell = b x spacing
    X .= clamp.(X, 0f0, Float32(Lb) * (1 - 1f-6))
    halos, _ = fof_halos(X, Lb, N; b, minnp)
    nh = length(halos)
    mass = [m_particle * length(h) for h in halos]
    xc = hcat([vec(mean(Float64.(xrel[:, h]); dims=2)) for h in halos]...)
    qc = hcat([vec(mean(Float64.(qrel[:, h]); dims=2)) for h in halos]...)
    Mlo, Mhi = mass_bin
    cand = findall(m -> Mlo <= m <= Mhi, mass)
    isempty(cand) && error("select_subtarget: no FoF sub-halo with M in ($(Mlo), $(Mhi)); found $nh halos with M up to $(isempty(mass) ? 0.0 : maximum(mass)) Msun/h (fine-tier particle mass $m_particle, >= $minnp particles)")
    rho_m = RHO_CRIT_H2 * Ωm; diso = zeros(length(cand))
    for (a, ih) in enumerate(cand)
        R = cbrt(3mass[ih] / (4π * 200 * rho_m)); dmin = Inf
        for jh in 1:nh
            (jh == ih || mass[jh] < iso_frac * mass[ih]) && continue
            dmin = min(dmin, norm(xc[:, jh] .- xc[:, ih]))
        end
        diso[a] = dmin / R
    end
    best = pick === :most_massive ? argmax(mass[cand]) : argmax(diso)
    ih = cand[best]
    return (; qc_rel=qc[:, ih], x_rel=xc[:, ih], mass=mass[ih], npart=length(halos[ih]), d_iso_R=diso[best], n_halos=nh, masses=mass, candidates=cand)
end
