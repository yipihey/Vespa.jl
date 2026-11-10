# T1b / T1c helpers (WP-E): generator tables + 2LPT parent ICs + oracle / LPT zooms.
using DiscoDJNative
include(joinpath(@__DIR__, "t1common.jl"))

"""
    t1_case(δ; Np, L, q_c, R_N, w, Ωm, a0, nsteps, R_out, t_out, l_max) -> NamedTuple
Parent run (2LPT ICs from `parent_ics`, periodic PM), generator table (3LPT, no filter), zone subset.
"""
function t1_case(δ; Np, L, q_c, R_N, w, Ωm = 0.31, a0 = 0.02, nsteps = 160, R_out = 0.44L, t_out = 0.05L, l_max = 24,
                 N_t = 16, verbose = true, order = 3, deconvolve = false)
    h = L / Np; t = 4h
    f = ZL.linear_field(δ; L)
    ics = ZL.parent_ics(f; a_start = a0, Omega_m = Ωm, order = 2)
    a_list = exp.(range(log(a0), 0.0; length = nsteps + 1))
    sim = ZL.PMSim(; mode = :periodic, N = Np, h, Ωm, x = copy(ics[1]), p = copy(ics[2]), V = copy(ics[3]), a = a0, deconvolve)
    q = ZL.lattice(Np, L)
    rec = ZL.ParentRecord(q, sim.V, L)
    ZL.compute_accel!(sim, a0); ZL.record!(rec, sim)
    t0 = time(); ZL.run!(sim, a_list[2:end]; callback = (s, i) -> ZL.record!(rec, s))
    verbose && @printf("  parent run %.1f s\n", time() - t0)
    t0 = time()
    tab = ZL.generate_table(f; q_c, R_N, w, t, order, k_c = Inf, l_max, R_out, t_out, N_t, Omega_m = Ωm, Drange = (0.02, 1.0))
    verbose && @printf("  table %.1f s\n", time() - t0)
    zs = ZL.zone_split(Np, L; q_c, R_N, R_S = R_N + w, t, offset = 1.0)
    xs, ps, Vs, idx = ZL.zone_subset(ics, zs)
    return (; f, ics, a_list, rec, tab, zs, xs, ps, Vs, idx, Np, L, h, Ωm, a0, nsteps, R_N, w, t, sim, deconvolve)
end

"""
    run_zoom(c; mode, far_method, nz_extra, kw...) -> (; out, ecs, zr, prof)
`out` = [(a, errors)] at the start, every 20th step and the end; profile of |Δg|(s) at start/end in `prof`.
"""
function run_zoom(c; mode = :lpt, far_method = :mesh, extra = 10.0, verbose = true, zkw = (;), maxdisp = 0.0, steps_every = 20, label = nothing)
    h = c.h; R_S = c.R_N + c.w
    Nz = 2 * ceil(Int, (R_S + c.t / 2 + maxdisp) / h) + 12
    gm = ZL.GrowthMemo(c.Ωm); D0, dD0 = ZL.growth_at(gm, c.a0)
    kw = (; mesh = (N = Nz, h = h), Ωm = c.Ωm, mode, lmax_far = 24, taper_t = c.t, box = c.L, zkw...)
    kw = (; kw..., oracle_source = c.rec, far_method, R_out = 0.44c.L, t_out = 0.05c.L)
    c.deconvolve && (kw = (; kw..., deconvolve = true))
    zr = ZL.ZoomRun(c.tab, (x = c.xs, p = c.ps, V = c.Vs, a = c.a0); kw...)
    ZL.compute_accel!(zr.sim, c.a0)
    out = Any[]
    e0 = zoom_errors(zr, c.rec, c.idx, 1); push!(out, (c.a0, e0))
    c.nsteps > 0 && ZL.run!(zr, c.a_list[2:end]; callback = (z, i) -> begin
        if i == c.nsteps || i % steps_every == 0
            push!(out, (c.a_list[i+1], zoom_errors(z, c.rec, c.idx, i + 1)))
        end
    end)
    e1 = out[end][2]
    if verbose
        @printf("  %-28s start dg %.2e | end dx %.2e (rms %.2e) dg %.2e | max over run: dx %.2e dg %.2e\n", something(label, string(mode, " ", mode === :oracle ? far_method : "")),
                e0.g, e1.dx, e1.dx_rms, e1.g, maximum(o[2].dx for o in out), maximum(o[2].g for o in out))
    end
    return (; out, zr, e0, e1)
end

"|Δg|/rms g and |Δx|/rmsΨ per particle binned in Lagrangian s (from zone_split)."
function profile_rows(c, e; nb = 16)
    s = c.zs.s[c.idx]
    edges = range(0, c.R_N; length = nb + 1)
    rows = []
    for b in 1:nb
        m = edges[b] .<= s .< edges[b+1]
        any(m) || continue
        push!(rows, (edges[b], edges[b+1], maximum(e.ndg[m]) / e.rmsg, sqrt(mean(e.ndg[m] .^ 2)) / e.rmsg,
                     maximum(e.ndx[m]) / e.rmsPsi, count(m)))
    end
    return rows
end
