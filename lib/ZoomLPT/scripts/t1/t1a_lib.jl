include(joinpath(@__DIR__, "t1common.jl"))
const PARENT_CACHE = Dict{Any,Any}()
function t1a(; Np = 32, nsteps = 40, σ0 = 0.04, Ωm = 0.31, lmax = 24, kernel = :spectral_matched, mesh_phase = :aligned,
             far_method = :mesh, a0 = 0.02, Nz = 0, seed = 11, verbose = true, proj_pad = 1.0, lmin_far = 1, taper_mult = 4.0,
             steps_zoom = nothing, kernel_Mfac = 8, do_run = true, w_frac = 0.12, RN_frac = 0.25, R_out = nothing, zkw = (;))
    h = 1.0; L = Np * h
    a_list = exp.(range(log(a0), 0.0; length = nsteps + 1))
    key = (Np, nsteps, σ0, seed, Ωm, a0)
    if !haskey(PARENT_CACHE, key)
        q, ψ = gaussian_psi(Np, h, σ0, seed)
        t0 = time(); sim, rec = run_parent(q, ψ, Np, h, Ωm, a_list); verbose && @printf("parent: %.1f s\n", time() - t0)
        empty!(PARENT_CACHE); PARENT_CACHE[key] = (q, ψ, sim, rec)
    end
    q, ψ, sim, rec = PARENT_CACHE[key]
    q_c = fill(L / 2, 3); R_N = RN_frac * L; w = w_frac * L; R_S = R_N + w; tt = taper_mult * h
    idxN = ZL.select_zoneN(q, q_c, R_N, L)
    table = make_frame_table(q, ψ, idxN, sim.V, q_c, R_N, R_S, Ωm, a0, 1.0; taper_t = tt, L, lmax)
    Nz == 0 && (Nz = 2 * ceil(Int, (R_S + tt / 2) / h) + 12)
    x0 = rec.X[1][:, idxN]; p0 = copy(sim.p)  # placeholder
    # parent momenta at a0: recompute
    gm = ZL.GrowthMemo(Ωm); D0, dD0 = ZL.growth_at(gm, a0)
    pz = a0^3 * ZL.pm_E(a0, Ωm) * dD0 .* ψ[:, idxN]
    zr = ZL.ZoomRun(table, (x = x0, p = pz, V = sim.V[idxN], a = a0); mesh = (N = Nz, h = h), Ωm, mode = :oracle,
                    oracle_source = rec, lmax_far = lmax, kernel, mesh_phase, far_method, taper_t = tt, proj_pad, lmin_far, kernel_Mfac, R_out, zkw...)
    ZL.compute_accel!(zr.sim, a0)
    out = []
    e0 = zoom_errors(zr, rec, idxN, 1); push!(out, (a0, e0))
    verbose && @printf("a=%.4f  max|Δx|/rmsΨ=%.2e  max|Δg|/rms g=%.2e   (rmsΨ=%.3e rms g=%.3e)\n", a0, e0.dx, e0.g, e0.rmsPsi, e0.rmsg)
    t0 = time()
    do_run && ZL.run!(zr, a_list[2:end]; callback = (z, i) -> begin
        if i == nsteps || i % 10 == 0
            e = zoom_errors(z, rec, idxN, i + 1); push!(out, (a_list[i+1], e))
            verbose && @printf("a=%.4f  max|Δx|/rmsΨ=%.2e  rms=%.2e  max|Δg|/rms g=%.2e\n", a_list[i+1], e.dx, e.dx_rms, e.g)
        end
    end)
    verbose && @printf("zoom: %.1f s\n", time() - t0)
    return (; out, zr, rec, idxN, sim)
end
if abspath(PROGRAM_FILE) == @__FILE__
    t1a()
end
