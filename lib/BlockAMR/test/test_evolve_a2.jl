# test_evolve_a2.jl — M21 S2 gate (d), spec A2: Sod and Sedov-Taylor with the per-level-step rebuild (regridding at EVERY level step), finest dx = 1/256 reached by AMR
# from a root grid <= 32^3 (Sod: 32 x 8 x 8, Sedov: 32^3), blocks B = 8, L3.  Exact solutions: Sod = exact Riemann (exact_riemann_2gamma.jl), Sedov = R = xi0 (E t^2/rho0)^(1/5).
# Tolerances (spec, fixed in advance): 2 % (L1 rho / p for Sod, shock radius for Sedov); M, P, E to round-off in the periodic box.  Long: BAM_EVOLVE_A2=1 (it is run by hand, logged).
const BA = BlockAMR
@isdefined(_ev_hier) || include(joinpath(@__DIR__, "fixtures_evolve.jl"))

# nested cubes of blocks: level l gets the children of every level-(l-1) block whose origin (level-(l-1) cells) lies in [lo[l], hi[l])
function _a2_nest!(hier, ranges)
    B = hier.B
    for (l, (lo, hi)) in enumerate(ranges)
        plev = hier.levels[l]; lev = BA.ensure_level!(hier, l)
        parents = [s for s in plev.live if all(d -> lo[d] <= Int(plev.meta[s].origin[d]) < hi[d], 1:3)]
        for p in parents, oz in (0, B ÷ 2), oy in (0, B ÷ 2), ox in (0, B ÷ 2)
            add_block!(hier, l, p, (ox, oy, oz); sync = false)
        end
        BA.sync_live!(lev)
    end
    for l in 0:length(hier.levels)-1
        build_level_tables!(hier, l); l >= 1 && build_cf_register!(hier, l)
    end
    return hier
end

function _a2_run!(h, T, pol; dyn::Bool, nprime::Int = 0, log = nothing)
    BA.reset_evolve_regrid_stats!()
    rg = (hh, l, th) -> hh.nstep[1] < nprime ? false : evolve_rebuild!(hh, l, pol; th)
    BA.set_evolve!(h; regrid = rg, dtfun = dyn ? _ev_dtfun(h.cfl) : nothing)
    t = 0.0; dx0 = BA.level_dx(h, 0); nroot = 0; t0 = time()
    while t < T * (1 - 1e-12)
        λ = 0.9f0 * BA.levelstep_root_λ(h); dt = Float64(λ) * dx0
        if t + dt > T; λ = Float32((T - t) / dx0); dt = Float64(λ) * dx0; end
        advance_level_w!(h, 0, λ); t += dt; nroot += 1
        log === nothing || (nroot % 5 == 0 && log(nroot, t, time() - t0))
        nroot > 100_000 && error("runaway")
    end
    BA.clear_evolve!()
    return t, nroot
end

if get(ENV, "BAM_EVOLVE_A2", "0") == "1"
for BE in BACKENDS
BE in (:cpu, :cuda) || continue      # (the CPU run is slow at dx = 1/256: BACKENDS = (:cuda,) runs it on the GPU, under the gpu.lock)

@testset "evolve A2 + regridding at every level step: Sod, finest dx = 1/256 from a 32x8x8 root, vs the exact Riemann solution (2 %) [$BE]" begin
    γ = 5 / 3; T = 0.08
    pol = BlockRefinementPolicy(; dthresh = 0.13, nbuf = 2, every = 1, lmax = 3)
    for (name, dyn) in (("natural dt_need", false), ("varying dt_need", true))
        h = AMRHierarchy(; nbase = (32, 8, 8), B = 8, ng = 2, backend = BE, T = Float32, nsp = 0, gamma = γ, cfl = 0.3, Lcap = 3, scheme = :rk2)
        init_base_level!(h); build_level_tables!(h, 0); set_ic!(h, 0, _sod_ic)
        for _ in 1:10
            ch = evolve_rebuild!(h, 0, pol)
            for l in 1:length(h.levels)-1; isempty(h.levels[l + 1].live) || set_ic!(h, l, _sod_ic); end
            ch || break
        end
        M0, _, _, _, E0 = total_conserved(h)
        c0 = _ev_cells(h); pscale = sum(c0.ρ .* c0.dV)
        t, nroot = _a2_run!(h, T, pol; dyn, log = (n, t, w) -> (println("  Sod $name root step $n t=$(round(t, digits = 5)) wall=$(round(w, digits = 1)) s live=", [length(l.live) for l in h.levels]); flush(stdout)))
        c = _ev_cells(h)
        num = 0.0; den = 0.0; nump = 0.0; denp = 0.0
        for i in eachindex(c.l)
            ρe, ue, pe = _sod_exact(c.x[i], t, γ)
            num += abs(c.ρ[i] - ρe) * c.dV[i]; den += ρe * c.dV[i]
            nump += abs(c.P[i] - pe) * c.dV[i]; denp += pe * c.dV[i]
        end
        ce = _cons_err(h, M0, pscale, E0)
        st = BA.EVOLVE_RGSTAT
        lev_cells = [count(==(l), c.l) for l in 0:3]
        # the region that contains waves at the final time (|rho|, |u| or |p| differ from the initial state by > 1 % of it) must be entirely at the finest level (S1's cube patch left 44 % of the x-lines coarse)
        wv = 0.0; wf = 0.0
        for i in eachindex(c.l)
            ρe, ue, pe = _sod_exact(c.x[i], t, γ); ρ0, p0 = (0.3 <= c.x[i] < 0.7) ? (1.0, 1.0) : (0.125, 0.1)
            (abs(ρe - ρ0) > 0.01 * ρ0 || abs(ue) > 0.01 || abs(pe - p0) > 0.01 * p0) || continue
            wv += c.dV[i]; c.l[i] == 3 && (wf += c.dV[i])
        end
        frac_fine = wf / wv
        @info "A2 Sod + regrid [$name]" t nroot wave_region_volume_fraction_at_finest = frac_fine L1_rho = num / den L1_p = nump / denp ce.dM ce.dP ce.dE leaf_cells_by_level = lev_cells nstep = h.nstep rebuilds = Dict(l => (Int(v[1]), Int(v[2]), Int(v[3]), Int(v[4]), round(v[5], digits = 1), Int(v[6])) for (l, v) in st)
        @test frac_fine >= 0.999
        @test num / den < 0.02
        @test nump / denp < 0.02
        @test ce.dM < 3e-5 && ce.dP < 3e-5 && ce.dE < 3e-5
        @test sum(v[3] for v in values(st)) > 0 && sum(v[4] for v in values(st)) >= 0
    end
end

@testset "evolve A2 + regridding at every level step: Sedov-Taylor, finest dx = 1/256 from a 32^3 root: shock radius vs exact (2 %) [$BE]" begin
    ξ0 = 1.15167; σ = 1.2 / 64; E0 = 1.0; γ = 5 / 3
    pol = BlockRefinementPolicy(; dthresh = 1.02, nbuf = 2, every = 1, lmax = 3)
    for Rt in (0.2, 0.3), (name, dyn) in (("natural dt_need", false), ("varying dt_need", true))
        h = AMRHierarchy(; nbase = (32, 32, 32), B = 8, ng = 2, backend = BE, T = Float32, nsp = 0, gamma = γ, cfl = 0.3, Lcap = 3, scheme = :rk2)
        init_base_level!(h)
        # initial refinement from the IC (the density criterion sees nothing in a uniform medium): nested centred cubes, L1 [0.25,0.75), L2 [0.375,0.625), L3 [0.4375,0.5625)
        _a2_nest!(h, [((8, 8, 8), (24, 24, 24)), ((24, 24, 24), (40, 40, 40)), ((56, 56, 56), (72, 72, 72))])
        prof = sedov(σ, E0, 1e-5)
        for l in 0:3; set_ic!(h, l, prof); end
        M0, _, _, _, Etot = total_conserved(h)
        T = (Rt / ξ0)^2.5 * sqrt(1.0 / E0)
        t, nroot = _a2_run!(h, T, pol; dyn, nprime = 2, log = (n, t, w) -> (println("  Sedov R=$Rt $name root step $n t=$(round(t, digits = 5)) wall=$(round(w, digits = 1)) s live=", [length(l.live) for l in h.levels]); flush(stdout)))
        Rex = ξ0 * (E0 * t^2)^0.2
        c = _ev_cells(h)
        Rnum = _sedov_radius(c; dr = BA.level_dx(h, 3))
        ce = _cons_err(h, M0, M0, Etot)
        st = BA.EVOLVE_RGSTAT
        @info "A2 Sedov + regrid R=$Rt [$name]" t nroot Rex Rnum rel = (Rnum - Rex) / Rex ce.dM ce.dP ce.dE leaf_cells_by_level = [count(==(l), c.l) for l in 0:3] nstep = h.nstep rebuilds = Dict(l => (Int(v[1]), Int(v[2]), Int(v[3]), Int(v[4]), round(v[5], digits = 1), Int(v[6])) for (l, v) in st)
        @test abs(Rnum - Rex) / Rex < 0.02
        @test ce.dM < 3e-5 && ce.dP < 3e-5 && ce.dE < 3e-5
    end
end
end
end
