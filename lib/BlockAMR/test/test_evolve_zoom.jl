# test_evolve_zoom.jl — M21 S3b-2a: the EvolveLevel gas steps under a root step of the two-fluid zoom (`gaszoom_evolve_step!`, evolve_zoom.jl; SPEC.md Amendment 5).  CPU, Float32 fields, root 32^3.
#   E1  phi^n of the root and every level from the new path == hybrid_compute_accel! on the same state, bitwise (1 thread); also the final solve of a step == a force evaluation on the final state;
#   E2  W empty, every level one step per root step, gas source detached: particles, frame and window after 5 steps == gaszoom_step!, bitwise (1 thread);
#   E3  gas source attached: the rms difference of gas velocity, density and DM velocity from gaszoom_step! at a fixed end time falls by >= 3 per halving of the root step and is <= 1e-3 of the rms change of the field;
#   E4  the frame kicks of any partition of the root step add up to kf1 g^n + kf2 g^{n+1} (1e-12); a uniform gas in a uniform frame force has the same velocity on all levels (1e-6).
# (E5 = the existing test files give the same results as at 97276acc: run by hand, see the S3b-2a log.)  BAM_EZ_SEL selects tests (default all); BAM_EZ_FULL=1 runs the three step sizes of E3.
const BA = BlockAMR
@isdefined(_ev_cells) || include(joinpath(@__DIR__, "fixtures_evolve.jl"))
import ChemistryKernels
const CKz = ChemistryKernels
using Random

function _ez_iso(be, N; g = -2.0f-3)
    Np = 2N + 4
    Ĝ = BA.to_device(be, fill(g, (Np ÷ 2 + 1, Np, Np)), Float32)
    pad = BA.device_zeros(be, Float32, (Np, Np, Np)); ĉ = BA.device_zeros(be, ComplexF32, (Np ÷ 2 + 1, Np, Np))
    mulf(dst, p, src) = p === :f ? (dst .= ComplexF32.(view(src, 1:size(dst, 1), :, :)); dst) :
                                   (fill!(dst, 0.0f0); view(dst, 1:size(src, 1), :, :) .= real.(src); dst)
    return BA.IsolatedTopgrid(be, N, Np, 1.0 / N, Ĝ, pad, ĉ, :f, :b, mulf)
end
function _ez_spec(be; pot = 1.0, gf = (1e-4, -2e-4, 5e-5))
    nl = 9
    dv(x) = BA.to_device(be, Float32.(x), Float32)
    ext = BA.ExternalField(2, 1, 0.5, 1.0, dv(fill(0.9, nl)), dv(fill(0.1, nl)), dv(ones(nl)), dv(ones(nl)), BA.device_zeros(be, Float32, (nl,)))
    alm = [0.0, 2e-3, -1e-3, 3e-3, 1e-4, -2e-4, 3e-4, 1e-4, -1e-4] .* pot
    rs = range(0.75, 0.85; length = 17)
    hole = BA.ZoomHole(be, 0.75, 0.85, -1e-3 * pot, 0.0, [-1e-3 * pot / r for r in rs], [1e-3 * pot / r^2 for r in rs])
    return BA.ZoomSpec(; Ωm = 0.3, L = 1.0, frame_state = a -> (a, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), gf, (0.0, 0.0, 0.0)), alm_at = D -> alm .* (D / 0.02),
                       kick_factor = (a1, a2) -> 2 * (sqrt(a2) - sqrt(a1)), drift_factor = (a1, a2) -> 2 * (a1^-0.5 - a2^-0.5), ext, hole, shell = nothing)
end
function _ez_ic(; n = 12_000, mass = 0.05, vamp = 1e-3, sig = 0.03)
    rng = Xoshiro(1234); ng_ = round(Int, 0.7n)
    x = clamp.(hcat(sig .* randn(rng, 3, ng_), 0.3 .* (rand(rng, 3, n - ng_) .- 0.5)), -0.16, 0.16)
    return x, vamp .* randn(rng, 3, n), fill(mass / n, n)
end

# two-fluid fixture: synthetic HybridZoom (as test_overlap.jl) + a gas hierarchy (nsp = 2, RK2) on the same levels; static levels (policy off after the build)
function _ez_make(; rhogas = 0.16, amp = 0.1, e = 1.0e-4, v = (0.0, 0.0, 0.0), giso = -2.0f-3, pot = 1.0, mass = 0.05, dyn = true, attach = false, n = 12_000, nl = 2, freeze = false, mass_after = nothing, bare = false, nreg = 3, vamp = 1e-3, sig = 0.03, gf = (1e-4, -2e-4, 5e-5))
    be = BA.backend(:cpu); N = 32
    hier = AMRHierarchy(; nbase = (N, N, N), ng = 3, B = 8, backend = :cpu, T = Float32, nsp = 2, gamma = 5 / 3, cfl = 0.3, Lcap = nl, scheme = :rk2)
    BA.init_base_level!(hier); BA.build_level_tables!(hier, 0)
    sp = (CKz.encode_log2sp(1.0f-3), CKz.encode_log2sp(1.0f-9))
    BA.set_gas_bc!(hier; rho = rhogas, v, e, sp)
    ii = 0:N^3-1
    D = rhogas .* (1 .+ amp .* sin.(2π .* (ii .% N) ./ N) .* cos.(2π .* ((ii .÷ N) .% N) ./ N) .* sin.(2π .* (ii .÷ N^2) ./ N .+ 0.3))
    BA.set_level0_gas!(hier; D, vx = fill(v[1], N^3), vy = fill(v[2], N^3), vz = fill(v[3], N^3), e = fill(e, N^3), sp1 = fill(sp[1], N^3), sp2 = fill(sp[2], N^3))
    x, p, V = _ez_ic(; n, mass, vamp, sig)
    pol = BlockRefinementPolicy(; dthresh = 2.0, nbuf = 2, every = 2, lmax = nl, dm_criterion = true)
    hz = HybridZoom(hier, _ez_spec(be; pot, gf), _ez_iso(be, N; g = giso); x_rel = x, p_rel = p, V, a0 = 0.02, mode = :frame, gradient = :fd4amr, amr_levels = nl, policy = pol, regrid_every = 2,
                    mg = (ncycle = 12, mgeps = 1e-5), compensated = true)
    for _ in 1:nreg; BA.tier_regrid!(hz); end
    hz.policy = nothing                                              # static levels
    freeze && (hz.parts.vx .= 0.0f0; hz.parts.vy .= 0.0f0; hz.parts.vz .= 0.0f0)      # (diagnostic: DM at rest)
    bare && (hz.use_hole = false; hz.use_ext = false)                                  # (no hole, no external potential)
    mass_after === nothing || (hz.mass .= Float32(mass_after))                         # (levels built from the real mass, then the DM source switched off)
    dyn && BA.set_dynamic_frame!(hz; source = :l1)
    attach && BA.attach_gas!(hz, BA.GasGravity(be, N; background = BA.to_device(be, fill(Float32(-rhogas), N^3), Float32)))
    gc = GasCosmo(; E = a -> a^-1.5, drift = hz.spec.drift_factor, kick = hz.spec.kick_factor, Ωb = 0.05, Ωc = 0.25, h = 0.7, box = 1.0)
    gs = GasZoom(; gc, hier, hz, outside = GasOutside(rhogas, e, 1.0e-3, 1.0e-9, 0.02, 1.0e-14), vbc = a -> (0.0, 0.0, 0.0), vtarget = a -> (0.0, 0.0, 0.0), a0 = 0.02, drag = false, chem = nothing)
    BA.hybrid_compute_accel!(hz, 0.02)
    return gs
end

_ez_pools(hier) = [Array(l.phi)[1:length(l.live) * l.stride] for l in hier.levels]
function _ez_state(gs)
    hz = gs.hz; d = BA.dynamic_frame_state(hz)
    out = Dict{Symbol,Any}(f => Array(getfield(hz.parts, f)) for f in keys(hz.parts))
    out[:ax] = Array(hz.ax); out[:ay] = Array(hz.ay); out[:az] = Array(hz.az); out[:Wq] = copy(hz.Wq); out[:xcq] = copy(hz.xcq); out[:pf] = copy(hz.pf)
    out[:Wqlog] = copy(hz.Wqlog); out[:Wlog] = copy(hz.Wlog); out[:nstep] = hz.nstep; out[:a] = hz.a
    d === nothing || (out[:xd] = d.xd; out[:pd] = d.pd; out[:dg] = d.g)
    out[:phi] = _ez_pools(gs.hier); out[:top] = Array(hz.φ)
    return out
end
# leaf cells only (a cell under a finer level is shadowed data: its content is the restriction plus the root's own K2)
function _ez_gasfields(gs)
    c = _ev_cells(gs.hier)
    return (; D = c.ρ, vx = c.u, vy = c.v, vz = c.w,
            pvx = Float64.(Array(gs.hz.parts.vx)), pvy = Float64.(Array(gs.hz.parts.vy)), pvz = Float64.(Array(gs.hz.parts.vz)))
end
_ez_rms(x) = sqrt(sum(abs2, x) / length(x))

for BE in BACKENDS
BE === :cpu || continue
sel(n) = (s = get(ENV, "BAM_EZ_SEL", "all"); s == "all" || occursin(n, s))
det = Threads.nthreads() == 1

sel("E1") && @testset "E1 phi^n of every level == hybrid_compute_accel! [$BE]" begin
    det || @info "E1: bitwise needs one thread"
    gA = _ez_make(); gB = _ez_make()
    BA.hybrid_compute_accel!(gA.hz, 0.02)
    BA._ez_phi_n!(gB, 0.02)
    sA = _ez_state(gA); sB = _ez_state(gB)
    @test length(sA[:phi]) == 3 && all(!isempty, sA[:phi])
    @test all(l -> !isempty(gA.hier.levels[l + 1].live), 0:2)
    if det
        @test all(l -> sA[:phi][l] == sB[:phi][l], 1:3)
        @test sA[:top] == sB[:top] && sA[:ax] == sB[:ax] && sA[:az] == sB[:az]
    end
    # the final solve of a step == a force evaluation on the final state (levels, root, particle acceleration)
    BA.gaszoom_evolve_step!(gB, 0.0202; one_step = true)
    s1 = _ez_state(gB)
    BA.hybrid_compute_accel!(gB.hz, 0.0202)
    s2 = _ez_state(gB)
    if det
        @test all(l -> s1[:phi][l] == s2[:phi][l], 1:3)
        @test s1[:top] == s2[:top] && s1[:ax] == s2[:ax] && s1[:ay] == s2[:ay] && s1[:az] == s2[:az]
    end
end

sel("E2") && @testset "E2 W empty, one step per level, gas detached == gaszoom_step! (particles, frame, window) [$BE]" begin
    kw = (; rhogas = 1.0e-20, e = 1.0e-4)
    gA = _ez_make(; kw...); gB = _ez_make(; kw...)
    a = 0.02; as = Float64[]
    for k in 1:5; a *= 1.004; push!(as, a); end
    for an in as; BA.gaszoom_step!(gA, an); end
    for an in as; BA.gaszoom_evolve_step!(gB, an; one_step = true); end
    sA = _ez_state(gA); sB = _ez_state(gB)
    ok(k) = sA[k] == sB[k]
    @test all(ok, (:px, :py, :pz, :vx, :vy, :vz))
    @test ok(:xd) && ok(:pd) && ok(:Wq) && ok(:xcq) && ok(:pf) && ok(:Wqlog) && ok(:Wlog) && ok(:nstep) && ok(:a)
    @test ok(:ax) && ok(:ay) && ok(:az)
    @test all(l -> sA[:phi][l] == sB[:phi][l], 1:3) && ok(:top)
    @info "E2" maxdv = maximum(abs.(sA[:vx] .- sB[:vx])) maxdx = maximum(abs.(sA[:px] .- sB[:px]))
end

sel("E3") && @testset "E3 gas attached: difference from gaszoom_step! converges [$BE]" begin
    full = get(ENV, "BAM_EZ_FULL", "0") == "1"
    giso = parse(Float32, get(ENV, "BAM_EZ_GISO", "-0.05"))
    dlna = parse(Float64, get(ENV, "BAM_EZ_DLNA", "0.04")); ns = full ? (2, 4, 8) : (1, 2)
    kw = (; attach = true, giso, e = parse(Float64, get(ENV, "BAM_EZ_E", "1e-4")), nl = parse(Int, get(ENV, "BAM_EZ_NL", "2")))      # (BAM_EZ_NL < 2: diagnostics of where a first-order difference comes from)
    get(ENV, "BAM_EZ_STATIC", "0") == "1" && (kw = merge(kw, (; giso = 0.0f0, pot = 0.0, freeze = true)))      # static DM / background: only the gas self-gravity acts
    get(ENV, "BAM_EZ_NOFORCE", "0") == "1" && (kw = merge(kw, (; giso = 0.0f0, pot = 0.0, bare = true, mass_after = 1.0e-20, dyn = false)))      # (diagnostic) only the pressure forces and the weak gas self-gravity act: the hydro of the two schemes
    get(ENV, "BAM_EZ_TRACER", "0") == "1" && (kw = merge(kw, (; rhogas = 1.0e-20, attach = false)))      # the gas is a passive tracer of the DM + frame + hole forces (no gas self-gravity at all)
    get(ENV, "BAM_EZ_HYDRO" , "0") == "1" && (kw = merge(kw, (; giso = 0.0f0, pot = 0.0, rhogas = 1.0e-20, mass_after = 1.0e-20, attach = false)))      # no gravity on the gas at all: the two hydro schemes only
    run(path, n; dlna = dlna, pert = false) = begin
        g = _ez_make(; kw...)
        if pert; rng = Xoshiro(5); for l in g.hier.levels; l.D .*= 1.0f0 .+ 6.0f-8 .* rand(rng, (-1.0f0, 1.0f0), length(l.D)); end; end      # one Float32 rounding: the floor
        f0 = _ez_gasfields(g)
        (path === :ref && get(ENV, "BAM_EZ_REFPF", "1") == "1") && BA.set_levelstep!(g.hier; nmax = typemax(Int), parent_first = true)      # SPEC Amendment 6: the reference with parent-first time-interpolated ghosts, as the new path has (BAM_EZ_REFPF=0: the frozen parent, first-order in time at the level boundaries)
        for k in 1:n
            an = 0.02 * exp(dlna * k / n)
            path === :ref ? BA.gaszoom_step!(g, an) : BA.gaszoom_evolve_step!(g, an; one_step = true)
            # gaszoom_step! leaves a second half kick in the root cells covered by level 1 (they enter slopes and fluxes next to level 1 in the next step: a first-order error at the boundary).  The
            # reference restores the restriction, as the new path does (BAM_EZ_REFREST=0: as it is).
            path === :ref && get(ENV, "BAM_EZ_REFREST", "1") == "1" && for l in length(g.hier.levels)-1:-1:1; isempty(g.hier.levels[l + 1].live) || BA.restrict_level!(g.hier, l); end
        end
        BA.clear_levelstep!()
        (f0, _ez_gasfields(g))
    end
    # SPEC Amendment 7: the ratio is asserted where the finer difference is above twice the rounding floor = the change of the reference when its initial density is perturbed by one Float32 rounding.
    for (dlna, ns) in (full && !haskey(ENV, "BAM_EZ_DLNA") ? ((dlna, ns), (0.16, (4, 8, 16, 32))) : ((dlna, ns),))
    dif = Float64[]; flo = Float64[]; chg = nothing
    for n in ns
        f0, fr = run(:ref, n; dlna); _, fn = run(:new, n; dlna)
        if full
            p0, fp = run(:ref, n; dlna, pert = true)
            push!(flo, _ez_rms(fp.vx .- fr.vx), _ez_rms((fp.D .- p0.D) .- (fr.D .- f0.D)), _ez_rms(vcat(fp.pvx .- fr.pvx, fp.pvy .- fr.pvy, fp.pvz .- fr.pvz)))
        end
        chg = (; vx = _ez_rms(fr.vx), D = _ez_rms(fr.D .- f0.D), pv = _ez_rms(vcat(fr.pvx .- f0.pvx, fr.pvy .- f0.pvy, fr.pvz .- f0.pvz)))
        d = (; vx = _ez_rms(fn.vx .- fr.vx), D = _ez_rms(fn.D .- fr.D), pv = _ez_rms(vcat(fn.pvx .- fr.pvx, fn.pvy .- fr.pvy, fn.pvz .- fr.pvz)))
        chgnew = (; vx = _ez_rms(fn.vx), D = _ez_rms(fn.D .- f0.D))      # (the change of the new path itself: its own convergence in the root step)
        @info "E3" dlna nroot = n d floor = full ? flo[end-2:end] : nothing chg chgnew ratio = (vx = d.vx / chg.vx, D = d.D / chg.D, pv = d.pv / chg.pv)
        push!(dif, d.vx, d.D, d.pv)
    end
    @test all(isfinite, dif)
    if full
        d = reshape(dif, 3, :); fl = reshape(flo, 3, :); nr = zeros(Int, 3)
        for q in 1:3, i in 1:size(d, 2)-1
            d[q, i + 1] <= 2 * fl[q, i + 1] && continue
            nr[q] += 1; @test d[q, i] / d[q, i + 1] >= 3
        end
        @info "E3: ratios asserted (gas velocity, density, DM velocity)" dlna nr
        dlna == 0.16 && @test nr[1] >= 1 && nr[2] >= 2          # the convergence of the gas must have been measured, not skipped
        @test d[1, end] <= 1e-3 * chg.vx && d[2, end] <= 1e-3 * chg.D && d[3, end] <= 1e-3 * chg.pv
    end
    end
end

sel("E4") && @testset "E4 frame kicks of a partition; uniform gas on all levels [$BE]" begin
    # (a) arithmetic of w(t): any partition adds up to kf1 g0 + kf2 g1
    st = BA.EZState(0.02, 0.0202, 0.07, 1.0003, 0.0345, 0.45, -1.0, 1.3e-3, 1.2e-3, (1e-4, -2e-4, 5e-5), (1.2e-4, -1.7e-4, 4e-5), 1.0, nothing, nothing, nothing, Dict{Int,Any}(), Dict{Int,Any}(), false, NaN, Tuple{Int,Int}[])
    rng = Xoshiro(7); tot = ntuple(i -> st.kf1 * st.g0[i] + st.kf2 * st.g1[i], 3); worst = 0.0
    for trial in 1:50
        n = rand(rng, 1:40); ts = vcat(0.0, sort(rand(rng, n - 1) .* st.T), st.T)
        s = ntuple(i -> sum(BA._ez_w(st, ts[j + 1])[i] - BA._ez_w(st, ts[j])[i] for j in 1:n), 3)
        worst = max(worst, maximum(abs.(s .- tot) ./ abs.(tot)))
    end
    @info "E4a partition sum" worst
    @test worst <= 1e-12
    # (b) uniform gas, uniform table frame force, no other force: the velocity is the same on every level (levels at free steps: the root step is long enough for 2 steps of level 2)
    # Free steps use a frame force 100 and 1000 times the default: at the default one the velocity is 3e-7 and the Float32 rounding of the refluxed pressure flux
    # (about eps c_s C = 1e-10, only where the child takes >= 2 steps) is 2e-4 of it, above the truncation error under test. The limit formula is the same.
    for (one, fg) in ((true, 1.0), (true, 100.0), (false, 100.0), (false, 1000.0))
        g = _ez_make(; gf = (1e-4, -2e-4, 5e-5) .* fg, amp = 0.0, e = 1.0e-4, giso = 0.0f0, pot = 0.0, mass_after = 1.0e-20, dyn = false, attach = true, bare = true)      # uniform gas + its background: no source
        a1 = 0.02 * 1.05
        BA.gaszoom_evolve_step!(g, a1; one_step = one)
        gc = g.gc; st = BA._EZSTATE[g]
        expect = (st.kf1 * st.g0[1] + st.kf2 * st.g1[1]) / g.hz.L
        h = g.hier; c = _ev_cells(h)                    # every leaf cell, the ones at the refinement boundaries included (their ghosts must carry the kick of the child's time)
        ev = [maximum(abs.(c.u[c.l .== l] .- expect)) / abs(expect) for l in 0:2]; er = [maximum(abs.(c.ρ[c.l .== l] ./ 0.16 .- 1)) for l in 0:2]
        lim = 1e-6 + (one ? 0.0 : sum(Float64(h.λ) * 2.0^p * abs(expect) for p in 0:1))      # SPEC Amendment 6: free steps add the truncation error of the refluxed momentum flux, λ_p g dt_p
        @info "E4b" one fg ev er lim nstep = Int.(h.nstep[1:3])
        @test maximum(ev) <= lim
        @test maximum(er) <= lim
        one || @test h.nstep[3] >= 2      # otherwise the reflux path is not tested
    end
end
end
