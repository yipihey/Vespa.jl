# test_pstream.jl — ADR-0009 S7: particles as a streamed class (pinned host SoA, tile slot sets) ≡ device-resident.
# Uses the synthetic HybridZoom of test_overlap.jl (`_make_hz`).  One CPU thread: `==` wherever no Float64 particle sum
# (dynamic frame / zero-mean) is re-associated over tiles; otherwise (and on the GPU, device atomics) within the
# reference's own run-to-run spread (floored at 1e-5, as the other HybridZoom gates).

function _pst_setup(BE; dyn = false, zero_mean = false, tiers = false, bins = false, lathole = false, tref = false, n = 6000, plmax = 2, pmr = 1, bad_ok = false, rim = nothing, stream_first = false, late = false)
    hz = _make_hz(BE; dyn = false, n)
    np = length(hz.parts.px)
    tier = [mod(i, 3) for i in 1:np]
    if tiers || tref
        BA.set_tiers!(hz, tier; drive = tier .== 0)
        bins && BA.set_time_bins!(hz; tier, bmax = 1, tmin = 2)
    end
    if lathole
        q = BA.hybrid_positions_rel(hz; to = :frame)
        BA.set_lattice_hole!(hz, q)
    end
    stream_first && enable_particle_stream!(hz; tile = 1000, K = 2)       # the tier refinement is then set on the STREAMED store (the L29 driver's order)
    if tref
        htop = hz.L / hz.N
        hz.policy = BlockRefinementPolicy(; dthresh = 2.0, nbuf = 2, every = 2, lmax = plmax, dm_criterion = true,
                                          must_refine_lmax = pmr)
        BA.set_tier_refinement!(hz, [htop / 1.5, 2htop, 4htop]; rtier = Int8.(tier), rim, marg_fac = 0.05)
        late || (BA.tier_regrid!(hz); BA.tier_regrid!(hz))
    end
    bad_ok && (BA._ALLOW_BAD_EXT[hz] = true)
    dyn && BA.set_dynamic_frame!(hz; source = :gathered)
    zero_mean && BA.set_zero_mean_accel!(hz)
    return hz
end

function _pst_run(BE, streamed; nsteps = 5, tile = 1000, K = 2, debug = false, kw...)
    BA.set_overlap!(:s1)
    hz = _pst_setup(BE; kw...)
    if streamed
        BA.stream_debug!(debug)
        try
            enable_particle_stream!(hz; tile, K)
        finally
            BA.stream_debug!(false)
        end
    end
    a = 0.02
    for _ in 1:nsteps; a *= 1.02; BA.hybrid_step!(hz, a); end
    x = BA.hybrid_positions(hz); p = BA.hybrid_momenta(hz)
    ax = Float64.(BA._hz_host(hz, :ax))
    d = BA.dynamic_frame_state(hz)
    return (; x, p, ax, xd = d === nothing ? zeros(3) : copy(d.xd), live = [copy(l.live) for l in hz.hier.levels], hz)
end

_pst_dif(a, b) = max(maximum(abs, a.x .- b.x), maximum(abs, a.p .- b.p), maximum(abs, a.ax .- b.ax), maximum(abs, a.xd .- b.xd))

for BE in BACKENDS
@testset "S7 streamed particles ≡ device-resident HybridZoom (regrid, MG, fd4amr, compensated drift) [$BE]" begin
    r0 = _pst_run(BE, false)
    rs = _pst_run(BE, true)
    @test rs.live == r0.live
    if _deterministic(BE)
        @test rs.x == r0.x && rs.p == r0.p && rs.ax == r0.ax
    else
        r1 = _pst_run(BE, false)
        sp = _pst_dif(r0, r1); d = _pst_dif(r0, rs)
        d <= max(10sp, 1e-5) || @info "streamed vs device" BE d sp
        @test d <= max(10sp, 1e-5)
    end
    st = particle_stream_stats(rs.hz)
    @test st.tiles == 6 && st.passes > 0 && st.h2d > 0 && st.d2h > 0
    @test length(rs.hz.parts.px) == 0 && length(rs.hz.mass) == 0 && length(rs.hz.ax) == 0     # nothing O(N_part) left on the device
    @test hz_nparticles(rs.hz) == 6000
end

@testset "S7 streamed particles: tiers (softened sub-points), time bins, lattice hole, static tier refinement [$BE]" begin
    for cfg in ((tiers = true, bins = true), (lathole = true, tiers = true), (tref = true, lathole = true))
        r0 = _pst_run(BE, false; cfg...)
        rs = _pst_run(BE, true; cfg...)
        @test rs.live == r0.live
        if _deterministic(BE)
            ok = rs.x == r0.x && rs.p == r0.p && rs.ax == r0.ax
            ok || @info "streamed vs device (CPU)" cfg _pst_dif(r0, rs)
            @test ok
        else
            r1 = _pst_run(BE, false; cfg...)
            sp = _pst_dif(r0, r1); d = _pst_dif(r0, rs)
            d <= max(10sp, 1e-5) || @info "streamed vs device" BE cfg d sp
            @test d <= max(10sp, 1e-5)
        end
    end
end

@testset "P18 threaded static-selection helpers == serial findall / gather (chunked path forced)" begin
    n = 3_000_017; rt = Int8[mod(i * 7919, 9) for i in 1:n]; x = Float32[sin(0.001i) for i in 1:n]
    for nt in (1, 3, 7, 16)
        @test BA._ps_tfind(i -> rt[i] >= 4, n; nt, nmin = 1) == findall(>=(Int8(4)), rt)
        ids = findall(==(Int8(2)), rt); h = zeros(Float32, length(ids))
        @test BA._ps_tgather!(h, x, ids; nt) == x[ids]
    end
    @test BA._ps_tfind(i -> false, n; nt = 5, nmin = 1) == Int[]
end

@testset "P18 static tier selections cache positions + mass only (device mode) [$BE]" begin
    hz = _pst_setup(BE; tref = true)
    tref = BA._TIERREF[hz]
    cached = collect(keys(tref.cache.cache)); @test !isempty(cached)
    for l in cached
        e = tref.cache.cache[l]
        @test keys(e.parts) == (:px, :py, :pz)                      # no velocities (the refinement deposit reads only positions)
        @test length(e.mass) == length(e.parts.px)
        @test tref.static_parts(l) === e.parts                      # the regrid's view of the selection
    end
    # the deposit the selection serves is unchanged: the same live blocks as a full SoA (positions + velocities) would give
    hz2 = _pst_setup(BE; tref = true)
    @test [copy(l.live) for l in hz.hier.levels] == [copy(l.live) for l in hz2.hier.levels]
end

@testset "S7 streamed particles: dynamic frame and zero-mean (tile partial sums) within the spread [$BE]" begin
    for cfg in ((dyn = true, tiers = true), (zero_mean = true,))
        r0 = _pst_run(BE, false; cfg...); r1 = _pst_run(BE, false; cfg...)
        rs = _pst_run(BE, true; cfg...)
        sp = _pst_dif(r0, r1); d = _pst_dif(r0, rs)
        d <= max(10sp, 1e-5) || @info "streamed vs device (sums)" BE cfg d sp
        @test d <= max(10sp, 1e-5)
        @test rs.live == r0.live
    end
end

@testset "S7 streamed particles: residency debug (poisoned device arrays, store-only tile buffers) [$BE]" begin
    r0 = _pst_run(BE, false; tiers = true, lathole = true)
    rs = _pst_run(BE, true; debug = true, tiers = true, lathole = true, K = 3, tile = 777)
    @test all(isfinite, rs.x) && all(isfinite, rs.p) && all(isfinite, rs.ax)
    _deterministic(BE) && @test rs.x == r0.x && rs.p == r0.p
    @test length(rs.hz.parts.px) == 6000                  # the poisoned full-size arrays …
    @test all(isnan, Array(rs.hz.parts.px)) && all(isnan, Array(rs.hz.ax))     # … never touched
end

@testset "S7 streamed particles: movie DM tap ≡ device [$BE]" begin
    function layers(streamed)
        hz = _pst_setup(BE; tiers = true)
        streamed && enable_particle_stream!(hz; tile = 900, K = 2)
        BA.hybrid_step!(hz, 0.0205)
        mv = ZoomMovie()
        src, m = BA._hz_dm_src(hz)
        zoommovie_dm!(mv, hz.hier, src; mass_code = m)
        out = Any[]
        for l in 0:length(hz.hier.levels)-1
            isempty(hz.hier.levels[l + 1].live) && continue
            for ax in 1:3; push!(out, zoommovie_layers(mv, l, ax; dm = true)); end
        end
        return out
    end
    a = layers(false); b = layers(true)
    if _deterministic(BE)
        @test all(i -> a[i][1] == b[i][1] && a[i][2] == b[i][2], eachindex(a))
    else
        @test all(i -> a[i][1] == b[i][1] && isapprox(a[i][2], b[i][2]; rtol = 1e-5, atol = 1e-6 * maximum(abs, a[i][2]; init = 1.0)), eachindex(a))
    end
end
end

for BE in BACKENDS
@testset "S7 particles born in host memory (HybridZoom(...; pstream)) ≡ device-resident setup [$BE]" begin
    # the same setup calls on a HybridZoom whose particles never existed on the device
    function hostbuilt(BE, streamed; tiers = true, lathole = true, tref = true, dyn = true, bins = false)
        be = BA.backend(BE)
        hier = AMRHierarchy(; nbase = (32, 32, 32), ng = 3, B = 8, backend = BE, T = Float32, nsp = 0, gamma = 5 / 3, cfl = 0.3,
                            Lcap = 2, scheme = :ctu, gravity_only = true)
        BA.init_base_level!(hier); BA.build_level_tables!(hier, 0)
        x, p, V = _fake_ic(; n = 6000)
        pol = BlockRefinementPolicy(; dthresh = 2.0, nbuf = 2, every = 2, lmax = 2, dm_criterion = true)
        kw = streamed ? (pstream = (tile = 1000, K = 2),) : (;)
        hz = HybridZoom(hier, _fake_spec(be), _fake_iso(be, 32); x_rel = x, p_rel = p, V, a0 = 0.02, mode = :frame, gradient = :fd4amr,
                        amr_levels = 2, policy = pol, regrid_every = 2, mg = (ncycle = 12, mgeps = 1e-5), compensated = true, kw...)
        for _ in 1:3; BA.tier_regrid!(hz); end
        np = 6000; tier = [mod(i, 3) for i in 1:np]
        if tiers
            BA.set_tiers!(hz, tier; drive = tier .== 0)
            bins && BA.set_time_bins!(hz; tier, bmax = 1, tmin = 2)
        end
        lathole && BA.set_lattice_hole!(hz, BA.hybrid_positions_rel(hz; to = :frame))
        if tref
            htop = hz.L / hz.N
            hz.policy = BlockRefinementPolicy(; dthresh = 2.0, nbuf = 2, every = 2, lmax = 2, dm_criterion = true, must_refine_lmax = 1)
            BA.set_tier_refinement!(hz, [htop / 1.5, 2htop, 4htop]; rtier = Int8.(tier))
            BA.tier_regrid!(hz); BA.tier_regrid!(hz)
        end
        dyn && BA.set_dynamic_frame!(hz; source = :gathered, xd0 = collect(hz.xcq) .+ [1e-4, -2e-4, 5e-5], pd0 = collect(hz.pf) .+ [1e-5, 0, -1e-5])
        a = 0.02
        for _ in 1:5; a *= 1.02; BA.hybrid_step!(hz, a); end
        d = BA.dynamic_frame_state(hz)
        return (; x = BA.hybrid_positions(hz), p = BA.hybrid_momenta(hz), ax = Float64.(BA._hz_host(hz, :ax)),
                xd = d === nothing ? zeros(3) : copy(d.xd), live = [copy(l.live) for l in hz.hier.levels], hz)
    end
    BA.set_overlap!(:s1)
    for cfg in ((dyn = false, bins = true), (dyn = true,))
        r0 = hostbuilt(BE, false; cfg...)
        rs = hostbuilt(BE, true; cfg...)
        @test rs.live == r0.live
        @test length(rs.hz.parts.px) == 0 && BA.is_particle_streamed(rs.hz)
        if _deterministic(BE) && !cfg.dyn
            ok = rs.x == r0.x && rs.p == r0.p && rs.ax == r0.ax
            ok || @info "host-built vs device (CPU)" cfg _pst_dif(r0, rs)
            @test ok
        else
            r1 = hostbuilt(BE, false; cfg...)
            sp = _pst_dif(r0, r1); d = _pst_dif(r0, rs)
            d <= max(10sp, 1e-5) || @info "host-built vs device" BE cfg d sp
            @test d <= max(10sp, 1e-5)
        end
    end
end
end

for BE in BACKENDS
@testset "P20 streamed: fused static deposit, no pass-A acceleration write-back, static regrid skip are exact [$BE]" begin
    old = (BA.FUSE_STATIC[], BA.ASTORE_SKIP[], BA.RGSKIP[])
    try
        # lmax = must_refine_lmax = 2: every flagged level is static -> a no-change regrid is a fixed point and later regrids are skipped
        BA.FUSE_STATIC[] = false; BA.ASTORE_SKIP[] = false; BA.RGSKIP[] = false
        r0 = _pst_run(BE, true; tref = true, lathole = true, plmax = 2, pmr = 2, bad_ok = true, nsteps = 9)
        BA.FUSE_STATIC[] = true; BA.ASTORE_SKIP[] = true; BA.RGSKIP[] = true
        sk0 = BA.RGSKIPPED[]
        r1 = _pst_run(BE, true; tref = true, lathole = true, plmax = 2, pmr = 2, bad_ok = true, nsteps = 9)
        @test BA.RGSKIPPED[] > sk0                                  # regrids were skipped
        @test r1.live == r0.live
        if _deterministic(BE)
            @test r1.x == r0.x && r1.p == r0.p
        else
            @test max(maximum(abs, r1.x .- r0.x), maximum(abs, r1.p .- r0.p)) <= 1e-5
        end
        # a dynamic level (lmax = 2 > must_refine_lmax = 1) is never skipped
        sk1 = BA.RGSKIPPED[]
        _pst_run(BE, true; tref = true, lathole = true, plmax = 2, pmr = 1, nsteps = 9)
        @test BA.RGSKIPPED[] == sk1
    finally
        BA.FUSE_STATIC[], BA.ASTORE_SKIP[], BA.RGSKIP[] = old
    end
end
end

# BAM_COMPACT: the lean store with MASK-SHAPED tiers (rim -> membership bits over the frozen positions) ≡ the host sub-store store
for BE in BACKENDS
@testset "lean store + rim (selbits) ≡ legacy sub-stores, streamed [$BE]" begin
    old = BA.LEAN[]
    try
        rim = (jm, marg, x, y, z) -> [sqrt((x[e] - 0.5)^2 + (y[e] - 0.5)^2 + (z[e] - 0.5)^2) <= 0.3 - marg for e in eachindex(x)]
        for late in (false, true)          # late: the first use of the static selections is after the particles moved (the restart case: rim on the set-time positions, deposits on the first-use positions)
            BA.LEAN[] = false
            r0 = _pst_run(BE, true; tref = true, lathole = true, rim, stream_first = true, late, nsteps = 6)
            BA.LEAN[] = true
            r1 = _pst_run(BE, true; tref = true, lathole = true, rim, stream_first = true, late, nsteps = 6)
            ps = BA._PSTREAM[r1.hz]
            @test haskey(ps.main.host, :selbits) && isempty(ps.subs) && count(!=(0x00000000), ps.main.host[:selbits]) > 0         # the lean rim path was taken
            @test r1.live == r0.live
            if _deterministic(BE)
                @test r1.x == r0.x && r1.p == r0.p && r1.ax == r0.ax
            else
                @test max(maximum(abs, r1.x .- r0.x), maximum(abs, r1.p .- r0.p)) <= 1e-5
            end
        end
    finally
        BA.LEAN[] = old
    end
end
end

# gaszoom-stream G5: the GasZoom particle kick / drift / max-|v| helpers on streamed particles ≡ resident (deferred ops, same kernels)
for BE in BACKENDS
@testset "GasZoom particle helpers: kick, drift, vmax, restart state of streamed particles ≡ resident [$BE]" begin
    function run1(streamed)
        BA.set_overlap!(:s1)
        hz = _pst_setup(BE; n = 4000)
        streamed && enable_particle_stream!(hz; tile = 900, K = 2)
        a = 0.02
        BA.hybrid_compute_accel!(hz, a)
        BA._gz_pkick!(hz, 0.003)
        BA._gz_pdrift!(hz, 0.002 * hz.hier.box)
        v1 = BA._gz_vmax(hz)
        BA.hybrid_compute_accel!(hz, a * 1.01)
        BA._gz_pkick!(hz, 0.003)
        return (; x = BA.hybrid_positions(hz), p = BA.hybrid_momenta(hz), v1, v2 = BA._gz_vmax(hz), px = Float32.(BA._hz_host(hz, :px)))
    end
    r0 = run1(false); rs = run1(true)
    d(a, b) = maximum(abs, a .- b)
    scale = max(maximum(abs, r0.p), 1e-30)
    if _deterministic(BE)
        @test rs.x == r0.x && rs.p == r0.p && rs.v1 == r0.v1 && rs.v2 == r0.v2
    else
        r1 = run1(false)
        spread = max(d(r0.p, r1.p) / scale, 1e-5)
        @test d(r0.p, rs.p) / scale <= 10 * spread && d(r0.x, rs.x) <= 1e-5 && abs(rs.v2 - r0.v2) / r0.v2 <= 10 * spread
    end
end
end

for BE in BACKENDS
@testset "hz_gather_host (O(n_idx) streamed gather) ≡ full original-order copy [$BE]" begin
    BA.set_overlap!(:s1)
    hz = _pst_setup(BE; n = 4000)
    enable_particle_stream!(hz; tile = 900, K = 2)
    BA.hybrid_compute_accel!(hz, 0.02); BA._gz_pdrift!(hz, 0.002 * hz.hier.box)          # a pending drift: the gather must flush it
    idx = collect(1:7:4000)
    for k in (:px, :vy, :cx)
        @test BA.hz_gather_host(hz, k, idx) == BA._hz_host(hz, k)[idx]
    end
end
end

for BE in BACKENDS
@testset "regrid-trigger violation count with streamed particles ≡ resident [$BE]" begin
    BA.set_overlap!(:s1)
    function nv(streamed)
        hz = _pst_setup(BE; n = 4000)
        hz.policy = BlockRefinementPolicy(; dthresh = 1.5, nbuf = 2, every = 2, lmax = 2, dm_criterion = true)
        streamed && enable_particle_stream!(hz; tile = 900, K = 2)
        BA._criterion_violations((; hz, hier = hz.hier), 0.0, 0.02)
    end
    r = nv(false); s = nv(true)
    @test r isa Integer && s isa Integer && s == r
end
end
