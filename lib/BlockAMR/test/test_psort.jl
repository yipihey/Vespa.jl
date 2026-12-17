# test_psort.jl — ADR-0009 S2: particles sorted by owner block (Morton pre-order), ranges per block, equivalence with the unsorted path.
# Uses the synthetic HybridZoom of test_overlap.jl (`_make_hz`, `_fake_*`).

# finest covering block ordinal of every particle, on the host, from the plan's own tables
function _ps_host_ord(hz)
    hier = hz.hier; plan = BA.psort_state(hz).plan; B = hier.B
    px = Float64.(Array(hz.parts.px)); py = Float64.(Array(hz.parts.py)); pz = Float64.(Array(hz.parts.pz))
    maps = [Dict(ntuple(d -> Int(lev.meta[s].origin[d]) ÷ B, 3) => Int(s) for s in lev.live) for lev in hier.levels[1:plan.lmaxp+1]]
    ord = zeros(Int, length(px))
    for p in eachindex(px)
        for l in plan.lmaxp:-1:0
            N = hier.nbase[1] * 2^l
            c = (floor(Int, Float32(px[p]) * Float32(N)) ÷ B, floor(Int, Float32(py[p]) * Float32(N)) ÷ B, floor(Int, Float32(pz[p]) * Float32(N)) ÷ B)
            s = get(maps[l + 1], c, 0)
            if s != 0
                ord[p] = Int(plan.ord_slot[l + 1][s]); break
            end
        end
    end
    return ord
end

for BE in BACKENDS
@testset "S2 particle sort: permutation, order, ranges, original-order readers [$BE]" begin
    BA.set_overlap!(:s1)
    hz = _make_hz(BE; dyn = false, n = 6000)
    x0 = BA.hybrid_positions(hz); p0 = BA.hybrid_momenta(hz); m0 = Float64.(Array(hz.mass))
    enable_psort!(hz; fetch_cum = true)
    BA.hybrid_compute_accel!(hz, 0.02)                          # sorts at the final positions
    st = BA.psort_state(hz); ids = Int.(Array(st.ids))
    @test sort(ids) == 1:length(ids)                            # a permutation
    @test BA.hybrid_positions(hz) == x0 && BA.hybrid_momenta(hz) == p0     # readers: original order, same values
    @test Float64.(BA._orig_host(hz, hz.mass)) == m0
    @test Float64.(Array(hz.mass)) == m0[ids]
    ord = _ps_host_ord(hz)
    @test issorted(ord)                                          # the SoA is in ordinal order
    plan = st.plan
    # the particles inside every block of every level lie in the block's range
    ok = true; nchk = 0
    for l in 0:plan.lmaxp
        lev = hz.hier.levels[l + 1]; B = hz.hier.B
        px = Array(hz.parts.px); py = Array(hz.parts.py); pz = Array(hz.parts.pz); N = hz.hier.nbase[1] * 2^l
        for s in lev.live
            r = BA.psort_slot_range(hz.hier, l, Int(s), Int(s), hz.parts)
            o = lev.meta[s].origin
            for p in eachindex(px)
                c = (floor(Int, px[p] * Float32(N)) ÷ B, floor(Int, py[p] * Float32(N)) ÷ B, floor(Int, pz[p] * Float32(N)) ÷ B)
                inside = c == ntuple(d -> Int(o[d]) ÷ B, 3)
                inside && (nchk += 1; ok &= p in r)
            end
        end
    end
    @test ok && nchk > 0
    # a second sort of the already sorted set keeps the order and ids consistent with the original index
    BA.hybrid_compute_accel!(hz, 0.02)
    @test issorted(_ps_host_ord(hz)) && BA.hybrid_positions(hz) == x0
end

@testset "S2 sorted HybridZoom ≡ unsorted reference within the atomic run-to-run spread (dynamic regrid, MG, tiers, fine_idx, time bins) [$BE]" begin
    BA.set_overlap!(:s1)
    function run(sorted; tiers = true, nsteps = 7)
        hz = _make_hz(BE; dyn = true, n = 6000)
        n = length(hz.parts.px)
        tier = [mod(i, 3) for i in 1:n]
        if tiers
            BA.set_tiers!(hz, tier; drive = tier .== 0)
            BA.set_time_bins!(hz; tier, bmax = 1, tmin = 2)
        end
        sorted && enable_psort!(hz)
        a = 0.02
        for _ in 1:nsteps; a *= 1.02; BA.hybrid_step!(hz, a); end
        return (BA.hybrid_positions(hz), BA.hybrid_momenta(hz), BA.dynamic_frame_state(hz), hz)
    end
    for tiers in (false, true)
        xr, pr, dr, _ = run(false; tiers)
        x2, p2, d2, _ = run(false; tiers)                         # run-to-run spread of the reference
        xs, ps, ds, hzs = run(true; tiers)
        spread = max(maximum(abs, xr .- x2), maximum(abs, pr .- p2))
        dif = max(maximum(abs, xr .- xs), maximum(abs, pr .- ps))
        tol = max(10 * spread, 2e-5)
        ok = dif <= tol && maximum(abs, dr.xd .- ds.xd) <= max(10 * maximum(abs, dr.xd .- d2.xd), 2e-5)
        ok || @info "sorted vs reference" BE tiers dif spread
        @test ok
        @test BA.psort_state(hzs).nsort > 0
    end
end

@testset "S2 sort enabled before / after the setup calls: the same tier bookkeeping [$BE]" begin
    BA.set_overlap!(:s1)
    hz = _make_hz(BE; dyn = false, n = 3000); n = length(hz.parts.px)
    tier = [mod(i, 3) for i in 1:n]
    enable_psort!(hz); BA.hybrid_compute_accel!(hz, 0.02)           # sorted first ...
    BA.set_tiers!(hz, tier; drive = tier .== 0)                     # ... then registered in original-order indices
    hz0 = _make_hz(BE; dyn = false, n = 3000)
    BA.set_tiers!(hz0, tier; drive = tier .== 0)
    ids = Int.(Array(BA.psort_state(hz).ids))
    fi_orig = sort(ids[Int.(Array(hz.fine_idx))])
    @test fi_orig == findall(==(0), tier)                            # fine_idx addresses exactly the tier-0 particles
    @test sort(ids[Int.(Array(BA.get_tiers(hz).groups[1].idx))]) == sort(ids[Int.(Array(BA.get_tiers(hz).groups[1].idx))])
    BA.hybrid_compute_accel!(hz, 0.02)                                # re-sort after: the remap keeps it consistent
    ids2 = Int.(Array(BA.psort_state(hz).ids))
    @test sort(ids2[Int.(Array(hz.fine_idx))]) == findall(==(0), tier)
    g1 = BA.get_tiers(hz).groups; g0 = BA.get_tiers(hz0).groups
    @test length(g1) == length(g0) && !isempty(g1)
    for (a, b) in zip(g1, g0)
        @test sort(ids2[Int.(Array(a.idx))]) == sort(Int.(Array(b.idx)))      # the same softened particles, addressed through the sort
    end
    m_orig = Float64.(BA._orig_host(hz, hz.mass))
    @test m_orig == Float64.(BA._orig_host(hz0, hz0.mass))
end
end

# ── compact format (16-bit block offsets + f16 velocities with a power-of-two scale per block) ──────────────────────────────
for BE in BACKENDS
@testset "S2 compact particle format: round trip within the quantum, idempotent, 12 B per particle [$BE]" begin
    BA.set_overlap!(:s1)
    hz = _make_hz(BE; dyn = false, n = 6000)
    enable_psort!(hz; fetch_cum = true)
    BA.hybrid_compute_accel!(hz, 0.02)
    P = hz.parts; hier = hz.hier
    pos(hz) = [Float64.(Array(getfield(hz.parts, f))) .+ Float64.(Array(getfield(hz.parts, c))) for (f, c) in ((:px, :cx), (:py, :cy), (:pz, :cz))]
    vel(hz) = [Float64.(Array(getfield(hz.parts, f))) for f in (:vx, :vy, :vz)]
    x0 = pos(hz); v0 = vel(hz)
    ord = Int.(Array(BA.psort_state(hz).scratch[:ord_sorted])); plan = BA.psort_state(hz).plan
    lvl = zeros(Int, plan.nord)
    for l in 0:plan.lmaxp, s in hier.levels[l + 1].live; lvl[plan.ord_slot[l + 1][s]] = l; end
    compact_roundtrip!(hz)
    x1 = pos(hz); v1 = vel(hz)
    B = hier.B
    # position error in cells of the covering block's level: at most half a quantum, B/65536/2 (+ the pair's rounding)
    emax = 0.0
    for p in eachindex(ord)
        ord[p] == 0 && continue
        Nl = hier.nbase[1] * 2.0^lvl[ord[p]]
        for c in 1:3; emax = max(emax, abs(x1[c][p] - x0[c][p]) * Nl); end
    end
    @test emax <= 0.5 * B / 65536 * 1.01
    # velocity error: half a Float16 ulp of the scaled value; scale <= 2 max|v| of the block
    vm = zeros(plan.nord)
    for p in eachindex(ord); ord[p] == 0 && continue; vm[ord[p]] = max(vm[ord[p]], abs(v0[1][p]), abs(v0[2][p]), abs(v0[3][p])); end
    ok = all(p -> ord[p] == 0 || all(c -> abs(v1[c][p] - v0[c][p]) <= 2.0^-10 * vm[ord[p]] * 1.001, 1:3), eachindex(ord))
    @test ok
    @test compact_bytes_per_particle() == 12
    compact_roundtrip!(hz)                                           # a fixed point of the quantisation
    @test pos(hz) == x1 && vel(hz) == v1
    # a short run with the round trip every step stays on the reference orbit (the physics study is bench/overlap/bench_incore.jl BENCH_COMPACT=1)
    function run(compact)
        h = _make_hz(BE; dyn = false, n = 6000); enable_psort!(h; fetch_cum = true)
        a = 0.02
        for _ in 1:5
            a *= 1.02; BA.hybrid_step!(h, a); compact && compact_roundtrip!(h)
        end
        return BA.hybrid_positions(h), BA.hybrid_momenta(h)
    end
    xr, pr = run(false); xc, pc = run(true)
    @info "compact round trip every step, 5 steps" BE max_dx = maximum(abs, xr .- xc) max_dp = maximum(abs, pr .- pc) scale_p = maximum(abs, pr)
    @test maximum(abs, xr .- xc) < 1e-4 && maximum(abs, pr .- pc) < 1e-2 * maximum(abs, pr)
end
end

# ── :fastcompact — the in-place registry renumbering of compact_level! is the reference's clear-and-re-register ─────────────
for BE in BACKENDS
@testset "S2 fastcompact: registries after Morton compaction equal the re-registered ones [$BE]" begin
    function regs(fast)
        BA.set_overlap!(:s1); BA.set_overlap!(; fastcompact = fast)
        try
            hz = _make_hz(BE; dyn = false, n = 6000)
            a = 0.02
            for _ in 1:6; a *= 1.02; BA.hybrid_step!(hz, a); end
            return [(copy(l.tilemap), copy(l.byorigin), copy(l.live), [m.origin for m in l.meta[l.live]], [m.parent for m in l.meta[l.live]]) for l in hz.hier.levels]
        finally
            BA.set_overlap!(:s1)
        end
    end
    r0 = regs(false); r1 = regs(true)
    @test length(r0) == length(r1) && length(r1) == 3
    for (a, b) in zip(r0, r1)
        @test a[1] == b[1] && a[2] == b[2] && a[3] == b[3] && a[4] == b[4] && a[5] == b[5]
    end
    @test !isempty(r1[3][3])
end
end

# ── threaded host table builds are the serial tables, entry for entry ────────────────────────────────────────────────────────
for BE in BACKENDS
@testset "S2 chunked host table builds ≡ serial builds [$BE]" begin
    BA.set_overlap!(:s1)
    hz = _make_hz(BE; dyn = false, n = 6000)
    a = 0.02; for _ in 1:3; a *= 1.02; BA.hybrid_step!(hz, a); end
    hier = hz.hier; same(t1, t2) = t1.njobs == t2.njobs && t1.total == t2.total && t1.jobs == t2.jobs && t1.cellstart == t2.cellstart
    old = BA._PARMIN[]
    try
        for l in 1:length(hier.levels)-1
            lev = hier.levels[l + 1]; plev = hier.levels[l]
            BA.set_parallel_builds!(false)
            s1 = BA.build_sibling_jobs(lev); s2 = BA.build_sibling_face_jobs(lev); s3 = BA.build_prolong_jobs(lev, plev); s4 = BA.build_prolong_jobs(lev, plev; interior = true)
            BA.set_parallel_builds!(true); BA._PARMIN[] = 6
            p1 = BA.build_sibling_jobs(lev); p2 = BA.build_sibling_face_jobs(lev); p3 = BA.build_prolong_jobs(lev, plev); p4 = BA.build_prolong_jobs(lev, plev; interior = true)
            @test same(s1, p1) && same(s2, p2) && same(s3, p3) && same(s4, p4) && s1.njobs > 0 && s3.njobs > 0
            if l >= 1                                   # M14: the threaded C/F face registry is the serial one entry for entry
                BA.set_parallel_builds!(false); n1, e1 = BA.build_cf_faces(lev, plev)
                BA.set_parallel_builds!(true); BA._PARMIN[] = 6; n2, e2 = BA.build_cf_faces(lev, plev)
                @test n1 == n2 && e1 == e2
            end
        end
    finally
        BA._PARMIN[] = old; BA.set_parallel_builds!(true)
    end
end
end
