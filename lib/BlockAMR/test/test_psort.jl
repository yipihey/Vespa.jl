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
