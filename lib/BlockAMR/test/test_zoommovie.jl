# test_zoommovie.jl — zoom-movie projection layers (src/zoommovie.jl):
#   * exclusive layers E_l equal a host projection of the LEAF cells of level l;
#   * the composite  S_l + Σ_{l'<l} E_l'  equals a direct host projection of all
#     leaf cells of the hierarchy at level-l resolution, every channel, every
#     axis, every level (the six gas moments incl. per-cell μ, and NGP DM);
#   * mass is conserved by the layers; isothermal gas reads back its temperature;
#   * the stepping hook taps each level 2^l times per root step and leaves the
#     same images as a from-scratch refresh, also across a regrid.
import ChemistryKernels
const ZBA = BlockAMR
const ZCK = ChemistryKernels

zm_axes(a) = a == 1 ? (2, 3) : (a == 2 ? (1, 3) : (1, 2))

# 3 levels: the 8-block centre refinement + three level-2 blocks, two of them
# stacked along z (same axis-3 column) and one offset in x.
function zm_three_level(; backend, T, nsp)
    B = 16
    hier = AMRHierarchy(; nbase = (32, 32, 32), B, backend, T, nsp)
    lev0 = init_base_level!(hier)
    for cz in 0:1, cy in 0:1, cx in 0:1
        p = lev0.byorigin[(UInt128(cx * B), UInt128(cy * B), UInt128(cz * B))]
        add_block!(hier, 1, p, (cx == 0 ? 8 : 0, cy == 0 ? 8 : 0, cz == 0 ? 8 : 0))
    end
    lev1 = hier.levels[2]
    o(x, y, z) = lev1.byorigin[(UInt128(x), UInt128(y), UInt128(z))]
    add_block!(hier, 2, o(16, 16, 16), (8, 8, 8))
    add_block!(hier, 2, o(16, 16, 32), (8, 8, 0))
    add_block!(hier, 2, o(32, 16, 16), (0, 8, 8))
    @test check_nesting(hier)
    for l in 0:2
        build_level_tables!(hier, l)
    end
    return hier
end

zm_cidx(lev, i, j, k) = ((lev.ng + k - 1) * lev.nd + (lev.ng + j - 1)) * lev.nd + (lev.ng + i - 1) + 1

# analytic ICs evaluated at each level's own cell centres (so covered coarse
# cells are NOT the mean of their children — the leaf mask has to exclude them)
function zm_set_ic!(hier; isothermal = false)
    for l in 0:length(hier.levels)-1
        lev = hier.levels[l + 1]
        dx = ZBA.level_dx(hier, l)
        n = lev.cap * lev.stride
        hD = zeros(n); hG = zeros(n); hz = zeros(n)
        h1 = fill(ZCK.encode_log2sp(1.0f-4), n); h2 = fill(ZCK.encode_log2sp(1.0f-6), n)
        for s in lev.live
            m = lev.meta[s]; base = (Int(s) - 1) * lev.stride
            for k in 1:lev.B, j in 1:lev.B, i in 1:lev.B
                x = ntuple(d -> (Float64(m.origin[d]) + (i, j, k)[d] - 0.5) * dx, 3)
                r2 = sum((x .- (0.52, 0.47, 0.55)) .^ 2)
                ρ = 0.3 + 40.0 * exp(-r2 / (2 * 0.06^2)) + 0.1 * sin(2π * x[1]) * cos(4π * x[2])
                e = isothermal ? 2.5 : 1.0 + 0.5 * cos(2π * x[3]) + 3.0 * exp(-r2 / 0.02)
                idx = base + zm_cidx(lev, i, j, k)
                hD[idx] = ρ; hG[idx] = ρ * e
                h1[idx] = ZCK.encode_log2sp(Float32(0.76 * (1e-4 + 0.9 * exp(-r2 / 0.01))))
                h2[idx] = ZCK.encode_log2sp(Float32(0.76 * (1e-6 + 0.5 * exp(-r2 / 0.003)) *
                                                    (1 - 0.9 * exp(-r2 / 0.01))))
            end
        end
        ZBA.encode_from_host!(lev, hD, hz, hz, hz, hG, hG)
        if lev.nsp >= 2
            copyto!(lev.sp[1], h1); copyto!(lev.sp[2], h2)
        end
    end
end

zm_covered(hier, l, g) = l + 2 <= length(hier.levels) && !isempty(hier.levels[l + 2].live) &&
    !isempty(overlapping_blocks(hier.levels[l + 2], ntuple(d -> Int128(2) * g[d], 3), (2, 2, 2)))

# every leaf cell of the hierarchy: (level, global cell, (D1,D2,D3,W1,W2,W3) per unit length)
function zm_gas_leaves(hier, mv)
    out = Tuple{Int,NTuple{3,Int},NTuple{6,Float64}}[]
    for l in 0:length(hier.levels)-1
        lev = hier.levels[l + 1]
        hD = Array(lev.D); hG = Array(lev.Ge)
        hds = Array(lev.Dsc); hgs = Array(lev.Gsc)
        hs1 = lev.nsp >= 2 ? Array(lev.sp[1]) : nothing
        hs2 = lev.nsp >= 2 ? Array(lev.sp[2]) : nothing
        for s in lev.live
            m = lev.meta[s]; base = (Int(s) - 1) * lev.stride
            for k in 1:lev.B, j in 1:lev.B, i in 1:lev.B
                g = (Int(m.origin[1]) + i - 1, Int(m.origin[2]) + j - 1, Int(m.origin[3]) + k - 1)
                zm_covered(hier, l, Int128.(g)) && continue
                idx = base + zm_cidx(lev, i, j, k)
                ρ = Float64(hD[idx]) * hds[s]; ge = Float64(hG[idx]) * hgs[s]
                μ = mv.mu
                if hs1 !== nothing
                    xh = ZCK.decode_log2sp(Float32, hs1[idx]); xm = ZCK.decode_log2sp(Float32, hs2[idx])
                    fh = Float32(mv.fh)
                    μ = Float64(1.0f0 / max(fh + xh - 0.5f0 * xm + 0.25f0 * (1.0f0 - fh), 1.0f-3))
                else
                    μ = Float64(Float32(μ))
                end
                w = ge * μ * mv.temp_fac
                push!(out, (l, g, (ρ, ρ^2, ρ^3, w, w * ρ, w * ρ^2)))
            end
        end
    end
    return out
end

# dense reference images: ex[l+1][a] = leaves of level l only (level-l pixels);
# full[l+1][a] = all leaves at level-l resolution.  Arrays (channel, u, v).
function zm_reference(hier, leaves, nch)
    L = length(hier.levels) - 1
    N(l) = hier.nbase[1] * 2^l
    ex   = [[zeros(nch, N(l), N(l)) for _ in 1:3] for l in 0:L]
    full = [[zeros(nch, N(l), N(l)) for _ in 1:3] for l in 0:L]
    for (lc, g, q) in leaves
        dl = ZBA.level_dx(hier, lc)
        for a in 1:3
            (u, v) = zm_axes(a)
            for c in 1:nch
                ex[lc + 1][a][c, g[u] + 1, g[v] + 1] += q[c] * dl
            end
            for l in 0:L
                if l <= lc                       # finer leaf: area-diluted into one pixel
                    sh = lc - l
                    for c in 1:nch
                        full[l + 1][a][c, (g[u] >> sh) + 1, (g[v] >> sh) + 1] += q[c] * dl / 4.0^sh
                    end
                else                             # coarser leaf: every pixel under it
                    f = 2^(l - lc)
                    for dv in 0:f-1, du in 0:f-1, c in 1:nch
                        full[l + 1][a][c, g[u] * f + du + 1, g[v] * f + dv + 1] += q[c] * dl
                    end
                end
            end
        end
    end
    return ex, full
end

# worst relative error of layers/composites against the dense reference
function zm_compare(hier, mv, ex, full; dm = false)
    werrE = 0.0; werrC = 0.0; B = hier.B
    for l in 0:length(hier.levels)-1, a in 1:3
        lay = zoommovie_layers(mv, l, a; dm)
        for (f, key) in enumerate(lay.keys)
            ur = Int(key[1]) * B .+ (1:B); vr = Int(key[2]) * B .+ (1:B)
            r = ex[l + 1][a][:, ur, vr]
            werrE = max(werrE, maximum(abs.(lay.E[:, :, :, f] .- r) ./ (abs.(r) .+ 1e-300 .+ 1e-12 * maximum(abs, r; dims = (2, 3)))))
            rc = full[l + 1][a][:, ur, vr]
            cimg = zoommovie_composite(mv, l, a, key; dm)
            werrC = max(werrC, maximum(abs.(cimg .- rc) ./ abs.(rc .+ (rc .== 0))))
        end
    end
    return werrE, werrC
end

for BE in BACKENDS, (T, nsp) in ((Float32, 0), (Float16, 2))
BE === :metal && continue                       # Float64 images: CPU/CUDA only
@testset "zoom movie: gas layers == direct leaf projection [$BE $T nsp=$nsp]" begin
    hier = zm_three_level(; backend = BE, T, nsp)
    zm_set_ic!(hier)
    mv = ZoomMovie(; temp_fac = 37.5, fh = 0.76, mu = 1.22)
    zoommovie_refresh!(mv, hier)
    leaves = zm_gas_leaves(hier, mv)
    ex, full = zm_reference(hier, leaves, 6)
    eE, eC = zm_compare(hier, mv, ex, full)
    tol = T === Float16 ? 2e-5 : 1e-11          # f32 per-block partial sums for f16 pools
    @test eE < tol
    @test eC < tol
    # footprint counts: 2×2 base, 2×2 level-1, level-2: the z-stack shares a column
    @test length(zoommovie_layers(mv, 2, 3).keys) == 2
    @test length(zoommovie_layers(mv, 2, 1).keys) == 2
    @test length(zoommovie_layers(mv, 2, 2).keys) == 3
    # mass: Σ S_0[D1]·dx0² == Σ leaf ρ dV, on every axis
    mref = sum(q[1] * ZBA.level_dx(hier, l)^3 for (l, _, q) in leaves)
    for a in 1:3
        S0 = zoommovie_layers(mv, 0, a).S
        @test isapprox(sum(S0[1, :, :, :]) * ZBA.level_dx(hier, 0)^2, mref; rtol = tol)
    end
    # depth control: dropping the coarse layers leaves exactly the subtree image
    lay2 = zoommovie_layers(mv, 2, 3)
    @test zoommovie_composite(mv, 2, 3, lay2.keys[1]; lmin = 2) == lay2.S[:, :, :, 1]
    # raw dump round-trips
    path = tempname() * ".jls"
    zoommovie_dump(path, mv, hier)
    d = ZBA.Serialization.deserialize(path)
    @test d.levels[3].gas[3].S == lay2.S && d.gas_channels == ZBA.ZM_GAS_CHANNELS
    rm(path; force = true)
end
end

for BE in BACKENDS
BE === :metal && continue
@testset "zoom movie: isothermal gas reads back T at every level [$BE]" begin
    hier = zm_three_level(; backend = BE, T = Float32, nsp = 0)
    zm_set_ic!(hier; isothermal = true)
    mv = ZoomMovie(; temp_fac = 100.0, mu = 1.22)
    zoommovie_refresh!(mv, hier)
    Tref = 100.0 * Float64(1.22f0) * 2.5
    for l in 0:2, a in 1:3
        key = zoommovie_layers(mv, l, a).keys[1]
        img = zoommovie_composite(mv, l, a, key)
        for n in 1:3
            @test maximum(abs.(img[3 + n, :, :] ./ img[n, :, :] .- Tref)) < 1e-4 * Tref
        end
    end
end

@testset "zoom movie: NGP dark matter layers [$BE]" begin
    hier = zm_three_level(; backend = BE, T = Float32, nsp = 0)
    be = hier.be
    # deterministic particle cloud: uniform background + a clump in the refined core
    np = 6000
    lcg = let s = UInt32(12345); () -> (s = s * 0x0019660d + 0x3c6ef35f; Float32(s >> 8) / Float32(2^24)); end
    xs = Float32[]; ys = Float32[]; zs = Float32[]
    for p in 1:np
        if p % 3 == 0
            push!(xs, 0.40f0 + 0.2f0 * lcg()); push!(ys, 0.40f0 + 0.2f0 * lcg()); push!(zs, 0.40f0 + 0.3f0 * lcg())
        else
            push!(xs, lcg()); push!(ys, lcg()); push!(zs, lcg())
        end
    end
    xs .= min.(xs, prevfloat(1.0f0)); ys .= min.(ys, prevfloat(1.0f0)); zs .= min.(zs, prevfloat(1.0f0))
    pm = Float32[1.0f-6 * (1 + (p % 5)) for p in 1:np]
    parts = (px = ZBA.to_device(be, xs, Float32), py = ZBA.to_device(be, ys, Float32),
             pz = ZBA.to_device(be, zs, Float32))
    for mass_code in (3.0e-6, ZBA.to_device(be, pm, Float32))
        mv = ZoomMovie()
        zoommovie_dm!(mv, hier, parts; mass_code)
        # host NGP reference: finest covering level, f32 cell arithmetic as on device
        cells = Dict{Tuple{Int,NTuple{3,Int}},Float32}()
        mtot = 0.0
        for p in 1:np
            mp = mass_code isa Real ? Float32(mass_code) : pm[p]
            mtot += mp
            for l in 2:-1:0
                N = Float32(32 * 2^l)
                g = (unsafe_trunc(Int, xs[p] * N), unsafe_trunc(Int, ys[p] * N), unsafe_trunc(Int, zs[p] * N))
                if ZBA.lattice_owner(hier.levels[l + 1], UInt128.(g), 16) != 0
                    cells[(l, g)] = get(cells, (l, g), 0.0f0) + mp
                    break
                end
            end
        end
        leaves = [(l, g, (ρ = Float64(m) / ZBA.level_dx(hier, l)^3; (ρ, ρ^2, ρ^3))) for ((l, g), m) in cells]
        @test any(x -> x[1] == 2, leaves) && any(x -> x[1] == 0, leaves)
        ex, full = zm_reference(hier, leaves, 3)
        eE, eC = zm_compare(hier, mv, ex, full; dm = true)
        @test eE < 1e-5                          # f32 atomic mass sums (order-dependent)
        @test eC < 1e-5
        for a in 1:3
            S0 = zoommovie_layers(mv, 0, a; dm = true).S
            @test isapprox(sum(S0[1, :, :, :]) * ZBA.level_dx(hier, 0)^2, mtot; rtol = 1e-5)
        end
    end
end

@testset "zoom movie: stepping hook, per-level clocks, regrid [$BE]" begin
    hier = AMRHierarchy(; nbase = (32, 32, 32), B = 16, backend = BE)
    init_base_level!(hier); build_level_tables!(hier, 0)
    blob = x -> (1.0 + 2.0 * exp(-sum((x .- 0.5) .^ 2) / (2 * 0.05^2)), 0.3, 0.0, 0.0, 1.0)
    set_ic!(hier, 0, blob)
    pol = BlockRefinementPolicy(; dthresh = 1.3, nbuf = 2, every = 2, lmax = 2)
    regrid!(hier, pol); regrid!(hier, pol)
    L = ZBA.lmax(hier)
    @test L == 2
    for l in 1:L
        set_ic!(hier, l, blob)
    end
    mv = ZoomMovie(; temp_fac = 1.0)
    taps = Tuple{Int,Int64}[]
    mv.ontap = (m, h, l) -> push!(taps, (l, m.levels[l + 1].stamp[3]))
    ZBA.ZOOMMOVIE[] = mv
    try
        zoommovie_refresh!(mv, hier)
        empty!(taps); fill!(mv.ntaps, 0)
        m0 = total_conserved(hier)[1]
        for step in 1:4
            mv.root = step
            advance_hierarchy!(hier)
            # each level tapped 2^l times this root step, stamped with its own clock
            @test mv.ntaps[1:L+1] == [step * 2^l for l in 0:L]
            @test all(mv.levels[l + 1].stamp == (step, l, step * 2^l) for l in 0:L)
            # hook-maintained images == from-scratch recomputation, bit for bit
            fresh = zoommovie_refresh!(ZoomMovie(; temp_fac = 1.0), hier)
            for l in 0:ZBA.lmax(hier), a in 1:3
                x = zoommovie_layers(mv, l, a); y = zoommovie_layers(fresh, l, a)
                @test x.keys == y.keys && x.E == y.E && x.S == y.S
            end
            S0 = zoommovie_layers(mv, 0, 1).S
            @test isapprox(sum(S0[1, :, :, :]) * ZBA.level_dx(hier, 0)^2, m0; rtol = 1e-5)
            if step == 2                          # blocks move/appear/vanish
                regrid!(hier, pol)
                @test check_nesting(hier)
            end
        end
        # fine-first W-cycle: a level's tap always follows its children's
        first3 = [t[1] for t in taps[1:7]]
        @test first3 == [2, 2, 1, 2, 2, 1, 0]
    finally
        ZBA.ZOOMMOVIE[] = nothing
    end
end

@testset "zoom movie: stream codec, error budget, rate cap, tombstones [$BE]" begin
    hier = AMRHierarchy(; nbase = (32, 32, 32), B = 16, backend = BE)
    init_base_level!(hier); build_level_tables!(hier, 0)
    blob = x -> (1.0 + 2.0 * exp(-sum((x .- 0.5) .^ 2) / (2 * 0.05^2)), 0.3, 0.0, 0.0, 1.0)
    set_ic!(hier, 0, blob)
    pol = BlockRefinementPolicy(; dthresh = 1.3, nbuf = 2, every = 2, lmax = 2)
    regrid!(hier, pol); regrid!(hier, pol)
    for l in 1:ZBA.lmax(hier)
        set_ic!(hier, l, blob)
    end
    be = hier.be
    xs = Float32[0.3f0 + 0.4f0 * ((p * 0.6180339f0) % 1) for p in 1:4000]
    ys = Float32[0.3f0 + 0.4f0 * ((p * 0.7548777f0) % 1) for p in 1:4000]
    zs = Float32[0.3f0 + 0.4f0 * ((p * 0.5698403f0) % 1) for p in 1:4000]
    parts = (px = ZBA.to_device(be, xs, Float32), py = ZBA.to_device(be, ys, Float32),
             pz = ZBA.to_device(be, zs, Float32),
             vx = ZBA.to_device(be, fill(0.3f0, 4000), Float32),
             vy = ZBA.to_device(be, zeros(Float32, 4000), Float32),
             vz = ZBA.to_device(be, zeros(Float32, 4000), Float32))
    dir = mktempdir()
    mv = ZoomMovie(; temp_fac = 1.0)
    w = ZoomMovieWriter(dir, mv, hier; eps_gas = 0.01, eps_dm = 0.05, mstep = 2, burst = 10^6)
    ZBA.ZOOMMOVIE[] = mv
    try
        zoommovie_keyframe!(w, hier)
        n0 = w.nrec
        @test n0 == sum(length(mv.levels[l + 1].views[a].keys) for l in 0:2, a in 1:3)
        zoommovie_keyframe!(w, hier)                     # nothing changed ⇒ nothing written
        @test w.nrec == n0 && sum(w.nskipped) == n0
        zoommovie_dm!(w, hier, parts; mass_code = 1e-4)
        tlast = 0.0
        for step in 1:6
            mv.root = step
            zoommovie_mark!(w; a = 0.01 * step)
            dt = advance_hierarchy!(hier); tlast += dt
            particles_drift!(hier, parts, dt)
            zoommovie_dm!(w, hier, parts; mass_code = 1e-4)
            step % 2 == 0 && (regrid!(hier, pol); zoommovie_regrid!(w, hier))
        end
        zoommovie_sync!(w, hier)
        zoommovie_dm!(w, hier, parts; mass_code = 1e-4)
        flush(w)
        @test isapprox(w.t_root, tlast; rtol = 1e-6)
        @test length(w.timeline) == 7 && w.timeline[end][3] == 0.06
        idx = zoommovie_read_index(dir)
        @test length(idx) == w.nrec
        @test count(r -> r.keyframe, idx) >= n0
        # rate cap: during stepping a gas footprint is written at most every 2nd substep of its level
        for l in 0:2
            nfp = maximum(length(mv.levels[l + 1].views[a].keys) for a in 1:3)
            for a in 1:3
                per = Dict{Any,Int}()
                for r in idx
                    (r.kind == 0 && r.level == l && r.axis == a && !r.tomb && 0 < r.t < tlast) || continue
                    per[r.key] = get(per, r.key, 0) + 1
                end
                isempty(per) || @test maximum(values(per)) <= 6 * 2^l ÷ 2 + 6   # + regrids, structural writes
            end
        end
        # the decoder reproduces the encoder's closed-loop state exactly
        rc = zoommovie_replay(dir; codes = true)
        nfeet = 0
        for ((kind, l, a), feet) in w.feet, (k, ft) in feet
            nfeet += 1
            @test rc[(Int(kind), Int(l), Int(a), (UInt128(k[1]), UInt128(k[2])))] == ft.R
        end
        @test length(rc) == nfeet                         # tombstones removed everything else
        # what a viewer sees is inside the error budget at every level and axis
        eg = zoommovie_stream_error(dir, mv)
        ed = zoommovie_stream_error(dir, mv; dm = true)
        @test eg.nfoot > 0 && ed.nfoot == eg.nfoot
        @test eg.D < 0.01 && eg.W < 0.01 && eg.T < 0.01
        @test ed.D < 0.05
        @test eg.Dshift <= eg.D && eg.Tshift <= eg.T
        man = read(joinpath(dir, "manifest.json"), String)
        @test occursin("\"format\": \"zoommovie\", \"version\": 1", man)
        @test isfile(joinpath(dir, "index.html"))
    finally
        ZBA.ZOOMMOVIE[] = nothing
        close(w)
        rm(dir; recursive = true, force = true)
    end
end

@testset "zoom movie: error stays bounded while stepping (burst rule) [$BE]" begin
    hier = AMRHierarchy(; nbase = (32, 32, 32), B = 16, backend = BE)
    init_base_level!(hier); build_level_tables!(hier, 0)
    blob = x -> (1.0 + 2.0 * exp(-sum((x .- 0.5) .^ 2) / (2 * 0.05^2)), 0.3, 0.0, 0.0, 1.0)
    set_ic!(hier, 0, blob)
    pol = BlockRefinementPolicy(; dthresh = 1.3, nbuf = 2, every = 2, lmax = 2)
    regrid!(hier, pol); regrid!(hier, pol)
    for l in 1:ZBA.lmax(hier)
        set_ic!(hier, l, blob)
    end
    for (mstep, burst, bound) in ((1, 3, 0.01), (4, 2, 0.02))
        dir = mktempdir()
        mv = ZoomMovie(; temp_fac = 1.0)
        w = ZoomMovieWriter(dir, mv, hier; mstep, burst)
        ZBA.ZOOMMOVIE[] = mv
        try
            zoommovie_keyframe!(w, hier)
            for step in 1:4
                mv.root = step
                advance_hierarchy!(hier)
                flush(w)
                e = zoommovie_stream_error(dir, mv)      # no sync: the stream as a viewer has it now
                @test max(e.D, e.W, e.T) < bound
                step == 2 && (regrid!(hier, pol); zoommovie_regrid!(w, hier))
            end
        finally
            ZBA.ZOOMMOVIE[] = nothing
            close(w); rm(dir; recursive = true, force = true)
        end
    end
end
end # for BE

# ── HybridZoom path (P15): global-KDK tap, tier-mass-weighted NGP DM, DM only ──────────────────
for BE in BACKENDS
@testset "zoom movie: HybridZoom tap, mass-weighted DM equals a direct projection, mass conserved [$BE]" begin
    hier = zm_three_level(; backend = BE, T = Float32, nsp = 0)
    be = hier.be
    # three "tiers" of very different particle mass (a fine tier in the refined core, coarse tiers outside)
    np = 5000
    lcg = let s = UInt32(777); () -> (s = s * 0x0019660d + 0x3c6ef35f; Float32(s >> 8) / Float32(2^24)); end
    xs = Float32[]; ys = Float32[]; zs = Float32[]; ms = Float32[]
    for p in 1:np
        t = p % 3
        if t == 0         # fine: inside the level-2 core
            push!(xs, 0.52f0 + 0.1f0 * lcg()); push!(ys, 0.52f0 + 0.1f0 * lcg()); push!(zs, 0.52f0 + 0.2f0 * lcg()); push!(ms, 1.0f-7)
        elseif t == 1     # intermediate: level-1 region
            push!(xs, 0.3f0 + 0.4f0 * lcg()); push!(ys, 0.3f0 + 0.4f0 * lcg()); push!(zs, 0.3f0 + 0.4f0 * lcg()); push!(ms, 8.0f-7)
        else              # coarse: anywhere
            push!(xs, lcg()); push!(ys, lcg()); push!(zs, lcg()); push!(ms, 6.4f-6)
        end
    end
    xs .= min.(xs, prevfloat(1.0f0)); ys .= min.(ys, prevfloat(1.0f0)); zs .= min.(zs, prevfloat(1.0f0))
    dev(a) = ZBA.to_device(be, a, Float32)
    parts = (px = dev(xs), py = dev(ys), pz = dev(zs), vx = dev(zeros(Float32, np)), vy = dev(zeros(Float32, np)), vz = dev(zeros(Float32, np)))
    hz = (; hier, parts, mass = dev(ms), a = 0.02)            # the fields the tap reads from a HybridZoom
    dir = mktempdir()
    mv = ZoomMovie()
    w = ZoomMovieWriter(dir, mv, hier; eps_dm = 0.05)
    tp = zoommovie_hybrid_attach!(w, 0.01)
    try
        @test ZBA.HYBRIDMOVIE[] === tp
        ZBA._hybrid_movie_hook!(hz)                          # what hybrid_step! calls
        @test tp.ntap == 1 && w.timeline[end][3] == 0.02 && isapprox(w.timeline[end][2], log(2.0); rtol = 1e-12)
        mtot = sum(Float64, ms)
        N0 = 32
        for a in 1:3
            # the level-0 subtree layer S_0 is the whole column at level-0 pixel resolution (D1 = mass per pixel area)
            lay = zoommovie_layers(mv, 0, a; dm = true)
            (u, v) = zm_axes(a)
            ref = zeros(N0, N0)
            for p in 1:np
                c = (unsafe_trunc(Int, xs[p] * Float32(N0)), unsafe_trunc(Int, ys[p] * Float32(N0)), unsafe_trunc(Int, zs[p] * Float32(N0)))
                ref[c[u] + 1, c[v] + 1] += Float64(ms[p])
            end
            dx0 = ZBA.level_dx(hier, 0)
            B = hier.B; err = 0.0; tot = 0.0
            for (f, key) in enumerate(lay.keys), pv in 1:B, pu in 1:B
                gu = Int(key[1]) * B + pu; gv = Int(key[2]) * B + pv
                got = lay.S[1, pu, pv, f] * dx0^2          # D1 = ∫ρ dl, ρ = m/dx³ per cell, dl = dx per cell: = column mass / dx0² (reduced units)
                err = max(err, abs(got - ref[gu, gv]) / max(ref[gu, gv], 1e-12))
                tot += got
            end
            @test err < 1e-4                                  # f32 atomic sums only
            @test isapprox(tot, mtot; rtol = 1e-5)            # mass conserved through the E/S restriction over all levels
        end
        # the tier masses matter: an unweighted count would differ by the mass ratio
        S0 = zoommovie_layers(mv, 0, 3; dm = true).S[1, :, :, :]
        @test maximum(S0) > 5 * minimum(filter(>(0), S0))
        # a second tap after the particles moved: new time stamp, timeline grows, stream within the DM budget
        hz2 = (; hier, parts = (; parts..., px = dev(mod.(xs .+ 0.013f0, 1f0))), mass = hz.mass, a = 0.04)
        ZBA._hybrid_movie_hook!(hz2)
        @test tp.ntap == 2 && length(w.timeline) == 2 && w.timeline[2][2] > w.timeline[1][2]
        flush(w)
        ed = zoommovie_stream_error(dir, mv; dm = true)
        @test ed.nfoot > 0 && ed.D < 0.05
        # cadence thinning
        zoommovie_hybrid_attach!(w, 0.01; every = 3)
        for _ in 1:6; ZBA._hybrid_movie_hook!(hz2); end
        @test ZBA.HYBRIDMOVIE[].ntap == 2
        # a HybridZoom-like step with the tap detached does nothing
        zoommovie_hybrid_detach!()
        @test ZBA.HYBRIDMOVIE[] === nothing
    finally
        zoommovie_hybrid_detach!()
        close(w)
        rm(dir; recursive = true, force = true)
    end
end
end

# ── ADR-0009 S2: the asynchronous tap writes the same stream as the synchronous one ────────────────────────────────────────
for BE in BACKENDS
@testset "zoom movie: asynchronous HybridZoom tap == synchronous tap, byte for byte [$BE]" begin
    hier = zm_three_level(; backend = BE, T = Float32, nsp = 0)
    be = hier.be
    np = 4000
    lcg = let s = UInt32(4242); () -> (s = s * 0x0019660d + 0x3c6ef35f; Float32(s >> 8) / Float32(2^24)); end
    xs = Float32[0.2f0 + 0.6f0 * lcg() for _ in 1:np]; ys = Float32[0.2f0 + 0.6f0 * lcg() for _ in 1:np]; zs = Float32[0.2f0 + 0.6f0 * lcg() for _ in 1:np]
    ms = Float32[(p % 3 == 0 ? 1.0f-7 : 8.0f-7) for p in 1:np]
    dev(a) = ZBA.to_device(be, a, Float32)
    function run_movie(dir; async)
        mv = ZoomMovie()
        w = ZoomMovieWriter(dir, mv, hier; eps_dm = 0.05, axes = [1, 3])
        async && zoommovie_async!(w)
        zoommovie_hybrid_attach!(w, 0.01)
        try
            for k in 1:5
                sh = 0.011f0 * k
                parts = (px = dev(mod.(xs .+ sh, 1f0)), py = dev(mod.(ys .+ 0.5f0 * sh, 1f0)), pz = dev(zs), vx = dev(zeros(Float32, np)), vy = dev(zeros(Float32, np)), vz = dev(zeros(Float32, np)))
                ZBA._hybrid_movie_hook!((; hier, parts, mass = dev(ms), a = 0.02 * 1.03^k))
            end
            flush(w)
            return (w.nrec, w.nchunk, copy(w.nwritten), copy(w.nbytes), w.cbytes)
        finally
            zoommovie_hybrid_detach!(); close(w)
        end
    end
    d1 = mktempdir(); d2 = mktempdir()
    try
        s1 = run_movie(d1; async = false); s2 = run_movie(d2; async = true)
        @test s1 == s2 && s1[1] > 0
        for f in sort(readdir(d1))
            (f == "index.html" || f == "manifest.json") && continue
            @test read(joinpath(d1, f)) == read(joinpath(d2, f))
        end
        @test read(joinpath(d1, "manifest.json")) == read(joinpath(d2, "manifest.json"))
    finally
        rm(d1; recursive = true, force = true); rm(d2; recursive = true, force = true)
    end
end
end
