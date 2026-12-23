# test_stream.jl — ADR-0009 S3/S4: the pinned staging executor (memory mode :stream).
# The arithmetic is the reference arithmetic (the level kernels run unchanged on chunk Levels), so a streamed level
# must reproduce device mode BIT FOR BIT on the W-cycle fixtures (hydro, gravity, chem, subcycling, reflux), forced to
# stream with a tiny chunk size; the only allowed differences are the order of the CIC deposit atomics (particles).
const BA = BlockAMR
using Random

# 3-level W-cycle hierarchy, B = 8: L0 nbase³, L1 a centred cube of side s1 (L1 cells), L2 a centred cube of side s2
function _st_hier(BE; nb = 32, s1 = 32, s2 = 32, s3 = 0, nsp = 0, T = Float32, B = 8, ng = 2, defer = false, scheme = :ctu)
    hier = AMRHierarchy(; nbase = (nb, nb, nb), B, ng, backend = BE, T, nsp, gamma = 5 / 3, cfl = 0.3, Lcap = s3 > 0 ? 3 : 2,
                        scheme)
    init_base_level!(hier)
    for (l, side) in (s3 > 0 ? ((1, s1), (2, s2), (3, s3)) : ((1, s1), (2, s2)))
        plev = hier.levels[l]; Pp = Int(plev.P[1]); half = side ÷ 4
        lo = Pp ÷ 2 - half; hi = Pp ÷ 2 + half
        parents = [s for s in plev.live if all(d -> lo <= Int(plev.meta[s].origin[d]) < hi, 1:3)]
        lev = defer && l == 2 ? BA.defer_pools(() -> BA.ensure_level!(hier, l)) : BA.ensure_level!(hier, l)
        for p in parents, oz in (0, B ÷ 2), oy in (0, B ÷ 2), ox in (0, B ÷ 2)
            add_block!(hier, l, p, (ox, oy, oz); sync = false)
        end
        BA.sync_live!(lev)
    end
    for l in 0:(s3 > 0 ? 3 : 2)
        build_level_tables!(hier, l); l >= 1 && build_cf_register!(hier, l)
    end
    for l in 1:(s3 > 0 ? 3 : 2)                                   # the executor streams Morton-compacted levels: do it in both runs
        BA.compact_level!(hier, l) && (build_level_tables!(hier, l); build_cf_register!(hier, l))
    end
    # smooth IC: an off-centre over-density + a shear flow (crosses the C/F faces and the chunk faces)
    for (il, lev) in enumerate(hier.levels)
        length(lev.D) == 0 && continue                  # deferred (pool-less) level: filled after stream_level!
        l = il - 1; hd = Array(lev.D); hs = Array(lev.S1); ht = Array(lev.Tau); hg = Array(lev.Ge); hs2 = Array(lev.S2)
        N = nb * 2^l
        for s in lev.live
            m = lev.meta[s]; base = (Int(s) - 1) * lev.stride
            for k in 0:B-1, j in 0:B-1, i in 0:B-1
                x = (Float64(m.origin[1]) + i + 0.5) / N; y = (Float64(m.origin[2]) + j + 0.5) / N
                z = (Float64(m.origin[3]) + k + 0.5) / N
                ρ = 1.0 + 0.5 * exp(-((x - 0.46)^2 + (y - 0.52)^2 + (z - 0.5)^2) / 0.004)
                idx = base + ((k + lev.ng) * lev.nd + (j + lev.ng)) * lev.nd + (i + lev.ng) + 1
                v = 0.3 * sin(2π * y); w = 0.2 * cos(2π * z)
                p = 0.01 + 0.5 * exp(-((x - 0.5)^2 + (y - 0.5)^2 + (z - 0.55)^2) / 0.002)
                hd[idx] = T(ρ); hs[idx] = T(ρ * v); hs2[idx] = T(ρ * w)
                e = p / (2 / 3); hg[idx] = T(e); ht[idx] = T(e + 0.5ρ * (v^2 + w^2))
            end
        end
        copyto!(lev.D, hd); copyto!(lev.S1, hs); copyto!(lev.S2, hs2); copyto!(lev.Tau, ht); copyto!(lev.Ge, hg)
        if nsp > 0                                      # species follow the density bump (non-uniform: the sigma-delta residuals spr become non-zero)
            hsp = [Array(lev.sp[q]) for q in 1:nsp]
            for s in lev.live
                m = lev.meta[s]; base = (Int(s) - 1) * lev.stride
                for k in 0:B-1, j in 0:B-1, i in 0:B-1
                    x = (Float64(m.origin[1]) + i + 0.5) / N; y = (Float64(m.origin[2]) + j + 0.5) / N; z = (Float64(m.origin[3]) + k + 0.5) / N
                    idx = base + ((k + lev.ng) * lev.nd + (j + lev.ng)) * lev.nd + (i + lev.ng) + 1
                    f = 1 + 0.7 * sin(2π * x) * cos(2π * y) + 0.3 * sin(6π * z)
                    for q in 1:nsp; hsp[q][idx] = BA.ChemistryKernels.encode_log2sp(Float32((q == 1 ? 1.0e-4 : 1.0e-6) * f)); end
                end
            end
            for q in 1:nsp; copyto!(lev.sp[q], hsp[q]); end
        end
    end
    return hier
end

const _ST_SG = (coef = 2.0e-2, nsweep = 4, nsweep0 = 8, rho_mean = 1.0, use_dm = true, mg = true, ncycle = 2, nu1 = 2,
                nu2 = 2, nub = 20, mgeps = 1e-6)

function _st_run(BE, mode; nroot = 2, grav = true, parts = true, chem = nothing, nsp = 0, chunk = 3, K = 2, nres = 1,
                 debug = false, levels = [2], nfix = nothing, pf = false, slim = false, post = nothing, kw...)   # post: layout-a S0 test hook (hier -> ...), run right after the hierarchy is built
    BA.set_memory_mode!(mode === :device ? :device : :stream)
    BA.stream_debug!(debug)
    BA.slim_pools!(slim)
    try
        hier = _st_hier(BE; nsp, kw...)
        post === nothing || post(hier)
        rng = Xoshiro(7); NP = 4000
        dv(a) = BA.to_device(hier.be, a, Float32)
        P = (px = dv(0.4f0 .+ 0.2f0 .* rand(rng, Float32, NP)), py = dv(0.4f0 .+ 0.2f0 .* rand(rng, Float32, NP)),
             pz = dv(0.4f0 .+ 0.2f0 .* rand(rng, Float32, NP)), vx = dv(zeros(Float32, NP)), vy = dv(zeros(Float32, NP)),
             vz = dv(zeros(Float32, NP)))
        ax = dv(zeros(Float32, NP)); ay = similar(ax); az = similar(ax)
        if mode === :stream
            for l in levels; BA.stream_level!(hier, l; chunk_blocks = chunk, K, nresident = nres); end
        end
        nfix === nothing || BA.set_levelstep!(hier; nfix, parent_first = pf)
        sg = grav ? (parts ? _ST_SG : merge(_ST_SG, (use_dm = false,))) : nothing
        for _ in 1:nroot
            if grav && parts
                for l in 0:2; deposit_particles_level!(hier, l, P; mass_code = 0.05 / NP); end
            end
            λ = compute_lambda!(hier)
            advance_level_w!(hier, 0, λ; selfgrav = sg, chem)
            if grav && parts
                gather_accel_particles!(hier, P, ax, ay, az)
                particles_kick!(hier, P, ax, ay, az, 0.5 * λ * BA.level_dx(hier, 0))
            end
        end
        out = Dict{Any,Any}()
        out[:lam] = compute_lambda!(hier)
        mode === :stream && for l in reverse(levels); BA.stream_unconfigure!(hier, l); end
        for (il, lev) in enumerate(hier.levels), f in (:D, :S1, :S2, :S3, :Tau, :Ge, :phi, (Symbol("sp", q) for q in 1:nsp)...)
            a = startswith(String(f), "sp") ? Array(lev.sp[parse(Int, String(f)[3:end])]) : Array(getfield(lev, f))
            act = Float32[]
            for s in lev.live                   # active cells only (ghost frames are scratch between phases)
                b = (Int(s) - 1) * lev.stride
                for k in 0:lev.B-1, j in 0:lev.B-1, i in 0:lev.B-1
                    push!(act, Float32(a[b + ((k + lev.ng) * lev.nd + (j + lev.ng)) * lev.nd + (i + lev.ng) + 1]))
                end
            end
            out[(il - 1, f)] = act
        end
        parts && (out[:ax] = Array(ax); out[:vx] = Array(P.vx))
        out[:nstep] = copy(hier.nstep)
        return out, hier
    finally
        BA.set_memory_mode!(:device); BA.stream_debug!(false); BA.clear_levelstep!(); BA.slim_pools!(false)
    end
end
_st_maxdiff(a, b) = maximum(k -> k === :nstep ? 0.0 : Float64(maximum(abs, Float64.(a[k]) .- Float64.(b[k]); init = 0.0)), keys(a))
function _st_maxrel(a, b)
    m = 0.0
    for k in keys(a)
        k in (:nstep, :lam) && continue
        s = max(maximum(abs, Float64.(a[k]); init = 0.0), 1e-30)
        m = max(m, maximum(abs, Float64.(a[k]) .- Float64.(b[k]); init = 0.0) / s)
    end
    return m
end
_st_det(BE) = BE === :cpu && Threads.nthreads() == 1

for BE in BACKENDS
    BE === :metal && continue
    @testset "stream W7: host-resident chunk metadata + host face buffers: bits and device bytes per block [$BE]" begin
        ref, _ = _st_run(BE, :device)
        on, hon = _st_run(BE, :stream)                                   # default: BAM_STREAM_HOSTMETA = BAM_STREAM_HOSTFB = 1
        off, hoff = withenv("BAM_STREAM_HOSTMETA" => "0", "BAM_STREAM_HOSTFB" => "0") do
            _st_run(BE, :stream)
        end
        @test all(k -> ref[k] == on[k], keys(ref))                       # BAM_DEPINT: the Int64 deposit + owner-partial fold make streamed ≡ resident bitwise, particles included
        @test all(k -> on[k] == off[k], filter(k -> !(k in (:ax, :vx)), collect(keys(on))))                          # the two layouts: same bits
        # accounting on a larger fixture: the per-block device bytes of the streamed level drop below 2 KB
        bytes = Dict{Bool,Any}()
        for hostm in (false, true)
            BA.set_memory_mode!(:stream)
            try
                withenv("BAM_STREAM_HOSTMETA" => hostm ? "1" : "0", "BAM_STREAM_HOSTFB" => hostm ? "1" : "0") do
                    h = _st_hier(BE; nb = 32, s1 = 64, s2 = 64, nsp = 4)
                    BA.stream_level!(h, 2; chunk_blocks = 64, K = 2, nresident = 0)
                    bytes[hostm] = BA.stream_block_bytes(h.levels[3])
                    hostm && (w7 = BA.stream_w7_inventory(h.levels[3]); @test w7.host_meta > 0 && w7.host_fb > 0)
                end
            finally
                BA.set_memory_mode!(:device)
            end
        end
        @test bytes[true].per_block < (BA._seg_on() ? 0.33 : 0.25) * bytes[false].per_block      # (seg: segment headroom + more, smaller chunks)
        @test bytes[true].per_block < 4096                    # = MG hierarchy 1.8 KB + the level C/F register of this small cube; the moved classes are gone
        @test bytes[true].chunks + bytes[true].fb < 64 * 512        # ≲ vb + placeholders: no per-chunk job tables / face buffers left on the device
    end
    @testset "Jeans criterion at a fixed T_J (GAS_JEANS_TFIX): density thresholds, off ≡ live-T, streamed ≡ resident [$BE]" begin
        jc = 1.0; NJ = 64.0; efix = 2.5e-3
        pol = BlockRefinementPolicy(; dthresh = 1e30, lmax = 2, jeans_ncells = NJ, jeans_rho_floor = 0.0)
        hier = _st_hier(BE)
        rng = Xoshiro(11)
        function fill_rho!(hier, l, ρthr)          # ρ = ρthr·exp(±) away from the 0.8–1.25 band; random Ge (must not matter under TFIX)
            lev = hier.levels[l + 1]; hd = Array(lev.D); hg = Array(lev.Ge)
            for i in eachindex(hd)
                x = exp(rand(rng) * 4 - 2); (0.8 < x < 1.25) && (x = x < 1 ? 0.8 : 1.25) * (rand(rng) < 0.5 ? 0.9 : 1.1)
                hd[i] = eltype(hd)(ρthr * x); hg[i] = eltype(hg)(10.0^(4 * rand(rng) - 3))
            end
            copyto!(lev.D, hd); copyto!(lev.Ge, hg)
            return hd, hg
        end
        function active_flags(hier, l, F)
            lev = hier.levels[l + 1]; Fh = Array(F); out = Tuple{Int,Int}[]; B = lev.B; ng = lev.ng; nd = lev.nd
            res = Dict{Int,Vector{UInt8}}()
            for s in lev.live
                v = UInt8[]; base = (Int(s) - 1) * lev.stride
                for k in 0:B-1, j in 0:B-1, i in 0:B-1; push!(v, Fh[base + ((k + ng) * nd + (j + ng)) * nd + (i + ng) + 1]); end
                res[Int(s)] = v
            end
            return res
        end
        cnts = Dict{Symbol,Any}()
        try
            for l in 0:2
                dx = BA.level_dx(hier, l); ρthr = jc * efix / (NJ * dx)^2
                hd, hg = fill_rho!(hier, l, ρthr)
                lev = hier.levels[l + 1]; B = lev.B; ng = lev.ng; nd = lev.nd
                # TFIX on: the flag set is exactly ρ > ρ_l = jcoef·e_J/(N_J dx_l)²  (λ_J(T_J) < N_J dx), independent of the live Ge
                BA.JEANS_EFIX[] = efix
                F, cnt = BA._criterion_flags(hier, l, pol; jeans_coef = jc)
                af = active_flags(hier, l, F); ok = true
                for s in lev.live
                    base = (Int(s) - 1) * lev.stride; n_ = 0
                    for k in 0:B-1, j in 0:B-1, i in 0:B-1
                        n_ += 1; r = Float64(hd[base + ((k + ng) * nd + (j + ng)) * nd + (i + ng) + 1]) * Float64(Array(lev.Dsc)[s])
                        ok &= (af[Int(s)][n_] != 0x00) == (r > ρthr)
                    end
                end
                @test ok
                hg2 = copy(hg); hg2 .*= 7; copyto!(lev.Ge, hg2)
                F2, _ = BA._criterion_flags(hier, l, pol; jeans_coef = jc)
                @test Array(F2) == Array(F)                         # no live-T dependence
                copyto!(lev.Ge, hg)
                # TFIX off: the live-T term, bit for bit the kernel's own expression
                BA.JEANS_EFIX[] = 0.0
                F0, _ = BA._criterion_flags(hier, l, pol; jeans_coef = jc)
                a0 = active_flags(hier, l, F0); ok0 = true; jdx2 = Float32((NJ * dx)^2); Gs = Array(lev.Gsc); Ds = Array(lev.Dsc)
                for s in lev.live
                    base = (Int(s) - 1) * lev.stride; n_ = 0
                    for k in 0:B-1, j in 0:B-1, i in 0:B-1
                        n_ += 1; ix = base + ((k + ng) * nd + (j + ng)) * nd + (i + ng) + 1; ρg = Float32(hd[ix]) * Ds[s]
                        ok0 &= (a0[Int(s)][n_] != 0x00) == ((Float32(jc) * Float32(hg[ix]) * Gs[s]) < (jdx2 * ρg * ρg))
                    end
                end
                @test ok0
                BA.JEANS_EFIX[] = efix
                l == 2 && (cnts[:res] = cnt[lev.live])
            end
            # streamed ≡ resident (level 2)
            BA.set_memory_mode!(:stream)
            BA.stream_level!(hier, 2; chunk_blocks = 3, K = 2, nresident = 1)
            cnt_s, _ = BA._stream_criterion!(hier, 2, pol; jeans_coef = jc)
            @test cnt_s[1:length(cnts[:res])] == cnts[:res]
            @test sum(cnts[:res]) > 0
        finally
            BA.JEANS_EFIX[] = 0.0; BA.set_memory_mode!(:device)
        end
    end
    @testset "halo-local NREFP region: streamed ≡ resident (predone dm), region off ≡ no region [$BE]" begin
        hier = _st_hier(BE); l = 2; lev = hier.levels[l + 1]
        isempty(lev.dm) && (lev.dm = BA.device_zeros(lev.be, Float32, (lev.cap * lev.stride,)))
        rng = Xoshiro(5); hdm = zeros(Float32, length(lev.dm)); for s in lev.live; b = (Int(s) - 1) * lev.stride; hdm[b+1:b+lev.stride] .= 10 .* rand(rng, Float32, lev.stride); end
        copyto!(lev.dm, hdm)
        pol0 = BlockRefinementPolicy(; dthresh = 6.0 / 8.0^l, nbuf = 0, lmax = 3, dm_criterion = true)
        pol = BlockRefinementPolicy(; dthresh = 6.0 / 8.0^l, nbuf = 0, lmax = 3, dm_criterion = true, dm_pmass_in = 3.0 / 8.0^l)
        BA.set_nrefp_region!(hier; center = (0.5, 0.5, 0.5), radius = 0.04, buffer = 0.04)
        F0, c0 = BA._criterion_flags(hier, l, pol0; parts = (;), predone = true)
        F1, c1 = BA._criterion_flags(hier, l, pol0; parts = (;), predone = true)       # dm_pmass_in = 0: the region is ignored
        @test Array(F0) == Array(F1)
        Fr, cr = BA._criterion_flags(hier, l, pol; parts = (;), predone = true)
        @test sum(cr) > sum(c0) && all(Array(F0) .<= Array(Fr))
        BA.set_memory_mode!(:stream)
        try
            BA.stream_level!(hier, l; chunk_blocks = 3, K = 2, nresident = 1)
            cs, _ = BA._stream_criterion!(hier, l, pol; parts = (;), predone = true)
            @test cs[1:length(cr[lev.live])] == cr[lev.live]
        finally
            BA.set_memory_mode!(:device); BA.clear_nrefp_region!(hier)
        end
    end
    @testset "stream: hydro W-cycle (no gravity) ≡ device [$BE]" begin
        ref, _ = _st_run(BE, :device; grav = false)
        str, h = _st_run(BE, :stream; grav = false)
        @test ref[:nstep] == str[:nstep] == [2, 4, 8]
        @test all(k -> ref[k] == str[k], keys(ref))
        @test ref[:lam] == str[:lam]
    end
    @testset "stream: gas + self-gravity W-cycle (MG, reflux, subcycle) ≡ device [$BE]" begin
        for kry in ("0", "1")
            withenv("BAM_BSMG_KRYLOV" => kry) do
                ref, _ = _st_run(BE, :device; parts = false)
                str, _ = _st_run(BE, :stream; parts = false)
                @test all(k -> ref[k] == str[k], keys(ref))
                str2, _ = _st_run(BE, :stream; parts = false, chunk = 5, K = 3, nres = 0)   # other chunking: same bits
                @test all(k -> ref[k] == str2[k], keys(ref))
            end
        end
    end
    @testset "stream: CG with the host-parked x (chunked cg_x) and private / shared coarse MG vectors ≡ device [$BE]" begin   # M13
        withenv("BAM_BSMG_KRYLOV" => "1") do
            ref, _ = _st_run(BE, :device; parts = false)
            for (xp, sh) in (("1", "1"), ("1", "0"), ("0", "0"))
                withenv("BAM_STREAM_MG_XPARK" => xp, "BAM_STREAM_MG_XCHUNK" => "37", "BAM_STREAM_MG_SHARED" => sh) do
                    str, _ = _st_run(BE, :stream; parts = false)
                    @test all(k -> ref[k] == str[k], keys(ref))
                    str2, _ = _st_run(BE, :stream; parts = false, chunk = 5, K = 3, nres = 0)
                    @test all(k -> ref[k] == str2[k], keys(ref))
                end
            end
        end
    end
    @testset "stream: DM deposit + gather W-cycle [$BE]" begin
        ref, _ = _st_run(BE, :device)
        ref2, _ = _st_run(BE, :device)
        str, _ = _st_run(BE, :stream)
        spread = _st_maxrel(ref, ref2)
        d = _st_maxrel(ref, str)
        # the deposits' fold order differs (cross-chunk halves are added after the in-chunk ones): last-bit spread only
        @test d <= max(10 * spread, 1e-5)
        _st_det(BE) && @test ref[:nstep] == str[:nstep]
    end
    @testset "stream: residency debug (poisoned pools and unloaded classes) [$BE]" begin
        ref, _ = _st_run(BE, :device; parts = false)
        str, _ = _st_run(BE, :stream; parts = false, debug = true)
        @test all(k -> ref[k] == str[k], keys(ref))
        # an op that bypasses the executor errors instead of reading host-resident data
        BA.set_memory_mode!(:stream)
        try
            h = _st_hier(BE)
            BA.stream_level!(h, 2; chunk_blocks = 4)
            @test_throws ErrorException fill_ghosts!(h, 2)
            @test_throws ErrorException ctu_level!(h, 2, 0.1f0)
            @test_throws ErrorException BA.update_scales!(h, 2)
            @test BA.is_streamed(h, 2) && !BA.is_streamed(h, 1)
            io = IOBuffer(); BA.memory_report(h; io); @test occursin("stream L2", String(take!(io)))
        finally
            BA.set_memory_mode!(:device)
        end
    end
    @testset "stream: chemistry W-cycle ≡ device [$BE]" begin
        ch = (a_value = 1 / 21, density_units = 1e-24, length_units = 3.0e21, time_units = 3.0e15, mode = :analytic_u16)
        withenv("BAM_TCMB_FLOOR" => "0") do
            ref, _ = _st_run(BE, :device; nsp = 2, chem = ch, parts = false)
            str, _ = _st_run(BE, :stream; nsp = 2, chem = ch, parts = false)
            @test all(k -> ref[k] == str[k], keys(ref))
        end
    end
    @testset "stream: residency plan [$BE]" begin
        BA.set_memory_mode!(:stream)
        try
            h = _st_hier(BE)
            tot = sum(BA.level_bytes(l).total for l in h.levels)
            p = BA.stream_plan(h; budget = 100 * tot, reserve = 0)
            @test p.fits && p.streamed === nothing && BA.stream_apply!(h, p) === nothing   # fits → executor bypassed
            p = BA.stream_plan(h; budget = 0.9 * tot, chunk_bytes = 4 * BA._st_set_bytes_per_block(h.levels[3]), K = 2,
                               reserve = 0)
            @test !p.fits && p.streamed == 2 && p.nchunks >= 2 && 0 <= p.nresident <= p.nchunks
            @test first(p.rank).l == 2 || first(p.rank).touches / first(p.rank).bytes >= 2.0^2 / BA.level_bytes(h.levels[3]).total
        finally
            BA.set_memory_mode!(:device)
        end
    end
end

# HybridZoom (gravity_only levels, global KDK): deposit + init = :parent block-sparse solve + gather on a streamed leaf
function _st_hz_accel(BE, mode; debug = false, sorted = false)
    BA.set_memory_mode!(mode === :device ? :device : :stream)
    BA.stream_debug!(debug)
    try
        hz = _make_hz(BE; dyn = false)
        h = hz.hier
        BA._ensure_all_tables!(h)
        BA.compact_level!(h, 2) && (build_level_tables!(h, 2); build_cf_register!(h, 2))
        mode === :stream && BA.stream_level!(h, 2; chunk_blocks = 5, K = 2, nresident = 1)
        sorted && enable_psort!(hz; fetch_cum = true)
        out = Dict{Symbol,Any}()
        for (i, a) in enumerate((0.0204, 0.0206))
            BA.hybrid_compute_accel!(hz, a)
            out[Symbol(:ax, i)] = BA._orig_host(hz, hz.ax); out[Symbol(:ay, i)] = BA._orig_host(hz, hz.ay); out[Symbol(:az, i)] = BA._orig_host(hz, hz.az)
        end
        mode === :stream && BA.stream_unconfigure!(h, 2)
        lev = h.levels[3]
        out[:phi] = Array(lev.phi)[1:length(lev.live)*lev.stride]
        return out
    finally
        BA.set_memory_mode!(:device); BA.stream_debug!(false)
    end
end
for BE in BACKENDS
    BE === :metal && continue
    @testset "stream: HybridZoom deposit / solve / gather on a streamed leaf [$BE]" begin
        ref = _st_hz_accel(BE, :device); ref2 = _st_hz_accel(BE, :device)
        str = _st_hz_accel(BE, :stream; debug = true)
        rel(a, b) = maximum(abs, a .- b; init = 0.0f0) / max(maximum(abs, a; init = 0.0f0), 1.0f-30)
        for k in (:ax1, :ay1, :az1, :ax2, :ay2, :az2)
            spread = rel(ref[k], ref2[k])
            @test rel(ref[k], str[k]) <= max(10 * spread, 1.0f-5)
        end
        # ADR-0009 S2: the same streamed run with the particles sorted by owner block: per-chunk particle ranges, O(N_part) in total
        fill!(BA._PSORT_STATS, 0)
        srt = _st_hz_accel(BE, :stream; debug = true, sorted = true)
        for k in (:ax1, :ay1, :az1, :ax2, :ay2, :az2)
            spread = rel(ref[k], ref2[k])
            @test rel(ref[k], srt[k]) <= max(10 * spread, 1.0f-5)
        end
        st_ = BA._PSORT_STATS
        @test st_[1] > 0 && st_[3] > 0                                      # the ranges were used by deposit and gather
        @test st_[2] <= 2 * 12_000 * 2 && st_[4] <= 2 * 12_000 * 2           # 2 evaluations x one sweep over the (12 000) particles, not x the chunk count
    end
end

for BE in BACKENDS
    BE === :metal && continue
    @testset "stream: a level born pool-less (defer_pools) + stream_map! ≡ device [$BE]" begin
        BA.set_memory_mode!(:stream)
        try
            h = _st_hier(BE; defer = true)
            @test length(h.levels[3].D) == 0 && length(h.levels[3].live) == 64
            BA.stream_level!(h, 2; chunk_blocks = 6, K = 2)
            h0 = _st_hier(BE)                                   # the same IC, resident (source of the fill)
            l2 = h0.levels[3]; st = l2.stride
            BA.stream_map!(h, 2, Symbol[], [:D, :S1, :S2, :S3, :Tau, :Ge]) do cl, s0
                for f in (:D, :S1, :S2, :S3, :Tau, :Ge), b in cl.live        # (by block ORIGIN: a seg layout's chunks carry holes and their slots are not ranks)
                    r = Int(l2.byorigin[cl.meta[b].origin])
                    copyto!(getfield(cl, f), (b - 1) * st + 1, getfield(l2, f), (r - 1) * st + 1, st)
                end
            end
            for _ in 1:2
                λ = compute_lambda!(h); advance_level_w!(h, 0, λ; selfgrav = merge(_ST_SG, (use_dm = false,)))
            end
            BA.stream_unconfigure!(h, 2)
            ref2, _ = _st_run(BE, :device; parts = false)
            lev = h.levels[3]
            act(a) = [Float32(a[(Int(s) - 1) * lev.stride + ((k + 2) * lev.nd + (j + 2)) * lev.nd + (i + 2) + 1])
                      for s in lev.live for k in 0:7 for j in 0:7 for i in 0:7]
            @test all(f -> act(Array(getfield(lev, f))) == ref2[(2, f)], (:D, :S1, :Tau, :phi))
        finally
            BA.set_memory_mode!(:device)
        end
    end
end

# ADR-0009 S4 (opt-in physics change): per-tier power-of-two time bins in HybridZoom
function _st_bins_run(BE, bins; nsteps = 4)
    hz = _make_hz(BE; dyn = false)
    x0 = Array(hz.parts.px)
    bins === nothing || BA.set_time_bins!(hz, bins(length(x0)))
    a = 0.02
    for _ in 1:nsteps; a *= 1.02; BA.hybrid_step!(hz, a); end
    return (Array(hz.parts.px), Array(hz.parts.py), Array(hz.parts.pz)), x0
end
for BE in BACKENDS
    BE === :metal && continue
    @testset "time bins: all-zero bins ≡ global KDK; bins ≥ 1 are a small, synchronised change [$BE]" begin
        ref, x0 = _st_bins_run(BE, nothing)
        z, _ = _st_bins_run(BE, n -> zeros(Int, n))
        if _st_det(BE)
            @test all(ref .== z)
        else
            ref2, _ = _st_bins_run(BE, nothing)
            sp = maximum(maximum(abs, ref[c] .- ref2[c]) for c in 1:3)
            @test maximum(maximum(abs, ref[c] .- z[c]) for c in 1:3) <= max(10sp, 1.0f-6)
        end
        b, _ = _st_bins_run(BE, n -> [i % 3 == 0 ? 2 : i % 3 == 1 ? 1 : 0 for i in 1:n])
        disp = maximum(abs, ref[1] .- x0)
        d = maximum(maximum(abs, ref[c] .- b[c]) for c in 1:3)
        @test 0 < d < 0.05 * disp
    end
end

# ── ADR-0009 S6: the cost model and the auto-tuner ────────────────────────────────────────────────────────────────────────────
@testset "S6 cost model: the three benchmark sizes, calibration, auto-tuner" begin
    # measured root steps (A6000, ADR-0009 S3/S4/S6): block counts per level, chunks, resident chunks, wall seconds
    for (blocks, nch, nres, meas) in (([32768, 21952, 21952], 8, 0, 4.03), ([32768, 32768, 110592], 64, 0, 14.90), ([4096, 32768, 216000], 125, 0, 27.44))
        pr = BA.stream_predict_counts(blocks; streamed = 2, nchunks = nch, nres)
        @test abs(pr.T / meas - 1) < 0.30
        @test pr.T >= pr.K && pr.X > 0
    end
    fits = BA.stream_predict_counts([32768, 21952, 21952])              # nothing streamed: the kernel time alone
    @test fits.streamed === nothing && fits.T == fits.K && fits.X == 0
    # more resident chunks => fewer bytes => faster
    a = BA.stream_predict_counts([100, 1000, 8000]; streamed = 2, nchunks = 40, nres = 0)
    b = BA.stream_predict_counts([100, 1000, 8000]; streamed = 2, nchunks = 40, nres = 20)
    @test b.H == a.H / 2 && b.T < a.T
    for BE in BACKENDS
        BE === :metal && continue
        hier = _st_hier(BE; s1 = 32, s2 = 32)
        full = BA.stream_plan(hier; budget = 1e30)
        @test full.fits && full.streamed === nothing
        budget = 0.9 * sum(BA._st_device_bytes(l) for l in hier.levels)
        p = BA.stream_autotune(hier; budget, chunk_gb = (2.0^-26, 2.0^-24, 2.0^-22), Ks = (2, 3), reserve = 0.0, margin = 0.0)
        @test p.streamed == 2 && p.device_fixed <= budget && p.predicted.T > 0 && p.predicted.streamed == 2
        # calibration: refitting k_unit from a "measured" wall reproduces it
        old = BA.STREAM_CAL[]
        try
            pr0 = BA.stream_predict(hier; plan = p)
            BA.calibrate_stream!(hier, 2 * pr0.T; kernel_s = 2 * pr0.K)
            @test BA.stream_predict(hier; plan = p).K ≈ 2 * pr0.K
        finally
            BA.STREAM_CAL[] = old
        end
    end
end

# gaszoom-stream G1: the RK2 scheme on streamed levels (two chunk passes per substep) ≡ device mode bit for bit
for BE in BACKENDS
    BE === :metal && continue
    @testset "stream RK2: hydro W-cycle (no gravity) ≡ device [$BE]" begin
        ref, _ = _st_run(BE, :device; grav = false, scheme = :rk2)
        str, _ = _st_run(BE, :stream; grav = false, scheme = :rk2)
        @test ref[:nstep] == str[:nstep] == [2, 4, 8]
        @test all(k -> ref[k] == str[k], keys(ref))
        str2, _ = _st_run(BE, :stream; grav = false, scheme = :rk2, chunk = 5, K = 3, nres = 0, debug = true)
        @test all(k -> ref[k] == str2[k], keys(ref))
        for levels in ([1], [1, 2])
            strp, _ = _st_run(BE, :stream; grav = false, scheme = :rk2, levels)
            @test all(k -> ref[k] == strp[k], keys(ref))
        end
    end
    @testset "stream RK2: gas + self-gravity + species/chem, leaf and parent ≡ device [$BE]" begin
        ref, _ = _st_run(BE, :device; parts = false, scheme = :rk2)
        str, _ = _st_run(BE, :stream; parts = false, scheme = :rk2, chunk = 5, K = 3, nres = 0)
        @test all(k -> ref[k] == str[k], keys(ref))
        strp, _ = _st_run(BE, :stream; parts = false, scheme = :rk2, chunk = 4, K = 2, nres = 0, levels = [1, 2])
        @test all(k -> ref[k] == strp[k], keys(ref))
        ch = (a_value = 1 / 21, density_units = 1e-24, length_units = 3.0e21, time_units = 3.0e15, mode = :analytic_u16)
        withenv("BAM_TCMB_FLOOR" => "0") do
            refc, _ = _st_run(BE, :device; nsp = 2, chem = ch, parts = false, scheme = :rk2)
            strc, _ = _st_run(BE, :stream; nsp = 2, chem = ch, parts = false, scheme = :rk2, levels = [1, 2], chunk = 4, nres = 0)
            @test all(k -> refc[k] == strc[k], keys(refc))
        end
    end
end

# gaszoom-stream G2: ADR-0009 S10 per-level steps (fine-first) on streamed levels ≡ device, both schemes
for BE in BACKENDS
    BE === :metal && continue
    for scheme in (:ctu, :rk2)
        @testset "stream per-level steps (n = 3, 2) $scheme ≡ device [$BE]" begin
            ref, _ = _st_run(BE, :device; grav = false, scheme, nfix = [2, 3, 2, 2])
            @test ref[:nstep] == [2, 6, 12]
            for levels in ([2], [1], [1, 2])
                str, _ = _st_run(BE, :stream; grav = false, scheme, nfix = [2, 3, 2, 2], levels)
                @test ref[:nstep] == str[:nstep]
                @test all(k -> ref[k] == str[k], keys(ref))
            end
            refg, _ = _st_run(BE, :device; parts = false, scheme, nfix = [2, 3, 2, 2])
            strg, _ = _st_run(BE, :stream; parts = false, scheme, nfix = [2, 3, 2, 2], levels = [1, 2], chunk = 4, nres = 0)
            @test all(k -> refg[k] == strg[k], keys(refg))
        end
    end
    @testset "stream: parent-first level steps (θ ghosts, φ ring, host stash) ≡ device [$BE]" begin
        for scheme in (:rk2, :ctu)
            ref, _ = _st_run(BE, :device; grav = false, scheme, nfix = [2, 3, 2, 2], pf = true)
            for levels in ([2], [1], [1, 2])
                str, _ = _st_run(BE, :stream; grav = false, scheme, nfix = [2, 3, 2, 2], pf = true, levels)
                @test all(k -> ref[k] == str[k], keys(ref))
            end
        end
        refg, _ = _st_run(BE, :device; parts = false, scheme = :rk2, nfix = [2, 3, 2, 2], pf = true)
        for (levels, chunk, nres) in (([2], 3, 1), ([1], 3, 0), ([1, 2], 4, 0))
            strg, _ = _st_run(BE, :stream; parts = false, scheme = :rk2, nfix = [2, 3, 2, 2], pf = true, levels, chunk, nres)
            @test all(k -> refg[k] == strg[k], keys(refg))
        end
        ch = (a_value = 1 / 21, density_units = 1e-24, length_units = 3.0e21, time_units = 3.0e15, mode = :analytic_u16)
        withenv("BAM_TCMB_FLOOR" => "0") do
            refc, _ = _st_run(BE, :device; nsp = 2, chem = ch, parts = false, scheme = :rk2, nfix = [2, 3, 2, 2], pf = true)
            strc, _ = _st_run(BE, :stream; nsp = 2, chem = ch, parts = false, scheme = :rk2, nfix = [2, 3, 2, 2], pf = true, levels = [1, 2], chunk = 4, nres = 0)
            @test all(k -> refc[k] == strc[k], keys(refc))
        end
    end
end

# gaszoom-stream G3: the regrid trigger's violation count on streamed levels (chunk-wise) ≡ the resident count; RK2 re-stream after regrid
for BE in BACKENDS
    BE === :metal && continue
    @testset "stream: regrid-trigger violation count (streamed levels) ≡ device [$BE]" begin
        function nviol(mode, levels, dth)
            BA.set_memory_mode!(mode === :device ? :device : :stream)
            try
                hier = _st_hier(BE; scheme = :rk2)
                pol = BlockRefinementPolicy(; dthresh = dth, nbuf = 2, every = 1, lmax = 2)
                mode === :stream && for l in levels; BA.stream_level!(hier, l; chunk_blocks = 3, K = 2); end
                λ = compute_lambda!(hier); advance_level_w!(hier, 0, λ)
                return BA._flag_violations(hier, pol, pol, (;))
            finally
                BA.set_memory_mode!(:device)
            end
        end
        # Jeans criterion confined to a region (set_jeans_region!): the chunk flags must honour the per-block enable (GasZoom GAS_JCONF)
        function nviolJ(mode, levels, region)
            BA.set_memory_mode!(mode === :device ? :device : :stream)
            try
                hier = _st_hier(BE; scheme = :rk2)
                region === nothing || BA.set_jeans_region!(hier; center = (0.46, 0.5, 0.5), radius = region)
                pol = BlockRefinementPolicy(; dthresh = 1e30, nbuf = 2, every = 1, lmax = 2, jeans_ncells = 400.0, jeans_rho_floor = 1.0)
                mode === :stream && for l in levels; BA.stream_level!(hier, l; chunk_blocks = 3, K = 2); end
                BA.clear_jeans_region!(hier); region === nothing || BA.set_jeans_region!(hier; center = (0.46, 0.5, 0.5), radius = region)
                return BA._flag_violations(hier, pol, pol, (jeans_coef = 1.0e4, jeans_efix = 0.0))
            finally
                BA.set_memory_mode!(:device)
            end
        end
        for region in (nothing, 0.15)
            rj = nviolJ(:device, Int[], region)
            region === nothing && @test rj > 0
            for levels in ([1], [1, 2])
                @test nviolJ(:stream, levels, region) == rj
            end
        end
        for dth in (1.02, 1.3)
            ref = nviol(:device, Int[], dth)
            dth == 1.02 && @test ref > 0
            for levels in ([1], [1, 2], [2])
                @test nviol(:stream, levels, dth) == ref
            end
        end
    end
end

# M21 S2b: the driver's target Jeans sphere is a PERSISTENT override: update_jeans_region! (called by gaszoom_step!/_regrid_due! right before the flags) must install it, not fac x the tier-0 envelope.
# Dense gas (Gaussian rho at (0.46,0.5,0.5)) lies between the envelope radius (0.02) and the override radius (0.15): with the old code the flags saw only the envelope.
for BE in BACKENDS
    BE === :metal && continue
    @testset "S2b: Jeans-sphere override survives update_jeans_region!, resident and streamed [$BE]" begin
        ctr = (0.46, 0.5, 0.5)
        function nviolO(mode, levels, override)
            BA.set_memory_mode!(mode === :device ? :device : :stream)
            try
                hier = _st_hier(BE; scheme = :rk2)
                pol = BlockRefinementPolicy(; dthresh = 1e30, nbuf = 2, every = 1, lmax = 2, jeans_ncells = 4000.0, jeans_rho_floor = 1.0)
                mode === :stream && for l in levels; BA.stream_level!(hier, l; chunk_blocks = 3, K = 2); end
                gs = BA.GasZoom(; gc = nothing, hier, hz = (; nstep = 0), outside = BA.GasOutside(1.0, 1.0, 0.0, 0.0, 1.0), vbc = nothing, vtarget = nothing, a0 = 1.0)
                BA.set_gas_jeans_confine!(gs; fac = 1.0)
                BA._GASJENVC[gs] = (; stamp = (0, 1.0), e = (; center = ctr, r = 0.02, n = 1), q = 0.99)          # the tier-0 envelope: tiny sphere about the same centre
                override === nothing || BA.set_gas_jeans_override!(gs; center = ctr, radius = override)
                BA.update_jeans_region!(gs)
                rg = BA.jeans_region(hier)
                nv = BA._flag_violations(hier, pol, pol, (jeans_coef = 1.0e4, jeans_efix = 0.0))
                return nv, rg.radius
            finally
                BA.set_memory_mode!(:device)
            end
        end
        nenv, renv = nviolO(:device, Int[], nothing)
        nov, rov = nviolO(:device, Int[], 0.15)
        @test renv == 0.02 && rov == 0.15                       # no override: unchanged behaviour (fac x envelope); override: installed
        @test nov > nenv                                        # dense gas between the radii is seen only with the override
        for levels in ([1], [1, 2])
            @test nviolO(:stream, levels, 0.15) == (nov, rov)
            @test nviolO(:stream, levels, nothing) == (nenv, renv)
        end
    end
end

# gaszoom-stream G4: checkpoint + leaf-selection diagnostics read the host stores of streamed levels
for BE in BACKENDS
    BE === :metal && continue
    @testset "stream: checkpoint_state + leaf_cell_densest/leaf_cells_in_box on streamed levels ≡ device [$BE]" begin
        function snap(mode, levels, scheme)
            BA.set_memory_mode!(mode === :device ? :device : :stream)
            try
                hier = _st_hier(BE; scheme, nsp = 2)
                mode === :stream && for l in levels; BA.stream_level!(hier, l; chunk_blocks = 4, K = 2); end
                λ = compute_lambda!(hier); advance_level_w!(hier, 0, λ; selfgrav = merge(_ST_SG, (use_dm = false,)))
                ck = BA.checkpoint_state(hier)
                dens = [BA.leaf_cell_densest(hier, l, 32 * 2^l, (0.5, 0.5, 0.5), 0.05, true) for l in 0:2]
                box = [BA.leaf_cells_in_box(hier, l, (0.5, 0.5, 0.5), 0.2, 32 * 2^l) for l in 0:2]
                return ck, dens, box
            finally
                BA.set_memory_mode!(:device)
            end
        end
        for scheme in (:ctu, :rk2)
            ref = snap(:device, Int[], scheme)
            for levels in ([2], [1, 2])
                str = snap(:stream, levels, scheme)
                for l in 1:3, f in (:D, :S1, :S2, :S3, :Tau, :Ge, :phi)
                    @test getfield(ref[1].levels[l], f) == getfield(str[1].levels[l], f)
                end
                @test ref[1].levels[3].sp == str[1].levels[3].sp
                @test ref[2] == str[2]
                @test ref[3] == str[3]
            end
        end
    end
end

for BE in BACKENDS
    BE === :metal && continue
    @testset "stream: hostpool / devpool accessors, gas_uniform_kick! on streamed levels ≡ device [$BE]" begin
        function go(mode, levels)
            BA.set_memory_mode!(mode === :device ? :device : :stream)
            try
                hier = _st_hier(BE; scheme = :rk2, nsp = 2)
                mode === :stream && for l in levels; BA.stream_level!(hier, l; chunk_blocks = 4, K = 2); end
                BA.gas_uniform_kick!(hier, (0.01, -0.02, 0.005))
                λ = compute_lambda!(hier); advance_level_w!(hier, 0, λ; selfgrav = merge(_ST_SG, (use_dm = false,)))
                BA.gas_uniform_kick!(hier, (0.01, 0.0, 0.0))
                out = Dict{Any,Any}()
                for l in 0:2, k in (:D, :S1, :Tau, :sp1, :phi)
                    lev = hier.levels[l + 1]
                    h = BA.hostpool(hier, lev, k); d = Array(BA.devpool(hier, lev, k))
                    @test h == d
                    out[(l, k)] = [h[(Int(s) - 1) * lev.stride + ((kk + 2) * lev.nd + (j + 2)) * lev.nd + i + 3] for s in lev.live for kk in 0:7 for j in 0:7 for i in 0:7]
                end
                return out
            finally
                BA.set_memory_mode!(:device)
            end
        end
        ref = go(:device, Int[])
        for levels in ([2], [1, 2])
            str = go(:stream, levels)
            @test all(k -> ref[k] == str[k], keys(ref))
        end
    end
end

# gaszoom-stream: production class (RK2, parent-first, BAM_SLIM shared O twins): streamed levels leave the shared set alone
for BE in BACKENDS
    BE === :metal && continue
    @testset "stream: slim pools + parent-first RK2 ≡ device (private pools) [$BE]" begin
        ref, _ = _st_run(BE, :device; parts = false, scheme = :rk2, nfix = [2, 3, 2, 2], pf = true)
        refs, _ = _st_run(BE, :device; parts = false, scheme = :rk2, nfix = [2, 3, 2, 2], pf = true, slim = true)
        @test all(k -> ref[k] == refs[k], keys(ref))
        for levels in ([2], [1, 2])
            str, _ = _st_run(BE, :stream; parts = false, scheme = :rk2, nfix = [2, 3, 2, 2], pf = true, slim = true, levels, chunk = 4, nres = 0)
            @test all(k -> ref[k] == str[k], keys(ref))
        end
    end
end

# gaszoom-stream: the diag_fast.jl access pattern (column gather from a reshaped pool) fails on the empty device pool of a streamed level and works through devpool
for BE in BACKENDS
    BE === :metal && continue
    @testset "stream: reshape(devpool)[:, slots] ≡ resident; raw pool of a streamed level is empty [$BE]" begin
        function col(mode)
            BA.set_memory_mode!(mode === :device ? :device : :stream)
            try
                hier = _st_hier(BE; scheme = :rk2)
                mode === :stream && BA.stream_level!(hier, 2; chunk_blocks = 4, K = 2)
                lev = hier.levels[3]
                idx = BA.to_device(hier.be, Int32[3, 5, 9], Int32)
                mode === :stream && @test_throws BoundsError reshape(lev.D, lev.stride, :)[:, Array(idx)]
                return Array(reshape(BA.devpool(hier, lev, :D), lev.stride, :)[:, idx])
            finally
                BA.set_memory_mode!(:device)
            end
        end
        @test col(:device) == col(:stream)
    end
end

# gaszoom-stream: the coverage mask of a level whose CHILD is streamed follows regrids (was stale: wrong leaf-only chemistry / diagnostics / trigger)
for BE in BACKENDS
    BE === :metal && continue
    @testset "stream: _cov_mask! of a level with a streamed child follows regrids ≡ device [$BE]" begin
        function covs(mode, levels)
            BA.set_memory_mode!(mode === :device ? :device : :stream)
            try
                hier = _st_hier(BE; scheme = :rk2)
                pol = BlockRefinementPolicy(; dthresh = 1.15, nbuf = 2, every = 1, lmax = 2)
                mode === :stream && for l in levels; BA.stream_level!(hier, l; chunk_blocks = 3, K = 2); end
                out = Int[]
                for r in 1:3
                    λ = compute_lambda!(hier); advance_level_w!(hier, 0, λ; selfgrav = merge(_ST_SG, (use_dm = false,)))
                    r < 3 && regrid!(hier, pol)
                    for l in 0:length(hier.levels)-1
                        lev = hier.levels[l + 1]; isempty(lev.live) && continue
                        cm = Array(BA._cov_mask!(hier, l))
                        push!(out, sum(count(i -> cm[(Int(s) - 1) * lev.stride + ((k + lev.ng) * lev.nd + (j + lev.ng)) * lev.nd + i + lev.ng + 1] != 0x00, 0:lev.B-1) for s in lev.live for k in 0:lev.B-1 for j in 0:lev.B-1))
                    end
                end
                return out
            finally
                BA.set_memory_mode!(:device)
            end
        end
        ref = covs(:device, Int[])
        @test length(unique(ref)) > 3
        for levels in ([1], [2], [1, 2])
            @test covs(:stream, levels) == ref
        end
    end
end

# gaszoom-stream: leaf selection on streamed levels after regrids (block geometry tables of a streamed level go stale on their own)
for BE in BACKENDS
    BE === :metal && continue
    @testset "stream: leaf_cells_in_box / leaf_cell_densest after regrids ≡ device [$BE]" begin
        function sel(mode, levels)
            BA.set_memory_mode!(mode === :device ? :device : :stream)
            try
                hier = _st_hier(BE; scheme = :rk2)
                pol = BlockRefinementPolicy(; dthresh = 1.15, nbuf = 2, every = 1, lmax = 2)
                mode === :stream && for l in levels; BA.stream_level!(hier, l; chunk_blocks = 3, K = 2); end
                out = Int[]
                for r in 1:3
                    λ = compute_lambda!(hier); advance_level_w!(hier, 0, λ; selfgrav = merge(_ST_SG, (use_dm = false,)))
                    r < 3 && regrid!(hier, pol)
                    for l in 0:2
                        push!(out, length(BA.leaf_cells_in_box(hier, l, (0.5, 0.5, 0.5), 0.2, 32 * 2^l).idx))
                        d = BA.leaf_cell_densest(hier, l, 32 * 2^l, (0.5, 0.5, 0.5), 0.05, true); push!(out, d === nothing ? -1 : Int(hash(hier.levels[l + 1].meta[d.slot].origin) % 1000003))      # (the block's ORIGIN, not its slot: a seg layout's slots are not ranks)
                    end
                end
                out
            finally
                BA.set_memory_mode!(:device)
            end
        end
        ref = sel(:device, Int[])
        @test any(>(0), ref)
        for levels in ([1], [2], [1, 2]); @test sel(:stream, levels) == ref; end
    end
end

# gaszoom-stream: restore_checkpoint!(; stream) creates the streamed levels pool-less and fills their host stores chunk-wise
for BE in BACKENDS
    BE === :metal && continue
    @testset "stream: restore_checkpoint! into pool-less streamed levels ≡ resident restore [$BE]" begin
        function mk()
            h = AMRHierarchy(; nbase = (32, 32, 32), B = 8, ng = 2, backend = BE, T = Float32, nsp = 2, gamma = 5 / 3, cfl = 0.3, Lcap = 2, scheme = :rk2)
            init_base_level!(h); h
        end
        src = _st_hier(BE; scheme = :rk2, nsp = 2)
        λ0 = compute_lambda!(src); advance_level_w!(src, 0, λ0; selfgrav = merge(_ST_SG, (use_dm = false,)))
        ck = BA.checkpoint_state(src)
        function cont(stream)
            BA.set_memory_mode!(stream === nothing ? :device : :stream)
            try
                h = mk(); BA.restore_checkpoint!(h, ck; stream)
                if stream isa AbstractDict
                    for l in keys(stream); @test BA.is_streamed(h, l); @test length(h.levels[l + 1].D) == 0; end
                end
                c1 = BA.checkpoint_state(h)
                for _ in 1:2; λ = compute_lambda!(h); advance_level_w!(h, 0, λ; selfgrav = merge(_ST_SG, (use_dm = false,))); end
                return c1, BA.checkpoint_state(h)
            finally
                BA.set_memory_mode!(:device)
            end
        end
        r1, r2 = cont(nothing)
        # planner form: a function of the checkpoint's level census (blocks, substeps per root step)
        let seen = Ref{Any}(nothing)
            s3, _ = cont((b, n) -> (seen[] = (b, n); Dict(2 => (chunk_blocks = 5,))))
            @test seen[][1] == [length(l.origins) for l in ck.levels] && length(seen[][2]) == 3 && seen[][2][1] == 1.0
            @test getfield(s3.levels[3], :D) == getfield(r1.levels[3], :D)
        end
        # BAM_SLIM: the O twins are shared by the resident levels; the pool-less levels leave the shared set
        empty!(BA._SHARED_O)                      # the shared O set is sized by the first slim level of the process (nsp)
        BA.slim_pools!(true)
        try
            BA.set_memory_mode!(:stream)
            h = mk(); BA.restore_checkpoint!(h, ck; stream = Dict(2 => (chunk_blocks = 5,)))
            @test BA.is_streamed(h, 2) && !BA._slim_is(h.levels[3]) && length(h.levels[2].Do) > 0
            @test BA.checkpoint_state(h).levels[3].D == ck.levels[3].D
        finally
            BA.set_memory_mode!(:device); BA.slim_pools!(false)
        end
        for st in (Dict(2 => (chunk_blocks = 5,)), Dict(1 => (chunk_blocks = 4,), 2 => (chunk_blocks = 6, K = 2)))
            s1, s2 = cont(st)
            for l in 1:3, f in (:D, :S1, :S2, :S3, :Tau, :Ge, :phi)
                @test getfield(s1.levels[l], f) == getfield(ck.levels[l], f)
                @test getfield(s2.levels[l], f) == getfield(r2.levels[l], f)
            end
            @test s1.levels[3].sp == ck.levels[3].sp && s2.levels[3].sp == r2.levels[3].sp
        end
    end
end

# gaszoom-stream: one slot-set pool + engine shared by every streamed level (BAM_STREAM_SHARE) ≡ device
for BE in BACKENDS
    BE === :metal && continue
    @testset "stream: shared slot-set pool, parent-first RK2 + gravity + chem, regrid ≡ device [$BE]" begin
        BA._ST_SHARE[] = true; empty!(BA._SLOTPOOLS); empty!(BA._WINPOOLS)
        try
            refg, _ = _st_run(BE, :device; parts = false, scheme = :rk2, nfix = [2, 3, 2, 2], pf = true)
            for (levels, chunk, K) in (([2], 3, 2), ([1, 2], 4, 2), ([1, 2], 6, 3))
                strg, _ = _st_run(BE, :stream; parts = false, scheme = :rk2, nfix = [2, 3, 2, 2], pf = true, levels, chunk, K, nres = 0)
                @test all(k -> refg[k] == strg[k], keys(refg))
            end
            @test length(BA._SLOTPOOLS) == 1                          # one pool for both levels (RK2)
            @test length(BA._WINPOOLS) == 1 && length(BA._WINPOOLS[first(keys(BA._WINPOOLS))].sets) >= 2   # the parent-window buffers are shared too
            refc, _ = _st_run(BE, :device; grav = false, scheme = :ctu)
            strc, _ = _st_run(BE, :stream; grav = false, scheme = :ctu, levels = [1, 2], chunk = 5, K = 2, nres = 0)
            @test all(k -> refc[k] == strc[k], keys(refc))
            ch = (a_value = 1 / 21, density_units = 1e-24, length_units = 3.0e21, time_units = 3.0e15, mode = :analytic_u16)
            withenv("BAM_TCMB_FLOOR" => "0") do
                refx, _ = _st_run(BE, :device; nsp = 2, chem = ch, parts = false, scheme = :rk2)
                strx, _ = _st_run(BE, :stream; nsp = 2, chem = ch, parts = false, scheme = :rk2, levels = [1, 2], chunk = 4, nres = 0)
                @test all(k -> refx[k] == strx[k], keys(refx))
            end
        finally
            BA._ST_SHARE[] = false; empty!(BA._SLOTPOOLS)
        end
    end
end

# M17: a streamed level with Int128 particle-lookup keys (L17+ of an L28 run) next to Int64 levels in ONE shared slot pool:
# the host-meta arrays of the two key widths must not collide (BoundsError in _st_hm_upload!, "Int128 d (20 el.)" at the L28 regrid that births L17)
for BE in BACKENDS
    BE === :metal && continue
    @testset "stream M17: host-meta with Int128 particle keys (mixed widths, shared pool, regrid) ≡ device [$BE]" begin
        BA._ST_SHARE[] = true; empty!(BA._SLOTPOOLS); empty!(BA._WINPOOLS)
        try
            withenv("BAM_PKEY128_FROM" => "2") do
                refg, _ = _st_run(BE, :device; parts = false, scheme = :rk2, nfix = [2, 3, 2, 2], pf = true)
                strg, hs = _st_run(BE, :stream; parts = false, scheme = :rk2, nfix = [2, 3, 2, 2], pf = true, levels = [1, 2], chunk = 4, K = 2, nres = 0)
                @test all(k -> refg[k] == strg[k], keys(refg))
                BA.set_memory_mode!(:stream)
                try
                    h = _st_hier(BE; nb = 32, s1 = 64, s2 = 64, scheme = :rk2)          # RK2: one slot pool for both levels
                    BA.stream_level!(h, 1; chunk_blocks = 64, K = 2, nresident = 0); BA.stream_level!(h, 2; chunk_blocks = 64, K = 2, nresident = 0)
                    ts = [Tuple(ch.hm.idx[:pkey][1] for ch in BA._stream(h.levels[l + 1]).chunks) for l in (1, 2)]
                    @test all(==(Int64), ts[1]) && all(==(Int128), ts[2])
                    @test length(BA._SLOTPOOLS) == 1; pool = BA._SLOTPOOLS[first(keys(BA._SLOTPOOLS))]
                    @test any(d -> haskey(d, :mt_pkey) && haskey(d, :mt_pkey_w), pool.sets)
                    # an upload of every chunk of both levels into the shared sets must not fail (it did: Int64 blob into the Int128 array)
                    for l in (1, 2), ch in BA._stream(h.levels[l + 1]).chunks
                        set = BA._stream(h.levels[l + 1]).sets[1]
                        @test BA._st_hm_upload!(nothing, ch.hm, set) >= 0
                    end
                finally
                    BA.set_memory_mode!(:device)
                end
            end
        finally
            BA._ST_SHARE[] = false; empty!(BA._SLOTPOOLS)
        end
    end
end

# gaszoom-stream: fused gravity + uniform gas kick (one chunk pass per streamed level) ≡ the two separate kicks, bit for bit
for BE in BACKENDS
    BE === :metal && continue
    @testset "stream: gas_kick_fused! ≡ gas_gravity_kick! + gas_uniform_kick! [$BE]" begin
        function go(mode, levels, fused)
            BA.set_memory_mode!(mode === :device ? :device : :stream)
            try
                hier = _st_hier(BE; scheme = :rk2, nsp = 2)
                mode === :stream && for l in levels; BA.stream_level!(hier, l; chunk_blocks = 4, K = 2); end
                λ = compute_lambda!(hier); advance_level_w!(hier, 0, λ; selfgrav = merge(_ST_SG, (use_dm = false,)))
                g = (0.01, -0.02, 0.005)
                if fused; BA.gas_kick_fused!(hier, 1.0e-3, g); else BA.gas_gravity_kick!(hier, 1.0e-3); BA.gas_uniform_kick!(hier, g); end
                act(lev, a) = Float32[a[(Int(s) - 1) * lev.stride + ((k + lev.ng) * lev.nd + (j + lev.ng)) * lev.nd + i + lev.ng + 1] for s in lev.live for k in 0:lev.B-1 for j in 0:lev.B-1 for i in 0:lev.B-1]
                [act(hier.levels[l + 1], BA.hostpool(hier, hier.levels[l + 1], k)) for l in 0:2 for k in (:D, :S1, :S2, :S3, :Tau)]
            finally
                BA.set_memory_mode!(:device)
            end
        end
        ref = go(:device, Int[], false)
        @test go(:device, Int[], true) == ref
        for levels in ([2], [1, 2])
            @test go(:stream, levels, true) == ref
            @test go(:stream, levels, false) == ref
        end
    end
end

# gaszoom-stream: the multi-level residency plan streams the big rarely-stepped levels and keeps the hot fine levels resident
@testset "stream_plan_levels: coarse/static levels to the host, hot fine levels resident" begin
    # L28g-like (levels 0..18): 4096 846 1319 2415 6020 19797 456 449 437 473 393 389 343 349 294 252 252 252 66 blocks; substeps per root step 1 (L<=9), then x2 per level
    bl = [4096, 846, 1319, 2415, 6020, 19797, 456, 449, 437, 473, 393, 389, 343, 349, 294, 252, 252, 252, 66]
    ns = [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 4, 8, 16, 32, 64, 128, 256, 512]
    GiB = 2.0^30
    p = BA.stream_plan_levels(bl, ns; B = 8, ng = 3, nsp = 3, budget = 40GiB, fixed = 2GiB, fresh = false)
    @test p.fits && isempty(p.levels)                               # fits: no streaming
    p = BA.stream_plan_levels(bl, ns; B = 8, ng = 3, nsp = 3, budget = 8GiB, fixed = 2GiB, fresh = false)
    @test p.fits && p.levels == [4, 5]                              # the static grid goes to the host, every hot level stays on the device
    pa = BA.stream_plan_levels(bl, ns; B = 8, ng = 3, nsp = 3, budget = 8GiB, fixed = 2GiB, chunk_blocks = :auto, fresh = false)
    pb = BA.stream_plan_levels(bl, ns; B = 8, ng = 3, nsp = 3, budget = 5GiB, fixed = 2GiB, chunk_blocks = :auto, fresh = false)
    @test pa.fits && (pb.fits ? pa.chunk_blocks >= pb.chunk_blocks : pb.chunk_blocks == 4096) && 5 in pa.levels && !(18 in pa.levels)       # a bigger budget buys bigger chunks; when nothing fits (M19) the plan falls back to 4096, not 512; the hot levels stay resident
    big = vcat(bl[1:6], [100_000, 200_000, 300_000, 400_000, 300_000, 200_000, 150_000, 100_000, 80_000, 60_000, 40_000, 30_000, 20_000])
    nsb = vcat(ns[1:6], [1, 1, 1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024])
    q = BA.stream_plan_levels(big, nsb; B = 8, ng = 3, nsp = 3, budget = 30GiB, fixed = 8GiB, chunk_blocks = 4096, fresh = false)
    @test length(q.levels) > 10 && 18 in q.levels                    # J1024-like: even the hottest levels exceed the card; the device-resident face buffers then dominate (fits = false)
    # M17: under BAM_FRESH_PGHOST=1 a resident level below the first streamed level needs a STREAMED parent (GAS_STREAM=auto:13 once picked [2,3,4,5,7,8])
    fresh_ok(lv) = isempty(lv) || all(l -> l in lv || (l - 1) in lv || blocks0[l+1] == 0, (first(lv) + 1):(length(bl) - 1))
    blocks0 = bl
    for bud in (8GiB, 5GiB, 3GiB, 2.6GiB)
        pf = BA.stream_plan_levels(bl, ns; B = 8, ng = 3, nsp = 3, budget = bud, fixed = 2GiB, fresh = true)
        pn = BA.stream_plan_levels(bl, ns; B = 8, ng = 3, nsp = 3, budget = bud, fixed = 2GiB, fresh = false)
        @test fresh_ok(pf.levels) && issubset(pn.levels, pf.levels)
    end
    @test !fresh_ok(BA.stream_plan_levels(bl, ns; B = 8, ng = 3, nsp = 3, budget = 8GiB, fixed = 2GiB, fresh = false).levels)     # [4, 5] + resident 7: the old plan is not valid under FRESH_PGHOST
end

# M5: restore_gas_restart_state! saves the level potentials before the accel recompute and puts them back afterwards; a STREAMED level keeps its φ in the pinned host store
# (empty device pool), which the resident-only copy missed: the streamed levels kept the re-solved φ (1e-8 off the checkpoint at L29) and a streamed restart diverged from the resident one.
for BE in BACKENDS
    BE === :metal && continue
    @testset "stream: _save_level_phi / _restore_level_phi! put back the checkpoint φ on streamed AND resident levels [$BE]" begin
        BA.set_memory_mode!(:stream)
        try
            h = _st_hier(BE; nsp = 0)
            BA.stream_level!(h, 2; chunk_blocks = 5, K = 2, nresident = 0)
            phis = BA.stream_field(h, 2, :phi)
            # a φ with structure (so a wrong slot / chunk mapping cannot pass)
            BA.stream_map!(h, 2, Symbol[], Symbol[:phi]) do cl, s0
                copyto!(cl.phi, Float32.(0.001 .* sin.(0.37 .* (collect(1:length(cl.phi)) .+ (s0 - 1) * h.levels[3].stride))))
            end
            copyto!(h.levels[2].phi, Float32.(0.002 .* cos.(0.11 .* collect(1:length(h.levels[2].phi)))))
            ref_s = BA.stream_field(h, 2, :phi); ref_r = Array(h.levels[2].phi)
            saved = BA._save_level_phi(h)
            BA.stream_map!(h, 2, Symbol[], Symbol[:phi]) do cl, s0; fill!(cl.phi, 7.0f-3); end     # the "recompute" overwrites both
            fill!(h.levels[2].phi, 5.0f-3)
            @test BA.stream_field(h, 2, :phi) != ref_s && Array(h.levels[2].phi) != ref_r
            BA._restore_level_phi!(h, saved)
            @test BA.stream_field(h, 2, :phi) == ref_s       # fails without the streamed-level save/restore
            @test Array(h.levels[2].phi) == ref_r
        finally
            BA.set_memory_mode!(:device)
        end
    end
end

# M5: the leaf-only chem coverage mask of a CHUNK of a streamed parent (stream.jl tabs[:chunk_s0]) ≡ that chunk's slice of the resident level's mask.  The whole-level restriction jobs
# painted GLOBAL parent slot numbers into the chunk-local mask: chunks other than the first covered the wrong cells, so chem ran on covered cells and skipped leaf cells (and the
# jobs of far-away parents wrote past the end of the mask); the streamed-vs-resident species residuals (σΔ carries) then diverged from the first chem call.
for BE in BACKENDS
    BE === :metal && continue
    @testset "stream: chunk-wise coverage mask provider (M13) ≡ level-wide mask slices [$BE]" begin
        BA.set_memory_mode!(:stream)
        try
            for (levels, chunk) in (([1], 3), ([1, 2], 4), ([1], 7))
                href = _st_hier(BE; nsp = 0)
                lrf = href.levels[2]; cmr = Array(BA._cov_mask!(href, 1)); @test any(!=(0x00), cmr)
                h = _st_hier(BE; nsp = 0)
                for l in levels; BA.stream_level!(h, l; chunk_blocks = chunk, K = 2, nresident = 0); end
                ss = BA._stream(h.levels[2]); prov = BA._cov_mask_chunks(h, 1); st = lrf.stride
                for ch in ss.chunks
                    cmc = Array(prov(ch, ch.cl))
                    @test length(cmc) == ch.n * st
                    for b in ch.cl.live        # (by block origin: slots of a seg layout are not ranks)
                        r = Int(lrf.byorigin[ch.cl.meta[b].origin]); @test cmc[(b - 1) * st + 1:b * st] == cmr[(r - 1) * st + 1:r * st]
                    end
                end
            end
        finally
            BA.set_memory_mode!(:device)
        end
    end
    @testset "stream: chem coverage mask of a streamed PARENT's chunks ≡ resident mask slices [$BE]" begin
        BA.set_memory_mode!(:stream)
        try
            for (levels, chunk) in (([1], 3), ([1, 2], 4), ([1], 7))
                href = _st_hier(BE; nsp = 0)
                lrf = href.levels[2]; cmr = Array(BA._cov_mask!(href, 1)); @test any(!=(0x00), cmr)
                h = _st_hier(BE; nsp = 0)
                for l in levels; BA.stream_level!(h, l; chunk_blocks = chunk, K = 2, nresident = 0); end
                ss = BA._stream(h.levels[2]); proxy = BA._st_proxy!(ss, h); nchunks = Ref(0)
                for ch in ss.chunks
                    cl = ch.cl; proxy.levels[2] = cl
                    cmc = Array(BA._cov_mask!(proxy, 1)); st = lrf.stride
                    for b in cl.live
                        r = Int(lrf.byorigin[cl.meta[b].origin]); @test cmc[(b - 1) * st + 1:b * st] == cmr[(r - 1) * st + 1:r * st]
                    end
                    nchunks[] += 1
                end
                proxy.levels[2] = h.levels[2]
                @test nchunks[] > 1
            end
        finally
            BA.set_memory_mode!(:device)
        end
    end
end
