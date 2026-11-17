# test_overlap.jl — ADR-0009 S0/S1: instrumentation and the host-wait removal / asynchronous regrid machinery.
# Every S1 switch is bit-identical by construction; the gates here compare the reference path (set_overlap!(:ref))
# against the S1 path with `==` on a synthetic HybridZoom (no ZoomLPT: a fake isolated solver, a small Φ_ext table, an
# analytic hole) that exercises the dynamic regrid, the masked-MG level solves, the dynamic frame and the lagged checks.
const BA = BlockAMR
using Random

# fake isolated "solve" φ = g·ρ (deterministic, FFT-free; the equivalence gates need determinism, not physics)
function _fake_iso(be, N; g = -2.0f-3)
    Np = 2N + 4
    Ĝ = BA.to_device(be, fill(g, (Np ÷ 2 + 1, Np, Np)), Float32)
    pad = BA.device_zeros(be, Float32, (Np, Np, Np)); ĉ = BA.device_zeros(be, ComplexF32, (Np ÷ 2 + 1, Np, Np))
    mulf(dst, p, src) = p === :f ? (dst .= ComplexF32.(view(src, 1:size(dst, 1), :, :)); dst) :
                                   (fill!(dst, 0.0f0); view(dst, 1:size(src, 1), :, :) .= real.(src); dst)
    return BA.IsolatedTopgrid(be, N, Np, 1.0 / N, Ĝ, pad, ĉ, :f, :b, mulf)
end

function _fake_spec(be)
    nl = 9                                                   # lmax = 2
    dv(x) = BA.to_device(be, Float32.(x), Float32)
    ext = BA.ExternalField(2, 1, 0.5, 1.0, dv(fill(0.9, nl)), dv(fill(0.1, nl)), dv(ones(nl)), dv(ones(nl)), BA.device_zeros(be, Float32, (nl,)))
    alm = [0.0, 2e-3, -1e-3, 3e-3, 1e-4, -2e-4, 3e-4, 1e-4, -1e-4]
    rs = range(0.75, 0.85; length = 17)                     # rl beyond the refined union (the P9c validity check)
    hole = BA.ZoomHole(be, 0.75, 0.85, -1e-3, 0.0, [-1e-3 / r for r in rs], [1e-3 / r^2 for r in rs])
    return BA.ZoomSpec(; Ωm = 0.3, L = 1.0,
                       frame_state = a -> (a, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), (1e-4, -2e-4, 5e-5), (0.0, 0.0, 0.0)),
                       alm_at = D -> alm .* (D / 0.02),
                       kick_factor = (a1, a2) -> 2 * (sqrt(a2) - sqrt(a1)), drift_factor = (a1, a2) -> 2 * (a1^-0.5 - a2^-0.5),
                       ext, hole, shell = nothing)
end

function _fake_ic(; n = 12_000, edge = false)
    rng = Xoshiro(1234)
    ng_ = round(Int, 0.7n)
    x = hcat(0.03 .* randn(rng, 3, ng_), 0.3 .* (rand(rng, 3, n - ng_) .- 0.5))
    x = clamp.(x, -0.16, 0.16)
    edge && (x[:, 1] .= (0.49, 0.0, 0.0))                   # within 2 topgrid cells of the box edge
    p = 1e-3 .* randn(rng, 3, n)
    V = fill(0.05 / n, n)
    return x, p, V
end

function _make_hz(BE; dyn = true, zero_mean = false, edge = false, n = 12_000)
    be = BA.backend(BE)
    hier = AMRHierarchy(; nbase = (32, 32, 32), ng = 3, B = 8, backend = BE, T = Float32, nsp = 0, gamma = 5 / 3, cfl = 0.3,
                        Lcap = 2, scheme = :ctu, gravity_only = true)
    BA.init_base_level!(hier); BA.build_level_tables!(hier, 0)
    x, p, V = _fake_ic(; n, edge)
    pol = BlockRefinementPolicy(; dthresh = 2.0, nbuf = 2, every = 2, lmax = 2, dm_criterion = true)
    hz = HybridZoom(hier, _fake_spec(be), _fake_iso(be, 32); x_rel = x, p_rel = p, V, a0 = 0.02, mode = :frame, gradient = :fd4amr,
                    amr_levels = 2, policy = pol, regrid_every = 2, mg = (ncycle = 12, mgeps = 1e-5), compensated = true)
    for _ in 1:3; BA.tier_regrid!(hz); end
    dyn && BA.set_dynamic_frame!(hz; source = :gathered)
    zero_mean && BA.set_zero_mean_accel!(hz)
    return hz
end

function _run_hz(BE, mode; nsteps = 7, instr = false, kw...)
    BA.set_overlap!(:s1)
    mode isa Symbol ? BA.set_overlap!(mode) : BA.set_overlap!(; mode...)
    try
        hz = _make_hz(BE; kw...)
        if instr
            BA.reset_timers!(); BA.enable_timers!(true); BA.reset_instrumentation!(); BA.enable_instrumentation!(true)
        end
        a = 0.02
        for _ in 1:nsteps
            a *= 1.02
            BA.hybrid_step!(hz, a)
        end
        npend = count(l -> BA.tables_pending(hz.hier, l), 0:length(hz.hier.levels)-1)
        out = Dict{Symbol,Any}(f => Array(getfield(hz.parts, f)) for f in keys(hz.parts))
        out[:ax] = Array(hz.ax); out[:ay] = Array(hz.ay); out[:az] = Array(hz.az)
        out[:live] = [copy(l.live) for l in hz.hier.levels]
        out[:phi] = [Array(l.phi)[1:length(l.live)*l.stride] for l in hz.hier.levels]
        d = BA.dynamic_frame_state(hz)
        d === nothing || (out[:xd] = d.xd; out[:pd] = d.pd)
        return out, npend, hz
    finally
        BA.enable_timers!(false); BA.enable_instrumentation!(false); BA.set_overlap!(:s1)
    end
end

const _OFF = (nowait = false, cache = false, mgpipe = false, asyncregrid = false, mgfuse = false)
_same(a, b) = all(k -> a[k] == b[k], keys(a)) && keys(a) == keys(b)
_dmax(a, b) = maximum(k -> (k in (:live, :phi) || size(a[k]) != size(b[k])) ? 0.0 : Float64(maximum(abs, a[k] .- b[k]; init = 0.0f0)), keys(a))
# Bit-for-bit comparison is meaningful only for a deterministic run: the CPU backend on ONE thread.  Device atomics (the CIC
# deposits) make two GPU runs of the SAME path differ at the last bits (and threaded KA-CPU likewise), so there the S1 run must
# agree with the reference to within the reference's own run-to-run spread (a second reference run), floored at 1e-5.
_deterministic(BE) = BE === :cpu && Threads.nthreads() == 1
function _agrees(BE, rref, r1; rerun)
    _deterministic(BE) && return _same(rref, r1)
    rr = rerun()
    d01 = _dmax(rref, r1); drr = _dmax(rref, rr)
    ok = d01 <= max(10 * drr, 1e-5)
    ok || @info "S1 vs reference beyond the run-to-run spread" BE d01 drr
    return ok
end

# deterministic MG fixture (gas source, no atomics): levels 1 (8 blocks) and 2 (8 blocks) under a 32³ base
function _mg_fixture(BE)
    hier = AMRHierarchy(; nbase = (32, 32, 32), B = 8, ng = 2, backend = BE, T = Float32, nsp = 0, scheme = :ctu)
    lev0 = BA.init_base_level!(hier)
    for cz in 0:1, cy in 0:1, cx in 0:1
        p = lev0.byorigin[(UInt128(8 + cx * 8), UInt128(8 + cy * 8), UInt128(8 + cz * 8))]
        for oz in (0, 4), oy in (0, 4), ox in (0, 4)
            (cx * 2 + ox ÷ 4 in (1, 2) && cy * 2 + oy ÷ 4 in (1, 2) && cz * 2 + oz ÷ 4 in (1, 2)) || continue
            BA.add_block!(hier, 1, p, (ox, oy, oz))
        end
    end
    lev1 = hier.levels[2]
    lo = argmin(s -> sum(Int.(lev1.meta[s].origin)), lev1.live); hi = argmax(s -> sum(Int.(lev1.meta[s].origin)), lev1.live)
    BA.add_block!(hier, 2, lo, (4, 4, 4)); BA.add_block!(hier, 2, hi, (0, 0, 0))   # around the union centre: properly nested
    for l in 0:2; BA.build_level_tables!(hier, l); end
    φex(x) = cos(2π * x[1]) * cos(2π * x[2]) * cos(2π * x[3])
    for l in 0:2
        lev = hier.levels[l + 1]; n = lev.cap * lev.stride
        hD = zeros(n); hz = zeros(n); hone = fill(1.0, n); dx = BA.level_dx(hier, l)
        for s in lev.live
            m = lev.meta[s]; base = (Int(s) - 1) * lev.stride
            for k in 1:lev.B, j in 1:lev.B, i in 1:lev.B
                x = ntuple(d -> (Float64(m.origin[d]) + (i, j, k)[d] - 0.5) * dx, 3)
                hD[base + ((lev.ng + k - 1) * lev.nd + (lev.ng + j - 1)) * lev.nd + (lev.ng + i - 1) + 1] = -12π^2 * φex(x) * (1 + 0.3 * x[1])
            end
        end
        BA.encode_from_host!(lev, hD, hz, hz, hz, hone, hone)
    end
    lev0 = hier.levels[1]; hphi = zeros(Float32, lev0.cap * lev0.stride)
    for s in lev0.live
        m = lev0.meta[s]; base = (Int(s) - 1) * lev0.stride
        for k in 1:lev0.nd, j in 1:lev0.nd, i in 1:lev0.nd
            g = ntuple(d -> (Float64(m.origin[d]) + (i, j, k)[d] - 1 - lev0.ng + 0.5) / 32, 3)
            hphi[base + ((k - 1) * lev0.nd + (j - 1)) * lev0.nd + (i - 1) + 1] = Float32(φex(g))
        end
    end
    copyto!(lev0.phi, hphi)
    return hier
end
function _mg_solve(BE, mode; kw...)
    BA.set_overlap!(:ref); mode === :ref || BA.set_overlap!(; mode...)
    BA.set_mgsolver!(:dense)                 # :mgpipe/:mgfuse are switches of the dense per-cluster solver
    try
        hier = _mg_fixture(BE)
        d = Float32[]
        for rep in 1:3, l in 1:2              # cold (:parent) then warm solves
            push!(d, BA.solve_gravity_level_mg!(hier, l; source_coef = 1.0, init = rep == 1 ? :parent : :warm, kw...))
        end
        return [Array(hier.levels[l + 1].phi) for l in 1:2], d
    finally
        BA.set_overlap!(:s1); BA.set_mgsolver!(:sparse)
    end
end

for BE in BACKENDS
    be = BA.backend(BE)
    @testset "S1 masked MG on a deterministic (atomics-free) fixture: :mgpipe / :mgfuse ≡ reference bit for bit [$BE]" begin
        for env in ([], ["BAM_MGCHECK" => "2"], ["BAM_MGEPS2" => "1e-4"], ["BAM_MGEPSREL" => "0.05"], ["BAM_MGCLUSTER_GIB" => "1e-6"], ["BAM_MGMAXCYC" => "2"])
            withenv(env...) do
                for kw in ((ncycle = 12, mgeps = 1e-6), (ncycle = 3, mgeps = 0.0), (ncycle = 4, mgeps = 1e-3))
                    φ0, d0 = _mg_solve(BE, :ref; kw...)
                    φ1, d1 = _mg_solve(BE, (mgpipe = true, mgfuse = true); kw...)
                    @test φ0 == φ1 && d0 == d1
                    φ2, d2 = _mg_solve(BE, (mgfuse = true,); kw...)
                    @test φ0 == φ2 && d0 == d2
                end
            end
        end
    end

    @testset "S1 device-resident reductions are the device mapreduce, bit for bit [$BE]" begin
        rng = Xoshiro(7)
        x = BA.to_device(be, randn(rng, Float32, 100_003), Float32); m = BA.to_device(be, rand(rng, Float32, 100_003), Float32)
        R = BA.device_zeros(be, Float32, (1,)); R64 = BA.device_zeros(be, Float64, (1,))
        BA._devreduce!(R, abs, max, x); @test Array(R)[1] == maximum(abs, x)
        BA._devreduce!(R, identity, max, x .^ 2 .+ m); @test Array(R)[1] == maximum(x .^ 2 .+ m)
        BA._devreduce!(R, BA._absfin_inf, max, x; init = 0.0f0); @test Array(R)[1] == mapreduce(x -> isfinite(x) ? abs(x) : Inf32, max, x; init = 0.0f0)
        BA._devreduce!(R64, Float64, Base.add_sum, x .* m); @test Array(R64)[1] == sum(Float64, x .* m)
        BA._devreduce!(R64, (u, v) -> Float64(u) * Float64(v), +, x, m); @test Array(R64)[1] == mapreduce((u, v) -> Float64(u) * Float64(v), +, x, m)
        BA._devreduce!(R, BA._maskabs2, +, x, m); @test Array(R)[1] == mapreduce((r, q) -> q > 0.0f0 ? abs2(r) : 0.0f0, +, x, m)
        # lagged read: async copy into pinned host memory + event
        lr = BA.LaggedRead(be, Int32, 2)
        copyto!(lr.dev, Int32[3, -4]); BA.issue!(lr, :tag)
        h, t = BA.fetch!(lr)
        @test h == Int32[3, -4] && t === :tag && !lr.pending && BA.ready(lr)
    end

    @testset "S0 instrumentation: counters, transfer bytes, zero effect on results [$BE]" begin
        BA.reset_instrumentation!(); BA.enable_instrumentation!(true)
        d = BA.to_device(be, ones(Float32, 1000), Float32); h = BA.to_host(d)
        s = BA.instrumentation(); BA.enable_instrumentation!(false)
        if BE === :cpu
            @test s.host_waits == 0 && s.h2d == 0              # CPU arrays never wait
        else
            @test s.by_site[:to_host] == 1 && s.d2h == 4000 && s.h2d == 4000 && s.h2d_n == 1
        end
        BA.reset_instrumentation!(); @test BA.instrumentation().host_waits == 0
        r_off, _, _ = _run_hz(BE, :s1; nsteps = 4)
        r_on, _, _ = _run_hz(BE, :s1; nsteps = 4, instr = true)
        @test _agrees(BE, r_off, r_on; rerun = () -> _run_hz(BE, :s1; nsteps = 4)[1])   # timers + counters on ⇒ identical results
        @test haskey(BA._TIMERS, (:hz_lsolve, 1)) && haskey(BA._TIMERS, (:hz_regrid, 0))
        BA.reset_timers!()
    end

    @testset "S1 HybridZoom: every switch on ≡ the reference, bit for bit (dynamic regrid, MG, dynamic frame) [$BE]" begin
        r_ref, _, _ = _run_hz(BE, :ref)
        r_s1, npend, hz = _run_hz(BE, :s1)
        @test npend == 0                                     # no asynchronous build leaks out of a step
        @test length(r_s1[:live]) == 3 && !isempty(r_s1[:live][3])   # level 2 exists: the regrids and MG solves ran
        @test _agrees(BE, r_ref, r_s1; rerun = () -> _run_hz(BE, :ref)[1])
        for sw in (:nowait, :cache, :mgpipe, :asyncregrid, :mgfuse)  # each switch alone
            r1, _, _ = _run_hz(BE, merge(_OFF, NamedTuple{(sw,)}((true,))); nsteps = 3, n = 6000)
            r0, _, _ = _run_hz(BE, :ref; nsteps = 3, n = 6000)
            @test _agrees(BE, r0, r1; rerun = () -> _run_hz(BE, :ref; nsteps = 3, n = 6000)[1])
        end
    end

    @testset "S1 masked-MG pipeline ≡ reference under the convergence variants (check cadence, L2 leg, split clusters) [$BE]" begin
        for env in (["BAM_MGCHECK" => "2"], ["BAM_MGEPS2" => "1e-3"], ["BAM_MGEPSREL" => "0.05"], ["BAM_MGCLUSTER_GIB" => "1e-5"], ["BAM_MGMAXCYC" => "3"])
            withenv(env...) do
                r0, _, _ = _run_hz(BE, :ref; nsteps = 3, n = 6000)
                r1, _, _ = _run_hz(BE, merge(_OFF, (mgpipe = true, mgfuse = true)); nsteps = 3, n = 6000)
                @test _agrees(BE, r0, r1; rerun = () -> _run_hz(BE, :ref; nsteps = 3, n = 6000)[1])
            end
        end
    end

    @testset "S1 zero-mean acceleration on the device ≡ reference [$BE]" begin
        r0, _, _ = _run_hz(BE, :ref; nsteps = 3, dyn = false, zero_mean = true)
        r1, _, _ = _run_hz(BE, :s1; nsteps = 3, dyn = false, zero_mean = true)
        @test _agrees(BE, r0, r1; rerun = () -> _run_hz(BE, :ref; nsteps = 3, dyn = false, zero_mean = true)[1])
    end

    @testset "S1 :mgpipe/:mgfuse are off under :managed memory unless forced [$BE]" begin
        BA.set_overlap!(:s1)
        @test BA.overlap(:mgpipe) && BA.overlap(:mgfuse)
        BA.set_memory_mode!(:managed)
        try
            @test !BA.overlap(:mgpipe) && !BA.overlap(:mgfuse) && BA.overlap(:nowait)
            BA.set_overlap_managed!(true); @test BA.overlap(:mgpipe)
        finally
            BA.set_overlap_managed!(false); BA.set_memory_mode!(:device)
        end
    end

    @testset "S1 cached mass sum and the lagged edge check [$BE]" begin
        BA.set_overlap!(:s1)
        hz = _make_hz(BE; dyn = false)
        @test BA._mass_sum(hz) == sum(Float64, hz.mass)
        hz.mass .*= 2.0f0
        @test BA._mass_sum(hz) != sum(Float64, hz.mass)      # cached (documented: invalidate after editing hz.mass)
        BA.invalidate_mass_cache!(hz)
        @test BA._mass_sum(hz) == sum(Float64, hz.mass)
        # edge particle: the reference errors in the evaluation, S1 one evaluation later (or at the next output read)
        BA.set_overlap!(:ref)
        hze = _make_hz(BE; dyn = false, edge = true)
        @test_throws ErrorException BA.hybrid_compute_accel!(hze, 0.02)
        BA.set_overlap!(:s1)
        hze = _make_hz(BE; dyn = false, edge = true)
        BA.hybrid_compute_accel!(hze, 0.02)                  # no error yet: the counter is in flight
        @test_throws ErrorException BA.hybrid_check!(hze)
        hze = _make_hz(BE; dyn = false, edge = true)
        BA.hybrid_compute_accel!(hze, 0.02)
        @test_throws ErrorException BA.hybrid_step!(hze, 0.0204)   # the next evaluation reads it
        hzo = _make_hz(BE; dyn = false)
        BA.hybrid_compute_accel!(hzo, 0.02); @test BA.hybrid_check!(hzo) === hzo
    end
end
BA.set_overlap!(:s1)
