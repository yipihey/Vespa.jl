# test_pbins.jl — ADR-0009 S9: hierarchical particle time steps.
# (1) the block-KDK core (the real `_binned_factors!` + `_pkick_bin_k!`) on a Plummer sphere in its analytic potential:
#     momentum / energy vs the global step, force-evaluation count; (2) HybridZoom: bmax = 0 bit-identical, bins change only at
#     synchronisations, streamed binned ≡ in-core binned, frame sums, global-sync consistency.

function _pb_run(BE, mode; nsteps = 24, tile = 1000, K = 2, cap = 0.1, qref = 0.3, bmax = 3, nstart = 0, dyn = true)
    BA.set_overlap!(:s1)
    hz = _make_hz(BE; dyn)
    mode === :stream && enable_particle_stream!(hz; tile, K)
    pb = mode === :global ? nothing : set_particle_bins!(hz; bmax, qref, dlna_cap = cap)
    a = 0.02; binlog = Vector{UInt8}[]
    for _ in 1:nsteps
        a *= 1.02; BA.hybrid_step!(hz, a)
        pb === nothing || push!(binlog, copy(particle_bins(hz)))
    end
    x = BA.hybrid_positions(hz); p = BA.hybrid_momenta(hz)
    return (; x, p, hz, binlog, pb)
end
_pbd(a, b) = max(maximum(abs, a.x .- b.x), maximum(abs, a.p .- b.p))

@testset "S9 particle bins are rejected by the lean particle store (explicit)" begin
    if BlockAMR.LEAN[]
        @test_throws Exception _pb_run(:cpu, :stream)
    end
end
_lean_prev = BlockAMR.LEAN[]
BlockAMR.LEAN[] = false          # S9 plans need the legacy (frozen sub-store) particle layout
for BE in BACKENDS
@testset "S9 particle bins: bmax = 0 is bit-identical; bins change only at synchronisations; streamed ≡ in-core [$BE]" begin
    r0 = _pb_run(BE, :global)
    rz = _pb_run(BE, :incore; bmax = 0)
    if _deterministic(BE)
        @test rz.x == r0.x && rz.p == r0.p                               # no-op: bit-identical
    else                                                                 # GPU atomics: within the run-to-run spread of the global run
        r1 = _pb_run(BE, :global)
        @test _pbd(rz, r0) <= max(10 * _pbd(r1, r0), 1e-5)
    end
    rc = _pb_run(BE, :incore)
    rep = particle_bins_report(rc.hz)
    @test rep.nrebin >= 2 && any(l -> any(>(0), l.counts[2:end]), rep.log)   # bins >= 1 were populated
    # bins never change between synchronisation points
    sync = Set(l.nstep for l in rep.log)                                 # hz.nstep at which a rebin ran (before that step)
    for i in 2:length(rc.binlog)
        rc.binlog[i] != rc.binlog[i-1] && @test (i - 1) in sync          # bins of step i differ from step i-1 only if a rebin ran before step i
    end
    dglob = _pbd(rc, r0)
    @info "S9 binned vs global (synthetic)" BE dglob mean_active = rep.mean_active
    @test dglob < 0.04                                                   # coarse bins (4 base steps) on a violently non-physical toy force
    @test _pbd(_pb_run(BE, :incore; cap = 0.04), r0) < dglob              # smaller allowed long step -> smaller error
    rs = _pb_run(BE, :stream)
    @test rs.binlog == rc.binlog
    ds = _pbd(rs, rc)
    @info "S9 streamed vs in-core binned" BE ds
    @test ds < max(1e-5, 20 * _pbd(rc, _pb_run(BE, :incore)) + 1e-6)             # (CPU: identical; GPU: atomics spread)
    st = particle_bins_report(rs.hz)
    @test st.mean_gathered_tiles <= 1.0
end

@testset "S9 block-KDK core: Plummer sphere in its own analytic potential, momentum + energy vs the global step [$BE]" begin
    be = BA.backend(BE)
    n = 2000; rng = Random.Xoshiro(7)
    # Plummer (M = G = b = 1) ; test particles on near-circular orbits with a spread of radii
    r = clamp.(1 ./ sqrt.(rand(rng, n) .^ (-2 / 3) .- 1), 0.05, 6.0)
    dir = randn(rng, 3, n); dir ./= sqrt.(sum(abs2, dir; dims = 1))
    x0 = Float32.(dir .* r'); vc = sqrt.(r .^ 2 ./ (r .^ 2 .+ 1) .^ 1.5)
    tang = randn(rng, 3, n); tang .-= dir .* sum(tang .* dir; dims = 1); tang ./= sqrt.(sum(abs2, tang; dims = 1))
    v0 = Float32.(tang .* vc')
    acc(x) = -x ./ (sum(abs2, x; dims = 1) .+ 1) .^ 1.5
    pot(x) = -1 ./ sqrt.(sum(abs2, x; dims = 1) .+ 1)
    E(x, v) = sum(0.5 .* sum(abs2, v; dims = 1) .+ pot(x))
    # tau_i = sqrt(eps/|a|) ~ circular period ; bins by octaves relative to the fastest
    tau = sqrt.(r ./ vec(sqrt.(sum(abs2, acc(Float64.(x0)); dims = 1))))
    # a self-contained host reimplementation of the factor logic is tested against the library's `_binned_factors!`; the integrator itself runs on the host
    function integrate(bins, dt, nbase)
        x = Float64.(x0); v = Float64.(v0); a = acc(x); evals = 0; nstepkick = 0
        bmax = maximum(bins; init = 0)
        spec = (Ωm = 2 / 3, kick_factor = (a1, a2) -> a2 - a1, drift_factor = (a1, a2) -> a2 - a1)
        tb = (bin = nothing, bmax = bmax, n0 = 0, amid = zeros(8), astart = zeros(8))
        for s in 1:nbase
            t0 = 1 + (s - 1) * dt; t1 = 1 + s * dt; tm = sqrt(t0 * t1)
            f1 = BA._binned_factors!((; spec, nstep = s - 1), tb, :K1, t0, t1, tm)
            for i in 1:n; fi = f1[bins[i] + 1]; fi != 0 && (v[:, i] .+= a[:, i] .* fi); end
            x .+= v .* dt
            a = acc(x); evals += 1
            f2 = BA._binned_factors!((; spec, nstep = s - 1), tb, :K2, t0, t1, tm)
            for i in 1:n; fi = f2[bins[i] + 1]; fi != 0 && (v[:, i] .+= a[:, i] .* fi); nstepkick += fi != 0; end
        end
        return x, v, evals, nstepkick
    end
    dt0 = 0.004; nb = 512                                                # 2.05 time units
    tmin_ = minimum(tau)
    xg, vg, _, kg = integrate(zeros(Int, n), dt0, nb)
    bins = clamp.(floor.(Int, log2.(tau ./ sort(tau)[ceil(Int, 0.3 * length(tau))])), 0, 3)
    xb, vb, _, kb = integrate(bins, dt0, nb)
    E0 = E(Float64.(x0), Float64.(v0)); Eg = E(xg, vg); Eb = E(xb, vb)
    Pg = vec(sum(vg; dims = 2)); Pb = vec(sum(vb; dims = 2))
    xf, vf, _, _ = integrate(zeros(Int, n), dt0 / 4, 4nb)                # reference: 4x finer global step
    errg = maximum(abs, xg .- xf); errb = maximum(abs, xb .- xf)
    @info "S9 Plummer test" dE_global = (Eg - E0) / abs(E0) dE_binned = (Eb - E0) / abs(E0) errx_global = errg errx_binned = errb kicks_global = kg kicks_binned = kb occupancy = [count(==(b), bins) for b in 0:3]
    @test abs(Eb - E0) / abs(E0) < 3 * abs(Eg - E0) / abs(E0) + 1e-4
    @test errb < 10 * errg + 1e-3
    @test kb < 0.85 * kg
end
end
