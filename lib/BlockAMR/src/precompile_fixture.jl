# precompile_fixture.jl — the fixture of the PrecompileTools workload (B3), also used by tools/snoop_cpu.jl: a tiny synthetic HybridZoom (32³ base, 2 levels, 6000 particles, fake isolated solver,
# small Φ_ext table, analytic hole — the fixture of test/test_overlap.jl), CPU backend, STREAMED particles with tiers and tier refinement, a few
# hybrid steps (deposit → MG → gather → kick/drift → dynamic regrid), the Int64 fixed-point deposit, and a checkpoint write/read.  It caches the
# type inference / native code of the host-side driver stack in the BlockAMR pkgimage.  No ENV is read at precompile time (switches are runtime Refs / functions).
function _pcw_fake_iso(be, N; g = -2.0f-3)
    Np = 2N + 4
    Ĝ = to_device(be, fill(g, (Np ÷ 2 + 1, Np, Np)), Float32)
    pad = device_zeros(be, Float32, (Np, Np, Np)); ĉ = device_zeros(be, ComplexF32, (Np ÷ 2 + 1, Np, Np))
    mulf(dst, p, src) = p === :f ? (dst .= ComplexF32.(view(src, 1:size(dst, 1), :, :)); dst) :
                                   (fill!(dst, 0.0f0); view(dst, 1:size(src, 1), :, :) .= real.(src); dst)
    return IsolatedTopgrid(be, N, Np, 1.0 / N, Ĝ, pad, ĉ, :f, :b, mulf)
end
function _pcw_fake_spec(be)
    nl = 9
    dv(x) = to_device(be, Float32.(x), Float32)
    ext = ExternalField(2, 1, 0.5, 1.0, dv(fill(0.9, nl)), dv(fill(0.1, nl)), dv(ones(nl)), dv(ones(nl)), device_zeros(be, Float32, (nl,)))
    alm = [0.0, 2e-3, -1e-3, 3e-3, 1e-4, -2e-4, 3e-4, 1e-4, -1e-4]
    rs = range(0.75, 0.85; length = 17)
    hole = ZoomHole(be, 0.75, 0.85, -1e-3, 0.0, [-1e-3 / r for r in rs], [1e-3 / r^2 for r in rs])
    return ZoomSpec(; Ωm = 0.3, L = 1.0,
                    frame_state = a -> (a, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), (1e-4, -2e-4, 5e-5), (0.0, 0.0, 0.0)),
                    alm_at = D -> alm .* (D / 0.02),
                    kick_factor = (a1, a2) -> 2 * (sqrt(a2) - sqrt(a1)), drift_factor = (a1, a2) -> 2 * (a1^-0.5 - a2^-0.5),
                    ext, hole, shell = nothing)
end
function _pcw_hz(BE::Symbol; n = 6000)
    be = backend(BE)
    hier = AMRHierarchy(; nbase = (32, 32, 32), ng = 3, B = 8, backend = BE, T = Float32, nsp = 0, gamma = 5 / 3, cfl = 0.3,
                        Lcap = 2, scheme = :ctu, gravity_only = true)
    init_base_level!(hier); build_level_tables!(hier, 0)
    # deterministic synthetic particles (no Random dependency): a clump + a smooth halo
    x = Matrix{Float64}(undef, 3, n); p = Matrix{Float64}(undef, 3, n)
    ng_ = round(Int, 0.7n)
    for i in 1:n, d in 1:3
        u = mod(sin(12.9898 * i + 78.233 * d) * 43758.5453, 1.0) - 0.5
        v = mod(sin(39.346 * i + 11.135 * d) * 24634.6345, 1.0) - 0.5
        x[d, i] = clamp(i <= ng_ ? 0.1u : 0.3u, -0.16, 0.16); p[d, i] = 2e-3v
    end
    V = fill(0.05 / n, n)
    pol = BlockRefinementPolicy(; dthresh = 2.0, nbuf = 2, every = 2, lmax = 2, dm_criterion = true)
    hz = HybridZoom(hier, _pcw_fake_spec(be), _pcw_fake_iso(be, 32); x_rel = x, p_rel = p, V, a0 = 0.02, mode = :frame, gradient = :fd4amr,
                    amr_levels = 2, policy = pol, regrid_every = 2, mg = (ncycle = 12, mgeps = 1e-5), compensated = true)
    tier = [mod(i, 3) for i in 1:n]
    set_tiers!(hz, tier; drive = tier .== 0)
    for _ in 1:3; tier_regrid!(hz); end
    enable_particle_stream!(hz; tile = 1000, K = 2)
    set_dynamic_frame!(hz; source = :gathered)
    return hz
end

