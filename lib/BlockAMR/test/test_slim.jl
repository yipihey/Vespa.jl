# test_slim.jl — slim pools (shared O twins, shared chemistry scratch, pool trimming after regrid) are bit-identical to the
# private-pool run under the RK2 parent-first per-level step, and trim the slot slack.  Also the checks that guard the mode.
const BA = BlockAMR
_slim_state(h) = [Array(getfield(h.levels[il], f)) for il in 1:length(h.levels) if !isempty(h.levels[il].live)
                  for f in (:D, :S1, :S2, :S3, :Tau, :Ge)]
_slim_sp(h) = [Array(a) for il in 1:length(h.levels) if !isempty(h.levels[il].live) for a in h.levels[il].sp]

function _slim_run(BE, slim::Bool; nroot = 6, nsp = 2, grav = false)
    BA.slim_pools!(slim)
    try
        σ = 2.0 / 64; prof = sedov(σ, 1.0, 1e-5)
        h = tower3(; backend = BE, nsp)
        for l in 0:2; set_ic!(h, l, prof); end
        BA.set_levelstep!(h; nfix = [2, 3, 3, 3], parent_first = true)
        λ = 0.5f0 * BA.compute_lambda!(h)
        sg = grav ? (coef = 20.0, nsweep = 12, nsweep0 = 40, rho_mean = 1.0) : nothing
        for _ in 1:nroot; advance_level_w!(h, 0, λ; selfgrav = sg); end
        BA.clear_levelstep!()
        return h
    finally
        BA.slim_pools!(false)
    end
end

for BE in BACKENDS
@testset "slim pools: parent-first level steps bit-identical to private pools; O twins shared [$BE]" begin
    h0 = _slim_run(BE, false); h1 = _slim_run(BE, true)
    @test all(_slim_state(h0) .== _slim_state(h1))
    @test all(_slim_sp(h0) .== _slim_sp(h1))
    # the O twins really are one set
    Ds = [lev.Do for lev in h1.levels]
    @test all(d -> d === Ds[1], Ds) && !all(d -> d === h0.levels[1].Do, Ds)
    @test BA.slim_shared_elems(h1.be) >= maximum(lev.cap * lev.stride for lev in h1.levels)
    @test_throws ErrorException BA.swap_buffers!(h1.levels[2])
    # self-gravity too (RB/MG solves use rhs/phi/dm: untouched by slimming)
    g0 = _slim_run(BE, false; nroot = 3, grav = true); g1 = _slim_run(BE, true; nroot = 3, grav = true)
    @test all(_slim_state(g0) .== _slim_state(g1))
    # guard: strict 2:1 steps with shared twins are refused
    BA.slim_pools!(true)
    try
        h = tower3(; backend = BE); for l in 0:2; set_ic!(h, l, sedov(2.0 / 64, 1.0, 1e-5)); end
        BA.clear_levelstep!()
        @test_throws ErrorException advance_level_w!(h, 0, 0.5f0 * BA.compute_lambda!(h))
    finally
        BA.slim_pools!(false)
    end
end

@testset "slim pools: advected pulse with regrid + compaction: bit-identical, slack trimmed [$BE]" begin
    function run(slim)
        BA.slim_pools!(slim)
        try
            hier = AMRHierarchy(; nbase = (32, 32, 32), B = 16, backend = BE, cap0 = 2, nsp = 2)
            init_base_level!(hier)
            pol = BlockRefinementPolicy(; dthresh = 1.05, nbuf = 2, every = 4, lmax = 1)
            σ = 0.05; vx = 0.5; vy = 0.5; x0 = (0.30, 0.30, 0.50)
            prof(t) = x -> begin
                r2 = sum(d -> (mod(x[d] - (x0[d] + (d == 1 ? vx : d == 2 ? vy : 0.0) * t) + 0.5, 1.0) - 0.5)^2, 1:3)
                (1.0 + 0.5 * exp(-r2 / (2σ^2)), vx, vy, 0.0, 1.0)
            end
            set_ic!(hier, 0, prof(0.0)); build_level_tables!(hier, 0)
            regrid!(hier, pol)
            set_ic!(hier, 0, prof(0.0)); set_ic!(hier, 1, prof(0.0))
            BA.set_levelstep!(hier; nfix = [2, 2, 2], parent_first = true)
            for n in 1:48
                advance_level_w!(hier, 0, 0.5f0 * BA.compute_lambda!(hier))
                n % pol.every == 0 && regrid!(hier, pol)
            end
            BA.clear_levelstep!()
            return hier
        finally
            BA.slim_pools!(false)
        end
    end
    a = run(false); b = run(true)
    @test length(a.levels) == length(b.levels)
    for l in 1:length(a.levels)
        la = a.levels[l]; lb = b.levels[l]
        @test sort(la.live) == sort(lb.live) || length(la.live) == length(lb.live)
        n = length(la.live)
        n == 0 && continue
        nn = n * la.stride
        for f in (:D, :S1, :S2, :S3, :Tau, :Ge)
            @test Array(view(getfield(la, f), 1:nn)) == Array(view(getfield(lb, f), 1:nn))
        end
        @test lb.cap <= max(8, ceil(Int, 1.10 * n) + 8, n + 8)
        @test lb.cap <= la.cap
    end
end
end # for BE

@testset "regrid: gas-density term is off beyond particle_lmax in DM-replace mode (cap-19 transient)" begin
    # Regression (collapse_convergence.md §7): deeper than particle_lmax the DM term is not evaluated and the gas-only branch used the DM
    # threshold dthresh·lfac^l (7.8e-4 x mean) as a gas density threshold, flagging every cell: L19 = all children of L18, +1 ring per cascade round.
    parts = (px = Float32[0.5], py = Float32[0.5], pz = Float32[0.5], vx = Float32[0], vy = Float32[0], vz = Float32[0])
    replace_pol = BlockRefinementPolicy(; dthresh = 7.8e-4, dm_criterion = true, lmax = 19)
    @test BA._gas_density_thr(replace_pol, 18, parts) == Inf32                     # DM-replace mode: gas term stays off at every level
    @test BA._gas_density_thr(replace_pol, 3, parts) == Inf32
    gas_pol = BlockRefinementPolicy(; dthresh = 7.8e-4, lmax = 19)                  # gas-only run: unchanged
    @test BA._gas_density_thr(gas_pol, 18, nothing) == Float32(7.8e-4)
    @test BA._gas_density_thr(replace_pol, 18, nothing) == Float32(7.8e-4)           # no particles passed: gas-only branch, unchanged
    additive_pol = BlockRefinementPolicy(; dthresh = 7.8e-4, dm_thresh = 2.0, dm_criterion = true, lmax = 19)
    @test BA._gas_density_thr(additive_pol, 18, parts) == Float32(7.8e-4)           # additive mode keeps its gas ladder
end
