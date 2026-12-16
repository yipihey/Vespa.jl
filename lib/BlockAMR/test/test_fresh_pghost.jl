# test_fresh_pghost.jl — M9: BAM_FRESH_PGHOST (children read FRESH parent ghosts).
#   * an analytic smooth field prolonged into a child's ghost shell across a parent-block face is MORE accurate when the parent's ghosts
#     were refreshed (normal exchange) than when they hold stale values (the old R/O-swap carry-over);
#   * the W-cycle (fine-first and parent-first) with the switch on conserves M, E to round-off-ish and stays close to the old solution;
#   * the switch is off by default (no ENV ⇒ identical to BAM_FRESH_PGHOST=0).
const BA = BlockAMR

for BE in BACKENDS
@testset "fresh parent ghosts: analytic ghost-prolongation error, stale vs fresh [$BE]" begin
    hier = AMRHierarchy(; nbase = (32, 32, 32), B = 16, backend = BE)
    lev0 = init_base_level!(hier)
    p0 = lev0.byorigin[(UInt128(0), UInt128(0), UInt128(0))]
    add_block!(hier, 1, p0, (0, 0, 0))                 # fine [0,16)³ = parent cells [0,8)³: its low ghosts reach the periodic neighbour block
    lev1 = hier.levels[2]
    f(x, ph) = 1.0 + 0.3 * sin(2π * x[1] + ph) * cos(2π * x[2]) + 0.2 * sin(2π * x[3] + 0.5)
    cc(g, n, ph) = f(ntuple(d -> (Float64(g[d]) + 0.5) / n, 3), ph)
    BA.build_level_tables!(hier, 0); BA.build_level_tables!(hier, 1)
    stage!(lev0, :D, g -> Float32(cc(g, 32, 0.0)))
    stage!(lev1, :D, g -> Float32(cc(g, 64, 0.0)))
    # stale ghosts: the parent's ghost cells hold an OLD state (phase-shifted field) — what the old swap/stash path left there
    stale = (fill_ghosts!(hier, 0); h = Array(lev0.D);
             for s in lev0.live, k in 1:lev0.nd, j in 1:lev0.nd, i in 1:lev0.nd
                 (lev0.ng < i <= lev0.ng + lev0.B && lev0.ng < j <= lev0.ng + lev0.B && lev0.ng < k <= lev0.ng + lev0.B) && continue
                 m = lev0.meta[s]; base = (Int(s) - 1) * lev0.stride
                 g = ntuple(d -> BA.wrapc(Int128(m.origin[d]) + (i, j, k)[d] - 1 - lev0.ng, lev0.P[d]), 3)
                 h[base + ((k-1) * lev0.nd + (j-1)) * lev0.nd + (i-1) + 1] = Float32(cc(g, 32, 1.0))
             end; h)
    function ghost_err(refresh)
        copyto!(lev0.D, stale)
        refresh && fill_ghosts!(hier, 0)
        fill_ghosts!(hier, 1)
        hD = Array(lev1.D); e = 0.0; n = 0; emax = 0.0; s = first(lev1.live); base = (Int(s) - 1) * lev1.stride
        for k in 1:lev1.nd, j in 1:lev1.nd, i in 1:lev1.nd
            (lev1.ng < i <= lev1.ng + lev1.B && lev1.ng < j <= lev1.ng + lev1.B && lev1.ng < k <= lev1.ng + lev1.B) && continue
            m = lev1.meta[s]
            g = ntuple(d -> BA.wrapc(Int128(m.origin[d]) + (i, j, k)[d] - 1 - lev1.ng, lev1.P[d]), 3)
            ee = abs(Float64(hD[base + ((k-1) * lev1.nd + (j-1)) * lev1.nd + (i-1) + 1]) - cc(g, 64, 0.0)); e += ee; emax = max(emax, ee); n += 1
        end
        return (e / n, emax)
    end
    (m_stale, x_stale) = ghost_err(false); (m_fresh, x_fresh) = ghost_err(true)
    @info "fresh-ghost analytic test: |ghost - exact| (mean, max)" stale = (m_stale, x_stale) fresh = (m_fresh, x_fresh)
    @test m_fresh < m_stale && x_fresh < 0.5 * x_stale
    @test x_fresh < 5e-3
end

@testset "fresh parent ghosts: W-cycle conservation + closeness to the old solution [$BE]" begin
    σ = 2.0 / 128; prof = sedov(σ, 1.0, 1e-5)
    function run(fresh, pf)
        withenv("BAM_FRESH_PGHOST" => fresh) do
            h = tower3(; backend = BE)
            for l in 0:2; set_ic!(h, l, prof); end
            M0, _, _, _, E0 = total_conserved(h)
            for _ in 1:8
                λ = BA.compute_lambda!(h)
                BA.set_levelstep!(h; nfix = [2, 2, 2, 2], parent_first = pf)
                advance_level_w!(h, 0, λ)
                BA.clear_levelstep!()
            end
            M1, _, _, _, E1 = total_conserved(h)
            return h, abs(M1 - M0) / M0, abs(E1 - E0) / E0
        end
    end
    for pf in (false, true)
        h0, m0, e0 = run("0", pf); h1, m1, e1 = run("1", pf)
        @test m1 < 3e-5 && e1 < 3e-5
        d = Array(h0.levels[2].D) .- Array(h1.levels[2].D); s0 = Array(h0.levels[2].D)
        rel = sum(abs, d) / sum(abs, s0)
        @info "fresh vs old W-cycle" pf rel dM0 = m0 dM1 = m1 dE0 = e0 dE1 = e1
        @test rel < 5e-3
    end
    h0, _ = run("0", true); h2, _ = run("", true)       # unset ⇒ old behaviour, bitwise
    @test Array(h0.levels[2].D) == Array(h2.levels[2].D)
end
end # for BE
