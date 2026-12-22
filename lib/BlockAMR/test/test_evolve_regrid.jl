# test_evolve_regrid.jl — M21 S2: every level rebuilds all finer levels (refine AND derefine) at the start of each of its own steps (`set_evolve!(...; regrid = ...)`,
# `evolve_rebuild!`).  Fixtures: fixtures_evolve.jl (S1), test_stream.jl (_st_hier).  CPU, Float32 fields.
#   (a) a rebuild that finds nothing to change returns false and leaves EVERY pool bitwise unchanged (and is cheap);
#   (b) mass / momentum / energy across every rebuild and over the run, periodic box, blocks both created and removed (asserted), levels 0 and 1 rebuilding;
#   (c) streamed == resident, bitwise, with births and removals (streamed leaf, streamed parent with resident / streamed children);
#   (e) a rapidly growing density peak (converging free-streaming flow): the density / Jeans criterion holds after the rebuild of every level step on every level.
# The analytic acceptance runs A1/A2 with regridding (spec) are in test_evolve_a2.jl (long).
const BA = BlockAMR
@isdefined(_ev_hier) || include(joinpath(@__DIR__, "fixtures_evolve.jl"))
@isdefined(_st_hier) || include(joinpath(@__DIR__, "test_stream.jl"))

# moving Gaussian over-density: 1 + amp exp(-r²/2σ²), velocity v, uniform pressure
_rg_blob(; σ = 0.05, xc = (0.3, 0.4, 0.5), v = (0.5, 0.3, 0.0), amp = 0.6, P = 1.0) =
    x -> (r2 = sum(d -> min(abs(x[d] - xc[d]), 1 - abs(x[d] - xc[d]))^2, 1:3); (1.0 + amp * exp(-r2 / (2σ^2)), v[1], v[2], v[3], P))

function _rg_hier(N, B, Lcap; scheme = :rk2, backend = :cpu)
    hier = AMRHierarchy(; nbase = (N, N, N), B, ng = 2, backend, T = Float32, nsp = 0, gamma = 5 / 3, cfl = 0.4, Lcap, scheme)
    init_base_level!(hier); build_level_tables!(hier, 0); return hier
end

# root rebuild + IC on the new levels, repeated until the topology is a fixed point (the IC is analytic: every level is the exact profile)
function _rg_settle!(h, pol, prof; maxit = 8)
    for _ in 1:maxit
        ch = evolve_rebuild!(h, 0, pol)
        for l in 1:length(h.levels)-1; isempty(h.levels[l + 1].live) || set_ic!(h, l, prof); end
        ch || return h
    end
    error("_rg_settle!: no topology fixed point in $maxit iterations")
end

# every pool of every level + the block bookkeeping, as plain host copies (ghosts, scales, φ included)
function _rg_dump(h)
    out = Any[]
    for lev in h.levels
        push!(out, copy(lev.live), [lev.meta[s].origin for s in lev.live], [lev.meta[s].parent for s in lev.live])
        for f in (:D, :S1, :S2, :S3, :Tau, :Ge, :Do, :S1o, :S2o, :S3o, :Tauo, :Geo, :phi, :Dsc, :Ssc, :Esc, :Gsc)
            push!(out, copy(Array(getfield(lev, f))))
        end
    end
    return out
end

for BE in BACKENDS
BE === :cpu || continue
pol2 = BlockRefinementPolicy(; dthresh = 1.15, nbuf = 2, every = 1, lmax = 2)

@testset "S2 (a): a rebuild with nothing to change returns false, leaves every pool bitwise unchanged, and is cheap [$BE]" begin
    prof = _rg_blob()
    h = _rg_hier(32, 8, 2); set_ic!(h, 0, prof); _rg_settle!(h, pol2, prof)
    @test length(h.levels[2].live) > 0 && length(h.levels[3].live) > 0
    snap = _rg_dump(h)
    BA.reset_evolve_regrid_stats!()
    h2 = _rg_hier(32, 8, 2); set_ic!(h2, 0, prof); _rg_settle!(h2, pol2, prof)       # same state, stepped without rebuilds, for the timing
    BA.set_evolve!(h2); λ = 0.5f0 * BA.levelstep_root_λ(h2)
    advance_level_w!(h2, 0, λ)                                                          # warm-up (compilation)
    tstep = @elapsed advance_level_w!(h2, 0, λ)
    BA.clear_evolve!()
    for l in 0:1
        evolve_rebuild!(h, l, pol2; memo = false)                                      # warm-up
        t = minimum(@elapsed(evolve_rebuild!(h, l, pol2; memo = false)) for _ in 1:3)
        ch = evolve_rebuild!(h, l, pol2; memo = false)
        @test !ch
        d = _rg_dump(h)
        @test length(d) == length(snap) && all(i -> d[i] == snap[i], eachindex(snap))   # bitwise: live lists, origins, parents, every pool incl. ghosts / φ / scales
        @info "S2 (a): rebuild of the levels > $l with nothing to change" seconds = t root_step_seconds = tstep ratio = t / tstep
        @test t < 0.5 * tstep                                                             # a no-op rebuild costs a small fraction of a step
    end
    # the memo: with nothing stepped in between, a repeated rebuild is skipped outright; after a level stepped, it examines the state again
    BA.reset_evolve_regrid_stats!()
    @test !evolve_rebuild!(h, 0, pol2)                                                    # runs, finds nothing, records
    @test !evolve_rebuild!(h, 1, pol2) && BA.EVOLVE_RGSTAT[1][7] == 1                     # skipped
    @test !evolve_rebuild!(h, 0, pol2) && BA.EVOLVE_RGSTAT[0][7] == 1
    BA.set_evolve!(h; regrid = (hh, l, th) -> evolve_rebuild!(hh, l, pol2; th))
    advance_level_w!(h, 0, 0.9f0 * BA.levelstep_root_λ(h))
    BA.clear_evolve!()
    @test BA.EVOLVE_RGSTAT[1][1] >= 2 && BA.EVOLVE_RGSTAT[1][7] < BA.EVOLVE_RGSTAT[1][1]  # level 1 took >= 2 steps: its second step's rebuild really examined the (stepped) state
end

@testset "S2 (b): M, P, E across every rebuild and over the run, periodic, blocks created AND removed [$BE]" begin
    prof = _rg_blob()
    h = _rg_hier(32, 8, 2); set_ic!(h, 0, prof); _rg_settle!(h, pol2, prof)
    BA.reset_evolve_regrid_stats!(); BA.EVOLVE_CHECK_REG[] = true
    jumps = Float64[]
    function rg(hh, l, th)
        a = total_conserved(hh); ch = evolve_rebuild!(hh, l, pol2; th); b = total_conserved(hh)
        ch && push!(jumps, maximum(abs(b[i] - a[i]) / max(abs(a[1]), abs(a[i])) for i in (1, 2, 3, 5)))
        return ch
    end
    BA.set_evolve!(h; regrid = rg)
    M0, P0, _, _, E0 = total_conserved(h)
    nroot = 40
    for k in 1:nroot; advance_level_w!(h, 0, 0.9f0 * BA.levelstep_root_λ(h)); end
    BA.clear_evolve!(); BA.EVOLVE_CHECK_REG[] = false
    M1, P1, _, _, E1 = total_conserved(h)
    st = BA.EVOLVE_RGSTAT
    added = sum(v[3] for v in values(st)); removed = sum(v[4] for v in values(st))
    dM = abs(M1 - M0) / M0; dP = abs(P1 - P0) / abs(P0); dE = abs(E1 - E0) / E0
    @info "S2 (b)" nroot added removed per_level = Dict(l => (Int(v[1]), Int(v[2]), Int(v[3]), Int(v[4]), Int(v[6])) for (l, v) in st) dM dP dE max_jump_per_rebuild = maximum(jumps) n_changing_rebuilds = length(jumps)
    @test added > 0 && removed > 0
    @test get(st, 1, zeros(6))[3] > 0 && get(st, 1, zeros(6))[4] > 0          # level 1's own step rebuilds level 2 (births and removals), not only the root
    @test maximum(jumps) < 3e-7                                                # one rebuild: Float32 round-off of the prolongation / restriction only
    @test dM < 1e-6 && dP < 1e-6 && dE < 1e-6
    @test h.nstep[1] == nroot
end

# ── (c) streamed == resident ──────────────────────────────────────────────────────────────────────────────────────────────────────────
function _rg_fields(hier)
    out = Dict{Any,Any}()
    for (il, lev) in enumerate(hier.levels), f in (:D, :S1, :S2, :S3, :Tau, :Ge)
        isempty(lev.live) && continue
        a = Array(getfield(lev, f))
        out[(il - 1, f)] = Dict(lev.meta[s].origin => Float32[a[(Int(s) - 1) * lev.stride + ((k + lev.ng) * lev.nd + (j + lev.ng)) * lev.nd + i + lev.ng + 1]
                                for k in 0:lev.B-1 for j in 0:lev.B-1 for i in 0:lev.B-1] for s in lev.live)
    end
    return out
end

# nroot root steps of the evolve-mode W-cycle (rk2 parent-first) with the per-level rebuild; `levels` = streamed levels, `s2/s3` = the initial nested cubes
function _rg_run(BE, pol; levels = Int[], scheme = :rk2, nroot = 6, dtfun = nothing, prof = _rg_blob(v = (0.9, 0.55, 0.0)), hk = (; s1 = 32, s2 = 32, s3 = 32), chunk = 3)
    BA.set_memory_mode!(isempty(levels) ? :device : :stream)
    try
        hier = _st_hier(BE; scheme, hk...)
        for l in 0:length(hier.levels)-1; set_ic!(hier, l, prof); end
        M0, P0, _, _, E0 = total_conserved(hier)
        for l in levels; BA.stream_level!(hier, l; chunk_blocks = chunk, K = 2); end
        BA.reset_evolve_regrid_stats!(); BA.EVOLVE_CHECK_REG[] = true
        BA.set_evolve!(hier; dtfun, regrid = (hh, l, th) -> evolve_rebuild!(hh, l, pol; th))
        for _ in 1:nroot; advance_level_w!(hier, 0, compute_lambda!(hier)); end
        BA.clear_evolve!()
        st = Dict(l => copy(v) for (l, v) in BA.EVOLVE_RGSTAT)
        for l in reverse(levels); BA.is_streamed(hier, l) && BA.stream_unconfigure!(hier, l); end
        M1, P1, _, _, E1 = total_conserved(hier)
        return (; f = _rg_fields(hier), live = [length(l.live) for l in hier.levels], nstep = copy(hier.nstep), st,
                added = sum(v[3] for v in values(st)), removed = sum(v[4] for v in values(st)), dM = abs(M1 - M0) / M0, dE = abs(E1 - E0) / E0,
                nan = any(l -> any(!isfinite, Array(l.D)[1:(isempty(l.live) ? 0 : Int(maximum(l.live)) * l.stride)]), hier.levels))
    finally
        BA.set_memory_mode!(:device); BA.clear_evolve!(); BA.EVOLVE_CHECK_REG[] = false
    end
end

@testset "S2 (c): streamed == resident bitwise with births and removals (leaf, parent with resident child, streamed chain) [$BE]" begin
    pol3 = BlockRefinementPolicy(; dthresh = 1.15, nbuf = 2, every = 1, lmax = 3)
    cfgs = (("seg", ("BAM_STREAM_SEG" => "1", "BAM_STREAM_PACKPARENT" => "0", "BAM_FRESH_PGHOST" => "0", "BAM_FRESH_NEWS" => "0")),
            ("seg+packparent+fresh+incr (production)", ("BAM_STREAM_SEG" => "1", "BAM_STREAM_PACKPARENT" => "1", "BAM_FRESH_PGHOST" => "1", "BAM_FRESH_NEWS" => "1", "BAM_STREAM_INCR" => "1")))
    for (cname, env) in cfgs, scheme in (:rk2,)
        withenv(env...) do
            ref = _rg_run(BE, pol3; scheme)
            @info "S2 (c) resident reference [$cname]" scheme live = ref.live added = ref.added removed = ref.removed per_level = Dict(l => Int.(v[[1, 2, 3, 4]]) for (l, v) in ref.st) dM = ref.dM dE = ref.dE
            @test ref.added > 0 && ref.removed > 0 && !ref.nan
            @test ref.dM < 1e-6 && ref.dE < 1e-6
            BA.INCR_STATS[:reused] = 0; BA.INCR_STATS[:built] = 0
            for levels in ([3], [2], [1], [2, 3], [1, 2], [1, 2, 3])
                str = _rg_run(BE, pol3; scheme, levels)
                @test str.live == ref.live && str.nstep == ref.nstep
                @test all(l -> str.st[l][3:4] == ref.st[l][3:4] && str.st[l][1:2] == ref.st[l][1:2], keys(ref.st))
                ok = all(k -> ref.f[k] == str.f[k], keys(ref.f)) && keys(ref.f) == keys(str.f)
                ok || @info "S2 (c) mismatch [$cname]" scheme levels [(k, maximum(o -> maximum(abs, ref.f[k][o] .- str.f[k][o]), keys(ref.f[k]))) for k in keys(ref.f) if haskey(str.f, k) && keys(ref.f[k]) == keys(str.f[k]) && ref.f[k] != str.f[k]]
                @test ok
                @test !str.nan && str.dM < 1e-6
            end
            @info "S2 (c) incremental restream chunk counts [$cname]" reused = BA.INCR_STATS[:reused] built = BA.INCR_STATS[:built] full = BA.INCR_STATS[:full] restream = copy(BA._ST_RESTREAM)
        end
    end
end

# ── (e) a rapidly growing density peak: the Jeans-type (cold-T density ladder) criterion holds after every level-step rebuild on every level ───────
# converging free-streaming flow v = -α (x - xc) exp(-r²/2s²) in a cold gas: the centre contracts homologously, ρ_c ~ (1 - α t)^-3 until the pressure stops it.
_rg_collapse(; α = 2.0, s = 0.15, P = 1.0e-3) = x -> (d = ntuple(k -> (u = x[k] - 0.5; u - round(u)), 3); f = exp(-sum(abs2, d) / (2s^2)); (1.0, -α * d[1] * f, -α * d[2] * f, -α * d[3] * f, P))

# after the rebuild at the entry of a level-`l` step: (flagged cells of levels j >= l not covered by level j+1, minimum Jeans number λ_J/dx over the leaf cells of levels < lmax, max ρ)
function _rg_jeans_check(h, pol, jc, ef, l)
    Lt = min(pol.lmax, h.Lcap); nviol = 0; nmin = Inf; ρmax = 0.0; cnt_leaf = 0
    for j in l:Lt-1
        lev = h.levels[j + 1]; isempty(lev.live) && continue
        F, _ = BA._criterion_flags(h, j, pol; jeans_coef = jc, jeans_efix = ef)
        Fh = Array(F); D = Array(lev.D); dsc = Array(lev.Dsc)
        cov = Set{NTuple{3,Int}}()
        if j + 2 <= length(h.levels)
            fl = h.levels[j + 2]
            for s in fl.live
                o = fl.meta[s].origin
                for k in 0:fl.B-1, jj in 0:fl.B-1, i in 0:fl.B-1; push!(cov, ((Int(o[1]) + i) >> 1, (Int(o[2]) + jj) >> 1, (Int(o[3]) + k) >> 1)); end
            end
        end
        dx = BA.level_dx(h, j)
        for s in lev.live
            o = lev.meta[s].origin; base = (Int(s) - 1) * lev.stride
            for k in 0:lev.B-1, jj in 0:lev.B-1, i in 0:lev.B-1
                idx = base + ((k + lev.ng) * lev.nd + (jj + lev.ng)) * lev.nd + (i + lev.ng) + 1
                ρ = Float64(D[idx]) * Float64(dsc[s]); ρmax = max(ρmax, ρ)
                covered = ((Int(o[1]) + i), (Int(o[2]) + jj), (Int(o[3]) + k)) in cov
                if !covered
                    Fh[idx] != 0 && (nviol += 1)
                    nmin = min(nmin, sqrt(jc * ef / ρ) / dx); cnt_leaf += 1       # cold-T term: λ_J² = jcoef·efix/ρ
                end
            end
        end
    end
    return nviol, nmin, ρmax
end

@testset "S2 (e): growing density peak, Jeans-type criterion after every level-step rebuild, every level [$BE]" begin
    jc = 1.0; ef = 0.03; NJ = 4.0
    pol = BlockRefinementPolicy(; dthresh = 1.0e30, nbuf = 2, every = 1, lmax = 3, jeans_ncells = NJ, jeans_rho_floor = 1.0e30, jeans_rho_floor2 = 0.0)
    prof = _rg_collapse()
    h = _rg_hier(32, 8, 3); set_ic!(h, 0, prof)
    # the settle loop uses the same criterion
    for _ in 1:8
        ch = evolve_rebuild!(h, 0, pol; jeans_coef = jc, jeans_efix = ef)
        for l in 1:length(h.levels)-1; isempty(h.levels[l + 1].live) || set_ic!(h, l, prof); end
        ch || break
    end
    BA.reset_evolve_regrid_stats!()
    viol = Ref(0); nmin = Ref(Inf); ρpk = Ref(0.0); nchecks = Ref(0); perlev = zeros(Int, 4); maxlive = zeros(Int, 4)
    function rg(hh, l, th)
        ch = evolve_rebuild!(hh, l, pol; th, jeans_coef = jc, jeans_efix = ef)
        v, n, r = _rg_jeans_check(hh, pol, jc, ef, l)
        viol[] += v; nmin[] = min(nmin[], n); ρpk[] = max(ρpk[], r); nchecks[] += 1; perlev[l + 1] += v
        for i in 1:4; maxlive[i] = max(maxlive[i], length(hh.levels[i].live)); end
        return ch
    end
    M0, _, _, _, E0 = total_conserved(h)
    BA.set_evolve!(h; regrid = rg)
    nroot = 0; ρhist = Float64[]
    while ρpk[] < 40 && nroot < 80
        advance_level_w!(h, 0, 0.9f0 * BA.levelstep_root_λ(h)); nroot += 1
        push!(ρhist, _rg_jeans_check(h, pol, jc, ef, 0)[3])
    end
    BA.clear_evolve!()
    M1, _, _, _, E1 = total_conserved(h)
    st = BA.EVOLVE_RGSTAT
    @info "S2 (e): growing peak" nroot max_blocks_by_level = maxlive max_growth_per_root_step = maximum(ρhist[2:end] ./ ρhist[1:end-1]) rho_history = round.(ρhist; digits = 2) rho_peak = ρpk[] violations = viol[] violations_per_level = perlev checks = nchecks[] min_jeans_number_leaf = nmin[] N_J = NJ deferred = sum(v[6] for v in values(st)) dM = abs(M1 - M0) / M0 dE = abs(E1 - E0) / E0
    @test ρpk[] >= 40                                       # the peak grew by a factor 40 (levels 1, 2, 3 all needed: thresholds 1.9, 7.7, 31)
    @test maxlive[4] > 0                                     # level 3 was born during the run
    @test viol[] == 0
    @test nmin[] >= NJ * (1 - 1e-6)
    @test abs(M1 - M0) / M0 < 1e-6
end
end
