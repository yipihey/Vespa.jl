# test_evolve_injected.jl — M21 S3b-2 Amendment 12: levels beyond the particle depth (`ldm` = hz.ldm = particle_lmax) under a root step of the two-fluid zoom with `wset = true`.  Such a level gets the DM density of its parent by
# injection; no particle belongs to it.  CPU, root 32^3, 3 levels, 60000 particles; BAM_PLMAX and hz.ldm are set together.
#   J1  case A (ldm = 1, l_w = 2: W stays empty), no policy: bitwise equal to path 2a (wset = false), resident.
#   J2  case A + rebuild inside the step (gas criterion, no root regrid): (a) blocks are created and removed inside the steps; (b) after every rebuild the stored DM densities of every level > ldm equal bitwise an
#       independent injection chain from level ldm (block metadata, host); (c) control: without the re-injection the check or the step fails.
#   J3  J1 and J2 with all gas levels and the particles streamed == resident bitwise (J2: production layout with the shared pool).
#   J4  case B (ldm = 2, l_w = 1 and 2): nested == not nested bitwise; deposit of W == deposit of all particles (0 cells differ); control margin 0; streamed == resident bitwise.
#   J5  case B against small global steps: the limits of F3 (2 %).
#   J6  errors: hz.ldm != particle_lmax with levels beyond; a resident level beyond ldm under a streamed parent in case B.
#   J7  selection of W at levels to 27 (N_l to 2^34, beyond Int32): flags == exact integer supercells for every level; every particle within the margin of a block is taken; some are not.
# BAM_EZJ_SEL selects tests (default all); BAM_EZJ_NR = number of root steps (default 3).  1 thread (bitwise).
const BA = BlockAMR
using Random: MersenneTwister
withenv("BAM_EZS_SEL" => "none", "BAM_EZP_SEL" => "none", "BAM_EW_SEL" => "none") do
    @isdefined(_ezp_run) || include(joinpath(@__DIR__, "test_evolve_pstream.jl"))
    @isdefined(_ew_fields) || include(joinpath(@__DIR__, "test_evolve_wset.jl"))
end

_ezj_ldm(ldm, pre = nothing) = g -> (g.hz.ldm = ldm; pre === nothing || pre(g); nothing)
_ezj_env(f, ldm) = withenv(f, "BAM_PLMAX" => string(ldm))
# gas criterion only; the root regrid is off, so that every change of the mesh is made inside a step
_ezj_pol(g) = (g.hz.policy = BA.BlockRefinementPolicy(; dthresh = parse(Float64, get(ENV, "BAM_EZJ_DTH", "1.5")), nbuf = 1, every = 2, lmax = 3, dm_criterion = false); g.hz.regrid_every = 10^6; g.hz.nstep = 1; nothing)

"Number of active cells of the levels > ldm whose stored DM density (X = st.dm0 or st.dm1) is not that of the parent cell; a missing or too short array counts all cells of the level."
function _ezj_chain(h, X, ldm)
    bad = 0; n = 0
    for k in ldm+1:length(h.levels)-1
        lev = h.levels[k + 1]; isempty(lev.live) && continue
        B, ng, nd, S = lev.B, lev.ng, lev.nd, lev.stride; nc = length(lev.live) * B^3; n += nc
        (haskey(X, k) && haskey(X, k - 1) && length(X[k]) >= maximum(lev.live) * S) || (bad += nc; continue)
        c = Array(X[k]); p = Array(X[k - 1])
        for s in lev.live
            m = lev.meta[s]; o = Int.(m.offset); bc = (Int(s) - 1) * S; bp = (Int(m.parent) - 1) * S
            for kk in 0:B-1, jj in 0:B-1, ii in 0:B-1
                q = bp + ((o[3] + kk ÷ 2 + ng) * nd + o[2] + jj ÷ 2 + ng) * nd + o[1] + ii ÷ 2 + ng + 1
                bad += !isequal(c[bc + ((kk + ng) * nd + jj + ng) * nd + ii + ng + 1], p[q])
            end
        end
    end
    return bad, n
end

for BE in BACKENDS
BE === :cpu || continue
sel(n) = (s = get(ENV, "BAM_EZJ_SEL", "all"); s == "all" || occursin(n, s))
nr = parse(Int, get(ENV, "BAM_EZJ_NR", "3"))
all3 = [1, 2, 3]
manychunks(i) = count(>=(3), i.chunks) >= 2
Threads.nthreads() == 1 || @info "J: bitwise needs one thread"
caseA = (; wset = true, lw_force = 2)

(sel("J1") || sel("J3")) && _ezj_env(1) do
    kw = (; pre = _ezj_ldm(1))
    r, ir, _ = _ezs_run(Int[], nr; kw..., step_kw = caseA)
    sel("J1") && @testset "J1 case A without policy == path 2a [$BE]" begin
        r0, i0, _ = _ezs_run(Int[], nr; kw...)
        @test _ezs_cmp(r0, r; tag = "J1")[1]
        @info "J1" steps = ir.steps lw = (i0.lws, ir.lws) nlive = ir.nlive
        @test all(==(2), ir.lws) && isempty(ir.wsz) && all(>(0), ir.nlive[1:4]) && all(s -> s[4] > s[3] >= s[2] >= 2, ir.steps)
        # the injection matters: ldm = 1 differs from deposits on every level
        r3, _, _ = withenv(() -> _ezs_run(Int[], 1), "BAM_PLMAX" => nothing); r1, _, _ = _ezs_run(Int[], 1; kw...)
        @test !_ezs_cmp(r3, r1; tag = "J1 ldm 1 vs all levels (must differ)")[1]
    end
    sel("J3") && @testset "J3 case A without policy, streamed == resident [$BE]" begin
        s, is, _ = _ezp_run(all3, nr; kw..., step_kw = caseA)
        @test _ezp_cmp(r, s; tag = "J3 (J1)")[1]
        @test all(==(2), is.lws) && manychunks(is)
    end
end

(sel("J2") || sel("J3")) && _ezj_env(1) do
    _, share, env = _EZP_LAYOUTS[3]; fr = Tuple(p for p in env if first(p) in ("BAM_FRESH_PGHOST", "BAM_FRESH_NEWS"))
    kw = (; pre = _ezj_ldm(1, _ezj_pol), step_kw = caseA)
    chk = Dict{Symbol,Any}()
    hook(g, st, l) = (for X in (st.dm0, st.dm1); b, n = _ezj_chain(g.hier, X, 1); chk[:bad] += b; chk[:n] += n; end; chk[:calls] += 1)
    chg = Ref{Any}(nothing)
    res(ctl) = begin
        merge!(chk, Dict(:bad => 0, :n => 0, :calls => 0)); BA._EWP_CTL[] = ctl; BA._EWP_RGHOOK[] = hook
        try
            withenv(() -> _ezs_run(Int[], nr; kw..., post = g -> (chg[] = deepcopy(BA.EVOLVE_CHG_LEVEL))), fr..., "BAM_STREAM_PACKPARENT" => "0")
        finally
            BA._EWP_CTL[] = :none; BA._EWP_RGHOOK[] = nothing
        end
    end
    r, ir, _ = res(:none)
    sel("J2") && @testset "J2 case A, rebuild inside the step [$BE]" begin
        @info "J2" steps = ir.steps calls_changed = ir.nchg blocks_changed = chg[] nlive = (ir.nlive, ir.nlive_end) check = copy(chk)
        @test sum(v[1] for v in values(chg[])) > 0 && sum(v[2] for v in values(chg[])) > 0            # (a)
        @test chk[:calls] > 0 && chk[:n] > 0 && chk[:bad] == 0                                         # (b)
        thrown = ""
        try; res(:noreinj); catch e; thrown = first(sprint(showerror, e), 200); end                    # (c)
        @info "J2 control" check = copy(chk) thrown
        @test chk[:bad] > 0
    end
    sel("J3") && @testset "J3 case A, rebuild inside the step, streamed == resident [$BE]" begin
        share0 = BA._ST_SHARE[]; BA._ST_SHARE[] = share; nrev = BA.ST_REVIVED[]
        s, is, _ = try; withenv(() -> _ezp_run(all3, nr; kw...), env...); finally BA._ST_SHARE[] = share0; end
        @test _ezp_cmp(r, s; tag = "J3 (J2)")[1]
        @info "J3" blocks_changed = (ir.nblk, is.nblk) chunks = is.chunks
        @test ir.nblk > 0 && ir.nblk == is.nblk && manychunks(is)
        @test BA.ST_REVIVED[] > nrev        # a streamed level was emptied inside a step and born again as a resident level
    end
end

sel("J4") && @testset "J4 case B (ldm = 2), l_w = $lw [$BE]" for lw in (1, 2)
    _ezj_env(2) do
        dlna = lw == 1 ? 0.16 : 0.04
        run(streamed; f = _ezs_run, kw...) = f(streamed, nr; dlna, pre = _ezj_ldm(2), step_kw = (; wset = true, lw_force = lw, cfl = 0.15, kw...))      # (small cfl: level 3 owns no particles, only the gas makes it subcycle)
        r, ir, _ = run(Int[])
        n, in_, _ = run(Int[]; wnest = false)
        @info "J4" lw steps = ir.steps sizes = ir.wsz
        # the stored DM density of level ldm = 2 is the deposit made for the LAST solve of a level >= 2 (P_3 when that was level 3: complete only around level 3); it is rewritten before
        # every use, so after nr root steps every other field and the particles must agree bitwise
        nodm(x) = filter(p -> first(p) != (2, :dm), x)
        @test haskey(r, (2, :dm)) && _ezs_cmp(nodm(n), nodm(r); tag = "J4 nested vs not, l_w = $lw")[1]
        @test all(==(lw), ir.lws) && all(s -> s[4] > s[3], ir.steps) && minimum(ir.wsz[3]) < 60000
        m, _, _ = run(Int[]; wmargin = 0.0)
        @test !_ezs_cmp(r, m; tag = "J4 control margin 0 (must differ)")[1]
        c, _, gc = run(Int[]; wnest = false, wcheck = true); st = BA.wset_stats(gc).stats
        @info "J4 F2" solves = st[:chk_solves] cells = st[:chk_cells]
        @test st[:chk_solves] > 0 && st[:chk_cells] == 0
        s, is, _ = run(all3; f = _ezp_run)
        @test _ezp_cmp(r, s; tag = "J4 streamed, l_w = $lw")[1]
        @test is.wsz == ir.wsz && manychunks(is)
    end
end

sel("J5") && @testset "J5 case B against small global steps [$BE]" begin
    _ezj_env(2) do
        a0 = 0.02; dtot = 0.08; nref = 32
        run(n; kw...) = begin
            g = _ew_make(); g.hz.ldm = 2; f0 = _ew_fields(g)
            for k in 1:n; BA.gaszoom_evolve_step!(g, a0 * exp(dtot * k / n); kw...); end
            f0, _ew_fields(g), g
        end
        f0, fr, gr = run(nref; one_step = true)
        cc = _ev_cells(gr.hier); edge(x) = (i = floor(Int, x / BA.level_dx(gr.hier, 0)); min(i, 31 - i))
        inn = [min(edge(cc.x[i]), edge(cc.y[i]), edge(cc.z[i])) >= 3 for i in eachindex(cc.x)]        # as F3
        rm = _ez_rms
        dif(f) = (; vx = rm(f.vx[inn] .- fr.vx[inn]) / rm(fr.vx[inn]), D = rm(f.D[inn] .- fr.D[inn]) / rm(fr.D[inn] .- f0.D[inn]),
                    dx = rm(_ew_dmdisp(f) .- _ew_dmdisp(fr)) / rm(_ew_dmdisp(fr) .- _ew_dmdisp(f0)), dv = rm(_ew_dmv(f) .- _ew_dmv(fr)) / rm(_ew_dmv(fr) .- _ew_dmv(f0)))
        _, fc, gc = run(1; wset = true); ws = BA.wset_stats(gc)
        d = dif(fc)
        @info "J5" lw = ws.lw nstep = Int.(gc.hier.nstep[1:4]) d
        @test 1 <= ws.lw <= 2 && gc.hier.nstep[4] > 1
        @test all(<=(0.02), values(d))
    end
end

sel("J7") && @testset "J7 selection at level $lc [$BE]" for lc in (12, 21, 22, 23, 24, 27)
    be = BA.KernelAbstractions.CPU(); rng = MersenneTwister(100 + lc); B = 8; Nl = 128 << lc; ldm = 17
    # blocks: a cluster around a point, one block at each end of the periodic box
    c = Int128.(floor.(BigFloat.((0.4893, 0.50459, 0.49679)) .* (Nl ÷ B)))
    orgs = [UInt128.(o) for o in unique(vcat([ntuple(d -> (c[d] + rand(rng, -3:3)) * Int128(B), 3) for _ in 1:40], [ntuple(_ -> Int128(0), 3), ntuple(_ -> Int128(Nl - B), 3)]))]
    hier = (; be, B, nbase = (128, 128, 128), levels = Dict(lc + 1 => (; live = collect(1:length(orgs)), meta = [(; origin = o) for o in orgs])))
    m, N1 = BA._ws_margin((; scale = 1.0, ldm), hier, 1e-9, lc)
    @test N1 == Nl
    kk = BA._ws_keys(hier, lc, m, Nl)
    n = 40000; w0 = Float32(Float64(kk.Bs) / Nl)
    x = [begin o = orgs[rand(rng, 1:length(orgs))][d]; mod(Float32(Float64(o) / Nl) + 3 * w0 * (2 * rand(rng, Float32) - 1), 1.0f0) end for d in 1:3, _ in 1:n]
    # x from one block only (row-wise): replace half of the points
    for p in 1:n÷2; o = orgs[rand(rng, 1:length(orgs))]; for d in 1:3; x[d, p] = mod(Float32(Float64(o[d]) / Nl) + 3 * w0 * (2 * rand(rng, Float32) - 1), 1.0f0); end; end
    scr = (; qx = x[1, :], qy = x[2, :], qz = x[3, :], flag = zeros(Int32, n))
    src = (; plev = zeros(UInt8, n))
    BA._ws_flag!((; scr), hier, src, n, lc, m, Nl, kk)
    # exact reference: supercell of (x -+ m) from the Float32 value, in integers
    cells = Set(Tuple(Int(o[d] ÷ kk.Bs) for d in 1:3) for o in orgs)
    sc(v) = Int(mod(floor(BigInt, BigFloat(v) * Nl), BigInt(Nl)) ÷ BigInt(kk.Bs))
    mf = Float32(m); m0 = m - 8 * Float64(eps(Float32)); bad = 0      # (m0: without the rounding allowance)
    bad = 0; missed = 0
    for p in 1:n
        e = Tuple((sc(x[d, p] - mf), sc(x[d, p] + mf)) for d in 1:3)
        ref = any(t -> (e[1][t[1]], e[2][t[2]], e[3][t[3]]) in cells, Iterators.product(1:2, 1:2, 1:2))
        bad += (scr.flag[p] != 0) != ref
        near = any(o -> all(d -> begin a = Float64(x[d, p]) - Float64(o[d]) / Nl; a -= round(a - 0.5B / Nl); -m0 <= a <= B / Nl + m0 end, 1:3), orgs)
        missed += near && scr.flag[p] == 0
    end
    @info "J7" lc Bs = Int(kk.Bs) Nk = kk.Nk Bk = kk.Bk nkey = kk.nkey taken = count(!=(0), scr.flag) n
    @test bad == 0 && missed == 0 && 0 < count(!=(0), scr.flag) < n
end

sel("J6") && @testset "J6 refusals [$BE]" begin
    @test_throws "particle_lmax" _ezj_env(() -> _ezs_run(Int[], 1; pre = _ezj_ldm(2), step_kw = (; wset = true, lw_force = 1)), 1)
    @test_throws "streamed parent" _ezj_env(() -> _ezs_run([1, 2], 1; pre = _ezj_ldm(2), step_kw = (; wset = true, lw_force = 1)), 2)
end
end
