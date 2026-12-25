# test_evolve_pstream.jl — M21 S3b-2c-2: streamed dark-matter particles under a root step of the two-fluid zoom (`gaszoom_evolve_step!`, SPEC.md Amendment 11).  CPU, root 32^3, 3 levels, 60000 particles,
# tile 7000 (not a divisor), K = 2, >= 3 root steps.
#   H1  streamed particles == resident particles BITWISE (every live block of every level, every particle in the original order, the frame state, the root potential):
#       (a) resident gas, one step per level, W empty; (b) resident gas, free steps, W empty; (c) resident gas, free steps + nested W; (d) all gas levels streamed + (c);
#       (h) W smaller than the store, also with rebuilds inside the step that create level 3; (i) build margin of these rebuilds;
#       (e) = (d) + the rebuild inside the step, the three layout sets of G1d of test_evolve_zoom_stream.jl; (f) mixed residency "3" and "1,2".  (g) softened tiers + lattice hole: not supported by the fixture (not tested).
#   H2  in (e) the store order changes between the W copy and the write-backs: re-sorts counted, store permuted at both write-backs; a forced re-sort before each write-back (test hook) is bitwise too.
#   H3  negative controls (each must make its case differ): write-back by slot instead of original id; W copied without the flush; no v write-back; margin from the last tile only.
#   H4  device memory of the particle class: tile buffers + the buffers of the sets P_l + the scratch; no device array of N_R entries in the PStream or the WSet except the P_l buffers.
# BAM_EZP_SEL selects tests (default all: H1a H1b H1c H1d H1e H1f H1h H1i H2 H3 H4); BAM_EZP_NR = number of root steps (default 3).  1 thread (bitwise).
const BA = BlockAMR
if !@isdefined(_ezs_run)
    include(joinpath(@__DIR__, "test_evolve_zoom_stream.jl"))
end

const _EZP_TILE = 7000
_ezp_enable(g) = (BA.enable_particle_stream!(g.hz; tile = _EZP_TILE, K = 2); nothing)

# host copy (original order) of the streamed particles, taken before the snapshot of the grid state (a flush applies the pending K2 / frame subtraction, as the resident run has done)
function _ezp_post(store)
    return g -> begin
        hz = g.hz
        for f in keys(hz.parts); store[(:p, f)] = Array(BA._hz_host(hz, f)); end
        for f in (:ax, :ay, :az); store[f] = Array(BA._hz_host(hz, f)); end
        store[:pn] = (BA.hz_nparticles(hz), BA._psg(BA._PSTREAM[hz]) === nothing ? 0 : 1)
    end
end

# streamed-particle run: the snapshot of `_ezs_run` with the particle entries replaced by the host store
function _ezp_run(streamed, nr; pre = nothing, post = nothing, kw...)
    store = Dict{Any,Any}()
    pre2 = g -> (pre === nothing || pre(g); _ezp_enable(g))
    post2 = g -> (_ezp_post(store)(g); post === nothing || post(g))
    snap, info, g = _ezs_run(streamed, nr; pre = pre2, post = post2, kw...)
    for (k, v) in store; k === :pn || (snap[k] = v); end
    return snap, (; info..., pn = store[:pn]), g
end

_ezp_cmp(ref, str; tag = "") = _ezs_cmp(ref, str; tag)
# the layout sets and the refinement policy of G1d (test_evolve_zoom_stream.jl; defined there inside its loop)
const _EZP_LAYOUTS = (("seg", false, ("BAM_STREAM_SEG" => "1", "BAM_STREAM_PACKPARENT" => "0", "BAM_FRESH_PGHOST" => "0", "BAM_FRESH_NEWS" => "0")),
                      ("production", false, ("BAM_STREAM_SEG" => "1", "BAM_STREAM_PACKPARENT" => "1", "BAM_FRESH_PGHOST" => "1", "BAM_FRESH_NEWS" => "1", "BAM_STREAM_INCR" => "1")),
                      ("production, shared pool", true, ("BAM_STREAM_SEG" => "1", "BAM_STREAM_PACKPARENT" => "1", "BAM_FRESH_PGHOST" => "1", "BAM_FRESH_NEWS" => "1", "BAM_STREAM_INCR" => "1")))
_ezp_pol(g) = (g.hz.policy = BA.BlockRefinementPolicy(; dthresh = parse(Float64, get(ENV, "BAM_EZS_DTH", "1.5")), nbuf = 2, every = 2, lmax = 3, dm_criterion = true); nothing)

for BE in BACKENDS
BE === :cpu || continue
sel(n) = (s = get(ENV, "BAM_EZP_SEL", "all"); s == "all" || occursin(n, s))
det = Threads.nthreads() == 1
nr = parse(Int, get(ENV, "BAM_EZP_NR", "3"))
all3 = [1, 2, 3]
manychunks(i) = count(>=(3), i.chunks) >= 2
refc = Dict{Any,Any}()                                                  # resident references, by configuration
ref(key, streamed_unused; kw...) = get!(() -> _ezs_run(Int[], nr; kw...), refc, key)

sel("H1a") && @testset "H1a resident gas, one step per level, W empty: streamed particles == resident [$BE]" begin
    det || @info "H1: bitwise needs one thread"
    kw = (; step_kw = (; one_step = true), dlna = 0.02)
    r, ir, _ = ref(:a, nothing; kw...)
    s, is, _ = _ezp_run(Int[], nr; kw...)
    ok, bad = _ezp_cmp(r, s; tag = "H1a")
    @test ok
    @test is.pn[1] == 60000 && all(st -> all(==(1), st[1:4]), ir.steps)
end

sel("H1b") && @testset "H1b resident gas, free steps, W empty [$BE]" begin
    r, ir, _ = ref(:b, nothing)
    s, is, _ = _ezp_run(Int[], nr)
    ok, bad = _ezp_cmp(r, s; tag = "H1b")
    @test ok
    @test all(st -> st[2] >= 2 && st[3] >= st[2] && st[4] >= 4, ir.steps) && all(==(0), ir.lws)
end

sel("H1c") && @testset "H1c resident gas, free steps + nested W [$BE]" begin
    kw = (; step_kw = (; wset = true))
    r, ir, _ = ref(:c, nothing; kw...)
    s, is, _ = _ezp_run(Int[], nr; kw...)
    ok, bad = _ezp_cmp(r, s; tag = "H1c")
    @test ok
    @test all(>=(1), ir.lws) && all(st -> st[2] >= 2 && st[4] >= 4, ir.steps)
    @info "H1c" lw = ir.lws sizes = ir.wsz
end

sel("H1d") && @testset "H1d all gas levels streamed + W [$BE]" begin
    kw = (; step_kw = (; wset = true))
    r, ir, _ = ref(:c, nothing; kw...)
    s, is, _ = _ezp_run(all3, nr; kw...)
    ok, bad = _ezp_cmp(r, s; tag = "H1d")
    @test ok
    @test all(>=(1), ir.lws) && manychunks(is)
end

sel("H1f") && @testset "H1f mixed residency [$BE]" begin
    kw = (; step_kw = (; wset = true))
    r, ir, _ = ref(:c, nothing; kw...)
    for streamed in ([3], [1, 2])
        s, is, _ = _ezp_run(streamed, nr; kw...)
        ok, bad = _ezp_cmp(r, s; tag = "H1f $streamed")
        @test ok
    end
end

# (h): W is a proper subset of the streamed store (l_w = 3, small steps: the production case; in (c)-(f) l_w = 1 and W holds every particle).  The particles outside W move with the root step in the store.
sel("H1h") && @testset "H1h W smaller than the store (l_w = 3) [$BE]" begin
    kw = (; step_kw = (; wset = true, lw_force = 3), dlna = 0.02)
    r, ir, _ = ref(:h, nothing; kw...)
    @test all(0 < n < 60000 for v in values(ir.wsz) for n in v) && !isempty(ir.wsz)
    for streamed in (Int[], all3)
        s, is, _ = _ezp_run(streamed, nr; kw...)
        ok, bad = _ezp_cmp(r, s; tag = "H1h $streamed")
        @info "H1h" streamed sizes = (ir.wsz, is.wsz) steps = ir.steps
        @test ok && ir.wsz == is.wsz
    end
    # + the rebuild inside the step at l_w = 2 (production layout, own reference): a wider particle cloud (level 2 does not hold all of it); no root regrid (nstep starts at 1), so that every change of the
    # mesh is made inside a step.  Level 3 does not exist at the start: it is created inside the first step (resident, as in the driver before stream_new_levels!).
    _, share, env = _EZP_LAYOUTS[3]; fr = Tuple(p for p in env if first(p) in ("BAM_FRESH_PGHOST", "BAM_FRESH_NEWS"))
    mk = (; k...) -> _ezs_make(; sig = 0.035, k...)
    pre = g -> (_ezp_pol(g); g.hz.regrid_every = 10^6; g.hz.nstep = 1)
    kw = (; mk, pre, step_kw = (; wset = true, lw_force = 2), dlna = 0.04)
    withenv("BAM_EZS_DTH" => "0.6") do
        rr, irr, _ = withenv(() -> _ezs_run(Int[], nr; kw...), fr..., "BAM_STREAM_PACKPARENT" => "0")
        @test all(0 < n < 60000 for v in values(irr.wsz) for n in v) && irr.nchg > 0 && irr.nlive[4] == 0 && irr.nlive_end[4] > 0
        share0 = BA._ST_SHARE[]; BA._ST_SHARE[] = share
        try
            for (streamed, ctl) in ((Int[], :none), ([1, 2], :none), ([1, 2], :slot))
                BA._EWP_CTL[] = ctl; empty!(BA._EWP_STAT)
                s, is, _ = withenv(() -> _ezp_run(streamed, nr; kw...), env...)
                ok, bad = _ezp_cmp(rr, s; tag = "H1h rebuild $streamed $ctl")
                @info "H1h rebuild" streamed ctl sizes = (irr.wsz, is.wsz) blocks_changed = (irr.nblk, is.nblk) nlive_end = is.nlive_end stats = copy(BA._EWP_STAT)
                @test ctl === :none ? (ok && is.nblk == irr.nblk) : !ok                     # control: write-back by slot instead of original id
                isempty(streamed) || @test get(BA._EWP_STAT, :perm_v, 0) >= nr              # the store was permuted at every velocity write-back
            end
        finally
            BA._EWP_CTL[] = :none; BA._ST_SHARE[] = share0
        end
    end
end

# (i): with the adaptive regrid trigger the rebuilds inside the step use the root regrid's build margin (production: 0.25); control = the bare policy, which removes the margin blocks again.
sel("H1i") && @testset "H1i build margin of the rebuilds inside the step [$BE]" begin
    pre = g -> (_ezp_pol(g); BA.set_adaptive_regrid!(g; margin = 0.05, build_margin = 0.25, growth = 2.0, maxint = 16))
    kw = (; step_kw = (; wset = true, lw_force = 1), dlna = 0.04, pre, mk = (; k...) -> _ezs_make(; sig = 0.05, k...))
    rem = Dict{Symbol,Any}()
    try
        for ctl in (:none, :barepol)
            BA._EWP_CTL[] = ctl; r = Ref{Any}(nothing)
            _, i, _ = _ezs_run(Int[], 1; kw..., post = g -> (r[] = (; calls = sum(v[1] for v in values(BA.EVOLVE_RGSTAT)), removed = sum(v[4] for v in values(BA.EVOLVE_RGSTAT)), nlive = [length(l.live) for l in g.hier.levels])))
            rem[ctl] = r[]
        end
    finally
        BA._EWP_CTL[] = :none
    end
    @info "H1i" rem
    @test rem[:none].calls > 0 && rem[:barepol].removed > 0              # the control removes margin blocks
    @test rem[:none].removed < rem[:barepol].removed && sum(rem[:none].nlive) > sum(rem[:barepol].nlive)
end

# (e): the rebuild inside the step; the references of a layout have the same two fresh options (they change the resident result too: G1d)
fresh(env) = Tuple(p for p in env if first(p) in ("BAM_FRESH_PGHOST", "BAM_FRESH_NEWS"))
_ezp_pre(g) = _ezp_pol(g)
if sel("H1e") || sel("H2") || sel("H3") || sel("H4")
    erefs = Dict{Any,Any}()
    for (_, _, env) in _EZP_LAYOUTS
        haskey(erefs, fresh(env)) || (erefs[fresh(env)] = withenv(() -> _ezs_run(Int[], nr; step_kw = (; wset = true), pre = _ezp_pre), fresh(env)..., "BAM_STREAM_PACKPARENT" => "0"))
    end
    erun(name, share, env; kw...) = begin
        share0 = BA._ST_SHARE[]; BA._ST_SHARE[] = share
        try; withenv(() -> _ezp_run(all3, nr; step_kw = (; wset = true), pre = _ezp_pre, kw...), env...); finally BA._ST_SHARE[] = share0; end
    end
    seg = first(_EZP_LAYOUTS)
    sel("H1e") && @testset "H1e rebuild inside the step, all levels streamed: $(name)" for (name, share, env) in _EZP_LAYOUTS
        empty!(BA._EWP_STAT)
        r, ir, _ = erefs[fresh(env)]
        s, is, _ = erun(name, share, env)
        ok, bad = _ezp_cmp(r, s; tag = "H1e $name")
        @test ok
        @info "H1e" layout = name regrid_calls_changed = (ir.nchg, is.nchg) blocks_changed = (ir.nblk, is.nblk) lw = ir.lws stats = copy(BA._EWP_STAT)
        @test ir.nchg > 0 && is.nchg > 0 && ir.nblk > 0 && all(>=(1), ir.lws) && manychunks(is)
    end
    if sel("H2")
        @testset "H2 the store order changes between the W copy and the write-backs [$(name)]" for (name, share, env) in _EZP_LAYOUTS
            r, ir, _ = erefs[fresh(env)]
            empty!(BA._EWP_STAT)
            s, is, _ = erun(name, share, env)
            st = copy(BA._EWP_STAT)
            @info "H2 natural" layout = name stats = st
            @test s isa Dict && _ezp_cmp(r, s; tag = "H2 $name")[1]
            @test get(st, :perm_x, 0) >= nr && get(st, :perm_v, 0) >= nr                    # the store is permuted (original ids != slots) at both write-backs of every step
            @test get(st, :resort_x, 0) + get(st, :resort_v, 0) >= 1                         # and was re-sorted between the copy and a write-back
            # forced re-sort before each write-back (test hook): bitwise too, and counted
            empty!(BA._EWP_STAT); BA._EWP_RESORT[] = true
            local s2
            try; s2, _, _ = erun(name, share, env); finally BA._EWP_RESORT[] = false; end
            st2 = copy(BA._EWP_STAT)
            @test _ezp_cmp(r, s2; tag = "H2 forced $name")[1]
            @test get(st2, :resort_x, 0) >= nr && get(st2, :resort_v, 0) >= nr
        end
    end
    if sel("H3")
        @testset "H3 negative controls: each must make the case differ [seg layout]" begin
            name, share, env = seg
            r, ir, _ = erefs[fresh(env)]
            for ctl in (:slot, :noflush, :nov)
                kw = ctl === :noflush ? (; lw_force = 1) : (;)
                rr = ctl === :noflush ? withenv(() -> _ezs_run(Int[], nr; step_kw = (; wset = true, lw_force = 1), pre = _ezp_pre), fresh(env)..., "BAM_STREAM_PACKPARENT" => "0") : (r, ir, nothing)
                BA._EWP_CTL[] = ctl
                local s, is
                try
                    share0 = BA._ST_SHARE[]; BA._ST_SHARE[] = share
                    try; s, is, _ = withenv(() -> _ezp_run(all3, nr; step_kw = (; wset = true, kw...), pre = _ezp_pre), env...); finally BA._ST_SHARE[] = share0; end
                finally
                    BA._EWP_CTL[] = :none
                end
                ok, bad = _ezp_cmp(rr[1], s; tag = "control $ctl")
                sizes_differ = rr[2].wsz != is.wsz
                @info "H3 control $ctl" differs_state = !ok differs_sizes = sizes_differ ref_sizes = rr[2].wsz ctl_sizes = is.wsz
                @test !ok
            end
            # margin from the last tile only: the whole-set test above takes every particle (W = N_R), so the margin cannot show; tested on the selected set (|W|, ids) of one small step with l_w = 3
            sets = Dict{Symbol,Any}()
            for ctl in (:none, :lastmargin)
                BA._EWP_CTL[] = ctl
                try
                    _, _, gg = _ezp_run(Int[], 1; step_kw = (; wset = true, lw_force = 3), dlna = 0.02, post = g -> (w = BA._WSET[g.hz]; b = w.bufs[1]; sets[ctl] = (n = b.n, ids = sort(Array(view(b.idx, 1:b.n))), m = w.stats[:margin_max])))
                finally
                    BA._EWP_CTL[] = :none
                end
            end
            @info "H3 control lastmargin (selected set, l_w = 3, one small step)" W_ref = sets[:none].n W_ctl = sets[:lastmargin].n margin_ref = sets[:none].m margin_ctl = sets[:lastmargin].m
            @test sets[:none].m != sets[:lastmargin].m && (sets[:none].n != sets[:lastmargin].n || sets[:none].ids != sets[:lastmargin].ids)
        end
    end
    if sel("H4")
        @testset "H4 device memory of the particle class [$BE]" begin
            name, share, env = seg
            share0 = BA._ST_SHARE[]; BA._ST_SHARE[] = share
            local gs
            try; _, _, gs = withenv(() -> _ezp_run(all3, nr; step_kw = (; wset = true, lw_force = 3), dlna = 0.02, pre = _ezp_pre), env...); finally BA._ST_SHARE[] = share0; end
            hz = gs.hz; ps = BA._PSTREAM[hz]; w = BA._WSET[hz]; NR = ps.main.n
            bytes(a) = length(a) * sizeof(eltype(a))
            tilearrs = [b for set in ps.bufs for b in values(set)]
            @test all(b -> length(b) == ps.tile, tilearrs)                                  # K tile slot sets
            @test length(ps.bufs) == ps.K
            scr = collect(values(pairs(w.scr)))
            bufarrs = [(l, a) for (l, b) in enumerate(w.bufs) if b.a !== nothing for a in vcat(collect(values(pairs(b.a))), [b.idx])]
            # no device array of N_R entries in the PStream or the WSet except the P_l buffers
            others = vcat(tilearrs, [ps.tmax, ps.gpart], [x for x in ps.rhog if x isa AbstractArray], scr)
            @test all(a -> length(a) < NR, others)
            # total: K tiles + the P_l buffers (cap, with idx) + the scratch of max(tile, largest set)
            cap_sum = sum(b.cap for b in w.bufs if b.a !== nothing; init = 0)
            per_set = sum(sizeof(eltype(a)) for a in values(pairs(w.bufs[1].a))) + sizeof(Int32)
            bound = sum(bytes, tilearrs) + cap_sum * per_set + w.scap * sum(sizeof(eltype(a)) for a in scr)
            actual = sum(bytes, tilearrs) + sum(bytes(a) for (_, a) in bufarrs; init = 0) + sum(bytes, scr)
            @info "H4 device bytes of the particle class" tiles = sum(bytes, tilearrs) sets = sum(bytes(a) for (_, a) in bufarrs; init = 0) scratch = sum(bytes, scr) caps = [b.cap for b in w.bufs] scap = w.scap NR tile = ps.tile
            @test actual <= bound
            @test w.scap <= ceil(Int, max(ps.tile, maximum(b.cap for b in w.bufs if b.a !== nothing)) * 1.125) + 16           # scratch = one tile, or the largest set where the DMState needs it
            @test sum(bytes, tilearrs) + sum(bytes(a) for (_, a) in bufarrs; init = 0) + sum(bytes, scr) < 40 * NR * 4              # (far below O(N_R) per field: reported above)
        end
    end
end
end
