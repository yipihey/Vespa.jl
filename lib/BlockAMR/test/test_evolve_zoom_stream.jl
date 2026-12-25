# test_evolve_zoom_stream.jl — M21 S3b-2c-1: streamed gas levels under a root step of the two-fluid zoom (`gaszoom_evolve_step!`, SPEC.md Amendment 10).  CPU, root 32^3, 3 levels, tiny chunks.
#   G1  streamed == resident BITWISE (every live block: D S1 S2 S3 Tau Ge species phi dm; every particle; the frame state; the root potential) after >= 3 root steps:
#       (a) one step per level, W empty; (b) free steps, W empty; (c) free steps with the nested working set; (d) = (c) with the rebuild inside the step; (e) mixed residency
#       (coarse resident / fine streamed, coarse streamed / fine resident); (f) = (c) with chemistry.
#   G2  negative controls, each must make G1(c) differ: kick factor 0.1 % too large; no frame kick; the end-of-step potential of a streamed parent in the DM gather.
# BAM_EZS_SEL selects tests (default all: G0 G1a G1b G1c G1d G1e G1f G2); BAM_EZS_NR = number of root steps (default 3).  1 thread (bitwise).
const BA = BlockAMR
if !@isdefined(_ez_make)
    let t = readlines(joinpath(@__DIR__, "test_evolve_zoom.jl")); i = findfirst(startswith("for BE in BACKENDS"), t)
        include_string(Main, join(t[1:i-1], "\n"))
    end
end

_ezs_make(; kw...) = _ez_make(; attach = true, giso = -0.05f0, e = 1.0e-4, nl = 3, nreg = 6, vamp = 1e-2, n = 60_000, sig = 0.02, kw...)

# levels in rank order (the executor streams Morton-compacted levels: both runs do it); `streamed` = the levels to stream; `chunk` blocks per chunk
function _ezs_build(streamed; chunk = 2, K = 2, mk = _ezs_make, pre = nothing)
    BA.set_memory_mode!(isempty(streamed) ? :device : :stream)
    g = mk()
    h = g.hier
    BA._ensure_all_tables!(h)
    for l in 1:length(h.levels)-1
        BA.compact_level!(h, l) && (BA.build_level_tables!(h, l); BA.build_cf_register!(h, l))
    end
    pre === nothing || pre(g)
    for l in streamed; BA.stream_level!(h, l; chunk_blocks = chunk, K, nresident = 0); end
    return g
end

# the state compared bitwise: actives of every pool of every level (live order), particles, frame, root potential
function _ezs_snap(g, streamed)
    h = g.hier
    for l in reverse(streamed); BA.stream_unconfigure!(h, l); end
    out = Dict{Any,Any}()
    hz = g.hz; d = BA.dynamic_frame_state(hz)
    for f in keys(hz.parts); out[(:p, f)] = Array(getfield(hz.parts, f)); end
    out[:ax] = Array(hz.ax); out[:ay] = Array(hz.ay); out[:az] = Array(hz.az)
    out[:Wq] = copy(hz.Wq); out[:xcq] = copy(hz.xcq); out[:pf] = copy(hz.pf); out[:Wqlog] = copy(hz.Wqlog); out[:Wlog] = copy(hz.Wlog); out[:a] = hz.a
    d === nothing || (out[:xd] = d.xd; out[:pd] = d.pd; out[:dg] = d.g)
    out[:top] = Array(hz.φ)
    for (il, lev) in enumerate(h.levels)
        isempty(lev.live) && continue
        nsp = lev.nsp
        for f in (:D, :S1, :S2, :S3, :Tau, :Ge, :phi, :dm, (Symbol("sp", q) for q in 1:nsp)...)
            a = startswith(String(f), "sp") ? Array(lev.sp[parse(Int, String(f)[3:end])]) : Array(getfield(lev, f))
            f === :dm && length(a) < length(lev.live) * lev.stride && continue
            act = eltype(a)[]
            for s in sort(collect(lev.live); by = s -> Tuple(Int.(lev.meta[s].origin)))      # block origin order (a rebuilt level's slot order differs between the layouts)
                b = (Int(s) - 1) * lev.stride
                for k in 0:lev.B-1, j in 0:lev.B-1, i in 0:lev.B-1
                    push!(act, a[b + ((k + lev.ng) * lev.nd + (j + lev.ng)) * lev.nd + (i + lev.ng) + 1])
                end
            end
            out[(il - 1, f)] = act
        end
    end
    out[:nstep] = copy(h.nstep)
    return out
end
_ezs_ndiff(a, b) = a isa AbstractArray ? (length(a) == length(b) ? count(i -> !isequal(a[i], b[i]), eachindex(a)) : typemax(Int)) : Int(!isequal(a, b))
function _ezs_cmp(ref, str; tag = "")
    keys(ref) == keys(str) || return (false, "key sets differ")
    bad = [(k, _ezs_ndiff(ref[k], str[k])) for k in keys(ref) if _ezs_ndiff(ref[k], str[k]) > 0]
    isempty(bad) || @info "G1 $tag: bitwise differences (key, number of differing entries)" bad = first(sort(bad; by = x -> -x[2]), 8) of = length(keys(ref))
    return (isempty(bad), bad)
end

# runs `nr` root steps; returns the snapshot and per-step data
function _ezs_run(streamed, nr; step_kw = (;), dlna = 0.16, mk = _ezs_make, pre = nothing, chunk = 2, K = 2, ctl = :none, post = nothing)
    BA._EZS_CTL[] = ctl
    try
        g = _ezs_build(streamed; chunk, K, mk, pre)
        h = g.hier
        info = (; chunks = [BA._isstreamed(h.levels[l + 1]) ? length(BA._stream(h.levels[l + 1]).chunks) : 0 for l in 1:length(h.levels)-1], nlive = [length(lv.live) for lv in h.levels])
        BA.reset_evolve_regrid_stats!(); empty!(BA.EVOLVE_CHG_LEVEL)
        steps = Vector{Vector{Int}}(); lws = Int[]
        a0 = 0.02
        for k in 1:nr
            n0 = copy(h.nstep)
            BA.gaszoom_evolve_step!(g, a0 * exp(dlna * k); step_kw...)
            push!(steps, Int.(h.nstep .- n0)[1:min(end, 4)])
            push!(lws, BA.wset_stats(g).lw)
        end
        post === nothing || post(g)
        nchg = sum((v[2] for v in values(BA.EVOLVE_RGSTAT)); init = 0.0); nblk = sum((v[1] + v[2] for v in values(BA.EVOLVE_CHG_LEVEL)); init = 0.0)
        wsz = BA.wset_stats(g).sizes
        return _ezs_snap(g, streamed), (; info..., steps, lws, nchg, nblk, wsz, nlive_end = [length(lv.live) for lv in h.levels]), g
    finally
        BA._EZS_CTL[] = :none
        BA.set_memory_mode!(:device)
    end
end

function _ezs_g1(tag, streamed, nr; kw...)
    ref, ir, _ = _ezs_run(Int[], nr; kw...)
    str, is, _ = _ezs_run(streamed, nr; kw...)
    @info "G1 $tag" streamed nsteps_per_root = ir.steps lw = ir.lws chunks = is.chunks nlive = is.nlive
    ok, bad = _ezs_cmp(ref, str; tag)
    return ok, ir, is
end

for BE in BACKENDS
BE === :cpu || continue
sel(n) = (s = get(ENV, "BAM_EZS_SEL", "all"); s == "all" || occursin(n, s))
det = Threads.nthreads() == 1
nr = parse(Int, get(ENV, "BAM_EZS_NR", "3"))
all3 = [1, 2, 3]
manychunks(i) = count(>=(3), i.chunks) >= 2                       # >= 2 levels with >= 3 chunks

sel("G0") && @testset "G0 host interpolation rounds as the device broadcast [$BE]" begin
    be = _ezs_make().hier.levels[2].be
    n = 200_000; a = Float32[sin(0.37f0 * i) for i in 1:n]; b = Float32[a[i] + 0.01f0 * cos(1.7f0 * i) for i in 1:n]
    dev(x) = (y = BA.KernelAbstractions.allocate(be, Float32, n); copyto!(y, x); y)
    A = dev(a); B = dev(b); D = dev(zeros(Float32, n)); h = zeros(Float32, n); fused = BA._st_dev_fma(be)
    for t in (0.0f0, 0.3f0, 0.5f0, 0.7123f0, 1.0f0)
        s = 1.0f0 - t; @. D = (1.0f0 - t) * A + t * B
        @test Array(D) == BA._st_host_lerp!(h, a, b, s, t, fused)
        t in (0.3f0, 0.7123f0) && @test Array(D) != BA._st_host_lerp!(h, a, b, s, t, !fused)       # the other form is distinguishable
    end
end

sel("G1a") && @testset "G1a one step per level, W empty: streamed == resident [$BE]" begin
    det || @info "G1: bitwise needs one thread"
    ok, ir, is = _ezs_g1("a", all3, nr; step_kw = (; one_step = true), dlna = 0.02)
    @test ok
    @test all(s -> all(==(1), s[1:4]), ir.steps) && all(>(0), ir.nlive[1:4])
    @test manychunks(is)
end

sel("G1b") && @testset "G1b free steps, W empty: streamed == resident [$BE]" begin
    ok, ir, is = _ezs_g1("b", all3, nr; step_kw = (;))
    @test ok
    @test all(s -> s[2] >= 2 && s[3] >= s[2] && s[4] >= 4, ir.steps)       # free steps; the finest level takes >= 4 own steps per root step
    @test all(==(0), ir.lws)
    @test manychunks(is)
end

sel("G3") && @testset "G3 MG record (D7): streamed == resident, cap hits are seen [$BE]" begin
    rec(streamed; kw...) = (BA.reset_bsmg_stats!(); _ezs_run(streamed, 1; kw...); (Dict(k => copy(v) for (k, v) in BA.MGREC), BA.bsmg_stats()))
    r, _ = rec(Int[]); s, _ = rec(all3)
    @test sort(collect(keys(s))) == all3 && all(l -> s[l][1] >= 1, all3)      # every streamed level is recorded
    @test r == s                                                              # solves, cap hits, residuals, cycles
    @test all(l -> s[l][2] == 0, all3)
    withenv("BAM_MGMAXCYC" => "1") do                                         # one cycle cannot reach the tolerance: the cap must be seen on both paths
        r1, _ = rec(Int[]); s1, st = rec(all3)
        @test r1 == s1 && sum(v[2] for v in values(s1)) > 0 && st[:capped] > 0
        @test_throws ErrorException rec(all3; step_kw = (; mgerror = true))
    end
end

sel("G1c") && @testset "G1c free steps with the nested working set: streamed == resident [$BE]" begin
    ok, ir, is = _ezs_g1("c", all3, nr; step_kw = (; wset = true))
    @test ok
    @test all(s -> s[2] >= 2 && s[3] >= s[2] && s[4] >= 4, ir.steps)
    @test all(>=(1), ir.lws)
    @test manychunks(is)
end

sel("G1e") && @testset "G1e mixed residency [$BE]" begin
    for streamed in [parse.(Int, split(x, ",")) for x in split(get(ENV, "BAM_EZS_E", "2,3;3;1;1,2"), ";")]
        ok, ir, is = _ezs_g1("e $streamed", streamed, nr; step_kw = (; wset = true))
        @test ok
        @test all(>=(1), ir.lws)
    end
end

# G1(d): the rebuild inside the step (policy on; streamed levels need the slot-stable layout: BAM_STREAM_SEG=1)
# the slot-stable layout alone, and with the production options (the "production" set of test_evolve_regrid.jl)
_EZS_LAYOUTS = (("seg", false, ("BAM_STREAM_SEG" => "1", "BAM_STREAM_PACKPARENT" => "0", "BAM_FRESH_PGHOST" => "0", "BAM_FRESH_NEWS" => "0")),
                ("production", false, ("BAM_STREAM_SEG" => "1", "BAM_STREAM_PACKPARENT" => "1", "BAM_FRESH_PGHOST" => "1", "BAM_FRESH_NEWS" => "1", "BAM_STREAM_INCR" => "1")),
                ("production, shared pool", true, ("BAM_STREAM_SEG" => "1", "BAM_STREAM_PACKPARENT" => "1", "BAM_FRESH_PGHOST" => "1", "BAM_FRESH_NEWS" => "1", "BAM_STREAM_INCR" => "1")))
_ezs_pol(g) = (g.hz.policy = BA.BlockRefinementPolicy(; dthresh = parse(Float64, get(ENV, "BAM_EZS_DTH", "1.5")), nbuf = 2, every = 2, lmax = 3, dm_criterion = true); nothing)
sel("G1d") && @testset "G1d free steps + working set + rebuild inside the step: streamed == resident [$BE]" begin
    # BAM_FRESH_PGHOST / BAM_FRESH_NEWS change the RESULT of a rebuild (which parent ghosts the new blocks read), resident runs included: the resident reference of a layout has the same two
    # values.  The references of the two schemes must differ (otherwise the options do nothing here and the production sets test nothing beyond "seg").
    fresh(env) = Tuple(p for p in env if first(p) in ("BAM_FRESH_PGHOST", "BAM_FRESH_NEWS"))
    refs = Dict{Any,Any}()
    for (_, _, env) in _EZS_LAYOUTS
        haskey(refs, fresh(env)) || (refs[fresh(env)] = withenv(() -> _ezs_run(Int[], nr; step_kw = (; wset = true), pre = _ezs_pol), fresh(env)..., "BAM_STREAM_PACKPARENT" => "0"))
    end
    @test length(refs) == 2 && !_ezs_cmp((r[1] for r in values(refs))...; tag = "d reference fresh vs historical ghosts (must differ)")[1]
    @testset "$name" for (name, share, env) in _EZS_LAYOUTS
        ref, ir, _ = refs[fresh(env)]
        share0 = BA._ST_SHARE[]; BA._ST_SHARE[] = share                      # read once at load time
        str, is, _ = try; withenv(() -> _ezs_run(all3, nr; step_kw = (; wset = true), pre = _ezs_pol), env...); finally BA._ST_SHARE[] = share0; end
        @info "G1 d" layout = name regrid_calls_changed = (ir.nchg, is.nchg) blocks_changed = (ir.nblk, is.nblk) lw = ir.lws nlive_end = (ir.nlive_end, is.nlive_end) chunks = is.chunks
        ok, bad = _ezs_cmp(ref, str; tag = "d $name")
        @test ok
        @test ir.nchg > 0 && is.nchg > 0 && ir.nblk > 0                      # the rebuild really changed blocks
        @test all(>=(1), ir.lws) && manychunks(is)
    end
end

# G1(g): the rebuild inside the step with a RESIDENT suffix (levels lr..finest resident, the coarser ones streamed), 3 and 4 levels, production options
sel("G1g") && @testset "G1g rebuild inside the step, resident suffix: streamed == resident [$BE]" begin
    # BAM_EZS_GPP=0: unpacked streamed parents.  With packed ones the parent of a changed level is re-streamed too, which refreshes one more link of the ghost chain and hides a missing refresh on 4 levels
    env = (last(_EZS_LAYOUTS)[3]..., "BAM_STREAM_PACKPARENT" => get(ENV, "BAM_EZS_GPP", "1")); fr = Tuple(p for p in env if first(p) in ("BAM_FRESH_PGHOST", "BAM_FRESH_NEWS"))
    ms = parse.(Int, split(get(ENV, "BAM_EZS_GM", "5,4,3,2,1"), ","))
    # fixtures: "3" = 3 levels; "4a" = 4 levels, rebuilds at level-2 steps that add blocks on level 4 ONLY (the ghosts of level 3 must be refreshed through the refreshed ghosts of level 2);
    # "4b" = 4 levels, rebuilds that add blocks on levels 3 and 4 together
    FX = Dict("3" => (3, (;), 1.5, nr), "4a" => (4, (; nreg = 8, sig = 0.01), 1.5, 1), "4b" => (4, (; nreg = 8, sig = 0.015, mass = 0.1), 3.0, 1),
              # (the ghosts of the level that rebuilds are fresh anyway: a stale link needs two levels between it and the parent of the new blocks)
              "4c" => (4, (; nreg = 8, sig = 0.015, mass = 0.1), 2.0, 3),       # level-1 rebuilds that add blocks on level 4 only
              "5" => (5, (; nreg = 10, sig = 0.005), 1.5, 3))                   # level-1 and level-2 rebuilds that add blocks on level 5 only
    for fx in split(get(ENV, "BAM_EZS_GFX", "3,4a,4b,4c,5"), ",")
        nl, mkw, dth, nrg = FX[fx]
        mk = () -> _ezs_make(; nl, mkw...); pre = g -> (g.hz.policy = BA.BlockRefinementPolicy(; dthresh = dth, nbuf = 2, every = 2, lmax = nl, dm_criterion = true); nothing)
        dlna = get(Dict("4b" => 0.1, "4c" => 0.08, "5" => 0.04), fx, 0.16)
        ref, ir, _ = withenv(() -> _ezs_run(Int[], nrg; step_kw = (; wset = true), pre, mk, dlna), fr..., "BAM_STREAM_PACKPARENT" => "0")
        @test ir.nchg > 0 && ir.nblk > 0
        @test length(ir.nlive) == nl + 1 && all(>(0), ir.nlive)              # the finest level exists at the start (it is configured as streamed)
        for m in filter(<=(nl), ms), share in (false, true)
            share0 = BA._ST_SHARE[]; BA._ST_SHARE[] = share
            str, is, _ = try; withenv(() -> _ezs_run(collect(1:m), nrg; step_kw = (; wset = true), pre, mk, dlna), env...); finally BA._ST_SHARE[] = share0; end
            @info "G1 g" fx streamed = 1:m share changed = (ir.nchg, is.nchg) blocks = (ir.nblk, is.nblk) steps = is.steps nlive_end = (ir.nlive_end, is.nlive_end) lw = is.lws
            @testset "$fx streamed 1:$m share $share" begin
                @test _ezs_cmp(ref, str; tag = "g $fx streamed 1:$m share $share")[1]
                @test ir.nblk == is.nblk
            end
        end
    end
end

# G1(f): chemistry on (analytic H + H2), as G1(c)
_ezs_chem(g) = (g.chem = (; mode = :analytic_u16); nothing)
sel("G1f") && @testset "G1f free steps + working set + chemistry: streamed == resident [$BE]" begin
    withenv("BAM_TCMB_FLOOR" => "0") do
        ref, ir, _ = _ezs_run(Int[], nr; step_kw = (; wset = true), pre = _ezs_chem)
        str, is, _ = _ezs_run(all3, nr; step_kw = (; wset = true), pre = _ezs_chem)
        r0, _, _ = _ezs_run(Int[], nr; step_kw = (; wset = true))
        ok, bad = _ezs_cmp(ref, str; tag = "f")
        @test ok
        chemchg = [k for k in keys(ref) if k isa Tuple && k[2] in (:sp1, :sp2) && !isequal(ref[k], r0[k])]
        @info "G1 f" species_arrays_changed_by_chemistry = length(chemchg) lw = ir.lws chunks = is.chunks
        @test length(chemchg) >= 1                                           # chemistry really changed the state
        @test all(>=(1), ir.lws) && manychunks(is)
    end
end

sel("G2") && @testset "G2 negative controls: each must make G1(c) differ [$BE]" begin
    ref, ir, _ = _ezs_run(Int[], nr; step_kw = (; wset = true))
    for ctl in (:kplain, :noframe, :liveparent)
        str, is, _ = _ezs_run(all3, nr; step_kw = (; wset = true), ctl)      # (an exception is an error of the test, not a difference)
        ok, bad = _ezs_cmp(ref, str; tag = "control $ctl")
        @info "G2 control $ctl" differs = !ok
        @test !ok
    end
end
end
