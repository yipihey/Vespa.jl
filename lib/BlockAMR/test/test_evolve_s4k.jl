# test_evolve_s4k.jl — M21 S4 (SPEC.md Amendment 14) residency by suffix.  CPU, 1 thread (bitwise).
#   K1  suffix resident (levels 1..lr-1 streamed, lr..finest resident, `set_stream_born!(; lr)`) == all streamed == all resident, free steps + working set + rebuilds inside the step.
#   K2  a level moved to the host == no move: (a) at a root-step start (`stream_suffix_demote!`); (b) inside a step at that level's own rebuild (budget 0); (c) past the particle depth: everything moves; (d) the finest level is born on the host inside a step.
# BAM_EZ4K_SEL selects tests, BAM_EZ4K_FX the fixtures (default 3,4c).
const BA = BlockAMR
if !@isdefined(_ezs_make)
    let t = readlines(joinpath(@__DIR__, "test_evolve_zoom_stream.jl")); i = findfirst(startswith("for BE in BACKENDS"), t)
        include_string(Main, join(t[1:i-1], "\n"), joinpath(@__DIR__, "test_evolve_zoom_stream.jl"))
    end
end
const _EZ4K_FX = Dict("3" => (nl = 3, mk = (;), dth = 1.5, nr = 3, dlna = 0.16), "4c" => (nl = 4, mk = (; nreg = 8, sig = 0.015, mass = 0.1), dth = 2.0, nr = 3, dlna = 0.08),
    "4n" => (nl = 4, mk = (; nl = 3, nreg = 8, sig = 0.015, mass = 0.1), dth = 2.0, nr = 3, dlna = 0.08))      # level 4 does not exist at the start: the level cap goes from 3 to 4 at the first level-3 step of root step 2, so level 4 is born inside a step
const _EZ4K_FRESH = ("BAM_FRESH_PGHOST" => "1", "BAM_FRESH_NEWS" => "1")
const _EZ4K_ENV = ("BAM_STREAM_SEG" => "1", "BAM_STREAM_PACKPARENT" => "1", _EZ4K_FRESH..., "BAM_STREAM_INCR" => "1")

# lr = first resident level (0 = all resident, no streaming); before(g, k) runs at the start of root step k
# ldm = particle depth (levels beyond it get their DM density by injection)
function _ez4k_run(fx, lr; budget = Inf, ldm = _EZ4K_FX[fx].nl, before = (g, k) -> nothing)
    F = _EZ4K_FX[fx]; streamed = collect(1:min(lr - 1, F.nl)); on = lr > 0
    pre = g -> (g.hz.policy = BA.BlockRefinementPolicy(; dthresh = F.dth, nbuf = 2, every = 2, lmax = F.nl, dm_criterion = true); g.hz.amr_levels = F.nl; g.hz.ldm = ldm; nothing)
    withenv((ldm < F.nl ? ("BAM_PLMAX" => string(ldm),) : ())..., (on ? _EZ4K_ENV : (_EZ4K_FRESH..., "BAM_STREAM_PACKPARENT" => "0"))...) do
        try
            g = _ezs_build(filter(<=(get(F.mk, :nl, F.nl)), streamed); mk = () -> _ezs_make(; nl = F.nl, F.mk...), pre)
            h = g.hier
            on && (BA.set_memory_mode!(:stream); BA.set_stream_born!(; budget, chunk_blocks = 2, K = 2, forced = streamed, lr))
            BA.reset_evolve_regrid_stats!(); empty!(BA.EVOLVE_CHG_LEVEL)
            res = Vector{Vector{Int}}(); lws = Int[]; capup = Ref((-1, -1)); hascap = h.Lcap < F.nl
            for k in 1:F.nr
                before(g, k)
                k == 2 && h.Lcap < F.nl && (BA.EV_HOOK[] = (hh, l, tag, _) -> (l == F.nl - 1 && tag === :enter && hh.Lcap < F.nl && (hh.Lcap = F.nl; capup[] = (length(res), h.nstep[1])); nothing))
                BA.gaszoom_evolve_step!(g, 0.02 * exp(F.dlna * k); wset = true)
                push!(res, [l for l in 1:length(h.levels)-1 if BA._isstreamed(h.levels[l + 1])]); push!(lws, BA.wset_stats(g).lw)
            end
            c = BA.STREAM_BORN[]
            info = (; streamed = res, lws, nblk = sum((v[1] + v[2] for v in values(BA.EVOLVE_CHG_LEVEL)); init = 0.0), nlive = [length(l.live) for l in h.levels],
                      lr = c === nothing ? 0 : c.lr, pending = c !== nothing && c.pending, migrated = c === nothing ? 0 : c.stats[:migrated], born = c === nothing ? 0 : c.stats[:born], capup = capup[])
            hascap && @assert(capup[][1] == 1 && length(h.levels) == F.nl + 1 && !isempty(h.levels[end].live), "fixture: level $(F.nl) was not born after the cap was raised (capup = $(capup[]))")
            BA.clear_stream_born!()
            return _ezs_snap(g, last(res)), info
        finally
            BA.EV_HOOK[] = nothing; BA.clear_stream_born!(); BA.set_memory_mode!(:device)
        end
    end
end

let sel = n -> (s = get(ENV, "BAM_EZ4K_SEL", "all"); s == "all" || occursin(n, s))
for fx in split(get(ENV, "BAM_EZ4K_FX", "3,4c"), ",")
    nl = _EZ4K_FX[fx].nl
    ref, ir = _ez4k_run(fx, 0)
    @info "S4 reference (all resident)" fx ir
    @test ir.nblk > 0 && all(>=(1), ir.lws)
    chk(tag, s, i) = (@info "S4 $tag" fx i; @test _ezs_cmp(ref, s; tag = "$tag fx $fx")[1]; @test i.nblk == ir.nblk)
    sel("K1") && @testset "K1 fx $fx first resident level $lr" for lr in 1:nl+1
        s, i = _ez4k_run(fx, lr)
        chk("K1 lr=$lr", s, i)
        @test all(==(collect(1:lr-1)), i.streamed) && i.migrated == 0 && !i.pending
    end
    sel("K2a") && @testset "K2a fx $fx: level $lr moved at the start of root step 2" for lr in 1:nl
        s, i = _ez4k_run(fx, lr; before = (g, k) -> k == 2 && @test(BA.stream_suffix_demote!(g.hier, lr + 1) == [lr]))
        chk("K2a lr=$lr", s, i)
        @test i.streamed[1] == collect(1:lr-1) && all(==(collect(1:lr)), i.streamed[2:end]) && i.lr == lr + 1
    end
    sel("K2b") && @testset "K2b fx $fx: budget 0, first resident level $lr" for lr in 1:nl
        s, i = _ez4k_run(fx, lr; budget = 0.0)
        chk("K2b lr=$lr", s, i)
        @test all(r -> r == collect(1:length(r)), i.streamed)               # the streamed set is always 1..m
        @test i.migrated > 0 || i.pending                                    # the budget was seen
    end
    # K3: levels beyond the particle depth `ldm`, first resident level lr: for lr > ldm + 1 a resident level gets its DM density through the window of its streamed parent, whose own density is injected from streamed levels
    # K6s: slim pools (BAM_SLIM=1, as in production: one shared O set).  A finest level that outgrows the shared set inside its parent's step must not re-point the parent's O fields (its new state)
    sel("K6s") && @testset "K6s fx $fx slim pools, first resident level $lr" for lr in 0:nl+1
        BA.slim_pools!(true); empty!(BA._SHARED_O); BA.SLIM_REGROWN[] = 0
        try
            s, i = _ez4k_run(fx, lr)
            chk("K6s lr=$lr", s, i)
            @info "K6s shared set replaced while a level was mid-step" fx lr BA.SLIM_REGROWN[]
        finally
            BA.slim_pools!(false); empty!(BA._SHARED_O)
        end
    end
    # K6g: the shared O set is replaced (one more slot) at every entry of the finest level, i.e. while its parents hold their new state in the O fields; `old` re-points them as the code before the fix did
    (sel("K6g") && fx != "4n") && @testset "K6g fx $fx slim pools, shared set replaced inside a step, first resident level $lr" for lr in 0:nl+1
        grow(old) = (g, k) -> (BA.EV_HOOK[] = (hh, l, tag, _) -> begin
            so = get(BA._SHARED_O, hh.be, nothing)
            (l == nl && tag === :enter && so !== nothing && !isempty(so.gas)) || return nothing
            lev = hh.levels[l + 1]
            BA._slim_ensure!(so, lev, length(so.gas[1]) + lev.stride)
            old && for w in so.levs; w.value === nothing || BA._slim_point!(w.value, so); end
            return nothing
        end; nothing)
        try
            BA.slim_pools!(true); empty!(BA._SHARED_O); BA.SLIM_REGROWN[] = 0
            s, i = _ez4k_run(fx, lr; before = grow(false))
            n = BA.SLIM_REGROWN[]
            @info "K6g shared set replaced while a level was mid-step" fx lr n
            chk("K6g lr=$lr", s, i)
            if lr < nl                                                       # (level nl-1 is resident and slim: it is mid-step at every entry of level nl)
                @test n > 0
                empty!(BA._SHARED_O)
                @test_throws "lost its new state" _ez4k_run(fx, lr; before = grow(true))
            end
        finally
            BA.slim_pools!(false); empty!(BA._SHARED_O)
        end
    end
    sel("K3") && @testset "K3 fx $fx particle depth $ldm" for ldm in (haskey(ENV, "BAM_EZ4K_LDM") ? [parse(Int, ENV["BAM_EZ4K_LDM"])] : 1:nl-1)
        r3, i3 = _ez4k_run(fx, 0; ldm)
        @test i3.nblk > 0 && all(l -> 1 <= l <= ldm, i3.lws)
        for lr in 1:nl+1
            s, i = _ez4k_run(fx, lr; ldm)
            @info "S4 K3 ldm=$ldm lr=$lr" fx i
            @test _ezs_cmp(r3, s; tag = "K3 ldm=$ldm lr=$lr fx $fx")[1]
            @test i.nblk == i3.nblk
        end
    end
    (sel("K2d") && fx == "4n") && @testset "K2d fx $fx: level $nl born on the host inside a step" begin
        s, i = _ez4k_run(fx, nl + 1)
        chk("K2d", s, i)
        @test i.born == 1 && i.capup == ir.capup && first(i.streamed) == collect(1:nl-1) && last(i.streamed) == collect(1:nl)
    end
    sel("K2c") && @testset "K2c fx $fx: everything moved at root step 2" begin
        s, i = _ez4k_run(fx, 2; before = (g, k) -> k == 2 && @test(BA.stream_suffix_demote!(g.hier, nl + 1) == collect(2:nl)))
        chk("K2c", s, i)
        @test last(i.streamed) == collect(1:nl)
    end
end
end
