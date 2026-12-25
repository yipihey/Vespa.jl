# evolve_regrid.jl — M21 S2: every level rebuilds all finer levels (refine AND derefine) at the start of each of its own steps ("EvolveLevel").
#
# `set_evolve!(hier; regrid = (hier, l, th) -> evolve_rebuild!(hier, l, pol; ...))` installs the rebuild; `advance_level_w!` calls it at the entry of the
# step of level `l`, before the level's own step.  At that instant every level > l is SYNCHRONISED with l: the children's loop of the previous step of l ended with
# `restrict_level!` + `reflux_apply!`, so (i) every flux register of an interface l <-> l+1 .. is empty (applied and re-captured only inside the coming step),
# (ii) the parents' covered cells hold the restriction of the fine data, hence a removed block loses nothing (conservative derefinement) and a new block is the
# conservative limited-linear prolongation of its parent (`_prolong_news!`).  The flux registers between l-1 and l (partly filled while l runs its substeps of the
# parent step) belong to levels <= l and are never touched: blocks of level l itself are not changed by its own rebuild.
#
# Criterion (the same flags as the root regrid, `regrid!` with `lmin = l`): flags of levels l..ltop rebuild levels l+1..Ltarget coarse -> fine (flag, dilate, project,
# nest, derefine = blocks that are not wanted any more are freed).  Particles: the S2 stage keeps dark matter on its root-step positions, so the DM-driven levels
# (pol.dm_criterion: levels <= particle depth `_plmax_default`, whose flags are DM deposits) keep their root-step topology between root regrids — the closure of the
# caller runs the full root regrid (with particles) at l = 0 only; for l >= 1 the levels <= plmax+1 are neither refined nor derefined and the gas criteria (Jeans, gas
# density) act on the deeper levels with the DM-replace-mode rule of `grow_level!` (no gas density term beyond the particle depth).
const EVOLVE_RGSTAT = Dict{Int,Vector{Float64}}()   # stepping level l => [calls, calls that changed blocks, blocks added, blocks removed, seconds, wants deferred (parent coverage), calls skipped by the memo]
# Memo of the last rebuild that found NOTHING to change: (lowest level it examined, `hier.nstep`, criterion inputs).  A later rebuild that examines a subset of those levels (lmin' >= lmin)
# with the SAME criterion inputs and no level >= lmin' having stepped since (nstep unchanged: the state is bitwise the same) would flag the same cells and change nothing, so it is skipped
# (this is what makes the rebuilds of the levels that share a time with their parent cheap: only a streamed level's flag sweep costs real time).  Any rebuild that changes a block drops it.
const _EV_CLEAN = IdDict{Any,Any}()
const EVOLVE_CHECK_REG = Ref(false)   # test hook: assert that every resident flux register of the levels to be rebuilt is empty (zero) at the rebuild, i.e. no partly filled register is lost
const EVOLVE_CHG_LEVEL = Dict{Int,Vector{Float64}}()   # TARGET level (the level whose blocks changed) => [blocks added, blocks removed, wants deferred (parent coverage)], summed over all rebuilds since the reset
reset_evolve_regrid_stats!() = (empty!(EVOLVE_RGSTAT); empty!(EVOLVE_CHG_LEVEL); empty!(_EV_CLEAN); nothing)

"""
    evolve_rebuild!(hier, l, pol; jeans_coef = 0.0, jeans_efix = 0.0, root = (;)) -> Bool

Rebuild levels `> l` from the current state of the (synchronised) hierarchy.  `root` = extra `regrid!` keywords (particles, static selections, ...) used only at
`l == 0` (the root step, which is the legacy regrid with `compact = false`).  `th` = the (θ0, θ1) of the level-`l` step (the fraction of its parent's step; the ghost refresh of BAM_FRESH_PGHOST reads the parent at θ0).  `jeans_coef` may be a number or a function `hier -> number`.  Returns whether any block
was added or removed.  Never compacts (slots stay put: the streamed layouts restream only the changed chunks).
"""
function evolve_rebuild!(hier::AMRHierarchy, l::Int, pol::BlockRefinementPolicy; jeans_coef = 0.0, jeans_efix = 0.0, root::NamedTuple = (;), th::NTuple{2,Float32} = (0.0f0, 0.0f0), memo::Bool = true, dm = nothing)
    # M21 S3b (D11 of S3b-1 scope): `dm = (; parts, mass_code)` (parts at the time of the step, `dm_parts_at`) makes the DM-driven levels follow the particles at every level step
    dm === nothing || (memo = false)          # (particles move without any level >= lmin stepping: the memo's `nstep` key does not see it)
    Ltarget = min(pol.lmax, hier.Lcap)
    lmin = l
    if dm === nothing && l >= 1 && pol.dm_criterion
        lmin = max(l, _plmax_default(hier) + 1)       # DM-driven levels: root-step topology (see the header)
    end
    lmin + 1 <= Ltarget || return false
    (lmin >= length(hier.levels) || isempty(hier.levels[lmin + 1].live)) && return false
    jc = jeans_coef isa Function ? Float64(jeans_coef(hier)) : Float64(jeans_coef)
    t0 = time()
    key = (jc, Float64(jeans_efix), objectid(pol), !isempty(root))
    if memo
        rec = get(_EV_CLEAN, hier, nothing)
        if rec !== nothing && rec.lmin <= lmin && rec.key == key && length(hier.nstep) == length(rec.nstep) && all(i -> hier.nstep[i] == rec.nstep[i], lmin + 1:length(hier.nstep))
            st = get!(() -> zeros(7), EVOLVE_RGSTAT, l); st[7] += 1; st[1] += 1
            return false
        end
    end
    dmrep = l >= 1 && pol.dm_criterion && pol.dm_thresh == 0 && !DEEP_GAS_TERM[]
    kw = l == 0 ? merge((; jeans_coef = jc, jeans_efix = Float64(jeans_efix)), root) : (; jeans_coef = jc, jeans_efix = Float64(jeans_efix), gas_off = dmrep)
    dm === nothing || (kw = merge(kw, (; parts = dm.parts, mass_code = dm.mass_code)))
    if EVOLVE_CHECK_REG[]
        for lv in lmin + 1:length(hier.levels)-1
            lev_ = hier.levels[lv + 1]
            (isempty(lev_.live) || _isstreamed(lev_) || !haskey(lev_.tabs, :cfreg)) && continue
            any(!iszero, Array(_tabf(lev_, :cfreg))) && error("EvolveLevel: the flux register of level $lv is partly filled at the rebuild of levels > $lmin (the levels are not synchronised with level $l)")
        end
    end
    for lv in lmin:length(hier.levels)-1                  # a streamed level needs the slot-stable layout: compaction would migrate every block at every level step
        (_isstreamed(hier.levels[lv + 1]) && !haskey(hier.levels[lv + 1].tabs, :seg)) &&
            error("EvolveLevel: streamed level $lv has no slot-stable layout (BAM_STREAM_SEG=1): the per-level rebuild does not compact, and compaction would restream every block at every level step")
    end
    lev_l = hier.levels[lmin + 1]
    reg0 = (EVOLVE_CHECK_REG[] && haskey(lev_l.tabs, :cfreg)) ? copy(Array(_tabf(lev_l, :cfreg))) : nothing      # the register between lmin-1 and lmin is partly filled: it must come out untouched
    nlive0 = [length(lv.live) for lv in hier.levels]
    try
        regrid!(hier, pol; compact = false, lmin, evolve = true, th0 = th[1], kw...)
    catch e
        println("EVOLVE REBUILD FAILED at the entry of a level-$l step (levels > $lmin rebuilt): live blocks before ", nlive0, " | streamed ", [_isstreamed(lv) for lv in hier.levels], " | live after ", [length(lv.live) for lv in hier.levels], " | wants deferred ", copy(REGRID_DEFER), " | changed ", copy(REGRID_CHG)); flush(stdout)
        rethrow()
    end
    reg0 === nothing || (haskey(lev_l.tabs, :cfreg) && Array(_tabf(lev_l, :cfreg)) == reg0) ||
        error("EvolveLevel: the partly filled flux register of level $lmin was lost or changed by the rebuild of the levels > $lmin")
    ch = LAST_REGRID_CHANGED[]
    ch ? delete!(_EV_CLEAN, hier) : (_EV_CLEAN[hier] = (; lmin, key, nstep = copy(hier.nstep)))
    st = get!(() -> zeros(7), EVOLVE_RGSTAT, l)
    st[1] += 1; st[5] += time() - t0
    if get(ENV, "BAM_EVOLVE_VERBOSE", "0") == "1"
        println("EVOLVE rebuild at the entry of a level-$l step (lmin $lmin, nstep $(Int.(hier.nstep[1:min(end, 3)])) ...): ", round(time() - t0; digits = 2), " s, changed=", ch, " +", sum((a for (_, (a, r)) in REGRID_CHG); init = 0), " -", sum((r for (_, (a, r)) in REGRID_CHG); init = 0), " deferred ", sum(values(REGRID_DEFER); init = 0), " by level ", join(("L$k:+$a-$r" for (k, (a, r)) in sort!(collect(REGRID_CHG)) if a + r > 0), " ")); flush(stdout)
    end
    if ch
        st[2] += 1
        for (_, (a, r)) in REGRID_CHG; st[3] += a; st[4] += r; end
        for (lc, (a, r)) in REGRID_CHG; v = get!(() -> zeros(3), EVOLVE_CHG_LEVEL, lc); v[1] += a; v[2] += r; end
    end
    for (lc, d) in REGRID_DEFER; v = get!(() -> zeros(3), EVOLVE_CHG_LEVEL, lc); v[3] += d; end
    st[6] += sum(values(REGRID_DEFER); init = 0)
    return ch
end
