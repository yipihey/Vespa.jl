# test_layout_s0.jl — layout (a) stage S0: invariance / dead-store tests, NO allocator.
# (design: /zpool/nvme/data/tabel_scratch/njstream/m15/layout_a_design.md §4 "Stage 0", status: .../njstream/layout/STATUS.md)
#
# Question: is the computation BITWISE unchanged when
#   (1) the chunk cuts of a streamed level are arbitrary (variable chunk sizes, cuts at arbitrary Morton ranks,
#       re-drawn at every regrid)                         → test hook `BA._TEST_CUTS` in stream_level! (A-tests)
#   (2) the host slots of a level contain holes (NaN-poisoned) and the live blocks sit at scattered slots while
#       `lev.live` stays in global Morton order           → `ls_scatter!` (B-tests; resident levels, the reference executor)
#   (3) the "restricted" passes of the incremental design are dead stores: φ ghost refresh of dirty blocks only,
#       O := R of dirty blocks only, fresh parent-ghost exchange of the news' source blocks only
#                                                          → NaN-poison probes (C-tests)
# Needs the definitions of test_stream.jl / test_stream_parent.jl (`_st_hier`, `_st_run`, `_sp_regrid_run`); run through
# `layout/run_s0.jl` (which evaluates only the function definitions of those two files), or `BAM_LAYOUT_S0=1` in runtests.jl.
using Random
const BA = BlockAMR

# ── poison ──────────────────────────────────────────────────────────────────────────────────────────────────────────
_ls_poison(::Type{T}) where {T<:AbstractFloat} = T(NaN)
_ls_poison(::Type{UInt16}) = 0xffff

# ── variable chunk cuts (A) ───────────────────────────────────────────────────────────────────────────────────────────
function ls_cuts(seed::Integer, nb::Integer; sizes = (1, 2, 3, 5, 7, 9, 13))
    rng = Xoshiro(Int(seed) * 1000003 + Int(nb)); s = Int[1]
    while true
        nx = s[end] + rand(rng, sizes)
        nx > nb && break
        push!(s, nx)
    end
    return s
end
function ls_withcuts(f, seed; kw...)
    BA._TEST_CUTS[] = nb -> ls_cuts(seed, nb; kw...)
    try
        return f()
    finally
        BA._TEST_CUTS[] = nothing
    end
end

# ── host slots with holes (B): move level l's live blocks to scattered slots, NaN-poison every other slot ───────────────
# `lev.live` stays in global Morton order (= the rank order), so only the ADDRESS of a block changes.  The children's `parent`
# slots, the registries, the freelist (random order) and the tables are rebuilt; the next `regrid!` therefore also recycles
# the scattered holes for its news (`alloc_slot!` pops `freelist`) before `compact_level!` re-packs a changed level.
function ls_scatter!(hier, l::Int; seed::Integer, hole_frac::Real = 0.4)
    lev = hier.levels[l + 1]
    (BA._isstreamed(lev) || isempty(lev.live)) && return nothing
    n = length(lev.live); stride = lev.stride
    order = sort(lev.live; by = s -> BA._morton(lev.meta[s], lev.B))                 # rank → old slot
    capn = max(lev.cap, n + max(3, round(Int, hole_frac * n)))
    capn > lev.cap && BA._grow!(lev, capn)
    cap = lev.cap
    rng = Xoshiro(seed); perm = Int32.(randperm(rng, cap)[1:n])                       # rank → new slot
    function pslots!(A, st)
        isempty(A) && return
        old = Array(A); new = fill(_ls_poison(eltype(A)), length(A))
        for r in 1:n
            copyto!(new, (Int(perm[r]) - 1) * st + 1, old, (Int(order[r]) - 1) * st + 1, st)
        end
        copyto!(A, new)
    end
    for A in (BA.gasfields(lev)..., BA.gasfields_o(lev)..., lev.sp..., lev.spo..., lev.spr..., lev.phi, lev.rhs, lev.dm)
        pslots!(A, stride)
    end
    for A in (lev.Dsc, lev.Ssc, lev.Esc, lev.Gsc); pslots!(A, 1); end
    old2new = zeros(Int32, cap)
    for r in 1:n; old2new[order[r]] = perm[r]; end
    newmeta = [BA.BlockMeta() for _ in 1:cap]
    for r in 1:n; newmeta[perm[r]] = lev.meta[order[r]]; end
    lev.meta = newmeta
    lev.live = copy(perm)
    hole = setdiff(Int32(1):Int32(cap), perm); shuffle!(rng, hole); lev.freelist = hole
    empty!(lev.tilemap); empty!(lev.byorigin)
    for s in lev.live; BA._register!(lev, s); end
    BA.sync_live!(lev)
    if l + 2 <= length(hier.levels)
        clev = hier.levels[l + 2]
        for s in clev.live; clev.meta[s].parent = old2new[clev.meta[s].parent]; end
    end
    for k in (:stash, :phi0, 1, 2); st = pop!(BA.PFCACHE, (objectid(lev), k), nothing); st === nothing || BA._pf_free!(st); end
    BA.build_level_tables!(hier, l); BA.build_cf_register!(hier, l)
    if l + 2 <= length(hier.levels) && !isempty(hier.levels[l + 2].live)
        BA.build_level_tables!(hier, l + 1); BA.build_cf_register!(hier, l + 1)
    end
    return nothing
end
ls_scatter_all!(hier, seed) = (for l in 1:length(hier.levels)-1; ls_scatter!(hier, l; seed = seed + 17l); end; nothing)

# ── dirty sets (C) ───────────────────────────────────────────────────────────────────────────────────────────────────
_ls_origins(hier) = [Set{BA.Origin}(hier.levels[l].meta[s].origin for s in hier.levels[l].live) for l in eachindex(hier.levels)]
function _ls_n26(o::BA.Origin, B::Int, P::BA.Origin)
    out = BA.Origin[]
    for dz in -1:1, dy in -1:1, dx in -1:1
        d = (dx, dy, dz)
        push!(out, ntuple(a -> UInt128(mod(Int128(o[a]) + d[a] * B, Int128(P[a]))), 3))
    end
    return out
end
# per level: C = created ∪ removed origins; dirty = (C ∪ N26(C)) ∩ live ∪ {blocks whose parent origin ∈ C_parent ∪ N26(C_parent)}
function ls_dirty(hier, before)
    after = _ls_origins(hier); L = length(hier.levels)
    C = [symdiff(before[l], after[l]) for l in 1:L]
    near(l) = (S = Set{BA.Origin}(); lev = hier.levels[l]; for o in C[l], q in _ls_n26(o, lev.B, lev.P); push!(S, q); end; S)
    N = [near(l) for l in 1:L]
    dirty = [Set{BA.Origin}() for _ in 1:L]
    for l in 1:L
        lev = hier.levels[l]
        for s in lev.live
            m = lev.meta[s]
            hit = m.origin in N[l]
            if !hit && l >= 2
                pm = hier.levels[l - 1].meta[m.parent]
                hit = pm.origin in N[l - 1]
            end
            hit && push!(dirty[l], m.origin)
        end
    end
    return (; C, dirty, after)
end
# NaN-poison the ghost cells of the blocks of `lev` selected by `sel(slot)::Bool`, in array `A` (full frames, stride per slot)
function _ls_poison_ghosts!(A, lev, sel; rows = nothing)
    isempty(A) && return 0
    h = Array(A); pv = _ls_poison(eltype(A)); nd = lev.nd; ng = lev.ng; B = lev.B; cnt = 0
    for s in lev.live
        sel(s) || continue
        base = (Int(s) - 1) * lev.stride
        for k in 0:nd-1, j in 0:nd-1, i in 0:nd-1
            (ng <= i < ng + B && ng <= j < ng + B && ng <= k < ng + B) && continue
            h[base + (k * nd + j) * nd + i + 1] = pv; cnt += 1
        end
    end
    copyto!(A, h)
    return cnt
end
# `part` = :all (whole frame), :ghost, :active ; stale = nothing (poison) or Dict(origin => frame copy) (restore the pre-regrid frame)
function _ls_poison_frames!(A, lev, sel; part = :all, stale = nothing)
    isempty(A) && return 0
    h = Array(A); pv = _ls_poison(eltype(A)); cnt = 0; nd = lev.nd; ng = lev.ng; B = lev.B
    for s in lev.live
        sel(s) || continue
        o = lev.meta[s].origin
        stale !== nothing && !haskey(stale, o) && continue
        base = (Int(s) - 1) * lev.stride
        for k in 0:nd-1, j in 0:nd-1, i in 0:nd-1
            act = ng <= i < ng + B && ng <= j < ng + B && ng <= k < ng + B
            (part === :ghost && act) && continue
            (part === :active && !act) && continue
            idx = (k * nd + j) * nd + i + 1
            h[base + idx] = stale === nothing ? pv : stale[o][idx]; cnt += 1
        end
    end
    copyto!(A, h)
    return cnt
end
function ls_snap(lev, A)
    h = Array(A); out = Dict{BA.Origin,Vector{eltype(A)}}()
    for s in lev.live; out[lev.meta[s].origin] = h[(Int(s) - 1) * lev.stride + 1:Int(s) * lev.stride]; end
    return out
end

# a φ array of a level, resident or streamed (streamed levels keep φ with ghosts in the pinned host pool)
_ls_phi(lev) = BA._isstreamed(lev) ? BA._stream(lev).host[:phi] : lev.phi

# ── runner-level comparison ──────────────────────────────────────────────────────────────────────────────────────────
const _LS_SKIP = (:Do, :S1o, :S2o, :S3o, :Tauo, :Geo)
function ls_same(ref, str; skipO = false)
    bad = Any[]
    for k in keys(ref)
        k === :born_stats && continue
        k === :live && (ref[k] == str[k] || push!(bad, (k, :neq)); continue)
        (skipO && k isa Tuple && k[2] in _LS_SKIP) && continue
        ref[k] == str[k] || push!(bad, k)
    end
    return bad
end
function ls_report(tag, ref, str; kw...)
    bad = ls_same(ref, str; kw...)
    if !isempty(bad)
        info = Any[]
        for k in bad
            (k isa Tuple && k[2] === :neq) && (push!(info, (k, ref[k[1]], str[k[1]])); continue)      # :live (per-round block counts) differ
            k isa Tuple || (push!(info, (k, :nontuple)); continue)
            r = ref[k]; s = str[k]
            if r isa AbstractDict
                keys(r) == keys(s) ? push!(info, (k, maximum(o -> maximum(abs, r[o] .- s[o]), keys(r)))) : push!(info, (k, :keys))
            else
                push!(info, (k, maximum(abs, Float64.(r) .- Float64.(s); init = 0.0)))
            end
        end
        @info "LS NONINVARIANT $tag" info
    else
        @info "LS invariant $tag"
    end
    return isempty(bad)
end

const LS_ENVS = (
    base = ("BAM_FRESH_PGHOST" => "0", "BAM_PHI_OFFSET" => "0", "BAM_STREAM_PACKPARENT" => "0", "BAM_FRESH_NEWS" => "0"),
    full = ("BAM_FRESH_PGHOST" => "1", "BAM_PHI_OFFSET" => "1", "BAM_STREAM_PACKPARENT" => "1", "BAM_FRESH_NEWS" => "1"),
)

# ════════════════════════════════ A: variable chunk cuts, streamed ≡ resident (bitwise) ════════════════════════════════
function ls_testsets_A(BE)
    ch = (a_value = 1 / 21, density_units = 1e-24, length_units = 3.0e21, time_units = 3.0e15, mode = :analytic_u16)
    for (en, env) in pairs(LS_ENVS)
        withenv(env...) do
            @testset "LS-A[$en] cuts: hydro ctu/rk2 (no gravity)" begin
                for scheme in (:ctu, :rk2)
                    ref, _ = _st_run(BE, :device; grav = false, scheme)
                    for seed in (1, 2)
                        str, _ = ls_withcuts(seed) do; _st_run(BE, :stream; grav = false, scheme); end
                        @test ls_report("A[$en] hydro $scheme seed$seed", ref, str)
                    end
                end
            end
            @testset "LS-A[$en] cuts: gas + gravity MG (CG on/off), reflux, subcycle, levels [2] / [1,2]" begin
                for kry in ("0", "1"), levels in ([2], [1, 2])
                    withenv("BAM_BSMG_KRYLOV" => kry) do
                        ref, _ = _st_run(BE, :device; parts = false)
                        for seed in (3, 4)
                            str, _ = ls_withcuts(seed) do; _st_run(BE, :stream; parts = false, levels, debug = true); end
                            @test ls_report("A[$en] grav krylov=$kry levels=$levels seed$seed", ref, str)
                        end
                    end
                end
            end
            @testset "LS-A[$en] cuts: RK2 gas + gravity, levels [1,2]" begin
                ref, _ = _st_run(BE, :device; parts = false, scheme = :rk2)
                str, _ = ls_withcuts(5) do; _st_run(BE, :stream; parts = false, scheme = :rk2, levels = [1, 2]); end
                @test ls_report("A[$en] rk2 grav", ref, str)
            end
            @testset "LS-A[$en] cuts: DM deposit (DEPINT) + gather + kick" begin
                withenv("BAM_DEPINT" => "1") do
                    ref, _ = _st_run(BE, :device)
                    for seed in (6, 7)
                        str, _ = ls_withcuts(seed) do; _st_run(BE, :stream); end
                        @test ls_report("A[$en] DEPINT seed$seed", ref, str)
                    end
                end
            end
            @testset "LS-A[$en] cuts: chemistry nsp=2" begin
                withenv("BAM_TCMB_FLOOR" => "0") do
                    ref, _ = _st_run(BE, :device; nsp = 2, chem = ch, parts = false)
                    str, _ = ls_withcuts(8) do; _st_run(BE, :stream; nsp = 2, chem = ch, parts = false, levels = [1, 2]); end
                    @test ls_report("A[$en] chem", ref, str)
                end
            end
            @testset "LS-A[$en] cuts: 4-level regrid chain (flags, restream, news, fresh exchange, φ refresh)" begin
                hk = (; s1 = 32, s2 = 32, s3 = 32)
                for scheme in (:ctu, :rk2)
                    ref = _sp_regrid_run(BE, :device; scheme, hk, lmax = 3, nroot = 4)
                    for (seed, levels) in ((11, [1, 2, 3]), (12, [1, 2]))
                        str = ls_withcuts(seed) do; _sp_regrid_run(BE, :stream; levels, scheme, hk, lmax = 3, nroot = 4, debug = true); end
                        @test ls_report("A[$en] chain $scheme levels=$levels seed$seed", ref, str; skipO = true)
                    end
                end
            end
        end
    end
end

# ════════════════════════════════ B: holes + scattered slots, resident ≡ compact resident (bitwise) ════════════════════════════════
function ls_testsets_B(BE)
    ch = (a_value = 1 / 21, density_units = 1e-24, length_units = 3.0e21, time_units = 3.0e15, mode = :analytic_u16)
    for (en, env) in pairs(LS_ENVS)
        withenv(env...) do
            @testset "LS-B[$en] holes: hydro ctu/rk2" begin
                for scheme in (:ctu, :rk2)
                    ref, _ = _st_run(BE, :device; grav = false, scheme)
                    sc, _ = _st_run(BE, :device; grav = false, scheme, post = h -> ls_scatter_all!(h, 100))
                    @test ls_report("B[$en] hydro $scheme", ref, sc)
                end
            end
            @testset "LS-B[$en] holes: gas + gravity MG (CG on/off), reflux" begin
                for kry in ("0", "1")
                    withenv("BAM_BSMG_KRYLOV" => kry) do
                        ref, _ = _st_run(BE, :device; parts = false)
                        sc, _ = _st_run(BE, :device; parts = false, post = h -> ls_scatter_all!(h, 200))
                        @test ls_report("B[$en] grav krylov=$kry", ref, sc)
                    end
                end
            end
            @testset "LS-B[$en] holes: DM deposit (DEPINT)" begin
                withenv("BAM_DEPINT" => "1") do
                    ref, _ = _st_run(BE, :device)
                    sc, _ = _st_run(BE, :device; post = h -> ls_scatter_all!(h, 300))
                    @test ls_report("B[$en] DEPINT", ref, sc)
                end
            end
            @testset "LS-B[$en] holes: chemistry nsp=2" begin
                withenv("BAM_TCMB_FLOOR" => "0") do
                    ref, _ = _st_run(BE, :device; nsp = 2, chem = ch, parts = false)
                    sc, _ = _st_run(BE, :device; nsp = 2, chem = ch, parts = false, post = h -> ls_scatter_all!(h, 400))
                    @test ls_report("B[$en] chem", ref, sc)
                end
            end
            @testset "LS-B[$en] holes: scattered resident PARENT L1 under a streamed child L2" begin
                ref, _ = _st_run(BE, :device; parts = false)
                sc, _ = _st_run(BE, :stream; parts = false, levels = [2], post = h -> ls_scatter!(h, 1; seed = 500))
                @test ls_report("B[$en] scattered parent, streamed child", ref, sc)
            end
            @testset "LS-B[$en] holes: regrid chain (news into scattered holes, re-scatter each round)" begin
                hk = (; s1 = 32, s2 = 32, s3 = 32)
                for scheme in (:ctu, :rk2)
                    ref = _sp_regrid_run(BE, :device; scheme, hk, lmax = 3, nroot = 4)
                    sc = _sp_regrid_run(BE, :device; scheme, hk, lmax = 3, nroot = 4, aft = (h, r) -> ls_scatter_all!(h, 600 + 31r))
                    @test ls_report("B[$en] chain $scheme", ref, sc)
                end
            end
        end
    end
end

# ════════════════════════════════ C: dead-store probes (NaN poison instead of the restricted pass) ════════════════════════════════
# C1 φ ghost refresh of DIRTY blocks only: after each level's refresh in regrid!, the φ ghosts of the clean blocks are NaN-poisoned.
# C2 O := R of dirty blocks only: after regrid!, the O twins (gas + species, all cells) of clean blocks of CHANGED levels are poisoned.
# C3 fresh parent-ghost exchange of the news' source blocks only: after regrid!, the R ghost frames of streamed parent blocks that are
#    not the parent of any new block are poisoned (host pools; hostg rows for packed parents).
function ls_chain(BE, mode; probe = :none, levels = [1, 2, 3], scheme = :ctu, kw...)
    hk = (; s1 = 32, s2 = 32, s3 = 32)
    state = Ref{Any}(nothing); snaps = Ref{Any}(nothing); stats = Dict{Symbol,Int}(:phi => 0, :O => 0, :R => 0)
    stale = probe in (:phi_stale, :O_stale, :both_stale)
    function pre(h, r)
        state[] = _ls_origins(h)
        stale && (snaps[] = [(phi = ls_snap(lev, _ls_phi(lev)), O = BA._isstreamed(lev) ? nothing : [ls_snap(lev, A) for A in (BA.gasfields_o(lev)..., lev.spo...)]) for lev in h.levels])
    end
    if probe in (:phi, :phi_stale, :both_stale)
        BA._TEST_PHI_REFRESH_HOOK[] = function (h, l)
            l >= 1 || return
            d = ls_dirty(h, state[]); lev = h.levels[l + 1]
            sel = s -> !(lev.meta[s].origin in d.dirty[l + 1])
            if probe === :phi
                stats[:phi] += _ls_poison_ghosts!(_ls_phi(lev), lev, sel)
            else
                stats[:phi] += _ls_poison_frames!(_ls_phi(lev), lev, sel; part = :ghost, stale = snaps[][l + 1].phi)
            end
        end
    end
    aft = nothing
    if probe in (:O, :Og, :Oa, :O_stale, :both_stale)
        part = probe === :Og ? :ghost : probe === :Oa ? :active : :all
        aft = function (h, r)
            r == 0 && return
            d = ls_dirty(h, state[])
            for l in 1:length(h.levels)-1
                lev = h.levels[l + 1]
                isempty(d.C[l + 1]) && continue                     # unchanged level: its O is not rewritten by the regrid
                BA._isstreamed(lev) && continue
                sel = s -> !(lev.meta[s].origin in d.dirty[l + 1])
                for (q, A) in enumerate((BA.gasfields_o(lev)..., lev.spo...))
                    stats[:O] += _ls_poison_frames!(A, lev, sel; part, stale = probe in (:O_stale, :both_stale) ? snaps[][l + 1].O[q] : nothing)
                end
            end
        end
    elseif probe === :R
        aft = function (h, r)
            r == 0 && return
            d = ls_dirty(h, state[])
            for l in 1:length(h.levels)-1
                lev = h.levels[l + 1]; BA._isstreamed(lev) || continue
                l + 2 <= length(h.levels) || continue
                kid = h.levels[l + 2]
                src = Set{Int32}(kid.meta[s].parent for s in kid.live if kid.meta[s].origin in d.C[l + 2] && kid.meta[s].origin in d.after[l + 2])
                ss = BA._stream(lev)
                sel = s -> !(s in src)
                keys_ = Symbol[BA._ST_GAS...]; for q in 1:lev.nsp; push!(keys_, BA._spk(q)); end
                pack = ss.shared[:pack]::Bool
                for k in keys_
                    if !pack
                        A = ss.host[k]
                        stats[:R] += _ls_poison_ghosts!(A, lev, sel)
                    elseif get(ss.shared, :gmode, false)::Bool
                        hg = ss.shared[:hostg][k]; fidx = ss.shared[:fidx]; pv = _ls_poison(eltype(hg)); nd = lev.nd; ng = lev.ng; B = lev.B
                        hh = Array(hg)
                        for s in lev.live
                            (sel(s) && fidx[s] != 0) || continue
                            base = (Int(fidx[s]) - 1) * lev.stride
                            for kk in 0:nd-1, j in 0:nd-1, i in 0:nd-1
                                (ng <= i < ng + B && ng <= j < ng + B && ng <= kk < ng + B) && continue
                                hh[base + (kk * nd + j) * nd + i + 1] = pv; stats[:R] += 1
                            end
                        end
                        copyto!(hg, hh)
                    end
                end
            end
        end
    end
    try
        out = _sp_regrid_run(BE, mode; scheme, hk, lmax = 3, nroot = 4, levels, pre, aft, kw...)
        return out, stats
    finally
        BA._TEST_PHI_REFRESH_HOOK[] = nothing
    end
end

function ls_testsets_C(BE)
    # (ls_chain probes: :phi :phi_stale :O :Og :Oa :O_stale :R)
    for (en, env) in pairs(LS_ENVS)
        withenv(env...) do
            for scheme in (:ctu, :rk2)
                @testset "LS-C[$en] φ refresh dirty-only, resident ($scheme)" begin
                    ref, _ = ls_chain(BE, :device; scheme)
                    out, st = ls_chain(BE, :device; probe = :phi, scheme)
                    @info "poisoned φ ghost cells" st
                    @test st[:phi] > 0
                    @test ls_report("C1[$en] φ-dirty resident $scheme", ref, out)
                end
                @testset "LS-C[$en] φ refresh dirty-only, streamed ($scheme)" begin
                    ref, _ = ls_chain(BE, :stream; scheme)
                    out, st = ls_chain(BE, :stream; probe = :phi, scheme)
                    @test st[:phi] > 0
                    @test ls_report("C1[$en] φ-dirty streamed $scheme", ref, out; skipO = true)
                end
                @testset "LS-C[$en] O := R dirty-only, resident ($scheme)" begin
                    ref, _ = ls_chain(BE, :device; scheme)
                    out, st = ls_chain(BE, :device; probe = :O, scheme)
                    @test st[:O] > 0
                    @test ls_report("C2[$en] O-clean-poison resident $scheme", ref, out)
                end
                @testset "LS-C[$en] restricted parent fresh exchange, streamed ($scheme)" begin
                    ref, _ = ls_chain(BE, :stream; scheme)
                    out, st = ls_chain(BE, :stream; probe = :R, scheme)
                    @info "poisoned parent R ghost cells" st
                    @test ls_report("C3[$en] parent-ghost-poison streamed $scheme", ref, out; skipO = true)
                end
            end
        end
    end
end

# D: finer probes of the two failing dead-store hypotheses (resident chain, ctu): poison vs STALE (pre-regrid) frames, ghost-only vs active-only
function ls_testsets_D(BE)
    for (en, env) in pairs(LS_ENVS)
        withenv(env...) do
            @testset "LS-D[$en] dead-store diagnostics" begin
                ref, _ = ls_chain(BE, :device)
                for probe in (:phi_stale, :Og, :Oa, :O_stale)
                    out, st = ls_chain(BE, :device; probe)
                    @info "probe $probe touched" st
                    @test ls_report("D[$en] $probe", ref, out)
                end
            end
        end
    end
end

# E: the restricted (stale-frame) semantics of the incremental design, bitwise vs today's full passes
function ls_testsets_E(BE)
    for (en, env) in pairs(LS_ENVS)
        withenv(env...) do
            for scheme in (:ctu, :rk2)
                @testset "LS-E[$en] restricted passes with STALE frames ($scheme)" begin
                    ref, _ = ls_chain(BE, :device; scheme)
                    for probe in (:phi_stale, :O_stale, :both_stale)
                        out, st = ls_chain(BE, :device; probe, scheme)
                        @test ls_report("E[$en] resident $probe $scheme", ref, out)
                    end
                    refs, _ = ls_chain(BE, :stream; scheme)
                    out, st = ls_chain(BE, :stream; probe = :phi_stale, scheme)
                    @test ls_report("E[$en] streamed phi_stale $scheme", refs, out; skipO = true)
                end
            end
        end
    end
end
