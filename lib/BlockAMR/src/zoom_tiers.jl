# zoom_tiers.jl — particle TIERS of the many-nested-level hybrid zoom (ADR-0008 P9).  OPT-IN (inert unless `set_tiers!` is called on a HybridZoom).
#
# A tier j = 0..J−1 is a set of particles of one mass (8^j × the fine mass) and one block size d_j = 2^j dx_f (a merged-lattice block, or a MUSIC cell of level lmax−j).  Three things:
#   1. REFINEMENT RESTRICTION: `set_tiers!` points `hz.fine_idx` at the tier-0 particles (optionally only a driving core), so the AMR policy sees the fine tier only and coarse tiers never
#      drive (or sit in) refined blocks (`tier_refined_overlap` checks it).
#   2. SOFTENING: a tier-j particle stands for a cube of side d_j.  On the grid a particle is smoothed by its cell h only, so a coarse particle (d_j > h) is a point mass that is far too
#      sharp for its spacing (two-body heating of the fine tier, spurious scattering).  RULE (`ZoomLPT.tier_softening`): ε_j = d_j/2.38 (Plummer equivalent of a uniform cube), i.e.
#      the force on a tier particle is the CUBE-AVERAGED grid force: the particle's mass is deposited on, and the acceleration gathered from, ns³ sub-points regularly filling its
#      block, ns = clamp(round(d_j/h_top), 1, nsmax).  Deposit and gather use the same sub-points (the adjoint pair), so momentum conservation of the CIC scheme is kept.  ns = 1
#      (d_j ≲ 1.5 h_top: the grid already smooths it) costs nothing.  The topgrid cell h_top = L/N is the softening floor of every tier.
#   3. CONTAMINATION DIAGNOSTICS: `tier_contamination` (coarse mass/count/nearest distance within given radii of a centre) and `tier_refined_overlap`.

const _TIERS = IdDict{Any,Any}()
const _ALLOW_BAD_EXT = IdDict{Any,Bool}()      # HybridZoom(...; allow_invalid_ext = true): debugging override of the Φ_ext validity error

"One softened group: particles (device indices) of one sub-point count ns."
struct TierGroup{I,O}
    idx::I               # device Int32 particle indices
    ns::Int
    offx::O; offy::O; offz::O      # device Float32 sub-point offsets, box units (length ns³)
    mass_sub::Any        # device Float32, per sub-point mass (= mass/ns³), length ns³·n
end

mutable struct ParticleTiers
    tier::Vector{Int8}
    block::Vector{Float64}          # physical side of each particle's block (h⁻¹Mpc)
    soften::Bool
    groups::Vector{TierGroup}
    mass_main::Any                  # device Float32: mass with the softened particles zeroed (deposited normally)
    nsoft::Int
    ns_of_tier::Dict{Int,Int}
end

"""
    set_tiers!(hz, tier; block = nothing, drive = nothing, soften = true, nsmax = 4, ns_min_ratio = 1.5) -> hz

Register the tiers of `hz`'s particles (`tier[i]` = 0 for the fine region, j ≥ 1 for the 2^j-spacing tiers; same order as the IC arrays).  `block[i]` = physical side of particle i's block
(default: the tier-0 value `h_f` times 2^tier, where `h_f` is read as the smallest `V^(1/3)` of the tier-0 particles).  `drive` (Bool vector or index list): the fine particles that drive
refinement (default all tier-0); `hz.fine_idx` is set to them.  `soften = false` registers the tiers (diagnostics, refinement restriction) without the cube-averaged force.
A particle is softened (ns ≥ 2) iff its block ≥ `ns_min_ratio`·h_top.
"""
function set_tiers!(hz::HybridZoom, tier::AbstractVector{<:Integer}; block = nothing, drive = nothing, soften::Bool = true, nsmax::Int = 4, ns_min_ratio::Real = 1.5)
    haskey(_PSTREAM, hz) && return _ps_set_tiers!(hz, tier; block, drive, soften, nsmax, ns_min_ratio)    # ADR-0009 S7
    be = hz.hier.be; L = hz.L; N = hz.N; n = length(tier)
    n == length(hz.ax) || error("set_tiers!: $n tiers for $(length(hz.ax)) particles")
    invalidate_mass_cache!(hz)
    mass_o = Float64.(_orig_host(hz, hz.mass))                  # original order
    Vh = mass_o .* L^3                  # per-particle volume
    tr = collect(Int8.(tier))
    if block === nothing
        hf = any(==(0), tr) ? minimum(Vh[tr .== 0])^(1 / 3) : minimum(Vh)^(1 / 3)
        block = [hf * 2.0^t for t in tr]
    end
    blk = collect(Float64.(block))
    h_top = L / N
    if drive === nothing
        fi = findall(==(0), tr)
    else
        fi = drive isa AbstractVector{Bool} ? findall(drive) : collect(Int.(drive))
    end
    # M15: with streamed particles nothing reads fine_idx on the device (only identity + `Array(hz.fine_idx)` of the envelope diagnostics): keep it on the host (4.8 GiB of the 40 GiB pool at L29)
    isempty(fi) || (hz.fine_idx = haskey(_PSTREAM, hz) ? Int32.(_slots_of(hz, fi)) : to_device(be, Int32.(_slots_of(hz, fi)), Int32))
    groups = TierGroup[]; ns_of_tier = Dict{Int,Int}()
    mass_main = copy(hz.mass)
    nsoft = 0
    if soften
        nsp = [blk[i] >= ns_min_ratio * h_top ? clamp(round(Int, blk[i] / h_top), 2, nsmax) : 1 for i in 1:n]
        for ns in sort(unique(nsp)); ns >= 2 || continue
            ids = findall(==(ns), nsp); isempty(ids) && continue
            nsoft += length(ids)
            ns3 = ns^3; c = ((0:ns-1) .+ 0.5) ./ ns .- 0.5          # sub-point centres in units of the block side
            ox = Float32[]; oy = Float32[]; oz = Float32[]
            for k in c, j in c, i in c
                push!(ox, Float32(i)); push!(oy, Float32(j)); push!(oz, Float32(k))
            end
            # offsets in box units depend on the particle's block: stored per unit block, scaled by blk/L at use through `scale` arrays
            idxd = to_device(be, Int32.(_slots_of(hz, ids)), Int32)
            ms = Float32.(repeat(mass_o[ids] ./ ns3, inner = 1))   # per particle mass/ns³ (expanded below)
            push!(groups, TierGroup(idxd, ns, to_device(be, ox, Float32), to_device(be, oy, Float32), to_device(be, oz, Float32),
                                    (to_device(be, Float32.(blk[ids] ./ L), Float32), to_device(be, ms, Float32))))
            for i in ids; ns_of_tier[Int(tr[i])] = ns; end
        end
        if nsoft > 0
            mm = Float32.(mass_o)
            idh = _ids_host(hz)
            for g in groups, i in to_host(g.idx); mm[idh[Int(i)]] = 0.0f0; end      # g.idx are slots; mm is in original order
            mass_main = to_device(be, _slot_host(hz, mm), Float32)
        end
    end
    _TIERS[hz] = ParticleTiers(tr, blk, soften, groups, mass_main, nsoft, ns_of_tier)
    return hz
end
clear_tiers!(hz::HybridZoom) = (delete!(_TIERS, hz); invalidate_mass_cache!(hz); hz)
"Registered tiers of `hz` or `nothing`."
get_tiers(hz::HybridZoom) = get(_TIERS, hz, nothing)

# sub-point SoA of one group: positions u + (block/L)·off, per-sub-point mass; layout (ns³, n) column-major, flattened
function _group_points(hz, g::TierGroup)
    parts = hz.parts; sc, ms = g.mass_sub
    ns3 = length(g.offx); n = length(g.idx)
    pos(p, off) = vec(reshape(off, :, 1) .* reshape(sc, 1, :) .+ reshape(p[g.idx], 1, :))
    return (px = pos(parts.px, g.offx), py = pos(parts.py, g.offy), pz = pos(parts.pz, g.offz)), vec(repeat(reshape(ms, 1, :), ns3, 1))
end

function _tier_deposit!(hz, tr::ParticleTiers)
    N = hz.N
    deposit_topgrid!(hz.rho, hz.parts, tr.mass_main, N, hz.bad)
    for g in tr.groups
        sp, msub = _group_points(hz, g)
        deposit_topgrid!(hz.rhoext, sp, msub, N, hz.bad)          # rhoext is free here (assigned from rho + rhos afterwards)
        hz.rho .+= hz.rhoext
    end
    return nothing
end

function _tier_gather!(hz, tr::ParticleTiers, amr::Bool)
    for g in tr.groups
        sp, _ = _group_points(hz, g)
        ns3 = length(g.offx); n = length(g.idx)
        asx = similar(hz.ax, ns3 * n); asy = similar(hz.ax, ns3 * n); asz = similar(hz.ax, ns3 * n)
        if hz.gradient === :fd4
            gather_topgrid_fd4!(asx, asy, asz, sp, hz.φ, hz.N, hz.g1, hz.g2, hz.g3)
        else
            gather_accel_particles!(hz.hier, sp, asx, asy, asz; lmax_dm = amr ? hz.amr_levels : 0)
        end
        avg(a) = vec(sum(reshape(a, ns3, n); dims = 1)) ./ Float32(ns3)
        hz.ax[g.idx] .= avg(asx); hz.ay[g.idx] .= avg(asy); hz.az[g.idx] .= avg(asz)
    end
    return nothing
end

"""
    tier_contamination(hz, radii; centre = (0,0,0), to = :frame) -> NamedTuple

Coarse (tier ≥ 1) content within each radius (h⁻¹Mpc) of `centre` (relative to the frame selected by `to`, see `hybrid_positions_rel`): `n_coarse`, `n_total`, `mass_frac` (V-weighted
coarse fraction), and `nearest` coarse particle distance.  Use R_200, 2 R_200 and the fine-sphere radius.
"""
function tier_contamination(hz::HybridZoom, radii; centre = (0.0, 0.0, 0.0), to::Symbol = :frame)
    tr = get(_TIERS, hz, nothing); tr === nothing && error("tier_contamination: call set_tiers! first")
    x = hybrid_positions_rel(hz; to); V = Float64.(_hz_host(hz, :mass)) .* hz.L^3
    d = [sqrt((x[1, j] - centre[1])^2 + (x[2, j] - centre[2])^2 + (x[3, j] - centre[3])^2) for j in axes(x, 2)]
    co = tr.tier .> 0
    n_c = Int[]; n_t = Int[]; mf = Float64[]
    for r in radii
        s = d .< r
        push!(n_t, count(s)); push!(n_c, count(s .& co)); push!(mf, sum(V[s]) > 0 ? sum(V[s .& co]) / sum(V[s]) : 0.0)
    end
    return (; radii = collect(Float64.(radii)), n_coarse = n_c, n_total = n_t, mass_frac = mf, nearest = any(co) ? minimum(d[co]) : Inf)
end

"""
    tier_refined_overlap(hz) -> NamedTuple

Per AMR level l = 1..amr_levels: the number of tier-0 (`fine`) and of coarse (tier ≥ 1, `coarse`) particles lying inside refined 8-cell tiles, and `by_tier[t+1, l]` = the number of tier-t particles
in refined tiles of level l (so that a tier-following refinement can be checked: tier t must not appear above its own level).  The fine-tier-only restriction holds iff `coarse` is all zero (`ok`).
"""
function tier_refined_overlap(hz::HybridZoom; tier = nothing)
    tr = get(_TIERS, hz, nothing); tr === nothing && error("tier_refined_overlap: call set_tiers! first")
    tr = tier === nothing ? tr : (tier = collect(Int8.(tier)),)
    hier = hz.hier; B = hier.B; nl = min(hz.amr_levels, length(hier.levels) - 1)
    u = hcat([Float64.(_hz_host(hz, f)) for f in (:px, :py, :pz)]...)'
    fine = Int[]; coarse = Int[]; nt = Int(maximum(tr.tier)) + 1; by_tier = zeros(Int, nt, nl)
    for l in 1:nl
        lev = hier.levels[l+1]; ncell = hz.N * 2^l
        tiles = Set{NTuple{3,Int}}()
        for s in lev.live
            o = lev.meta[s].origin
            for a in (0, B ÷ 2), b in (0, B ÷ 2), c in (0, B ÷ 2)
                push!(tiles, ((Int(o[1]) + a) ÷ (B ÷ 2), (Int(o[2]) + b) ÷ (B ÷ 2), (Int(o[3]) + c) ÷ (B ÷ 2)))
            end
        end
        inb = [(floor(Int, u[1, j] * ncell) ÷ (B ÷ 2), floor(Int, u[2, j] * ncell) ÷ (B ÷ 2), floor(Int, u[3, j] * ncell) ÷ (B ÷ 2)) in tiles for j in axes(u, 2)]
        push!(fine, count(inb .& (tr.tier .== 0))); push!(coarse, count(inb .& (tr.tier .> 0)))
        for t in 0:nt-1; by_tier[t+1, l] = count(inb .& (tr.tier .== t)); end
    end
    return (; fine, coarse, by_tier, ok = all(==(0), coarse))
end

# ── P9b: LATTICE HOLE ─────────────────────────────────────────────────────────────────────────────────────────────────────────
# The analytic spherical hole (the −ρ̄ that removes the uniform background of the region) does not cancel the RAGGED cell union actually deposited (particles + shell, several levels):
# at ψ = 0 the source is not zero and the net force on the set is a D-independent floor (ADR-0008 P9, ⟨g′⟩ ≈ 7e-4).  The lattice hole deposits −V (particles) and −V·W (shell elements)
# at their LAGRANGIAN positions q (frame-relative, i.e. the ψ = 0 image of the same deposit, with the same kernels, same sub-points for softened tiers), so that it cancels exactly at ψ = 0.
const _LATHOLE = IdDict{Any,Any}()

mutable struct LatticeHole
    qparts::Any          # (px,py,pz) device Float32, Lagrangian positions in box units (frame mode: q/L + 1/2)
    shell0::Any          # ShellData with ψ = 0 (same qrel, weights) or nothing
    buf::Any; tmp::Any; tmp2::Any
    keep_analytic::Bool
end

"""
    set_lattice_hole!(hz, qrel; keep_analytic = false) -> hz

Switch the −1 background of the isolated region from the analytic taper hole to the lattice hole.  `qrel` (3×n, h⁻¹Mpc) = the particles' Lagrangian positions relative to the table
centre (`ic.q`); the shell comes from the spec.  `:frame` mode only.  The analytic hole is switched off (`hz.use_hole = false`) unless `keep_analytic`; `clear_lattice_hole!` restores it.
"""
function set_lattice_hole!(hz::HybridZoom, qrel::AbstractMatrix; keep_analytic::Bool = false)
    hz.mode === :frame || error("set_lattice_hole!: :frame mode only")
    haskey(_PSTREAM, hz) && return _ps_set_lattice_hole!(hz, qrel; keep_analytic)    # ADR-0009 S7
    be = hz.hier.be; L = hz.L; n = size(qrel, 2); n == length(hz.ax) || error("set_lattice_hole!: $n positions for $(length(hz.ax)) particles")
    dev(a) = to_device(be, Float32.(a), Float32)
    qp = (px = dev(_slot_host(hz, qrel[1, :] ./ L .+ 0.5)), py = dev(_slot_host(hz, qrel[2, :] ./ L .+ 0.5)), pz = dev(_slot_host(hz, qrel[3, :] ./ L .+ 0.5)))
    sh = hz.spec.shell
    sh0 = sh === nothing ? nothing : ShellData(sh.qrel, zero(sh.psi), sh.vw, sh.nS, sh.nord, nothing)
    z = () -> device_zeros(be, Float32, (hz.N^3,))
    _LATHOLE[hz] = LatticeHole(qp, sh0, z(), z(), z(), keep_analytic)
    keep_analytic || (hz.use_hole = false)
    return hz
end
clear_lattice_hole!(hz::HybridZoom) = (delete!(_LATHOLE, hz); hz.use_hole = true; hz)

# fills lat.buf with −(ψ = 0 image of particles + shell) on the topgrid
const _LATSHIFT = IdDict{Any,Any}()      # lattice -> scratch positions of a dynamic (baryon) frame
function _lattice_parts(hz, lat::LatticeHole, off)
    # The frozen lattice image sits at q/L + 1/2 (expansion centre = window centre).  A dynamic frame displaces the expansion centre to c_b = off/L: the image follows it (a copy shifted in Float64, Float32-rounded).
    s = ntuple(c -> Float64(off[c]) / hz.L - 0.5, 3)
    maximum(abs, s) < 1e-12 && return lat.qparts
    sc = get!(_LATSHIFT, lat) do
        (px = similar(lat.qparts.px), py = similar(lat.qparts.py), pz = similar(lat.qparts.pz))
    end
    sc.px .= Float32.(Float64.(lat.qparts.px) .+ s[1]); sc.py .= Float32.(Float64.(lat.qparts.py) .+ s[2]); sc.pz .= Float32.(Float64.(lat.qparts.pz) .+ s[3])
    return sc
end
function _lattice_hole!(hz, lat::LatticeHole, tiers, D, off)
    fill!(lat.buf, 0.0f0)
    qp = _lattice_parts(hz, lat, off)
    if tiers !== nothing && tiers.nsoft > 0
        h2 = (parts = qp, N = hz.N, rho = lat.tmp, rhoext = lat.tmp2, bad = hz.bad)
        _tier_deposit!(h2, tiers)
    else
        deposit_topgrid!(lat.tmp, qp, hz.mass, hz.N, hz.bad)      # same (TOPDEP64) accumulation as the particles' own deposit, else the drift does not cancel
    end
    lat.buf .-= lat.tmp
    if lat.shell0 !== nothing
        deposit_shell!(lat.tmp, lat.shell0, D, off, hz.L, hz.N, hz.bad)
        lat.buf .-= lat.tmp
    end
    return lat.buf
end

# ── P9b: TIER-FOLLOWING STATIC REFINEMENT ─────────────────────────────────────────────────────────────────────────────────────
# Tier j (block d_j) is resolved by the level l_j = ceil(log2(h_top/d_j)) (cell ≤ d_j).  Level l+1 is refined (static, by PRESENCE, frozen IC positions) wherever particles of tiers with
# l_j ≥ l+1 are present: nested footprints, finest tier deepest, and a tier-j particle never lies in a refined block finer than its own level except in the dilation layer at its tier boundary.
const _TIERREF = IdDict{Any,Any}()
struct TierRefinement
    lj::Vector{Int}                 # per tier
    static_parts::Function          # l -> frozen SoA of the particles that drive level l+1
    static_mass::Function
    lstatic::Int                    # = max l_j: levels 1..lstatic are static (policy.must_refine_lmax)
    rtier::Vector{Int8}
    cache::Any                      # l -> the frozen selection (filled lazily; ADR-0009 S7 moves it to pinned host memory)
end

"""
    set_tier_refinement!(hz, d_tier; policy-compatible) -> NamedTuple(lj, lstatic)

`d_tier[j+1]` = block side of tier j (h⁻¹Mpc).  Requires `set_tiers!` first.  Returns `lj` and `lstatic`; build the policy with
`BlockRefinementPolicy(...; dm_criterion = true, must_refine_lmax = lstatic, lmax = lstatic + ndyn)` and `hz.amr_levels = lmax`.  The existing dynamic refinement on tier 0 acts at l ≥ lstatic (via `hz.fine_idx`).
"""
function set_tier_refinement!(hz::HybridZoom, d_tier::AbstractVector; rtier = nothing, r_out = nothing, nbuf::Int = 2, marg_fac::Real = 3.0, rim = nothing, lcap::Int = typemax(Int), shell_slack::Real = 0.0, selmask::Bool = get(ENV, "BAM_SELMASK", "0") == "1", selbits::Bool = get(ENV, "BAM_SELBITS", "0") == "1")
    tr = get(_TIERS, hz, nothing); tr === nothing && error("set_tier_refinement!: call set_tiers! first")
    haskey(_PSTREAM, hz) && return _ps_set_tier_refinement!(hz, d_tier; rtier, r_out, nbuf, marg_fac, rim, lcap, shell_slack)    # ADR-0009 S7
    rt = rtier === nothing ? tr.tier : collect(Int8.(rtier))      # refinement tier: the radial shell a particle sits in (skin singles carry the tier of their shell)
    be = hz.hier.be; htop = hz.L / hz.N
    lj = [min(lcap, max(0, ceil(Int, log2(htop / d) - 1e-9))) for d in d_tier]      # ic-l29: lcap = the finest STATIC level (tier-0 regions of 1e8 particles cannot be refined to the particle spacing on the card)
    lst = maximum(lj)
    if r_out !== nothing      # P10c HARD rule: tier shells >= (2B+1) finest cells (see ZoomLPT.tier_shell_check); the trim margin `marg_fac` (default 3) assumes it
        hfin = htop / 2.0^lst; req = (2 * hz.hier.B + 1) * hfin
        ws = [r_out[j+1] - r_out[j] for j in 1:length(r_out)-1]; bad = [j for j in findall(<(req * (1 - max(1e-12, shell_slack))), ws) if j + 1 > length(lj) || lj[j+1] < lj[j]]      # ic-l29: a shell next to a tier of the SAME static level (lcap) has no tile-spill problem
        isempty(bad) || error("set_tier_refinement!: tier shell(s) $bad are $(round.(ws[bad] ./ hfin, digits = 1)) finest cells wide; the rule needs >= 2B+1 = $(2 * hz.hier.B + 1) (B = $(hz.hier.B)): refined tiles would reach into coarser tiers (ADR-0008 P10c)")
    end
    p0 = hz.parts; m0 = hz.mass
    cache = Dict{Int,Any}(); shared = Dict{Tuple{Int,UInt},Any}()
    pxh = _orig_host(hz, p0.px); pyh = _orig_host(hz, p0.py); pzh = _orig_host(hz, p0.pz)
    selbits && (selmask = true)
    # the static selections are FROZEN at the IC positions (regrid.jl: the zoom mesh reproduces the IC grid and must not follow the particles; the dynamic-frame shift in `sparts` assumes IC-frame positions):
    # the mask modes share ONE frozen copy of the positions (12 B/particle, taken here = at set-up, so a restarted run also freezes the IC positions, not the restored ones) instead of aliasing the live arrays
    fz = selmask ? (px = copy(p0.px), py = copy(p0.py), pz = copy(p0.pz)) : nothing
    nP = length(p0.px); hbits = selbits ? zeros(UInt32, nP) : UInt32[]; dbits = Ref{Any}(nothing)
    function sel(l)                       # particles driving the refinement of level l -> l+1: tiers with lj >= l+1
        get!(cache, l) do
            _t0s = time()
            ids = findall(t -> lj[Int(t)+1] >= l + 1, rt)
            isempty(ids) && (ids = findall(==(0), rt))
            if rim !== nothing                    # ic-l29: mask-shaped tiers: `rim(jm, marg, x, y, z) -> keep::Vector{Bool}` (positions in box units, marg in length units) replaces the radial trim
                jm = maximum(rt[ids]); hl = htop / 2.0^l; marg = marg_fac * (hz.hier.B ÷ 2 - 1 + nbuf) * hl
                top = findall(i -> rt[i] == jm, ids)           # only the outermost driving tier is trimmed: evaluate the rim for those particles alone (threaded gathers)
                nt = length(top); xs = Vector{Float64}(undef, nt); ys = similar(xs); zs = similar(xs)
                Threads.@threads for a in 1:nt; i = ids[top[a]]; xs[a] = pxh[i]; ys[a] = pyh[i]; zs[a] = pzh[i]; end
                ktop = rim(Int(jm), Float64(marg), xs, ys, zs)
                kk = trues(length(ids)); kk[top] .= ktop
                any(kk) && (ids = ids[kk])
            elseif r_out !== nothing                  # trim the outer rim of the outermost driving tier by the footprint spill (tile of level l + dilation), so the refined union stops at the tier boundary
                jm = maximum(rt[ids]); hl = htop / 2.0^l; marg = marg_fac * (hz.hier.B ÷ 2 - 1 + nbuf) * hl
                rad = [sqrt((Float64(pxh[i]) - 0.5)^2 + (Float64(pyh[i]) - 0.5)^2 + (Float64(pzh[i]) - 0.5)^2) * hz.L for i in ids]
                keep = [!(rt[i] == jm && rad[a] > r_out[Int(jm)+1] - marg) for (a, i) in enumerate(ids)]
                any(keep) && (ids = ids[keep])
            end
            # ic-l29: levels whose driving set is IDENTICAL share one frozen copy (all tiers with lj >= l + 1 are the same for l below the first level change and the rim trim
            # drops nothing there: 7 copies of 1.7e8 particles x 16 B = 20 GB at L28 otherwise)
            haskey(ENV, "BAM_RGPROF") && (println("  TIERSEL l=$l ids+rim $(round(time()-_t0s, digits=2)) s n=$(length(ids))"); flush(stdout))
            skey = (length(ids), hash(ids))
            if selbits
                # ic-l29 BAM_SELBITS: ONE UInt32 per particle holds the membership of all (<= 32) selection levels (UInt8/UInt16 overflowed at levels 8/16 in L28c/L28d: selections exist down to particle_lmax) (bit l = particle drives level l -> l+1); the per-level mass vector is
                # built into a single shared scratch when a level's selection is consumed (the contract of the dynamic-frame shift scratch): 1 B + 4 B instead of 4 B per level
                l < 32 || error("BAM_SELBITS: static level $l >= 32")
                sl = _slots_of(hz, ids); bit = UInt32(1) << UInt32(l)
                Threads.@threads for a in eachindex(sl); @inbounds hbits[sl[a]] |= bit; end
                dbits[] === nothing ? (dbits[] = to_device(be, hbits, UInt32)) : copyto!(dbits[], hbits)
                return (parts = fz, mass = nothing)
            end
            get!(shared, skey) do
                if selmask
                    # ic-l29: BAM_SELMASK: the selection is a per-particle MASS vector over the FULL resident store (positions shared, no copy): a 4 B/particle
                    # mass (0 = not driving) instead of a 16 B/particle gathered copy per distinct selection; a zero-mass particle adds exactly 0 to the CIC deposit
                    msk = zeros(Float32, length(p0.px)); sl = _slots_of(hz, ids)
                    Threads.@threads for a in eachindex(sl); @inbounds msk[sl[a]] = 1.0f0; end
                    md = to_device(be, msk, Float32); msk = nothing
                    (parts = fz, mass = m0 isa AbstractVector ? m0 .* md : Float32(m0) .* md)
                else
                ix = to_device(be, Int32.(_slots_of(hz, ids)), Int32)
                # P18: positions + mass only — the frozen selection feeds only the refinement deposit (deposit_particles_level!: px, py, pz, mass);
                # the velocities were 3 of the 7 cached arrays per static level (~6 GiB of P17b's ~15 GiB at level 27)
                sp = (px = p0.px[ix], py = p0.py[ix], pz = p0.pz[ix]); ms = m0[ix]; ix = nothing
                (parts = sp, mass = ms)
                end
            end
        end
    end
    # dynamic (baryon) frame: the frozen IC selection must follow the particles through the window, i.e. shift by -(x_d - x_c,table)/L = c_b - 1/2 (Float64 shift of the frozen Float32 positions, per-level scratch copy)
    shifted = Dict{Int,Any}()
    function sparts(l)
        _pt = time(); sp = sel(l).parts; _ptsel = time() - _pt
        haskey(ENV, "BAM_RGPROF") && _ptsel > 0.5 && (println("  TIERSEL l=$l sel=$(round(_ptsel, digits=2)) s"); flush(stdout))
        haskey(_DYNFRAME, hz) || return sp
        cb = _expansion_cb(hz); s = ntuple(c -> Float64(cb[c]) - 0.5, 3)
        maximum(abs, s) < 1e-12 && return sp
        n = length(sp.px)
        sc = if _slim_on(4)       # one scratch for every static level (consumed by the caller before the next level's call)
            (px = view(shared_scratch(be, :tier_px, Float32, n), 1:n), py = view(shared_scratch(be, :tier_py, Float32, n), 1:n),
             pz = view(shared_scratch(be, :tier_pz, Float32, n), 1:n))
        else
            get!(shifted, l) do
                (px = similar(sp.px), py = similar(sp.py), pz = similar(sp.pz))
            end
        end
        sc.px .= Float32.(Float64.(sp.px) .+ s[1]); sc.py .= Float32.(Float64.(sp.py) .+ s[2]); sc.pz .= Float32.(Float64.(sp.pz) .+ s[3])
        return sc
    end
    function smass(l)
        r = sel(l)
        selbits || return r.mass
        msc = view(shared_scratch(be, :tier_selmass, Float32, nP), 1:nP); bt = UInt32(l); bd = dbits[]
        if m0 isa AbstractVector; msc .= m0 .* Float32.((bd .>> bt) .& 0x00000001); else msc .= Float32(m0) .* Float32.((bd .>> bt) .& 0x00000001); end
        return msc
    end
    _TIERREF[hz] = TierRefinement(lj, sparts, smass, lst, rt, (cache = cache, sel = sel))
    return (; lj, lstatic = lst)
end

"Regrid now with the tier-following static levels (call once before the first force evaluation)."
function tier_regrid!(hz::HybridZoom)
    tref = get(_TIERREF, hz, nothing)
    hz.policy === nothing && error("tier_regrid!: no policy")
    _do_regrid!(hz, tref)
    hz.acc_valid = false
    return hz
end
const _CONFMARK = IdDict{Any,Any}()          # hz -> device 0/1 mark per particle (full parts array)
_conf_mass(m::AbstractVector, mark) = m .* eltype(m).(mark)
_conf_mass(m::Real, mark) = Float32(m) .* Float32.(mark)
"""
    set_conf_mark!(hz, idx; clear = false)

Mark the particles `idx` (1-based indices into `hz.parts`) as the Lagrangian region whose Eulerian image confines DM refinement at levels >= `policy.conf_lmin`.
`clear = true` removes the mark.  With `conf_lmin` at its default (typemax) the mark has no effect.
"""
function set_conf_mark!(hz, idx; clear::Bool = false)
    clear && (delete!(_CONFMARK, hz); return hz)
    n = length(hz.parts.px); h = zeros(Float32, n); h[Int.(idx)] .= 1.0f0
    _CONFMARK[hz] = to_device(hz.hier.be, h, Float32)
    return hz
end
function _do_regrid!(hz, tref; jeans_coef::Real = 0.0, jeans_efix::Real = 0.0, grow_only::Bool = false, margin::Real = 0.0)
    kw = tref === nothing ? (;) : (static_parts = tref.static_parts, static_mass_code = tref.static_mass)
    jeans_coef > 0 && (kw = merge(kw, (jeans_coef = Float64(jeans_coef), jeans_efix = Float64(jeans_efix))))     # gas Jeans criterion (GasZoom): OR'd with the DM / tier criteria
    grow_only && (kw = merge(kw, (grow_only = true,)))
    kw = merge(kw, (defer_tables = overlap(:asyncregrid),))     # HybridZoom: every level solve is init = :parent (see regrid_async.jl)
    pol = margin == 0 ? hz.policy : _scaled_policy(hz.policy, margin)       # adaptive trigger: build with tightened thresholds
    ps = get(_PSTREAM, hz, nothing)
    cm = get(_CONFMARK, hz, nothing)
    if cm !== nothing && pol.conf_lmin < typemax(Int)             # Lagrangian confinement: the marked particles only (regrid.jl `conf_lmin`)
        ps === nothing || error("conf_lmin: streamed particles are not supported")
        if hz.fine_idx === nothing
            kw = merge(kw, (conf_parts = hz.parts, conf_mass = _conf_mass(hz.mass, cm)))
        else
            ix = hz.fine_idx; pt = hz.parts
            kw = merge(kw, (conf_parts = (px = pt.px[ix], py = pt.py[ix], pz = pt.pz[ix], vx = pt.vx[ix], vy = pt.vy[ix], vz = pt.vz[ix]), conf_mass = _conf_mass(hz.mass[ix], cm[ix])))
        end
    end
    if ps !== nothing                                            # ADR-0009 S7: streamed particles — the driving mass is a class
        regrid!(hz.hier, pol; parts = PSel(ps, ps.main, _PS_X, ps.fine ? :mfine : :mass), mass_code = 0.0, kw...)
    elseif hz.fine_idx === nothing
        regrid!(hz.hier, pol; parts = hz.parts, mass_code = hz.mass, kw...)
    else
        _tg = time()
        ix = hz.fine_idx; pt = hz.parts
        fp = (px = pt.px[ix], py = pt.py[ix], pz = pt.pz[ix], vx = pt.vx[ix], vy = pt.vy[ix], vz = pt.vz[ix])
        fm = hz.mass[ix]
        haskey(ENV, "BAM_RGPROF") && (KernelAbstractions.synchronize(hz.hier.be); println("  FINEIDX gather $(round(time()-_tg, digits=2)) s  ix::$(typeof(ix)) n=$(length(ix))"); flush(stdout))
        regrid!(hz.hier, pol; parts = fp, mass_code = fm, kw...)
    end
end

"""
    tier_refine_violations(hz) -> NamedTuple(lj, frac, count, by_tier)

Tier-j particles inside refined tiles of a level l > l_j (finer than the tier), per tier, as a count and as a fraction of the tier.
"""
function tier_refine_violations(hz::HybridZoom)
    tref = get(_TIERREF, hz, nothing); tref === nothing && error("no tier refinement")
    ov = tier_refined_overlap(hz; tier = tref.rtier)
    nt = length(tref.lj); cnt = zeros(Int, nt); frac = zeros(nt)
    for t in 0:nt-1
        nj = count(==(t), tref.rtier)
        for l in 1:size(ov.by_tier, 2)
            l > tref.lj[t+1] && (cnt[t+1] += ov.by_tier[t+1, l])      # counted once per violating level (a particle in l_j+1 and l_j+2 counts twice)
        end
        frac[t+1] = nj > 0 ? cnt[t+1] / nj : 0.0
    end
    return (; lj = tref.lj, frac, count = cnt, by_tier = ov.by_tier)
end

"""
    refined_union_radius(hier, cb) -> Float64

Largest distance (box units) from the point `cb` to a corner of a level-1 block: the radius to which Φ_ext must be evaluated for the refined levels' Dirichlet rings (P6c), and the radius that
must stay inside the validity sphere of the multipole expansion (P9c).
"""
function refined_union_radius(hier, cb)
    lev1 = hier.levels[2]; Pc = Float64(hier.nbase[1]) * 2.0; Bc = lev1.B; Rb = 0.0
    for s in lev1.live
        o = lev1.meta[s].origin
        for ca in (0, 1), cb2 in (0, 1), cc in (0, 1)
            d2 = ((Float64(o[1]) + ca * Bc) / Pc - cb[1])^2 + ((Float64(o[2]) + cb2 * Bc) / Pc - cb[2])^2 + ((Float64(o[3]) + cc * Bc) / Pc - cb[3])^2
            Rb = max(Rb, sqrt(d2))
        end
    end
    return Rb
end

"`(; R_union, R_valid, ratio)` in h⁻¹Mpc: the refined level-1 union against the validity radius of Φ_ext; ratio > 1 means the refined-level forces are wrong."
function ext_footprint_check(hz::HybridZoom)
    cb = _expansion_cb(hz)
    Ru = (length(hz.hier.levels) > 1 && !isempty(hz.hier.levels[2].live)) ? refined_union_radius(hz.hier, cb) * hz.L : 0.0
    Rv = Float64(hz.spec.hole.rl) * hz.L
    return (; R_union = Ru, R_valid = Rv, ratio = Ru / Rv)
end


"""
    park_fine_idx!(hz)

M15: with streamed particles nothing reads `hz.fine_idx` on the device (the envelope diagnostics use its identity and `Array(hz.fine_idx)`), but the constructor keeps the 4.8 GiB device index (1.29e9 tier-0
particles at L29).  Move it to the host (same values; idempotent) and free the device copy.
"""
function park_fine_idx!(hz)
    fi = hz.fine_idx
    (fi === nothing || fi isa Array || !haskey(_PSTREAM, hz)) && return hz
    hz.fine_idx = Array(fi); _dev_free!(fi)
    return hz
end
