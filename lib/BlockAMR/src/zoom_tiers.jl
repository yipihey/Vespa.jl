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
    be = hz.hier.be; L = hz.L; N = hz.N; n = length(tier)
    n == length(hz.ax) || error("set_tiers!: $n tiers for $(length(hz.ax)) particles")
    Vh = Float64.(to_host(hz.mass)) .* L^3                  # per-particle volume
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
    isempty(fi) || (hz.fine_idx = to_device(be, Int32.(fi), Int32))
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
            idxd = to_device(be, Int32.(ids), Int32)
            ms = Float32.(repeat(Float64.(to_host(hz.mass))[ids] ./ ns3, inner = 1))   # per particle mass/ns³ (expanded below)
            push!(groups, TierGroup(idxd, ns, to_device(be, ox, Float32), to_device(be, oy, Float32), to_device(be, oz, Float32),
                                    (to_device(be, Float32.(blk[ids] ./ L), Float32), to_device(be, ms, Float32))))
            for i in ids; ns_of_tier[Int(tr[i])] = ns; end
        end
        if nsoft > 0
            mm = Float32.(Float64.(to_host(hz.mass)))
            for g in groups, i in to_host(g.idx); mm[Int(i)] = 0.0f0; end
            mass_main = to_device(be, mm, Float32)
        end
    end
    _TIERS[hz] = ParticleTiers(tr, blk, soften, groups, mass_main, nsoft, ns_of_tier)
    return hz
end
clear_tiers!(hz::HybridZoom) = (delete!(_TIERS, hz); hz)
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
    x = hybrid_positions_rel(hz; to); V = Float64.(to_host(hz.mass)) .* hz.L^3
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
function tier_refined_overlap(hz::HybridZoom)
    tr = get(_TIERS, hz, nothing); tr === nothing && error("tier_refined_overlap: call set_tiers! first")
    hier = hz.hier; B = hier.B; nl = min(hz.amr_levels, length(hier.levels) - 1)
    u = hcat([Float64.(to_host(getfield(hz.parts, f))) for f in (:px, :py, :pz)]...)'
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
