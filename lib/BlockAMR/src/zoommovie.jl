# zoommovie.jl — space-time zoom movies: additive per-level projection layers.
#
# (Unrelated to the fixed-level raster `movie.jl` of the 2-D/MHD line: this is
# the many-level 3-D product, every level on its own clock.)
#
# For each projection axis a ∈ 1:3 and each AMR level l, the level's blocks fall
# on a 2-D lattice of B×B-pixel FOOTPRINTS keyed by the exact integers
# (origin[u]÷B, origin[v]÷B), (u,v) = the two image axes in increasing order.
# Per footprint two images are kept, per channel:
#
#   E_l  (exclusive)  ∫ q dl over the LEAF cells of level l in the column
#   S_l  (subtree)    E_l + ¼Σ(2×2) of the child footprints' S_{l+1}
#
# so S_l is the projection of all material at levels ≥ l at level-l pixel
# resolution, and the full column at level-l resolution is
#       S_l + Σ_{l'<l} E_{l'}(ancestor pixel).
# Only ADDITIVE quantities are stored, which makes the 2-D restriction exact for
# the higher moments (restricting 3-D cells first would give ⟨ρ⟩², not ⟨ρ²⟩):
#
#   gas  D_n = ∫ρⁿ dl,  W_n = ∫ρⁿ T dl   (n = 1,2,3;  T_n = W_n/D_n in Kelvin)
#   dm   D_n = ∫ρ_dmⁿ dl                 (NGP in the particle's finest level)
#
# Units: code density (× K) × box length.  Per-cell sums run in the stored
# block units (f32 for f16 pools) and are widened to Float64 through the exact
# power-of-two block scales; all images are Float64 — ∫ρ³dl carried up 40+
# levels leaves the f32 range.  (No Float64 on Metal: CPU and CUDA only.)
#
# Clocking: `zoommovie_tap!` runs at the end of every level substep (hook in
# advance_level_w!), when the level's children are synchronized with it.  Images
# are owned by a per-level registry that is rebuilt lazily whenever the level's
# topology epoch (bumped by build_level_tables!) changes; state is keyed by
# footprint ORIGIN, never by slot (compact_level! permutes slots).

const ZM_NGAS = 6          # D1 D2 D3 W1 W2 W3
const ZM_NDM  = 3          # D1 D2 D3
const ZM_GAS_CHANNELS = (:D1, :D2, :D3, :W1, :W2, :W3)
const ZM_DM_CHANNELS  = (:D1, :D2, :D3)

"Global topology epoch source; build_level_tables! stamps `lev.tabs[:topo_epoch]`."
const _TOPO_EPOCH = Ref(0)
_bump_topo_epoch!(lev::Level) = (lev.tabs[:topo_epoch] = (_TOPO_EPOCH[] += 1); nothing)
_topo_epoch(lev::Level) = get(lev.tabs, :topo_epoch, 0)::Int

"Image axes (u, v) for line-of-sight axis `a`."
zm_image_axes(a::Int) = a == 1 ? (2, 3) : (a == 2 ? (1, 3) : (1, 2))

# One (level, axis) view: footprints + depth-sorted column lists + images.
mutable struct ZMView
    keys     :: Vector{NTuple{2,UInt128}}        # footprint lattice coords (origin÷B)
    index    :: Dict{NTuple{2,UInt128},Int32}
    colstart :: Any                              # device Int32[nfp+1] (0-based prefix)
    colslot  :: Any                              # device Int32[nlive], depth-sorted per column
    child    :: Any                              # device Int32[4·nfp] → child footprint (0 = none)
    child_epoch :: Int                           # child registry epoch `child` was built against
    E  :: Any;  S  :: Any                        # device Float64[ZM_NGAS·B²·nfp]
    Ed :: Any;  Sd :: Any                        # device Float64[ZM_NDM·B²·nfp]
end

mutable struct ZMLevel
    epoch :: Int                                 # level topology epoch at build
    nlive :: Int
    views :: NTuple{3,ZMView}
    valid :: Bool                                # gas images computed since (re)build
    stamp :: NTuple{3,Int64}                     # (root step, level, substep) of the last tap
    cnt   :: Any                                 # device f32 NGP mass scratch (cap·B³), lazy
end

"""
    ZoomMovie(; temp_fac = 1.0, fh = 0.76, mu = 1.22)

State of the zoom-movie projection layers.  `temp_fac` converts code specific
internal energy to Kelvin per unit μ: T = temp_fac·μ·e, i.e.
`(γ−1)·(length_units/time_units)²·m_H/k_B` — refresh it with
`set_zoommovie_units!` whenever the code units change (each root step in
comoving runs).  μ comes per cell from the HII/H₂ species codes when the
hierarchy has `nsp ≥ 2` (hydrogen mass fraction `fh`), else the constant `mu`.

Install with `BlockAMR.ZOOMMOVIE[] = mv`; `nothing` disables (zero overhead).
`ontap(mv, hier, l)` (optional) is called after each level tap.
"""
mutable struct ZoomMovie
    temp_fac :: Float64
    fh       :: Float64
    mu       :: Float64
    root     :: Int64                            # root-step index (driver-maintained)
    levels   :: Vector{Union{Nothing,ZMLevel}}
    ntaps    :: Vector{Int64}
    plev     :: Any                              # device UInt8 particle levels (DM pass)
    ontap    :: Any
    onregrid :: Any                              # (mv, hier, l) after blocks were added on level l+1
end
ZoomMovie(; temp_fac::Real = 1.0, fh::Real = 0.76, mu::Real = 1.22, ontap = nothing) =
    ZoomMovie(Float64(temp_fac), Float64(fh), Float64(mu), 0,
              Union{Nothing,ZMLevel}[], Int64[], nothing, ontap, nothing)

"The installed movie (or `nothing`): tapped by advance_level_w! every level substep."
const ZOOMMOVIE = Ref{Any}(nothing)

set_zoommovie_units!(mv::ZoomMovie; temp_fac::Real) = (mv.temp_fac = Float64(temp_fac); mv)

# ── registry ──────────────────────────────────────────────────────────────────
function _zm_build_view(hier::AMRHierarchy, lev::Level, a::Int)
    B = UInt128(hier.B); (u, v) = zm_image_axes(a)
    cols = Dict{NTuple{2,UInt128},Vector{Int32}}()
    for s in lev.live
        o = lev.meta[s].origin
        push!(get!(Vector{Int32}, cols, (o[u] ÷ B, o[v] ÷ B)), s)
    end
    keys_ = sort!(collect(keys(cols)); by = k -> (k[2], k[1]))     # deterministic order
    index = Dict{NTuple{2,UInt128},Int32}()
    colstart = zeros(Int32, length(keys_) + 1)
    colslot  = Int32[]
    for (i, k) in enumerate(keys_)
        index[k] = Int32(i)
        ss = sort!(cols[k]; by = s -> lev.meta[s].origin[a])       # fixed summation order
        append!(colslot, ss)
        colstart[i + 1] = Int32(length(colslot))
    end
    nfp = length(keys_); npx = hier.B^2 * nfp
    z(n) = device_zeros(lev.be, Float64, (n * npx,))
    return ZMView(keys_, index, to_device(lev.be, colstart, Int32),
                  to_device(lev.be, isempty(colslot) ? Int32[0] : colslot, Int32),
                  to_device(lev.be, zeros(Int32, max(4nfp, 1)), Int32), -1,
                  z(ZM_NGAS), z(ZM_NGAS), z(ZM_NDM), z(ZM_NDM))
end

"The level-`l` registry, rebuilt if the level's topology changed since the last build."
function _zm_level!(mv::ZoomMovie, hier::AMRHierarchy, l::Int)
    while length(mv.levels) < l + 1
        push!(mv.levels, nothing); push!(mv.ntaps, 0)
    end
    lev = hier.levels[l + 1]
    zl = mv.levels[l + 1]
    if zl === nothing || zl.epoch != _topo_epoch(lev) || zl.nlive != length(lev.live)
        zl = ZMLevel(_topo_epoch(lev), length(lev.live),
                     ntuple(a -> _zm_build_view(hier, lev, a), 3), false,
                     (Int64(-1), Int64(l), Int64(-1)), nothing)
        mv.levels[l + 1] = zl
    end
    return zl
end

_zm_haskids(hier::AMRHierarchy, l::Int) =
    l + 2 <= length(hier.levels) && !isempty(hier.levels[l + 2].live)

# (re)build the parent→child footprint table of view `vw` against child view `cv`
function _zm_link_children!(lev::Level, vw::ZMView, cv::Union{Nothing,ZMView}, cepoch::Int)
    vw.child_epoch == cepoch && return nothing
    h = zeros(Int32, max(4 * length(vw.keys), 1))
    if cv !== nothing
        for (ci, ck) in enumerate(cv.keys)
            pi = get(vw.index, (ck[1] >> 1, ck[2] >> 1), Int32(0))
            pi == 0 && error("zoom movie: child footprint $ck has no parent footprint (nesting violation)")
            h[4(Int(pi) - 1) + Int(ck[1] & 1) + 2Int(ck[2] & 1) + 1] = Int32(ci)
        end
    end
    vw.child = to_device(lev.be, h, Int32)
    vw.child_epoch = cepoch
    return nothing
end

# ── kernels ───────────────────────────────────────────────────────────────────
@inline function _zm_cell(a::Int32, u::Int32, v::Int32, w::Int32, ng::Int32, nd::Int32)
    i = (a == Int32(1) ? w : u) + ng
    j = (a == Int32(1) ? u : (a == Int32(2) ? w : v)) + ng
    k = (a == Int32(3) ? w : v) + ng
    return _lidx(i, j, k, nd)
end

# One thread per (footprint, pixel): walk the column's blocks in depth order,
# sum the leaf cells along the line of sight.  `z` fixes the per-block partial-
# sum type (f32 for f16 pools — stored values are windowed to [0,2) — else f64).
@kernel function _zm_project_gas_k!(E, @Const(D), @Const(Ge), @Const(sp1), @Const(sp2),
                                    @Const(cov), @Const(colstart), @Const(colslot),
                                    @Const(Dsc), @Const(Gsc), z, hassp::Bool,
                                    fh::Float32, mu0::Float32, a::Int32, B::Int32,
                                    ng::Int32, nd::Int32, stride::Int32,
                                    dl::Float64, tfac::Float64)
    t = @index(Global)
    t0 = Int32(t) - Int32(1)
    B2 = B * B
    fp = t0 ÷ B2; p0 = t0 % B2
    u = p0 % B; v = p0 ÷ B
    A = typeof(z)
    @inbounds begin
        a1 = 0.0; a2 = 0.0; a3 = 0.0; b1 = 0.0; b2 = 0.0; b3 = 0.0
        for c in colstart[fp + Int32(1)]:(colstart[fp + Int32(2)] - Int32(1))
            slot = colslot[c + Int32(1)]
            base = (slot - Int32(1)) * stride
            s1 = zero(A); s2 = zero(A); s3 = zero(A)
            w1 = zero(A); w2 = zero(A); w3 = zero(A)
            for w in Int32(0):(B - Int32(1))
                idx = base + _zm_cell(a, u, v, w, ng, nd)
                d = A(D[idx]); g = A(Ge[idx])
                ok = (cov[idx] == 0x00) & (d > zero(A)) & isfinite(d) & isfinite(g)
                if ok
                    μ = mu0
                    if hassp
                        xh = ChemistryKernels.decode_log2sp(Float32, sp1[idx])
                        xm = ChemistryKernels.decode_log2sp(Float32, sp2[idx])
                        # particles per m_H: HI + 2·HII + H2/2 + neutral He
                        μ = 1.0f0 / max(fh + xh - 0.5f0 * xm + 0.25f0 * (1.0f0 - fh), 1.0f-3)
                    end
                    gm = max(g, zero(A)) * A(μ)
                    d2 = d * d
                    s1 += d; s2 += d2; s3 += d2 * d
                    w1 += gm; w2 += gm * d; w3 += gm * d2
                end
            end
            ds = Float64(Dsc[slot]); gs = Float64(Gsc[slot])
            a1 += Float64(s1) * ds; a2 += Float64(s2) * ds * ds
            a3 += Float64(s3) * ds * ds * ds
            b1 += Float64(w1) * gs; b2 += Float64(w2) * gs * ds
            b3 += Float64(w3) * gs * ds * ds
        end
        o = Int(t0) * ZM_NGAS
        E[o + 1] = a1 * dl; E[o + 2] = a2 * dl; E[o + 3] = a3 * dl
        tf = dl * tfac
        E[o + 4] = b1 * tf; E[o + 5] = b2 * tf; E[o + 6] = b3 * tf
    end
end

# S = E + ¼ Σ(2×2) S_child  (per channel; `child` = 0 ⇒ quadrant has no finer data)
@kernel function _zm_restrict_k!(S, @Const(E), @Const(Sc), @Const(child), hask::Bool,
                                 nch::Int32, B::Int32)
    t = @index(Global)
    t0 = Int(t) - 1
    Bi = Int(B); B2 = Bi * Bi; Bh = Bi >> 1; nc = Int(nch)
    c = t0 % nc; pp = t0 ÷ nc
    p0 = pp % B2; fp = pp ÷ B2
    u = p0 % Bi; v = p0 ÷ Bi
    @inbounds begin
        acc = E[t0 + 1]
        if hask
            ci = Int(child[4fp + (u >= Bh ? 1 : 0) + (v >= Bh ? 2 : 0) + 1])
            if ci != 0
                cu = 2 * (u % Bh); cv = 2 * (v % Bh)
                cb = (ci - 1) * B2
                acc += 0.25 * (Sc[(cb + cv * Bi + cu) * nc + c + 1] +
                               Sc[(cb + cv * Bi + cu + 1) * nc + c + 1] +
                               Sc[(cb + (cv + 1) * Bi + cu) * nc + c + 1] +
                               Sc[(cb + (cv + 1) * Bi + cu + 1) * nc + c + 1])
            end
        end
        S[t0 + 1] = acc
    end
end

# NGP mass deposit of the particles classified to this level (plev == lid)
@kernel function _zm_ngp_k!(cnt, @Const(px), @Const(py), @Const(pz), @Const(pm),
                            @Const(plev), @Const(pkey), @Const(pslot), nkey::Int32,
                            usepm::Bool, mass::Float32, N::Float32, Nmax::Int32,
                            B::Int32, lid::UInt8)
    p = @index(Global)
    @inbounds if plev[p] == lid
        cx = min(unsafe_trunc(Int32, px[p] * N), Nmax)
        cy = min(unsafe_trunc(Int32, py[p] * N), Nmax)
        cz = min(unsafe_trunc(Int32, pz[p] * N), Nmax)
        key = Int64(cx ÷ B) | (Int64(cy ÷ B) << 21) | (Int64(cz ÷ B) << 42)
        slot = _lookup_slot(pkey, pslot, nkey, key)
        if slot != Int32(0)
            idx = (Int(slot) - 1) * Int(B) * Int(B) * Int(B) +
                  (Int(cz % B) * Int(B) + Int(cy % B)) * Int(B) + Int(cx % B) + 1
            KA.@atomic cnt[idx] += usepm ? pm[p] : mass
        end
    end
end

@kernel function _zm_project_dm_k!(E, @Const(cnt), @Const(colstart), @Const(colslot),
                                   a::Int32, B::Int32, invdx3::Float64, dl::Float64)
    t = @index(Global)
    t0 = Int32(t) - Int32(1)
    B2 = B * B
    fp = t0 ÷ B2; p0 = t0 % B2
    u = p0 % B; v = p0 ÷ B
    Bi = Int(B)
    @inbounds begin
        a1 = 0.0; a2 = 0.0; a3 = 0.0
        for c in colstart[fp + Int32(1)]:(colstart[fp + Int32(2)] - Int32(1))
            base = (Int(colslot[c + Int32(1)]) - 1) * Bi * Bi * Bi
            for w in Int32(0):(B - Int32(1))
                i = Int(a == Int32(1) ? w : u)
                j = Int(a == Int32(1) ? u : (a == Int32(2) ? w : v))
                k = Int(a == Int32(3) ? w : v)
                ρ = Float64(cnt[base + (k * Bi + j) * Bi + i + 1]) * invdx3
                a1 += ρ; a2 += ρ * ρ; a3 += ρ * ρ * ρ
            end
        end
        o = Int(t0) * ZM_NDM
        E[o + 1] = a1 * dl; E[o + 2] = a2 * dl; E[o + 3] = a3 * dl
    end
end

# ── gas tap ───────────────────────────────────────────────────────────────────
function _zm_restrict!(mv::ZoomMovie, hier::AMRHierarchy, l::Int, dm::Bool)
    lev = hier.levels[l + 1]; zl = mv.levels[l + 1]::ZMLevel
    hask = _zm_haskids(hier, l)
    zc = hask ? _zm_level!(mv, hier, l + 1) : nothing
    nch = dm ? ZM_NDM : ZM_NGAS
    for a in 1:3
        vw = zl.views[a]
        isempty(vw.keys) && continue
        cv = hask ? zc.views[a] : nothing
        _zm_link_children!(lev, vw, cv, hask ? zc.epoch : 0)
        E = dm ? vw.Ed : vw.E; S = dm ? vw.Sd : vw.S
        Sc = hask ? (dm ? cv.Sd : cv.S) : E                 # dummy when no children
        _zm_restrict_k!(lev.be)(S, E, Sc, vw.child, hask, Int32(nch), Int32(hier.B);
                                ndrange = length(E))
    end
    return nothing
end

"""
    zoommovie_tap!(mv, hier, l)

Recompute level `l`'s gas layers: project the leaf cells (E), then fold in the
children's subtree images (S).  The children must be synchronized with level
`l` (true at the end of a level substep); a child whose images are stale (fresh
registry after a regrid) is tapped first.
"""
function zoommovie_tap!(mv::ZoomMovie, hier::AMRHierarchy, l::Int)
    lev = hier.levels[l + 1]
    isempty(lev.live) && return nothing
    isempty(lev.Ge) && return nothing                       # gravity_only: no gas
    zl = _zm_level!(mv, hier, l)
    hask = _zm_haskids(hier, l)
    if hask
        zc = _zm_level!(mv, hier, l + 1)
        zc.valid || zoommovie_tap!(mv, hier, l + 1)
    end
    cov = _cov_mask!(hier, l)
    hassp = lev.nsp >= 2
    # no species: a typed 1-element stand-in (the kernel never reads it, but the
    # GPU compiler still needs a UInt16 element type for the dead decode branch)
    sp1 = hassp ? lev.sp[1] : get!(() -> device_zeros(lev.be, UInt16, (1,)), lev.tabs, :zm_nosp)
    sp2 = hassp ? lev.sp[2] : sp1
    z = eltype(lev.D) === Float16 ? 0.0f0 : 0.0
    dl = level_dx(hier, l)
    for a in 1:3
        vw = zl.views[a]
        _zm_project_gas_k!(lev.be)(vw.E, lev.D, lev.Ge, sp1, sp2, cov, vw.colstart,
                                   vw.colslot, lev.Dsc, lev.Gsc, z, hassp,
                                   Float32(mv.fh), Float32(mv.mu), Int32(a),
                                   Int32(hier.B), Int32(lev.ng), Int32(lev.nd),
                                   Int32(lev.stride), dl, mv.temp_fac;
                                   ndrange = hier.B^2 * length(vw.keys))
    end
    _zm_restrict!(mv, hier, l, false)
    zl.valid = true
    zl.stamp = (mv.root, Int64(l), Int64(hier.nstep[l + 1]))
    mv.ntaps[l + 1] += 1
    mv.ontap === nothing || mv.ontap(mv, hier, l)
    return nothing
end

"Recompute every level's gas layers, fine → coarse (after ICs / a root regrid)."
function zoommovie_refresh!(mv::ZoomMovie, hier::AMRHierarchy)
    ot = mv.ontap; mv.ontap = nothing          # a recomputation, not a clock event
    try
        for l in (length(hier.levels) - 1):-1:0
            zoommovie_tap!(mv, hier, l)
        end
    finally
        mv.ontap = ot
    end
    return mv
end

# hook body for advance_level_w! (kept out of line: the Ref is untyped)
function _zoommovie_hook!(hier::AMRHierarchy, l::Int)
    mv = ZOOMMOVIE[]
    mv === nothing && return nothing
    lev = hier.levels[l + 1]
    t = _tic(lev.be)
    zoommovie_tap!(mv::ZoomMovie, hier, l)
    _toc(lev.be, :zoommovie, l, t)
    return nothing
end

# hook body for the per-substep grow-only refinement in advance_level_w!
function _zoommovie_regrid_hook!(hier::AMRHierarchy, l::Int)
    mv = ZOOMMOVIE[]
    (mv === nothing || (mv::ZoomMovie).onregrid === nothing) && return nothing
    lev = hier.levels[l + 1]
    t = _tic(lev.be)
    mv.onregrid(mv, hier, l)
    _toc(lev.be, :zoommovie, l, t)
    return nothing
end

# ── dark matter (NGP) ─────────────────────────────────────────────────────────
"""
    zoommovie_dm!(mv, hier, parts; mass_code)

Recompute the dark-matter layers of every level from the global particle SoA:
each particle is assigned NGP to its cell on the FINEST level covering it (down
to `particle_lmax`), so every level's exclusive layer holds exactly the
particles that live there; D_n = ∫ρ_dmⁿ dl with ρ_dm = Σm/dx_l³ per cell.
`mass_code` as in `deposit_particles_level!` (scalar or per-particle vector).
Call whenever the particles have moved (root-step cadence in the drivers).
"""
function zoommovie_dm!(mv::ZoomMovie, hier::AMRHierarchy, parts; mass_code)
    np = length(parts.px)
    (mv.plev === nothing || length(mv.plev) != np) &&
        (mv.plev = device_zeros(hier.be, UInt8, (np,)))
    L = length(hier.levels) - 1
    lpm = min(L, particle_lmax(hier))
    particle_levels!(hier, parts, mv.plev; lmax_dm = lpm)
    usepm = mass_code isa AbstractVector
    B = hier.B
    for l in L:-1:0
        lev = hier.levels[l + 1]
        isempty(lev.live) && continue
        zl = _zm_level!(mv, hier, l)
        if l <= lpm
            n3 = lev.cap * B^3
            (zl.cnt === nothing || length(zl.cnt) != n3) &&
                (zl.cnt = device_zeros(lev.be, Float32, (n3,)))
            fill!(zl.cnt, 0.0f0)
            haskey(lev.tabs, :pkey) || build_block_lookup!(hier, l)
            Nl = hier.nbase[1] * 2^l
            for r in ptile_ranges(np)
                pm = usepm ? view(mass_code, r) : view(parts.px, r)
                _zm_ngp_k!(lev.be)(zl.cnt, view(parts.px, r), view(parts.py, r),
                                   view(parts.pz, r), pm, view(mv.plev, r),
                                   lev.tabs[:pkey], lev.tabs[:pslot],
                                   Int32(length(lev.live)), usepm,
                                   usepm ? 0.0f0 : Float32(mass_code), Float32(Nl),
                                   Int32(Nl - 1), Int32(B), UInt8(l); ndrange = length(r))
            end
            dx = level_dx(hier, l)
            for a in 1:3
                vw = zl.views[a]
                _zm_project_dm_k!(lev.be)(vw.Ed, zl.cnt, vw.colstart, vw.colslot,
                                          Int32(a), Int32(B), 1.0 / dx^3, dx;
                                          ndrange = B^2 * length(vw.keys))
            end
        else
            for a in 1:3
                fill!(zl.views[a].Ed, 0.0)
            end
        end
        _zm_restrict!(mv, hier, l, true)
    end
    return mv
end

# ── host access ───────────────────────────────────────────────────────────────
"""
    zoommovie_layers(mv, l, axis; dm = false) -> (keys, E, S)

Host copies of level `l`'s layers for line-of-sight `axis`: `keys[f]` is the
footprint lattice coordinate (origin÷B on the two image axes) and `E`, `S` are
`(channel, u, v, footprint)` Float64 arrays.
"""
function zoommovie_layers(mv::ZoomMovie, l::Int, axis::Int; dm::Bool = false)
    zl = mv.levels[l + 1]::ZMLevel
    vw = zl.views[axis]
    nfp = length(vw.keys)
    nch = dm ? ZM_NDM : ZM_NGAS
    B = nfp == 0 ? 0 : isqrt(length(vw.E) ÷ (ZM_NGAS * nfp))
    sh(a) = reshape(to_host(a), nch, B, B, nfp)
    return (keys = copy(vw.keys), E = sh(dm ? vw.Ed : vw.E), S = sh(dm ? vw.Sd : vw.S))
end

"""
    zoommovie_composite(mv, l, axis, key; dm = false, lmin = 0) -> (channel, u, v) image

The full column at level-`l` resolution over footprint `key`: the subtree image
S_l plus the exclusive layers of the coarser levels `lmin ≤ l' < l` sampled at
the ancestor pixel.  Raising `lmin` drops the far-field column of the coarse
levels (the viewer's depth control).  Host-side reference compositor.
"""
function zoommovie_composite(mv::ZoomMovie, l::Int, axis::Int, key::NTuple{2,UInt128};
                             dm::Bool = false, lmin::Int = 0)
    lays = Dict{Tuple{Int,Int},Any}((lc, axis) => zoommovie_layers(mv, lc, axis; dm) for lc in lmin:l)
    return _zm_composite_from(lays, l, axis, key, lmin)
end

# composite from a table (level, axis) → (keys, E, S) of host layers
function _zm_composite_from(lays, l::Int, axis::Int, key::NTuple{2,UInt128}, lmin::Int)
    lay = lays[(l, axis)]
    f = findfirst(==(key), lay.keys)
    f === nothing && error("no footprint $key on level $l (axis $axis)")
    img = lay.S[:, :, :, f]
    B = size(img, 2)
    for lc in (l - 1):-1:lmin
        sh = l - lc
        layc = lays[(lc, axis)]
        # level-l pixel (key·B + p) ↦ level-lc pixel (… >> sh); one footprint spans ≤ 1 ancestor footprint
        g0 = (key[1] * UInt128(B), key[2] * UInt128(B))
        fc = findfirst(==(((g0[1] >> sh) ÷ UInt128(B), (g0[2] >> sh) ÷ UInt128(B))), layc.keys)
        fc === nothing && continue
        for v in 0:B-1, u in 0:B-1
            gu = (g0[1] + UInt128(u)) >> sh; gv = (g0[2] + UInt128(v)) >> sh
            @views img[:, u + 1, v + 1] .+= layc.E[:, Int(gu % UInt128(B)) + 1,
                                                   Int(gv % UInt128(B)) + 1, fc]
        end
    end
    return img
end

"""
    zoommovie_dump(path, mv, hier; extra = NamedTuple())

Raw (uncompressed, host Float64) dump of every level's layers — the milestone-1
validation/inspection product; the streaming container replaces it.
"""
function zoommovie_dump(path::AbstractString, mv::ZoomMovie, hier::AMRHierarchy;
                        extra = NamedTuple())
    levels = Any[]
    for l in 0:length(mv.levels)-1
        zl = mv.levels[l + 1]
        (zl === nothing || l + 1 > length(hier.levels) ||
         isempty(hier.levels[l + 1].live)) && continue
        push!(levels, (l = l, stamp = zl.stamp,
                       gas = ntuple(a -> zoommovie_layers(mv, l, a), 3),
                       dm  = ntuple(a -> zoommovie_layers(mv, l, a; dm = true), 3)))
    end
    open(path, "w") do io
        Serialization.serialize(io, (version = 1, B = hier.B, nbase = hier.nbase,
                                     box = hier.box, temp_fac = mv.temp_fac,
                                     gas_channels = ZM_GAS_CHANNELS,
                                     dm_channels = ZM_DM_CHANNELS,
                                     root = mv.root, levels = levels, extra = extra))
    end
    return path
end
