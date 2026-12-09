# Mask-shaped fine tiers (ic-l29, docs/zoomlpt/reports/ic_mask_l29.md).
#
# The spherical tier shells of `many_level_layout` / `tiered_sources` (tier j = Lagrangian shell r_in <= s < r_out about the target) are replaced, for the FINEST K tiers,
# by nested regions of a lattice mask: the Lagrangian region of the collapsing halo (occupied cells of the coarse lattice, e.g. the level-24 tier-0 cells of the
# 3 R200 set of scripts/gas/deepdm_lagrangian.py) dilated by `dil` cells = R_0 (the region of the finest tier), then R_j = dilate(R_{j-1}, buf_j) (buffer shells of
# `buf_j` coarse cells per tier, like MUSIC's region_convex_hull refinement).  The octree rule of `tiered_sources` ("selected = acceptable(c) && !acceptable(parent(c))")
# only needs, per level, the predicate acceptable_l(c) = "the cube of c lies outside the region that must be resolved finer than l".  For a sphere that is
# min-distance >= rin[l]; for a mask level the regions are unions of cells of the COARSE lattice (level `lvl`), every cell of a level >= lvl lies in exactly one coarse
# cell, so the predicate is one lookup `!R[coarse cell]`.  The selected cells still tile the periodic box exactly, so every consumer of the tiered sources (nested_setup,
# hybrid_particles, the table, ICs) is unchanged.
#
# Cell indices are GLOBAL integer lattice indices (mod 2^lvl): exact, independent of the patch centre.

export region_extent_axes, make_rim_trim, mask_layout, region_extent_about, mask_centre, TierRegion, TierMask, region_has, region_local, dilate_region, erode_region, region_bbox, build_tier_mask, tier_mask_cells, region_axis_index, region_linf, write_tier_mask, read_tier_mask, mask_rin!, tier_of_mask_cell, mask_shell_check, ntiers
"""
    TierRegion(lvl, lo, inside)

A set of cells of the level-`lvl` lattice: `inside[i,j,k]` is the cell with global index `lo .+ (i-1, j-1, k-1)` (mod 2^lvl).  Cells outside the array are not in the set.
"""
struct TierRegion
    lvl::Int
    lo::NTuple{3,Int}
    inside::Array{Bool,3}
end
"number of cells"
Base.length(R::TierRegion) = count(R.inside)
"membership of the cell with global (mod 2^lvl) indices t1, t2, t3"
@inline function region_has(R::TierRegion, t1::Integer, t2::Integer, t3::Integer)
    nl = 1 << R.lvl; s = size(R.inside)
    i = mod(Int(t1) - R.lo[1], nl) + 1; i <= s[1] || return false
    j = mod(Int(t2) - R.lo[2], nl) + 1; j <= s[2] || return false
    k = mod(Int(t3) - R.lo[3], nl) + 1; k <= s[3] || return false
    return @inbounds R.inside[i, j, k]
end
"1-based local index of the global cell index `t` along axis `a` (0 when outside the array)"
@inline function region_local(R::TierRegion, a::Int, t::Integer)
    i = mod(Int(t) - R.lo[a], 1 << R.lvl) + 1
    return i <= size(R.inside, a) ? i : 0
end

"""
    dilate_region(R, n) -> TierRegion

Chebyshev (cube) dilation by `n` cells (the 3x3x3 structuring element applied `n` times), three separable window passes.
"""
function dilate_region(R::TierRegion, n::Integer)
    n <= 0 && return R
    s = size(R.inside); ns = s .+ 2n
    A = falses(ns...); A[n+1:n+s[1], n+1:n+s[2], n+1:n+s[3]] .= R.inside
    for ax in 1:3
        B = falses(ns...); m = ns[ax]
        for I in CartesianIndices(A)
            A[I] || continue
            t = I[ax]
            for d in max(1, t - n):min(m, t + n)
                J = ntuple(a -> a == ax ? d : I[a], 3); B[J...] = true
            end
        end
        A = B
    end
    return TierRegion(R.lvl, R.lo .- n, Array{Bool,3}(A))
end

"axis-aligned bounding box of the region: (lo, hi) global cell indices (inclusive, unwrapped from `lo`)"
function region_bbox(R::TierRegion)
    I = findall(R.inside); isempty(I) && error("region_bbox: empty region")
    lo = ntuple(a -> minimum(c[a] for c in I), 3); hi = ntuple(a -> maximum(c[a] for c in I), 3)
    return (R.lo .+ lo .- 1, R.lo .+ hi .- 1)
end
"erode by `n` cells: cells whose whole (2n+1)^3 neighbourhood is inside the region (the outside of the array counts as outside).  Separable window test by prefix sums: O(cells) in the region's own array, independent of n (n larger than the half-width gives the empty set)"
function erode_region(R::TierRegion, n::Integer)
    n <= 0 && return R
    A = R.inside; s = size(A)
    any(a -> 2n + 1 > s[a], 1:3) && return TierRegion(R.lvl, R.lo, falses(s...) |> Array{Bool,3})        # the window does not fit in one direction: nothing survives
    cur = A
    for ax in 1:3
        m = s[ax]; out = falses(s...)
        cs = cumsum(Int32.(cur); dims=ax)                                  # count of true cells up to and including i along the axis
        for I in CartesianIndices(cur)
            i = I[ax]; (i - n >= 1 && i + n <= m) || continue
            hi = cs[I]; lo = i - n - 1 >= 1 ? cs[CartesianIndex(ntuple(a -> a == ax ? i - n - 1 : I[a], 3))] : Int32(0)
            hi_ = cs[CartesianIndex(ntuple(a -> a == ax ? i + n : I[a], 3))]
            out[I] = (hi_ - lo) == 2n + 1
        end
        cur = Array{Bool,3}(out)
    end
    return TierRegion(R.lvl, R.lo, cur)
end

"""
    TierMask

`lvl` = the coarse lattice level of the mask cells; `lmax` the finest particle level; `tier_levels[j+1] = lmax - j` the level of mask tier j (j = 0..K-1, finest first);
`regions[j+1]` = R_j, the OUTER region of tier j (tier j holds the cells of R_j \\ R_{j-1}); `base` the undilated mask; `dil`, `buf` the dilations.
The level `lmax - K` (= `lvl` when K = lmax - lvl) is the first level outside the mask tiers: its cells are acceptable outside R_{K-1}.
"""
struct TierMask
    lvl::Int
    lmax::Int
    tier_levels::Vector{Int}
    regions::Vector{TierRegion}
    base::TierRegion
    dil::Int
    buf::Vector{Int}
end
ntiers(m::TierMask) = length(m.regions)

"""
    build_tier_mask(cells, lvl; lmax, K = lmax - lvl, dil = 2, buf = 2) -> TierMask

`cells` = 3 x N global level-`lvl` cell indices of the Lagrangian mask (any duplicates are merged).  R_0 = dilate(mask, dil); R_j = dilate(R_{j-1}, buf[j]) (`buf` an Int
or a vector of K-1).
"""
function build_tier_mask(cells::AbstractMatrix{<:Integer}, lvl::Int; lmax::Int, K::Int=lmax - lvl, dil::Int=2, buf=2)
    size(cells, 1) == 3 || error("build_tier_mask: cells must be 3 x N")
    nl = 1 << lvl
    # unwrap about the first cell so a region across the box edge stays contiguous
    c0 = Int.(cells[:, 1]); rel = Matrix{Int}(undef, 3, size(cells, 2))
    for e in axes(cells, 2), a in 1:3; rel[a, e] = mod(Int(cells[a, e]) - c0[a] + nl ÷ 2, nl) - nl ÷ 2; end
    lo = ntuple(a -> minimum(rel[a, :]), 3); hi = ntuple(a -> maximum(rel[a, :]), 3)
    A = zeros(Bool, (hi .- lo .+ 1)...)
    for e in axes(rel, 2); A[rel[1, e]-lo[1]+1, rel[2, e]-lo[2]+1, rel[3, e]-lo[3]+1] = true; end
    base = TierRegion(lvl, ntuple(a -> mod(c0[a] + lo[a], nl), 3), A)
    bufv = buf isa Integer ? fill(Int(buf), max(K - 1, 0)) : Int.(collect(buf))
    length(bufv) == max(K - 1, 0) || error("build_tier_mask: need K-1 = $(K - 1) buffers")
    regs = TierRegion[dilate_region(base, dil)]
    for j in 2:K; push!(regs, dilate_region(regs[end], bufv[j-1])); end
    return TierMask(lvl, lmax, collect(lmax:-1:lmax-K+1), regs, base, dil, bufv)
end

"""
    tier_mask_cells(q, origin, lvl) -> 3 x N Int matrix

Global level-`lvl` cell indices of Lagrangian points `q` (3 x N, h^-1 Mpc, relative to the lattice `origin` of a hierarchy: `ic.origin`, `lattice_origin`).
"""
function tier_mask_cells(q::AbstractMatrix{<:Real}, origin, lvl::Int)
    size(q, 1) == 3 || error("tier_mask_cells: q must be 3 x N")
    origin.level == lvl || error("tier_mask_cells: origin level $(origin.level) != lvl $lvl")
    N = size(q, 2); out = Matrix{Int}(undef, 3, N); nl = Int128(1) << lvl
    for e in 1:N
        la = lattice_absolute_position(origin, (Float64(q[1, e]), Float64(q[2, e]), Float64(q[3, e])))
        for a in 1:3; out[a, e] = Int(mod(la.cell[a], nl)); end
    end
    return out
end

# --- per-level selection tables used by tiered_geometry / tiered_sources ------------------------------------------------------------------------------------------
"""
    region_axis_index(R, l, st, n) -> NTuple{3,Vector{Int}}

For a level-`l` (>= R.lvl) patch with true start `st` and size `n`: per axis the 1-based local index into `R.inside` of the coarse cell containing each patch cell (0 = outside
the array, hence not in the region).  `shift` extra right-shifts apply to the parent (level l-1) lookup.
"""
function region_axis_index(R::TierRegion, l::Int, st, n; shift::Int=0)
    l >= R.lvl || error("region_axis_index: level $l below the mask lattice level $(R.lvl)")
    s = l - R.lvl + shift; nl = 1 << l
    return ntuple(a -> [region_local(R, a, (mod(Int(st[a]) + i - 1, nl)) >> s) for i in 1:n[a]], 3)
end

"bounding half-extents about `c` (3 floats, h^-1 Mpc) of a region of coarse cells: max over axes of max |edge - c| (the L-infinity radius of the region about c)"
function region_linf(R::TierRegion, origin, c::AbstractVector{<:Real}=zeros(3))
    lo, hi = region_bbox(R); dx = origin.boxlength / 2.0^R.lvl
    # position of the origin in cell units of the region lattice (origin.level == R.lvl is required; otherwise the caller passes the lattice position)
    o = ntuple(a -> Float64(origin.idx2[a]) / 2.0^(origin.level - R.lvl + 1), 3)
    ext = 0.0
    for a in 1:3
        el = ((lo[a] - o[a]) * dx - c[a]); eh = ((hi[a] + 1 - o[a]) * dx - c[a])
        ext = max(ext, abs(el), abs(eh))
    end
    return ext
end

# --- HDF5 --------------------------------------------------------------------------------------------------------------------------------------------------------
"write the mask into the open HDF5 group/file `h` (group `tiermask`)"
function write_tier_mask(h, m::TierMask)
    g = HDF5.create_group(h, "tiermask")
    HDF5.attributes(g)["lvl"] = m.lvl; HDF5.attributes(g)["lmax"] = m.lmax; HDF5.attributes(g)["dil"] = m.dil
    g["tier_levels"] = m.tier_levels; g["buf"] = m.buf
    for (name, R) in [("base", m.base); [("R$(j-1)", R) for (j, R) in enumerate(m.regions)]]
        gg = HDF5.create_group(g, name); gg["lo"] = collect(R.lo); gg["inside"] = UInt8.(R.inside)
    end
    return nothing
end
"read a mask written by `write_tier_mask` from the open HDF5 object `h`"
function read_tier_mask(h)
    g = h["tiermask"]; at = HDF5.attributes(g); lvl = Int(read(at["lvl"])); lmax = Int(read(at["lmax"])); tl = Int.(read(g["tier_levels"]))
    rd(name) = (gg = g[name]; TierRegion(lvl, Tuple(Int.(read(gg["lo"]))), Array{Bool,3}(read(gg["inside"]) .!= 0x00)))
    regs = [rd("R$(j)") for j in 0:length(tl)-1]
    return TierMask(lvl, lmax, tl, regs, rd("base"), Int(read(at["dil"])), Int.(read(g["buf"])))
end
"read the mask from an HDF5 file path (nothing when the file has no `tiermask` group)"
function read_tier_mask(path::AbstractString)
    return HDF5.h5open(path, "r") do h; haskey(h, "tiermask") ? read_tier_mask(h) : nothing; end
end

"""
    mask_rin!(rin, m::TierMask) -> rin

Install the mask regions into a `tier_rin` dictionary: `rin[lmax - j]` for j = 1..K gets R_{j-1} (acceptable = outside the region that is resolved finer), `rin[lmax]` stays 0.
"""
function mask_rin!(rin::AbstractDict, m::TierMask)
    rin[m.lmax] = 0.0
    for j in 1:ntiers(m); rin[m.lmax-j] = m.regions[j]; end
    return rin
end

"""
    tier_of_mask_cell(m, t1, t2, t3) -> Int

Mask tier (0 = finest) of the coarse cell (global level-`m.lvl` indices), or K (= `ntiers(m)`) when it lies outside every region.
"""
function tier_of_mask_cell(m::TierMask, t1, t2, t3)
    for j in 1:ntiers(m)
        region_has(m.regions[j], t1, t2, t3) && return j - 1
    end
    return ntiers(m)
end

"""
    mask_shell_check(m; min_cells, what) -> NamedTuple

HARD rule (the mask analogue of `tier_shell_check`): every shell R_j \\ R_{j-1} must be at least `min_cells` coarse cells thick (Chebyshev), i.e. R_{j-1} dilated by
min_cells-1 is inside R_j.  Returns the smallest thickness.
"""
function mask_shell_check(m::TierMask; min_cells::Int=1, what::AbstractString="mask")
    thick = Int[]
    for j in 2:ntiers(m); push!(thick, m.buf[j-1]); end
    bad = findall(<(min_cells), thick)
    isempty(bad) || error("$what: mask shell(s) $(bad .+ 1) are $(thick[bad]) coarse cells thick, rule needs >= $min_cells")
    # explicit containment check R_{j-1} dilated by thick_j == R_j
    for j in 2:ntiers(m)
        D = dilate_region(m.regions[j-1], m.buf[j-1])
        ok = all(c -> region_has(m.regions[j], (D.lo .+ Tuple(c) .- 1)...), findall(D.inside))
        ok || error("$what: R_$(j - 1) dilated by $(m.buf[j-1]) is not inside R_$(j - 1) of the next tier")
    end
    return (; ok=true, min_thickness=isempty(thick) ? m.dil : minimum(thick))
end

# --- generic octree selection (spherical and/or mask levels) ---------------------------------------------------------------------------------------------------------
# acceptable_l(c) as a type-stable callable per level; `select_cells` is the loop of `tiered_sources` / `tiered_geometry` with those predicates (same selection rule and
# order: k outer, j, i inner; linear index i + n1 ((j-1) + n2 (k-1))).  The all-spherical case keeps the original loops (bit-identical) in the callers.
struct AccS
    r2::Float64
    c::NTuple{3,Vector{Float64}}        # per-axis squared distance terms of the cube to the target
end
struct AccR
    R::TierRegion
    ix::NTuple{3,Vector{Int}}
end
@inline acceptable(a::AccS, i, j, k) = @inbounds (a.c[1][i] + a.c[2][j] + a.c[3][k] >= a.r2)
@inline function acceptable(a::AccR, i, j, k)
    @inbounds p = a.ix[1][i]; @inbounds q = a.ix[2][j]; @inbounds r = a.ix[3][k]
    return !(p > 0 && q > 0 && r > 0 && @inbounds a.R.inside[p, q, r])
end
_clterm(q, h) = (v = abs(q) - h; v > 0 ? v * v : 0.0)
"acceptable predicate of level `l` for the entry `rinl` (a radius or a TierRegion); `ax` = per-axis cell-centre offsets of the cells being tested (cell half-size `h`), `st`/`n` their true start/size"
function make_acceptable(rinl, l::Int, ax, h::Float64, st, n)
    rinl isa TierRegion && return AccR(rinl, region_axis_index(rinl, l, st, n))
    return AccS(Float64(rinl)^2, ntuple(a -> [_clterm(x, h) for x in ax[a]], 3))
end
"""
    select_cells(l, rin, st, n, ax, pax, dx, hasparent, smax) -> Vector{Int}

Linear indices of the level-`l` patch cells that are acceptable and whose parent is not (and, optionally, within `smax`), for `rin` a Dict level -> radius | TierRegion.
`ax`/`pax` as in `tiered_geometry` (cell / parent cell-centre offsets per axis).
"""
function select_cells(l::Int, rin::AbstractDict, st, n, ax, pax, dx::Float64, hasparent::Bool, smax::Real)
    own = make_acceptable(rin[l], l, ax, dx / 2, st, n)
    par = if hasparent && rin[l-1] isa TierRegion
        AccR(rin[l-1], region_axis_index(rin[l-1], l, st, n))
    elseif hasparent
        AccS(Float64(rin[l-1])^2, ntuple(a -> [_clterm(x, dx) for x in pax[a]], 3))
    else
        AccS(Inf, ntuple(a -> zeros(0), 3))          # never acceptable: the root level has no parent to exclude
    end
    sm2 = Float64(smax)^2; cs = ntuple(a -> [_clterm(x, dx / 2) for x in ax[a]], 3)
    return _select_kernel(own, par, cs, sm2, Tuple(n))
end
function _select_kernel(own, par, cs, sm2::Float64, n)
    per = [Int[] for _ in 1:n[3]]
    Threads.@threads for k in 1:n[3]
        out = per[k]
        @inbounds for j in 1:n[2], i in 1:n[1]
            acceptable(own, i, j, k) || continue
            isinf(sm2) || cs[1][i] + cs[2][j] + cs[3][k] < sm2 || continue
            acceptable(par, i, j, k) && continue
            push!(out, i + n[1] * ((j - 1) + n[2] * (k - 1)))
        end
    end
    return reduce(vcat, per)
end

# --- layout -----------------------------------------------------------------------------------------------------------------------------------------------------------
"L-infinity extent (h^-1 Mpc) of the region about the absolute position `c` (3 floats): max over axes of the distance to the farther face of the bounding box"
function region_extent_about(R::TierRegion, boxlength::Real, c)
    lo, hi = region_bbox(R); dm = boxlength / 2.0^R.lvl
    return maximum(max(abs(lo[a] * dm - c[a]), abs((hi[a] + 1) * dm - c[a])) for a in 1:3)
end
"per-axis extent (h^-1 Mpc) of the region about the absolute position `c`: max(|lower face - c|, |upper face - c|) on every axis (the L-infinity extent is the maximum of the three)"
function region_extent_axes(R::TierRegion, boxlength::Real, c)
    lo, hi = region_bbox(R); dm = boxlength / 2.0^R.lvl
    return ntuple(a -> max(abs(lo[a] * dm - c[a]), abs((hi[a] + 1) * dm - c[a])), 3)
end
"centre (absolute, h^-1 Mpc) of the bounding box of the outermost region"
function mask_centre(m::TierMask, boxlength::Real)
    lo, hi = region_bbox(m.regions[end]); dm = boxlength / 2.0^m.lvl
    return ntuple(a -> (lo[a] + hi[a] + 1) / 2 * dm, 3)
end

"""
    mask_layout(m::TierMask; R_f, R_T, L, n_tiers_sph, levelmin, centre = mask_centre(m, L), margin_cells = 2, kw...) -> NamedTuple

The tier layout of the mask hybrid: the K finest tiers (levels lmax .. lmax-K+1) are the nested mask regions, the next `n_tiers_sph` tiers are the spherical tiers of
`many_level_layout` at the mask lattice level (= the ordinary layout of a level-`m.lvl` run, bit-for-bit the same radii, h_top, NB, R_S), re-indexed j -> j + K (the spacing
d_j = dx_f 2^j is unchanged).  The mask tiers' `r_in`/`r_out` are the L-infinity extents of R_{j-1}/R_j about `centre` (+ `margin_cells` mask cells for the snapping of the MUSIC
patch centre): they enter the MUSIC patch rule `r_out + 3.5 d <= 0.7 G` exactly as the sphere radii do (a cubic patch of half-width G holds a cube of half-width 0.7 G).
Errors if the outermost mask region is not inside the sphere R_f.
"""
function mask_layout(m::TierMask; R_f::Real, R_T::Real, L::Real, n_tiers_sph::Int, levelmin::Int, centre=mask_centre(m, L), margin_cells::Real=2.0, kw...)
    K = ntiers(m); dm = L / 2.0^m.lvl; dxf = L / 2.0^m.lmax
    m.lmax - K == m.lvl || error("mask_layout: the mask tiers must end at the mask lattice level (lmax - K = $(m.lmax - K) != $(m.lvl))")
    lay = many_level_layout(; R_f, R_T, dx_f=dm, L, levelmin, n_tiers=n_tiers_sph, kw...)
    lay.lmax == m.lvl || error("mask_layout: sphere layout lmax $(lay.lmax) != $(m.lvl)")
    ext = [region_extent_about(R, L, centre) + margin_cells * dm for R in m.regions]
    axx = [region_extent_axes(R, L, centre) .+ margin_cells * dm for R in m.regions]           # per-axis extents (anisotropic patches)
    # corner distance of the outermost region must stay inside R_f (the sphere tier it is carved out of)
    lo, hi = region_bbox(m.regions[end]); rc = sqrt(sum(max(abs(lo[a] * dm - centre[a]), abs((hi[a] + 1) * dm - centre[a]))^2 for a in 1:3))
    rc < R_f || error("mask_layout: the outermost mask region reaches $(round(rc, sigdigits=4)) from the centre, beyond the sphere tier R_f = $R_f")
    tiers = Any[]
    for j in 0:K-1
        d = dxf * 2.0^j; cells = length(m.regions[j+1]) - (j == 0 ? 0 : length(m.regions[j]))
        push!(tiers, (; j, level=m.lmax - j, d, mass_ratio=8^j, r_in=j == 0 ? 0.0 : ext[j], r_out=ext[j+1], r_axes=axx[j+1], n_part=cells * (dm / d)^3,
                      eps=tier_softening(d), n_cells_music=NaN, G=NaN, used=NaN, mask=true))
    end
    for t in lay.tiers
        j = t.j + K; d = dxf * 2.0^j
        abs(d / t.d - 1) < 1e-12 || error("mask_layout: spacing mismatch")
        push!(tiers, merge(t, (; j, level=m.lmax - j, mass_ratio=8^j, mask=false, r_axes=(t.r_out, t.r_out, t.r_out))))
    end
    return merge(lay, (; tiers, J=lay.J + K, lmax=m.lmax, dx_f=dxf, n_total=sum(t -> t.n_part, tiers), K_mask=K, mask_ext=ext, mask_centre=centre,
                       lowest_tier_level=m.lmax - (lay.J + K - 1), growth=lay.growth))
end

"""
    make_rim_trim(m::TierMask, x_c0, L, r_out) -> rim

The outer-rim trim callback of `BlockAMR.set_tier_refinement!(...; rim)` for mask tiers: `rim(jm, marg, x, y, z) -> keep` (x, y, z = frozen positions in box units, `marg` in
h^-1 Mpc).  A tier-`jm` particle (jm < K) is kept iff its coarse cell lies in R_jm eroded by ceil(marg / dm) cells (Chebyshev distance to the outside of its tier region >= marg);
spherical tiers keep the radial rule |(p - 1/2) L| <= r_out[jm+1] - marg.  `x_c0` = absolute frame centre at a_start (`ic.x_c0`), `L` = the simulation box (box-unit positions), `Lbox` = the cosmological box that defines the mask cells (`ic.origin.boxlength`).
"""
function make_rim_trim(m::TierMask, x_c0, L::Real, r_out; Lbox::Real=16384.0)
    dm = Lbox / 2.0^m.lvl; K = ntiers(m); cache = Dict{Tuple{Int,Int},TierRegion}()      # dm: the mask cell in the COSMOLOGICAL box (positions x_c0 are absolute); L: the simulation box of the box-unit positions
    return function (jm::Int, marg::Float64, x, y, z)
        n = length(x); keep = fill(true, n)      # Vector{Bool}: the threaded writes below raced on the packed chunks of a BitVector
        if jm < K
            nn = ceil(Int, marg / dm); R = get!(() -> erode_region(m.regions[jm+1], nn), cache, (jm, nn))
            any(R.inside) || return falses(n)                      # the margin exceeds the half-width of the region: every particle of the tier is within the margin of its boundary
            Threads.@threads for e in 1:n
                t1 = floor(Int, (x_c0[1] + (x[e] - 0.5) * L) / dm); t2 = floor(Int, (x_c0[2] + (y[e] - 0.5) * L) / dm); t3 = floor(Int, (x_c0[3] + (z[e] - 0.5) * L) / dm)
                keep[e] = region_has(R, t1, t2, t3)
            end
        else
            cut = r_out[jm+1] - marg
            Threads.@threads for e in 1:n; keep[e] = sqrt((x[e] - 0.5)^2 + (y[e] - 0.5)^2 + (z[e] - 0.5)^2) * L <= cut; end
        end
        return BitVector(keep)
    end
end
