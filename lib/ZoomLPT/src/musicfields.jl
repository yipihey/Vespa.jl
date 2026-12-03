# musicfields.jl — WP-C: MUSIC2 "generic" HDF5 reader + conversions to the ZoomLPT/DiscoDJ
# LPT convention (see reports/zoomlpt/T0_music_fields.md for the measurements behind the
# conventions stated here).  Only HDF5/FFTW/LinearAlgebra/Statistics are used.
#
# MUSIC2 `generic` output plugin (src/plugins/output_generic.cc):
#   /header/grid_off_{x,y,z}, grid_len_{x,y,z} : UInt32 vectors, one entry per level
#        levelmin..levelmax (entry 1 = levelmin).  len = interior cells of THAT level.  off = offset of the
#        level's first cell relative to the first cell of its PARENT level, in PARENT cells (MUSIC
#        `grid_hierarchy::offset`), hence absolute start = 2·(start_parent + off); level levelmin starts at 0.
#   DOMAIN SHIFT: for a zoom MUSIC translates the whole domain by `shift` (levelmin cells; log line
#        "Domain will be shifted by (a, b, c)", NOT in the HDF5 file) so that the refinement region is
#        central.  True box lattice index at level ℓ = (stored index − shift·2^(ℓ−levelmin)) mod 2^ℓ.
#        PANPHASIA phases refer to the TRUE frame.  Cells are CELL-CENTRED: centre = (index+1/2)/2^ℓ.
#   /header attrs levelmin, levelmax.
#   level_LLL_DM_{rho,potential,dx,dy,dz,vx,vy,vz}: Float64, (n+2nb)^3 with nb = 4 (hard-coded
#        `nbnd` in main.cc), written i,j,k with k fastest (C order, x = first index); HDF5.jl
#        returns the dims reversed, so we permute to [i,j,k] = [x,y,z].
#   Ghost layers: rho ghosts are 0; potential ghosts are filled; dx/dy/dz/v* ghosts hold a copy
#   of the potential ghost values (garbage).  ALL ghost layers are stripped here.
#   Levels < levelmin (and, for a unigrid, the coarsened copy below levelmax) are Fourier-coarsened
#   duplicates / empty and are NOT returned.

export MusicLevel, MusicFields, read_music_generic, music_level, music_displacement,
       music_delta, music_psi1, music_psi2, lcdm_growth_ratio, music_cell_origin,
       music_true_start, music_unshift, music_domain_shift, music_dplus_start,
       NestedSources, nested_sources, nested_from_unigrid, nested_mean_psi, nested_check_tiling, music_level_center

"""One MUSIC refinement level: interior (ghost-stripped) fields on lattice cells
`offset .. offset+n-1` of the global `2^level` lattice, cell size `boxlength/2^level`."""
struct MusicLevel
    level::Int
    offset::NTuple{3,Int}   # raw header offset: parent-level cells, relative to parent's first cell
    start::NTuple{3,Int}    # absolute lattice start at this level, in MUSIC's (shifted) frame
    n::NTuple{3,Int}
    fields::Dict{Symbol,Array{Float64,3}}   # :delta :phi :dx :dy :dz :vx :vy :vz
end

struct MusicFields
    levelmin::Int
    levelmax::Int
    boxlength::Float64     # comoving Mpc/h
    nbnd::Int
    shift::NTuple{3,Int}         # domain shift in levelmin cells (see header comment); (0,0,0) for unigrid
    levels::Vector{MusicLevel}   # levelmin..levelmax
end

const _FIELDSUFFIX = (delta="rho", phi="potential", dx="dx", dy="dy", dz="dz", vx="vx", vy="vy", vz="vz")

"""
    read_music_generic(path; boxlength, nbnd=4, fields=keys(_FIELDSUFFIX)) -> MusicFields

Read a MUSIC2 `format = generic` file.  Missing datasets are skipped.  `boxlength` (Mpc/h) is
not stored in the file and must be given.  Arrays are returned as `[x,y,z]`, ghost layers
(`nbnd` on every side) removed.
"""
function read_music_generic(path::AbstractString; boxlength::Real, nbnd::Integer=4,
                            shift::NTuple{3,Int}=(0, 0, 0), fields=keys(_FIELDSUFFIX))
    h5open(path, "r") do f
        hd = f["header"]
        lmin = Int(read(attributes(hd)["levelmin"])); lmax = Int(read(attributes(hd)["levelmax"]))
        off = ntuple(a -> Int.(read(hd["grid_off_" * "xyz"[a:a]])), 3)
        len = ntuple(a -> Int.(read(hd["grid_len_" * "xyz"[a:a]])), 3)
        levs = MusicLevel[]
        for (il, l) in enumerate(lmin:lmax)
            n = (len[1][il], len[2][il], len[3][il])
            o = (off[1][il], off[2][il], off[3][il])
            st = il == 1 ? (0, 0, 0) : ntuple(a -> 2 * (levs[il-1].start[a] + o[a]), 3)
            d = Dict{Symbol,Array{Float64,3}}()
            for fld in fields
                key = @sprintf("level_%03d_DM_%s", l, getproperty(_FIELDSUFFIX, fld))
                haskey(f, key) || continue
                raw = read(f[key])
                sz = size(raw)
                all(sz .== reverse(n .+ 2nbnd)) ||
                    error("dataset $key has size $sz, expected $(reverse(n .+ 2nbnd)) (n=$n, nbnd=$nbnd)")
                d[fld] = _crop_permute(raw, n, nbnd)          # C-order [i,j,k] -> Julia [x,y,z], ghosts dropped (one threaded pass, IC-fast 2)
            end
            push!(levs, MusicLevel(l, o, st, n, d))
        end
        MusicFields(lmin, lmax, Float64(boxlength), Int(nbnd), shift, levs)
    end
end

"out[x, y, z] = raw[z + nb, y + nb, x + nb] (= permutedims(raw, (3, 2, 1)) cropped by `nb` ghosts), threaded over z-planes; exact copy."
function _crop_permute(raw::AbstractArray{T,3}, n::NTuple{3,Int}, nb::Int; out = Array{T,3}(undef, n...)) where {T}
    B = 32; tx = cld(n[1], B); tz = cld(n[3], B)
    Threads.@threads for t in 0:tx*tz-1                # 32x32 (x, z) tiles: reads contiguous in z, writes contiguous in x
        x0 = (t % tx) * B; z0 = (t ÷ tx) * B
        @inbounds for y in 1:n[2], z in z0+1:min(z0 + B, n[3]), x in x0+1:min(x0 + B, n[1])
            out[x, y, z] = raw[z+nb, y+nb, x+nb]
        end
    end
    return out
end

"Level `l` of `m`."
function music_level(m::MusicFields, l::Integer)
    (m.levelmin <= l <= m.levelmax) || error("level $l not in $(m.levelmin):$(m.levelmax)")
    m.levels[l-m.levelmin+1]
end

"""
    music_true_start(m, l) -> NTuple{3,Int}

Lattice index (0-based, global lattice 2^l per axis, TRUE unshifted box frame) of the first interior
cell of level `l`.  May wrap modulo 2^l (full-box coarse level, or a patch crossing the box boundary).
"""
function music_true_start(m::MusicFields, l::Integer)
    lev = music_level(m, l); nl = 2^l
    ntuple(a -> mod(lev.start[a] - m.shift[a] * 2^(l - m.levelmin), nl), 3)
end

"""
    music_cell_origin(m, l) -> NTuple{3,Float64}

Position (Mpc/h, true frame) of the CENTRE of the first interior cell of level `l`:
`(true_start + 1/2) * boxlength/2^l` (MUSIC cell-centred lattice; verified in scripts/q4_phases.jl).
"""
function music_cell_origin(m::MusicFields, l::Integer)
    st = music_true_start(m, l); dx = m.boxlength / 2^l
    ntuple(a -> (st[a] + 0.5) * dx, 3)
end

"""
    music_unshift(m, l, A) -> Array

Undo the domain shift of a FULL-BOX level (array of size 2^l per axis, i.e. the levelmin level):
returns `A` re-indexed so that index i ↔ true lattice cell i-1.
"""
function music_unshift(m::MusicFields, l::Integer, A::AbstractArray)
    size(A)[1:3] == ntuple(_ -> 2^l, 3) || error("music_unshift needs a full-box level array")
    circshift(A, ntuple(d -> d <= 3 ? -m.shift[d] * 2^(l - m.levelmin) : 0, ndims(A)))
end

"Parse MUSIC's log (`<conf>_log.txt`) for the line `Domain will be shifted by (a, b, c)`; (0,0,0) if absent."
function music_domain_shift(logfile::AbstractString)
    for ln in eachline(logfile)
        m = match(r"Domain will be shifted by \(\s*(-?\d+),\s*(-?\d+),\s*(-?\d+)\)", ln)
        m === nothing || return (parse(Int, m[1]), parse(Int, m[2]), parse(Int, m[3]))
    end
    return (0, 0, 0)
end

"Stack the three displacement components of a level into an `(nx,ny,nz,3)` array, in BOX units (fraction of boxlength) at zstart, MUSIC sign."
function music_displacement(lev::MusicLevel)
    cat(lev.fields[:dx], lev.fields[:dy], lev.fields[:dz]; dims=4)
end

"""
    lcdm_growth_ratio(z; Om, OL=1-Om) -> D(z)/D(0)

Linear growth factor of flat/curved ΛCDM matter+Λ (no radiation, w=-1) via the Heath integral
D ∝ H(a) ∫ da'/(a'H(a'))³, normalised to 1 at a = 1.  MUSIC2 (ZeroRadiation=no) includes radiation
so its D(zstart) differs at the 1e-3 level at z=50; use the measured ratio if that matters.
"""
function lcdm_growth_ratio(z::Real; Om::Real, OL::Real=1 - Om)
    E(a) = sqrt(Om / a^3 + (1 - Om - OL) / a^2 + OL)
    # composite Simpson in a (integrand smooth, ~a^{3/2} at small a)
    function Dun(a; n=4000)
        h = a / n; s = 0.0
        for i in 0:n
            x = max(i * h, 1e-12); w = (i == 0 || i == n) ? 1.0 : (isodd(i) ? 4.0 : 2.0)
            s += w * (x == 1e-12 ? 0.0 : 1 / (x * E(x))^3)
        end
        2.5 * Om * E(a) * s * h / 3
    end
    Dun(1 / (1 + z)) / Dun(1.0)
end

"""
    music_delta(lev, D) -> Array

Linear overdensity extrapolated to D = 1: δ(D=1) = MUSIC `rho` / D(zstart).  (MUSIC's `rho` is
the linear δ at zstart, cell-centred.)  Our convention: ∇²φ = δ.
"""
music_delta(lev::MusicLevel, D::Real) = lev.fields[:delta] ./ D

"""
    music_psi1(lev, boxlength, D) -> (nx,ny,nz,3) in Mpc/h at D=1

First-order displacement in our convention (x = q + D ψ₁, ∇·ψ₁ = −δ(D=1), ∇²φ=δ, ψ₁=−∇φ) from a MUSIC
**1LPT** run:  ψ₁ = L·(dx,dy,dz)/D(zstart).  Sign +1 and unit slope were MEASURED against
DiscoDJNative `compute_core` fed with MUSIC's δ (corr 1.000000, rms ratio 1.00000, unigrid 64³; report Q2).
MUSIC's `dx` is in BOX units (fraction of boxlength) at zstart and satisfies ∇_box·dx = −δ(zstart).
`D` must be MUSIC's own D+(zstart)/D+(1) (log line "D+_start", `music_dplus_start`); it includes radiation
(0.8 % above the matter+Λ `lcdm_growth_ratio` at z = 50).
"""
music_psi1(lev::MusicLevel, boxlength::Real, D::Real) = music_displacement(lev) .* (boxlength / D)

"""
    music_psi2(lev2, lev1, boxlength, D) -> (nx,ny,nz,3) in Mpc/h at D=1

Second-order displacement in our convention (x = q + D ψ₁ + D² ψ₂; DiscoDJNative `compute_core`, EdS
recursion, ψ₂ carrying the −3/7 weight) from the **difference** of a MUSIC **2LPT** run and a **1LPT**
run of the same config (MUSIC writes u₁ + (3/7)u₂-type combined displacement, identical δ):
`ψ₂ = L·(disp₂ − disp₁)/D(zstart)²`.  Sign +1, unit amplitude measured (transfer 0.9996 at |k|≤1.5 k_f
falling to 0.99 at 6 k_f; the droop at high k is MUSIC's finite-difference 2LPT source, see report Q2).
"""
music_psi2(lev2::MusicLevel, lev1::MusicLevel, boxlength::Real, D::Real) =
    (music_displacement(lev2) .- music_displacement(lev1)) .* (boxlength / D^2)

"Parse `D+_start = x` from MUSIC's log (`<conf>_log.txt`) -> D+(zstart)/D+(1) as used by MUSIC."
function music_dplus_start(logfile::AbstractString)
    for ln in eachline(logfile)
        m = match(r"D\+_start\s*=\s*([0-9.eE+-]+)", ln)
        m === nothing || return parse(Float64, m[1])
    end
    error("no D+_start line in $logfile")
end


# ---------------------------------------------------------------------------------------------------------------------------
# Nested hierarchy -> LPT mass elements (ADR-0008 P2).
#
# MUSIC2 nested run: level ℓ (levelmin..levelmax) has `n` interior cells (cell size dx_ℓ = L/2^ℓ) starting at the lattice index
# `start` (stored, shifted frame); level ℓ+1 sits inside it at parent cells [start_{ℓ+1}/2 , (start_{ℓ+1}+n_{ℓ+1})/2) (stored frame).  The cells
# of level ℓ under that footprint are REPRESENTED by level ℓ+1 (MUSIC's coarse values there are restrictions of the fine field), so the mass
# elements of level ℓ are its OWN cells = interior minus the child footprint.  The own cells of all levels tile the periodic box exactly
# (Σ V = L³, `nested_check_tiling`).  An element is the cell (volume dx³) at the cell centre q, with the level's ψ₁, ψ₂ at that cell.
#
# PRECISION.  Positions are stored RELATIVE TO THE TARGET `q_ref` in Float64: with the exact integer lattice difference n = (true index −
# floor(q_ref/dx)) wrapped to the minimum image and the fraction f = q_ref/dx − floor(q_ref/dx):  qrel = (n + ½ − f)·dx.  No absolute coordinate
# is ever formed, so the only absolute quantity left is q_ref itself (Float64: 1.4e-14 h⁻¹Mpc at 100 h⁻¹Mpc).
"""
    NestedSources

Own-cell mass elements of a nested level hierarchy, in the (Float64) frame relative to the target `q_ref`:
`qrel` (3×N, minimum image about `q_ref`), `V` (N), `psi[n]` (3×N, absolute displacement fields ψ_n at D = 1 in Mpc/h; x = q + Σ Dⁿψ_n),
`li` (level index 1..nlev of each element).  Elements are stored level by level (levelmin first); level `li` owns
`level_offsets[li]+1 : level_offsets[li]+level_sizes[li]`.  `level_dx`, `level_n` (interior cells per axis of the MUSIC level),
`level_start` (true-frame lattice start of the level's first interior cell, mod 2^ℓ) record the layout.
"""
struct NestedSources
    L::Float64
    levelmin::Int
    q_ref::Vector{Float64}
    order::Int
    levels::Vector{Int}
    level_dx::Vector{Float64}
    level_n::Vector{NTuple{3,Int}}
    level_start::Vector{NTuple{3,Int}}
    level_offsets::Vector{Int}
    level_sizes::Vector{Int}
    li::Vector{UInt8}
    qrel::Matrix{Float64}
    V::Vector{Float64}
    psi::Vector{Matrix{Float64}}          # stored displacement; absolute ψ_n(e) = psi[n][:, e] + bulk[:, n]
    bulk::Matrix{Float64}                 # 3×order: ψ_n of the target point (finest level), kept apart so `psi` has the magnitude of the local modes
    delta::Vector{Float64}                # linear δ at D = 1 of the cell (empty if not provided)
end
Base.length(s::NestedSources) = length(s.V)

# piece = (level, n, start_true, child = nothing | (lo::NTuple{3,Int}, hi::NTuple{3,Int}) local 0-based [lo,hi) of the finer level's footprint,
#          psi = Vector{Array{Float64,4}} (nx,ny,nz,3) per order)
# q_ref in level-`lvl` cells as (integer cell Ic mod 2^lvl, fraction in [0,1)).  With an exact lattice `origin = (; level, idx2)` (axis a: q_ref = idx2[a]/2 cells of level `origin.level`,
# Int128) this is exact integer arithmetic at ANY depth; without, it falls back to the Float64 q_ref (fraction good to ~1e-16·q/dx cells: 0.02 cell at level 48).
function _qcells(origin, a::Int, qr_a::Float64, lvl::Int, dx::Float64)
    if origin === nothing
        Ic = floor(Int, qr_a / dx); return Ic, qr_a / dx - Ic
    end
    k = origin.level - lvl; nl = Int128(2)^lvl; i2 = Int128(origin.idx2[a])
    if k >= 0
        den = Int128(2)^(k + 1); q, r = fldmod(i2, den)
        return Int(mod(q, nl)), Float64(r) / Float64(den)
    else
        return Int(mod(i2 * Int128(2)^(-k - 1), nl)), 0.0
    end
end
function _nested_assemble(L::Real, levelmin::Int, q_ref::AbstractVector, pieces; bulk=nothing, origin=nothing)
    order = length(pieces[1].psi)
    qr = Float64[q_ref[1], q_ref[2], q_ref[3]]
    cnt = Int[]
    for pc in pieces
        tot = prod(pc.n)
        cov = pc.child === nothing ? 0 : prod(pc.child[2] .- pc.child[1])
        push!(cnt, tot - cov)
    end
    N = sum(cnt)
    qrel = Matrix{Float64}(undef, 3, N); V = Vector{Float64}(undef, N); li = Vector{UInt8}(undef, N)
    hasdelta = all(pc -> hasproperty(pc, :delta) && pc.delta !== nothing, pieces)
    dlt = hasdelta ? Vector{Float64}(undef, N) : Float64[]
    psi = [Matrix{Float64}(undef, 3, N) for _ in 1:order]
    offs = Int[]; e = 0
    for (ip, pc) in enumerate(pieces)
        push!(offs, e)
        dx = L / 2.0^pc.level; nl = 2^pc.level
        qc_ = ntuple(a -> _qcells(origin, a, qr[a], pc.level, dx), 3)
        Ic = ntuple(a -> qc_[a][1], 3); fc = ntuple(a -> qc_[a][2], 3)
        n = pc.n; ch = pc.child
        Vc = dx^3
        for k in 0:n[3]-1, j in 0:n[2]-1, i in 0:n[1]-1
            if ch !== nothing && ch[1][1] <= i < ch[2][1] && ch[1][2] <= j < ch[2][2] && ch[1][3] <= k < ch[2][3]
                continue
            end
            e += 1
            ii = (i, j, k)
            for a in 1:3
                tt = mod(pc.start[a] + ii[a], nl)
                nr = tt - Ic[a]
                nr -= nl * round(Int, (nr + 0.5 - fc[a]) / nl)
                qrel[a, e] = (nr + 0.5 - fc[a]) * dx
            end
            V[e] = Vc; li[e] = UInt8(ip)
            hasdelta && (dlt[e] = pc.delta[i+1, j+1, k+1])
            for o in 1:order, c in 1:3
                psi[o][c, e] = pc.psi[o][i+1, j+1, k+1, c]
            end
        end
    end
    @assert e == N
    return NestedSources(Float64(L), levelmin, qr, order, [pc.level for pc in pieces], [L / 2.0^pc.level for pc in pieces],
                         [pc.n for pc in pieces], [ntuple(a -> mod(pc.start[a], 2^pc.level), 3) for pc in pieces],
                         offs, cnt, li, qrel, V, psi, bulk === nothing ? zeros(3, order) : Matrix{Float64}(bulk), dlt)
end

"""
    nested_sources(m1::MusicFields, m2::Union{MusicFields,Nothing}; q_ref, D, provider = :music, max_music_level = 25) -> NestedSources

Mass elements of a MUSIC2 nested run pair: `m1` = the 1LPT run, `m2` = the 2LPT run of the same config (or `nothing` for order 1); both read with
`read_music_generic(...; boxlength, shift = music_domain_shift(log))` and the same layout.  `D` = MUSIC's D₊(zstart) (`music_dplus_start(log)`).
`q_ref` = the target point in the TRUE box frame (Mpc/h); take it from `music_level_center(m1, m1.levelmax)` (MUSIC quantises its region).
`origin` (P6a, optional) = `lattice_origin(m1, m1.levelmax)`: the EXACT integer lattice position of q_ref, so that qrel = (n + 1/2 − f)·dx has the exact fraction f at any depth
(without it f comes from the Float64 q_ref: 0.02 cell at level 48).

DISPLACEMENT PROVIDER (ADR-0008 P1b: MUSIC's own displacements are roundoff beyond level ~27):
  * `provider = :music`  ψ₁ = `music_psi1`, ψ₂ = `music_psi2` (conventions of T0_music_fields.md).  Allowed only if `m1.levelmax ≤ max_music_level` (25),
    otherwise it errors and tells you to use a function provider.
  * `provider = f`  a function called once per level in increasing level order (levelmin first) as
        `f(ld) -> (psi1, psi2, V1, V2)`
    with `ld = (; level, dx, n, start, shift, boxlength, delta, q_ref, D, order, first)`:  `n` interior cells, `start` the TRUE-frame lattice start (Int64, mod 2^level),
    `delta` the (nx,ny,nz) linear overdensity extrapolated to D = 1 (`rho/D`; exact to level 48), `dx` = boxlength/2^level.  It returns `psi1`, `psi2` as (nx,ny,nz,3)
    arrays in Mpc/h at D = 1 (our sign convention, x = q + Dψ₁ + D²ψ₂; `psi2` may be `nothing` for order 1) in FRAME-RELATIVE form, ψ_abs(x) = psi(x) + V with
    `V1`, `V2` 3-vectors (Float64) = the level's own estimate of ψ at the target point `q_ref`.  A stateful (correction-form) solver keeps what it needs between calls.
    `V` of the finest level becomes `NestedSources.bulk`; coarser levels are shifted by V_ℓ − V_finest, so every stored array has the magnitude of the local modes.
"""
function nested_sources(m1::MusicFields, m2::Union{MusicFields,Nothing}; q_ref, D::Real, provider=:music, max_music_level::Int=25, origin=nothing)
    if m2 !== nothing
        (m1.levelmin == m2.levelmin && m1.levelmax == m2.levelmax) || error("1LPT and 2LPT runs have different level ranges")
        for (a, b) in zip(m1.levels, m2.levels)
            (a.start == b.start && a.n == b.n) || error("1LPT and 2LPT runs have different level $(a.level) layouts")
        end
    end
    if provider === :music && m1.levelmax > max_music_level
        error("nested_sources: provider = :music is only allowed for levels ≤ $max_music_level (MUSIC2's displacements are roundoff beyond level ~27, ADR-0008 P1b); " *
              "this hierarchy reaches level $(m1.levelmax). Pass a function provider (P1c nested correction-form solver): provider = psi_provider(ld) -> (psi1, psi2, V1, V2).")
    end
    provider === :music || provider isa Function || error("provider must be :music or a function")
    L = m1.boxlength
    order = m2 === nothing ? 1 : 2
    pieces = Any[]; Vs = Vector{Any}()
    nlev = length(m1.levels)
    for (il, lev) in enumerate(m1.levels)
        dlt = haskey(lev.fields, :delta) ? music_delta(lev, D) : nothing
        if provider === :music
            psi = Array{Float64,4}[music_psi1(lev, L, D)]
            m2 === nothing || push!(psi, music_psi2(m2.levels[il], lev, L, D))
            push!(Vs, zeros(3, order))
        else
            ld = (; level=lev.level, dx=L / 2.0^lev.level, n=lev.n, start=Int64.(music_true_start(m1, lev.level)), shift=m1.shift, boxlength=L,
                  delta=dlt, q_ref=Float64.(q_ref), D=Float64(D), order, first=il == 1)
            r = provider(ld)
            psi = Array{Float64,4}[r[1]]
            order >= 2 && push!(psi, r[2] === nothing ? error("provider returned no ψ₂ for an order-2 request") : r[2])
            push!(Vs, hcat(Float64.(r[3]), order >= 2 ? Float64.(r[4]) : zeros(3))[:, 1:order])
        end
        child = nothing
        if il < nlev
            c = m1.levels[il+1]
            lo = ntuple(a -> (c.start[a] ÷ 2) - lev.start[a], 3)
            hi = ntuple(a -> lo[a] + c.n[a] ÷ 2, 3)
            (all(c.start .% 2 .== 0) && all(c.n .% 2 .== 0)) || error("level $(c.level): odd start/size")
            (all(lo .>= 0) && all(hi .<= lev.n)) || error("level $(c.level) footprint [$lo,$hi) outside parent level (n = $(lev.n))")
            child = (lo, hi)
        end
        push!(pieces, (; level=lev.level, n=lev.n, start=music_true_start(m1, lev.level), child, psi, delta=dlt))
    end
    Vfin = Vs[end]
    for (ip, pc) in enumerate(pieces), o in 1:order, c in 1:3
        d = Vs[ip][c, o] - Vfin[c, o]
        d == 0 || (pc.psi[o][:, :, :, c] .+= d)
    end
    return _nested_assemble(L, m1.levelmin, q_ref, pieces; bulk=Vfin, origin)
end

"""
    nested_from_unigrid(psi::Vector{Array{Float64,4}}, L; q_ref, nlev, patches) -> NestedSources

Synthetic nested hierarchy by RESTRICTION of a unigrid field (bookkeeping tests without MUSIC): `psi[n]` = Np³×3 shapes (Np a power of two), level
j = 1..nlev has 2^(ℓ_j) cells per side, ℓ_nlev = log2 Np, ℓ_j = ℓ_nlev − (nlev − j); ψ of a level = block average of the fine ψ (centre-of-mass preserving:
mean(q + Σ Dⁿψ_n) is exactly the coarse cell's mass-weighted mean position).  `patches[j]` for j = 2..nlev: `(lo, hi)` 0-based half-open cell range
(tuples of 3) of level j in ITS OWN cell indices, nested in 2× the previous one.  Level 1 is the full periodic box.
"""
function nested_from_unigrid(psi::Vector{<:AbstractArray{Float64,4}}, L::Real; q_ref, nlev::Int, patches, root_start::NTuple{3,Int}=(0, 0, 0))
    Np = size(psi[1], 1); lfine = round(Int, log2(Np)); 2^lfine == Np || error("Np must be a power of two")
    length(patches) == nlev - 1 || error("need nlev−1 patches")
    pieces = Any[]
    for j in 1:nlev
        lev = lfine - (nlev - j); nl = 2^lev; b = Np ÷ nl
        avg = [reshape(sum(reshape(P, b, nl, b, nl, b, nl, 3); dims=(1, 3, 5)), nl, nl, nl, 3) ./ b^3 for P in psi]
        if j == 1
            lo = root_start; n = (nl, nl, nl)
        else
            lo, hi = patches[j-1]; n = hi .- lo
        end
        ids = ntuple(a -> mod.(lo[a] .+ (0:n[a]-1), nl) .+ 1, 3)      # true-frame cell indices (wrapping allowed)
        child = nothing
        if j < nlev
            clo, chi = patches[j]
            c_lo = ntuple(a -> mod(clo[a] ÷ 2 - lo[a], nl), 3); c_hi = ntuple(a -> c_lo[a] + (chi[a] - clo[a]) ÷ 2, 3)
            (all(clo .% 2 .== 0) && all(chi .% 2 .== 0) && all(c_hi .<= n)) || error("patch $(j+1) not nested in patch $j (even-aligned, inside)")
            child = (c_lo, c_hi)
        end
        push!(pieces, (; level=lev, n=Tuple(n), start=Tuple(lo), child, psi=[Array(a[ids..., 1:3]) for a in avg], delta=nothing))
    end
    return _nested_assemble(L, pieces[1].level, q_ref, pieces)
end

"""
    music_level_center(m, l; near) -> NTuple{3,Float64}

Centre (Mpc/h, true box frame) of the interior block of level `l`, unwrapped to the periodic image nearest to `near` (default: the box centre).  MUSIC quantises its refinement
region to coarse cells, so the finest patch is NOT centred exactly on `ref_center` (up to ~a levelmin cell in some axes): take the target `q_ref` from here
(or check that zone S still fits) before `nested_sources`.
"""
function music_level_center(m::MusicFields, l::Integer; near=nothing)
    lev = music_level(m, l); dx = m.boxlength / 2^l; st = music_true_start(m, l)
    c = ntuple(a -> (st[a] + lev.n[a] / 2) * dx, 3)
    nr = near === nothing ? ntuple(_ -> m.boxlength / 2, 3) : Tuple(near)
    return ntuple(a -> c[a] - m.boxlength * round((c[a] - nr[a]) / m.boxlength), 3)
end

"Tiling check: Σ V = L³ to rounding (own cells of all levels partition the periodic box); returns the relative error."
nested_check_tiling(s::NestedSources) = abs(sum(s.V) / s.L^3 - 1)

"""
    nested_mean_psi(s::NestedSources, R) -> 3×order

Volume-weighted mean of ψ_n over the elements with centre distance |qrel| < R (the frame x_c(D) = q_ref + Σ Dⁿ m_n of the V-weighted LPT centre of mass
of the region).  Use it on the INSIDE run's sources (finest levels) to take the frame from the inside, or on the outside run for the filtered frame.
"""
function nested_mean_psi(s::NestedSources, R::Real)
    m = zeros(3, s.order); Vt = 0.0
    for e in 1:length(s)
        r2 = s.qrel[1, e]^2 + s.qrel[2, e]^2 + s.qrel[3, e]^2
        r2 < R^2 || continue
        Vt += s.V[e]
        for o in 1:s.order, c in 1:3
            m[c, o] += s.V[e] * s.psi[o][c, e]
        end
    end
    Vt > 0 || error("nested_mean_psi: no element within R = $R")
    return m ./ Vt .+ s.bulk
end
