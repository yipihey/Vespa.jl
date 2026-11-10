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
       music_true_start, music_unshift, music_domain_shift, music_dplus_start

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
                a = permutedims(raw, (3, 2, 1))                # C-order [i,j,k] -> Julia [x,y,z]
                d[fld] = Array(a[nbnd+1:end-nbnd, nbnd+1:end-nbnd, nbnd+1:end-nbnd])
            end
            push!(levs, MusicLevel(l, o, st, n, d))
        end
        MusicFields(lmin, lmax, Float64(boxlength), Int(nbnd), shift, levs)
    end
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
