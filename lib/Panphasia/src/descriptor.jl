# descriptor.jl — PANPHASIA phase descriptors ([Panph1,L12,(3668,1732,3177),S1,CH-999,NAME]; parse_descriptor) and the per-level geometry of
# MUSIC2-deep's RNG_panphasia::fill_grid (random_panphasia.cc): which PANPHASIA cells the padded noise patch of a MUSIC level covers.

struct Descriptor
    level::Int          # wn_level_base
    origin::NTuple{3,Int64}
    side::NTuple{3,Int}
    check::Int64
    name::String
end
function Descriptor(s::AbstractString)
    m = match(r"\[\s*Panph(\d+)\s*,\s*L(\d+)\s*,\s*\(\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*\)\s*,\s*S(\d+)\s*,\s*CH(-?\d+)\s*,\s*([^\]\s]+)\s*\]", s)
    m === nothing && error("Panphasia: cannot parse descriptor $s")
    parse(Int, m[1]) == 1 || error("Panphasia: only Panph1 descriptors are supported")
    sd = parse(Int, m[6])
    return Descriptor(parse(Int, m[2]), (parse(Int64, m[3]), parse(Int64, m[4]), parse(Int64, m[5])), (sd, sd, sd), parse(Int64, m[7]), String(m[8]))
end

"""
    LevelGeom

PANPHASIA cells of one MUSIC level: the MUSIC noise patch is n[1] x n[2] x n[3] cells (MUSIC x, y, z); MUSIC cell (ii, jj, kk) (0-based) is the
PANPHASIA level-`level_p` cell  X = abs0 + mod(rel + ii, per)  (the Fortran's `px` origin switch, per axis).
"""
struct LevelGeom
    level::Int                 # MUSIC level
    level_p::Int               # PANPHASIA level of the cells
    n::NTuple{3,Int}           # noise patch (= nx_m = nxremap: descriptor side 1)
    rel::NTuple{3,Int64}       # ileft_corner_p
    abs0::NTuple{3,Int64}      # ix_abs
    per::Int64                 # ix_per
end

"""
    level_geom(d, level; levelmin, levelmin_final, ileft, n, margin, shift) -> LevelGeom

The geometry of fill_grid(level, R) for R of size `n` (the padded patch; the top grid at levelmin) at absolute offset `ileft`
(refh.offset_abs of the unpadded patch), convolution margin `margin` (-1: the nx/4 rule), the domain shift `shift` ([setup] shift_x..z at
`levelmin_final`).  Only descriptors of side 1 (grid_p = grid_m = 1, no Fourier remap) are supported.
"""
function level_geom(d::Descriptor, level::Int; levelmin::Int, levelmin_final::Int, ileft::NTuple{3,<:Integer}, n::NTuple{3,Int}, margin::Int, shift::NTuple{3,<:Integer})
    d.side == (1, 1, 1) || error("Panphasia: only side-1 descriptors are supported (incongruent fields need MUSIC's Fourier remap)")
    nlev = Int64(1) << level
    rel = ntuple(3) do k
        @assert n[k] % 4 == 0
        ic = level == levelmin ? Int64(ileft[k]) : (Int64(ileft[k]) - (margin < 0 ? n[k] ÷ 4 : margin) + nlev) % nlev
        # grid_m = 1: iexpand_left = 0;  ileft_corner_m = (ic + shift 2^(level - levelmin_final) + nlev) % nlev;  grid_p = grid_m: _p = _m
        (ic + (-Int64(shift[k])) * (Int64(1) << (level - levelmin_final)) + nlev) % nlev
    end
    all(iseven, n) || error("Panphasia: odd patch")
    lextra = level                       # ng_level = 2^level, i_base = 1
    level_p = d.level + lextra
    abs0 = ntuple(k -> d.origin[k] << lextra, 3)
    per = Int64(1) << lextra
    for k in 1:3
        (rel[k] < 0 || abs0[k] + rel[k] >= Int64(1) << level_p) && error("Panphasia: origin out of range")
        # the Fortran's px = 1 origin is max(0, abs + rel - per)/2: valid only if abs >= per - rel (true for any descriptor origin > 0)
        abs0[k] + rel[k] - per < 0 && error("Panphasia: descriptor origin 0 with a wrapping patch is not supported")
    end
    return LevelGeom(level, level_p, n, rel, abs0, per)
end
"absolute PANPHASIA coordinate of MUSIC cell index i (0-based) along axis k (wrap: the px = 1 origin)"
@inline cellcoord(abs0::Int64, rel::Int64, per::Int64, i::Int64) = (s = rel + i; s >= per ? abs0 + s - per : abs0 + s)
"true if the patch wraps the periodic box along some axis"
wraps(g::LevelGeom) = any(g.rel[k] + g.n[k] > g.per for k in 1:3)

"""
    xeff(g, k, i) -> Int64

The PANPHASIA coordinate whose cell properties MUSIC's fill_grid stores at patch index i (0-based) along axis k.  Normally abs0 + (rel + i) mod per;
where the patch wraps the periodic box at an odd offset, the pair of cells straddling the wrap shares the parent of its first cell (the Fortran
caches cell_data by the relative half-index, which is the same on both sides of the wrap: adv_panphasia_cell_properties), so the cell beyond
the wrap keeps the unwrapped coordinate.
"""
@inline function xeff(g::LevelGeom, k::Int, i::Integer)
    rel = g.rel[k]; per = g.per; A0 = g.abs0[k] + rel
    odd = rel & 1
    pair = (i + odd) >> 1
    lead = max(2pair - odd, 0)
    Alead = rel + lead >= per ? A0 - per : A0
    return (((Alead + lead) >> 1) << 1) | ((A0 + i) & 1)
end
"maximal runs (i0, len, X0) of consecutive patch indices [b0, b1) along axis k with consecutive xeff"
function xruns(g::LevelGeom, k::Int, b0::Int, b1::Int)
    runs = Tuple{Int,Int,Int64}[]
    i0 = b0; X0 = xeff(g, k, b0); len = 1
    for i in b0+1:b1-1
        X = xeff(g, k, i)
        if X == X0 + len
            len += 1
        else
            push!(runs, (i0, len, X0)); i0 = i; X0 = X; len = 1
        end
    end
    push!(runs, (i0, len, X0))
    return runs
end
