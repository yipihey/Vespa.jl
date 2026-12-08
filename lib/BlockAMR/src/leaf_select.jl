# leaf_select.jl -- device-side ordered selection of LEAF interior cells (snapshot / diagnostic writers).
# The host loops these replace visit  slots in `lev.live` order, then k, j, i  and skip covered cells; here the same visiting order is kept (chunks of live slots, within a slot the local linear index
# (k, j, i)), so a selection / first-maximum equals the loop's.  Positions use the loops' own arithmetic: x = (Float32(gi0) + gfr + (i + 1/2) * 2^-l) / Nn  (Float64 after the first sum).
# One device pass + a small readback replaces whole-level host copies of the pools.

const _LS_INTERIOR = IdDict{Any,Any}()
function _ls_interior(lev)
    get!(_LS_INTERIOR, (lev.be, lev.B, lev.ng, lev.stride)) do
        B = lev.B; ng = lev.ng; nd = lev.nd
        ok = falses(lev.stride); oi = fill(Inf, lev.stride); oj = fill(Inf, lev.stride); ok_ = fill(Inf, lev.stride)
        ci = zeros(Int, lev.stride); cj = zeros(Int, lev.stride); ck = zeros(Int, lev.stride)
        for k in 0:B-1, j in 0:B-1, i in 0:B-1
            q = ((k + ng) * nd + (j + ng)) * nd + (i + ng) + 1
            ok[q] = true; oi[q] = i + 0.5; oj[q] = j + 0.5; ok_[q] = k + 0.5; ci[q] = i; cj[q] = j; ck[q] = k
        end
        (pat = to_device(lev.be, Vector{Bool}(ok), Bool), oi = to_device(lev.be, oi, Float64), oj = to_device(lev.be, oj, Float64), ok = to_device(lev.be, ok_, Float64), ci, cj, ck)
    end
end

# per-chunk positions (stride × n Float64 device arrays) of all local cells of the chunk's slots
function _ls_pos(lev, hl, Nn, gi0, gfr, slots, P)
    xb = ntuple(d -> to_device(lev.be, Float64[Float64((Float64(gi0[3 * (Int(s) - 1) + d]) + Float64(gfr[3 * (Int(s) - 1) + d]))) for s in slots], Float64), 3)   # Float64 sum (Int32 + Float32 was evaluated in Float32: block origins quantised beyond AMR 20, the L28g P40+ snapshot stripes)
    off = (P.oi, P.oj, P.ok)
    return ntuple(d -> (reshape(xb[d], 1, :) .+ off[d] .* hl) ./ Nn, 3)
end

function _ls_decode(slots, ix, lev, P)
    stride = lev.stride; n = length(ix)
    slot = Vector{Int}(undef, n); i = similar(slot); j = similar(slot); k = similar(slot); idx = similar(slot)
    for q in 1:n
        t = ix[q] - 1; loc = t % stride + 1; s = Int(slots[t ÷ stride + 1])
        slot[q] = s; idx[q] = (s - 1) * stride + loc; i[q] = P.ci[loc]; j[q] = P.cj[loc]; k[q] = P.ck[loc]
    end
    return (; slot, i, j, k, idx)
end

"""
    leaf_cells_in_box(hier, l, c, hw, Nn; chunk = 2048) -> (slot, i, j, k, idx)

Leaf interior cells of level `l` with |x_d - c_d| <= hw (non-periodic box units, per axis; the bound is widened by a relative 1e-9, so this is a SUPERSET of the exact host test, which the caller applies
to the (few) selected cells), in the host loops' visiting order.  `i, j, k` are 0-based interior indices, `idx` the linear pool index (slot-1)*stride + local linear index.
"""
function leaf_cells_in_box(hier::AMRHierarchy, l::Int, c, hw::Real, Nn::Real; chunk::Int = 2048)
    lev = hier.levels[l + 1]; stride = lev.stride; live = lev.live
    cm = reshape(_cov_mask!(hier, l), stride, :); (gi0d, gfrd) = block_geometry(lev); gi0 = Array(gi0d); gfr = Array(gfrd); hl = 2.0^(-l); P = _ls_interior(lev)
    w = Float64(hw) * (1 + 1e-9) + 1e-12
    out = (slot = Int[], i = Int[], j = Int[], k = Int[], idx = Int[])
    for a in 1:chunk:length(live)
        slots = live[a:min(a + chunk - 1, length(live))]
        sd = to_device(lev.be, Int32.(slots), Int32)
        X = _ls_pos(lev, hl, Nn, gi0, gfr, slots, P)
        m = P.pat .& (cm[:, sd] .== 0x00) .& (abs.(X[1] .- Float64(c[1])) .<= w) .& (abs.(X[2] .- Float64(c[2])) .<= w) .& (abs.(X[3] .- Float64(c[3])) .<= w)
        ix = Array(findall(vec(m))); isempty(ix) && continue
        r = _ls_decode(slots, ix, lev, P)
        for f in keys(out); append!(out[f], r[f]); end
    end
    return out
end

"""
    leaf_cell_densest(hier, l, Nn, c, r2, inside; chunk = 2048) -> (rho, slot, i, j, k) | nothing

First (in the host loops' visiting order) leaf interior cell of level `l` with the maximal rho = Float64(D) * Dsc among those with rho > 0 and
`(x-c1)^2 + (y-c2)^2 + (z-c3)^2 <= r2` equal to `inside` (the host loop's strict `>` running maximum picks exactly this cell).  `nothing` if there is none.
"""
function leaf_cell_densest(hier::AMRHierarchy, l::Int, Nn::Real, c, r2::Real, inside::Bool; chunk::Int = 2048)
    lev = hier.levels[l + 1]; stride = lev.stride; live = lev.live
    cm = reshape(_cov_mask!(hier, l), stride, :); Dsc = Array(lev.Dsc)
    Dm = _isstreamed(lev) ? reshape(hostpool(hier, lev, :D), stride, :) : reshape(lev.D, stride, :)    # streamed: host store, chunks uploaded below
    (gi0d, gfrd) = block_geometry(lev); gi0 = Array(gi0d); gfr = Array(gfrd); hl = 2.0^(-l); P = _ls_interior(lev)
    best = nothing; bv = 0.0
    for a in 1:chunk:length(live)
        slots = live[a:min(a + chunk - 1, length(live))]
        sd = to_device(lev.be, Int32.(slots), Int32)
        X = _ls_pos(lev, hl, Nn, gi0, gfr, slots, P)
        ρ = Float64.(_isstreamed(lev) ? to_device(lev.be, Dm[:, Int.(slots)], eltype(Dm)) : Dm[:, sd]) .* reshape(to_device(lev.be, Float64.(Dsc[slots]), Float64), 1, :)
        ins = ((X[1] .- Float64(c[1])) .^ 2 .+ (X[2] .- Float64(c[2])) .^ 2 .+ (X[3] .- Float64(c[3])) .^ 2) .<= Float64(r2)
        v = ifelse.(P.pat .& (cm[:, sd] .== 0x00) .& (ρ .> 0.0) .& (ins .== inside), ρ, -1.0)
        m = maximum(v); m > bv || continue
        ix = findfirst(==(m), vec(v)); r = _ls_decode(slots, [ix], lev, P)
        best = (; rho = m, slot = r.slot[1], i = r.i[1], j = r.j[1], k = r.k[1]); bv = m
    end
    return best
end
