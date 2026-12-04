# Device-side versions of the DM-core host diagnostics of run_gas.jl (core_state, the HF DM-core velocity, the core_conc / gas_profile particle selections).
# The L28 core holds 4e7-7e7 particles: the original code copied 3-6 full Float32 arrays to the host and ran several full-length Float64 broadcasts, a sort
# of the 7e7 radii and 40 mask passes per call (~9 s per core_state, ~5-6 s per HF step).  Everything here returns the SAME numbers bit for bit:
#   * order statistics (median, r10) by exact bit-pattern bisection on the device (no sort) -- the k-th smallest of an array is unique;
#   * masks: the device only PRESELECTS a superset (radius inflated by 1e-3 >> the Float32 round-off of the predicate), the exact original predicate is then
#     evaluated on the host on the (order-preserving) subset, and every sum / mean is taken on the same elements in the same order as before, so the host
#     pairwise summation sees an identical array.
# All functions are generic over the array type (CuArray or Array): test_core_dev.jl checks them against the original code on the CPU.
using Statistics

_ukey(x::Float32) = (u = reinterpret(UInt32, x); (u >> 31) == 0x00000001 ? ~u : (u | 0x80000000))
_ukey(x::Float64) = (u = reinterpret(UInt64, x); (u >> 63) == 0x0000000000000001 ? ~u : (u | 0x8000000000000000))
_ukey_inv(::Type{Float32}, k::UInt32) = reinterpret(Float32, (k >> 31) == 0x00000001 ? (k & 0x7fffffff) : ~k)
_ukey_inv(::Type{Float64}, k::UInt64) = reinterpret(Float64, (k >> 63) == 0x0000000000000001 ? (k & 0x7fffffffffffffff) : ~k)

"k-th smallest element (1-based) of `x` (no NaN), exact; bisection on the order-preserving integer key, one `count` reduction per bit."
function kth_smallest(x::AbstractArray{T}, k::Integer) where {T<:Union{Float32,Float64}}
    U = typeof(_ukey(zero(T))); ans = zero(U)
    for b in (8 * sizeof(U) - 1):-1:0
        trial = ans | (one(U) << b)
        count(v -> _ukey(v) < trial, x) < k && (ans = trial)
    end
    return _ukey_inv(T, ans)
end

"== Statistics.median(Float64.(Array(x))) for a Float32/Float64 array without moving it to the host."
function median_dev(x::AbstractArray)
    n = length(x); k = (n + 1) ÷ 2
    vals = isodd(n) ? Float64[kth_smallest(x, k)] : Float64[kth_smallest(x, k), kth_smallest(x, k + 1)]
    return Statistics.median!(vals)
end

"== the original core_state(hz) given the gathered core coordinates (device or host arrays, particle storage type)."
function core_state_dev(px, py, pz, L, RCORE)
    cx = median_dev(px); cy = median_dev(py); cz = median_dev(pz)
    r = sqrt.((Float64.(px) .- cx) .^ 2 .+ (Float64.(py) .- cy) .^ 2 .+ (Float64.(pz) .- cz) .^ 2) .* L      # the original: sort!(...)[k] with the same elementwise expression
    r10 = kth_smallest(r, max(2, length(r) ÷ 10))
    return (; r10, ρ10 = 0.1 * (RCORE / r10)^3, c = (cx, cy, cz))
end
function core_state_ref(px32, py32, pz32, L, RCORE)      # the original code (host arrays), for the tests
    px = Float64.(px32); py = Float64.(py32); pz = Float64.(pz32)
    cx, cy, cz = median(px), median(py), median(pz)
    r = sort!(sqrt.((px .- cx) .^ 2 .+ (py .- cy) .^ 2 .+ (pz .- cz) .^ 2) .* L)
    r10 = r[max(2, length(r) ÷ 10)]; return (; r10, ρ10 = 0.1 * (RCORE / r10)^3, c = (cx, cy, cz))
end

"Device preselection: Bool mask of the particles within `rad` (inflated by 1e-3 in radius^2) of `c`; a SUPERSET of the exact original mask."
_hf_pre(px, py, pz, c, rad) = (c1 = Float64(c[1]); c2 = Float64(c[2]); c3 = Float64(c[3]); r2 = rad^2 * (1 + 1e-3);
    ((Float64.(px) .- c1) .^ 2 .+ (Float64.(py) .- c2) .^ 2 .+ (Float64.(pz) .- c3) .^ 2) .< r2)

"""
Exact mask of the original host predicate, evaluated on the device in the SAME element types (Float64 for the first pass, Float32 once c is a mean of Float32 data), plus an exact host re-evaluation of the
(few) particles within 1e-4 of the boundary, so a device FMA / rounding difference cannot flip a particle: the mask is identical to the host one.
"""
function _hf_mask_exact(px, py, pz, c, rad)
    d2 = (px .- c[1]) .^ 2 .+ (py .- c[2]) .^ 2 .+ (pz .- c[3]) .^ 2; r2 = rad^2
    m = d2 .< r2
    idx = findall(abs.(Float64.(d2) .- r2) .< 1e-4 * r2)
    if !isempty(idx)
        xs = Array(px[idx]); ys = Array(py[idx]); zs = Array(pz[idx])
        mh = ((xs .- c[1]) .^ 2 .+ (ys .- c[2]) .^ 2 .+ (zs .- c[3]) .^ 2) .< r2
        mdev = similar(idx, Bool); copyto!(mdev, Vector{Bool}(mh)); m[idx] = mdev
    end
    return m
end

"""
== the original dm_core_vel (shrinking-sphere centre of the DM about `c0` and the mean velocity inside HF_R).  px,py,pz: gathered core coordinates; getv(d) gathers velocity component d.
The mask is exact (above); only the selected elements are copied to the host, in the original order, where the Float32 means are taken exactly as before.
"""
function dm_core_vel_dev(px, py, pz, getv, c0, rad0, HF_R)
    c = collect(c0); rad = rad0
    for _ in 1:40
        rad = max(HF_R, rad * 0.75)
        m = _hf_mask_exact(px, py, pz, c, rad)
        count(m) < 50 && return nothing
        c = [mean(Array(px[m])), mean(Array(py[m])), mean(Array(pz[m]))]; rad <= HF_R && break
    end
    m = _hf_mask_exact(px, py, pz, c, HF_R)
    return (; c, n = count(m), v = ntuple(d -> mean(Array(getv(d)[m])), 3))
end
function dm_core_vel_ref(px, py, pz, vel, c0, rad0, HF_R)      # the original code (host arrays), for the tests
    c = collect(c0); rad = rad0; m = falses(length(px))
    for _ in 1:40
        rad = max(HF_R, rad * 0.75); m = ((px .- c[1]) .^ 2 .+ (py .- c[2]) .^ 2 .+ (pz .- c[3]) .^ 2) .< rad^2
        count(m) < 50 && return nothing
        c = [mean(px[m]), mean(py[m]), mean(pz[m])]; rad <= HF_R && break
    end
    m = ((px .- c[1]) .^ 2 .+ (py .- c[2]) .^ 2 .+ (pz .- c[3]) .^ 2) .< HF_R^2
    return (; c, n = count(m), v = ntuple(d -> mean(vel[d][m]), 3))
end

"Particles within `rmax` of `c` (Float64 host coordinates, ORIGINAL order, and their indices into the gathered core arrays): the exact predicate is applied by the caller."
function core_subset(px, py, pz, c, rmax)
    md = _hf_pre(px, py, pz, c, rmax)
    return Float64.(Array(px[md])), Float64.(Array(py[md])), Float64.(Array(pz[md])), Array(findall(md))
end
