# particles.jl — DM particles in the block hierarchy.
#
# Particles remain ONE global device SoA (positions f32 box-normalized [0,1),
# velocities f32, equal mass — the patch_cicass convention); no per-block
# particle lists to maintain under regrid.  Two directions of coupling:
#
#   * DEPOSIT: per level, CIC clouds at the LEVEL's resolution land in the
#     owner block's `dm` pool (ghost ring included — a cloud never reaches past
#     it), then a reverse-sibling pass folds ghost mass into the true owners.
#     The level Poisson solve adds `dm` to its source.
#   * GATHER: each particle takes its acceleration from the FINEST level whose
#     block union covers it — trilinear interpolation of cell-centred central
#     differences of that level's φ pool (the ±1 taps live in the ghost ring;
#     ng = 2 is exactly deep enough).
#
# Owner lookup on device: block origins are multiples of B (lattice clustering),
# so a level's blocks live on a global (nbase·2^l/B)³ lattice; keys pack the
# lattice coords into 3×21 bits of an Int64 and a per-particle binary search
# over the sorted key table finds the slot.  This (and f32 positions) bounds the
# particle-coupled depth at l ≤ 21 − log2(nbase/B) (nbase=512, B=16: l ≤ 16;
# f32 positions give out at a similar depth) — deeper levels see DM only through
# their Dirichlet boundaries and rho_ext, which is the physically sensible
# treatment of topgrid-mass particles far below their native resolution.

# ── particle streaming (out-of-core SoA) ─────────────────────────────────────
# The global particle SoA (positions/velocities/mass/accel, ~7×4 B/particle) is
# the last device-resident chunk that caps the run at device memory.  To use the
# 2 TB host as the limit we keep the SoA host/managed and TILE every
# particle-length launch: no single kernel touches more than `particle_tile()`
# particles, so its working set fits; the managed driver auto-evicts cold tiles
# under pressure → device residency is bounded to ~one tile, not the full count.
# Tiling is per-particle-independent for kick/drift/gather (bit-identical) and
# accumulates identically (to fp round-off) for the atomic CIC deposit.
const _PTILE = Ref(0)                       # 0 ⇒ streaming off (one whole-array launch)
"Set the particle streaming tile size (0 disables tiling — one whole-array launch)."
set_particle_tile!(n::Integer) = (_PTILE[] = Int(n); nothing)
particle_tile() = _PTILE[]

"Sub-ranges of the contiguous index range `rng` of at most `particle_tile()` particles (the whole range when tiling is off)."
function _sub_ranges(rng::UnitRange{Int})
    t = _PTILE[]
    (t <= 0 || length(rng) <= t) && return (rng,)
    return (i:min(i + t - 1, last(rng)) for i in first(rng):t:last(rng))
end

"""
    ptile_ranges(np) -> iterable of contiguous UnitRanges

Particle tiles of the current `particle_tile()` size covering `1:np`
(0 or ≥ np ⇒ a single whole-array range).  Every particle-length launch — here
and in the driver's topgrid deposit — iterates these to bound its working set.
"""
function ptile_ranges(np::Integer)
    t = _PTILE[]; np = Int(np)
    (t <= 0 || t >= np) && return (1:np,)
    return (i:min(i + t - 1, np) for i in 1:t:np)
end

"""
    particle_lmax(hier) -> Int

Deepest level the particle machinery couples to: the 21-bit lattice-key bound
l ≤ 21 − log2(nbase/B) (nbase=512, B=16 → 16).  Deeper levels see DM through
their Dirichlet boundaries and covering-level φ — the design-intended treatment
of topgrid-mass particles far below native resolution (f32 positions give out
at a similar depth anyway).  The gather/level loops CLAMP here; the error in
build_block_lookup! remains as the backstop against uncapped callers (it fired
the first time any run survived into the L17 era — firststar16, Aug 2026).
"""
_plmax_default(hier::AMRHierarchy) = Int(21 - ceil(Int, log2(maximum(hier.nbase) / hier.B)))

# BAM_PLMAX (runtime switch, precompile-safe): the particle coupling depth.  Unset (or = the 21-bit default) is bit-identical to the original behaviour; lower
# values clamp every particle loop earlier; HIGHER values need the wide (Int128) block key and the double-float (px + cx) position path (`_FINE` kernels):
# levels l >= `_pfine_l0` (BAM_PFINE, default = default+1) cell/CIC-fraction arithmetic is done in Float64 from the compensated pair (px, cx).  Capped so the
# Int32 cell index N = nbase*2^l < 2^31 holds.
function particle_lmax(hier::AMRHierarchy)
    d = _plmax_default(hier); s = get(ENV, "BAM_PLMAX", "")
    isempty(s) && return d
    return max(0, min(parse(Int, s), 30 - ceil(Int, log2(maximum(hier.nbase)))))
end
"The depth the legacy Float32 / 21-bit-key machinery (sorted ordinals, streamed grid levels, zoom movie) can serve: min(particle_lmax, default)."
_plmax_f32(hier::AMRHierarchy) = min(particle_lmax(hier), _plmax_default(hier))
"First level whose particle arithmetic uses the double-float (px + cx) Float64 path (BAM_PFINE overrides; default one past the 21-bit key bound)."
function _pfine_l0(hier::AMRHierarchy)
    s = get(ENV, "BAM_PFINE", "")
    return isempty(s) ? _plmax_default(hier) + 1 : parse(Int, s)
end
_isfine(hier::AMRHierarchy, l::Int) = l >= _pfine_l0(hier)
"True when any particle level uses the fine path (a streamed pass then needs the cx/cy/cz low parts)."
_fine_active(hier::AMRHierarchy) = particle_lmax(hier) >= _pfine_l0(hier)

"Key element type of level l: Int64 (3 x 21 bits) when the block lattice fits, else Int128 (3 x 42 bits)."
_pkey_type(hier::AMRHierarchy, l::Int) =
    (get(ENV, "BAM_PKEY128", "0") == "1" ? false : true) &&       # BAM_PKEY128=1 forces the wide key (tests)
    (l < parse(Int, get(ENV, "BAM_PKEY128_FROM", "1000"))) &&      # BAM_PKEY128_FROM=<l0> forces it from level l0 up (tests of mixed-width slot pools)
    all(d -> (UInt128(hier.nbase[d]) << l) ÷ UInt128(hier.B) <= UInt128(1) << 21, 1:3) ? Int64 : Int128
@inline _mkkey(::Type{Int64}, a, b, c) = Int64(a) | (Int64(b) << 21) | (Int64(c) << 42)
@inline _mkkey(::Type{Int128}, a, b, c) = Int128(a) | (Int128(b) << 42) | (Int128(c) << 84)
"Host part of `build_block_lookup!` (sorted packed lattice keys + slots)."
function _block_lookup_host(hier, l::Int)
    lev = hier.levels[l + 1]
    K = _pkey_type(hier, l)
    all(d -> (UInt128(hier.nbase[d]) << l) ÷ UInt128(hier.B) < UInt128(1) << 42, 1:3) ||
        error("level $l block lattice exceeds the 42-bit particle-lookup key")
    keys_ = Vector{K}(undef, length(lev.live))
    slots = Vector{Int32}(undef, length(lev.live))
    for (i, s) in enumerate(lev.live)
        m = lev.meta[s]
        keys_[i] = _mkkey(K, m.origin[1] ÷ UInt128(hier.B), m.origin[2] ÷ UInt128(hier.B), m.origin[3] ÷ UInt128(hier.B))
        slots[i] = s
    end
    p = sortperm(keys_)
    return keys_[p], slots[p]
end

"Build the per-level device block-lookup (sorted packed lattice keys + slots)."
function build_block_lookup!(hier::AMRHierarchy, l::Int)
    lev = hier.levels[l + 1]
    k, s = _block_lookup_host(hier, l)
    lev.tabs[:pkey]  = to_device(lev.be, k, eltype(k))
    lev.tabs[:pslot] = to_device(lev.be, s, Int32)
    return nothing
end

@inline function _lookup_slot(pkey, pslot, nkey::Int32, key::Union{Int64,Int128})
    lo = Int32(1); hi = nkey
    while lo <= hi
        mid = (lo + hi) >> 0x01
        @inbounds km = pkey[mid]
        if km == key
            @inbounds return pslot[mid]
        elseif km < key
            lo = mid + Int32(1)
        else
            hi = mid - Int32(1)
        end
    end
    return Int32(0)
end

# ── fixed-point (Int64) deposits: BAM_DEPINT ────────────────────────────────────────────────────────────────────────
# Float32 atomic adds are order-dependent (the GPU's atomic order is arbitrary), so identical runs differ by ~ulp·sqrt(N/cell), amplified
# by the 1/δ_rms of the gravity source.  With BAM_DEPINT=1 (default) every CIC term m·w is converted to round(m·w·S) in Int64 (S = 2^BAM_DEPINT_LOG2,
# a power of two so m·w·S is exact in Float32 and only the final rounding is lossy) and added to an Int64 scratch: integer addition is
# associative, hence the sum is independent of particle and atomic order.  The scratch is folded (ghost → owner) in Int64 and converted ONCE to
# Float32 into lev.dm.  Bound: density is in code units (mean matter = 1); with S = 2^33 the quantum is 2^-33 = 1.2e-10 (below Float32's 6e-8
# relative resolution for cells ≥ 2e-3 mean density) and the largest representable per-cell sum is 2^62/S = 2^29 = 5e8 (overflow is
# flagged by the converter; `dm_depint_check()` throws).  BAM_DEPINT=0: legacy Float32 atomics.  Runtime switches (no ENV const: precompile-safe).
_depint_on() = get(ENV, "BAM_DEPINT", "1") != "0"
_depint_S() = ldexp(1.0f0, parse(Int, get(ENV, "BAM_DEPINT_LOG2", "33")))
@inline _dterm(::Type{Float32}, x::Float32, S::Float32) = x
@inline _dterm(::Type{Int64}, x::Float32, S::Float32) = unsafe_trunc(Int64, x * S + copysign(0.5f0, x))      # round half away from zero (signed terms: shell momenta)
@inline _dadd!(dm::AbstractArray{Float32}, idx, x::Float32, S::Float32) = (KA.@atomic dm[idx] += x; nothing)
@inline _dadd!(dm::AbstractArray{Int64}, idx, x::Float32, S::Float32) = (KA.@atomic dm[idx] += unsafe_trunc(Int64, x * S + copysign(0.5f0, x)); nothing)

# Int64 scratch pool: arrays are acquired per (backend, level) between `_dm_prepare!` and the fold/export and returned to a grow-only free list, so
# all levels (and all streamed chunks) reuse the same few buffers; fused multi-level deposits hold one per level at a time.
const _DMI_POOL = IdDict{Any,Vector{Any}}()
const _DMI_ACTIVE = Dict{Tuple{Any,Int},Any}()
const _DMI_KEEP = Ref(0)            # >0: a streamed pass owns the scratch (the fold must not release it before the export)
function _dmi_acquire!(be, l::Int, n::Int)
    haskey(_DMI_ACTIVE, (be, l)) && length(_DMI_ACTIVE[(be, l)]) >= n && return _DMI_ACTIVE[(be, l)]
    haskey(_DMI_ACTIVE, (be, l)) && _dmi_release!(be, l)
    pool = get!(() -> Any[], _DMI_POOL, be)
    i = findfirst(a -> length(a) >= n, pool)
    if i === nothing
        empty!(pool); GC.gc(false)                      # undersized buffers are dropped
        a = device_zeros(be, Int64, (n,))
    else
        a = popat!(pool, i)
    end
    _DMI_ACTIVE[(be, l)] = a
    return a
end
_dmi_get(be, l::Int, n::Int) = _dmi_acquire!(be, l, n)
function _dmi_release!(be, l::Int)
    a = pop!(_DMI_ACTIVE, (be, l), nothing)
    a === nothing || push!(get!(() -> Any[], _DMI_POOL, be), a)
    return nothing
end
const _DMI_FLAG = IdDict{Any,Any}()
_dmi_flag(be) = get!(() -> device_zeros(be, Int32, (1,)), _DMI_FLAG, be)
# Int64 → Float32 (one rounding), flags |I| ≥ 2^62 (overflow guard)
@kernel function _dm_i2f_k!(dm, @Const(I), invS::Float32, flag)
    i = @index(Global)
    @inbounds begin
        v = I[i]
        dm[i] = Float32(v) * invS
        (v >= Int64(0x4000000000000000) || v <= -Int64(0x4000000000000000)) && (flag[1] = Int32(1))
    end
end
"""throw if any Int64 fixed-point deposit overflowed since the last check (one tiny D2H)"""
function dm_depint_check()
    for (be, f) in _DMI_FLAG
        KernelAbstractions.synchronize(be)
        if Array(f)[1] != 0
            fill!(f, Int32(0))
            error("BAM_DEPINT: Int64 fixed-point dm overflow (|ρ| ≥ 2^62/S); lower BAM_DEPINT_LOG2 (now $(get(ENV, "BAM_DEPINT_LOG2", "33"))) or set BAM_DEPINT=0")
        end
    end
    return nothing
end

# per-particle CIC deposit into the owner block's dm pool (ghosts included)
@kernel function _pdeposit_k!(dm, @Const(px), @Const(py), @Const(pz),
                              @Const(pkey), @Const(pslot), nkey::Int32,
                              mass::Float32, N::Float32, B::Int32, ng::Int32,
                              nd::Int32, stride::Int32, S::Float32)
    p = @index(Global)
    @inbounds begin
        # containing cell (owner) and CIC cloud on cell centers
        gx = px[p] * N; gy = py[p] * N; gz = pz[p] * N
        cx = unsafe_trunc(Int32, gx); cy = unsafe_trunc(Int32, gy)
        cz = unsafe_trunc(Int32, gz)
        key = Int64(cx ÷ B) | (Int64(cy ÷ B) << 21) | (Int64(cz ÷ B) << 42)
        slot = _lookup_slot(pkey, pslot, nkey, key)
        if slot != Int32(0)
            base = (slot - Int32(1)) * stride
            hx = gx - 0.5f0; hy = gy - 0.5f0; hz = gz - 0.5f0
            i0 = unsafe_trunc(Int32, floor(hx)); fx = hx - Float32(i0)
            j0 = unsafe_trunc(Int32, floor(hy)); fy = hy - Float32(j0)
            k0 = unsafe_trunc(Int32, floor(hz)); fz = hz - Float32(k0)
            # local coords of the low corner (may sit in the ghost ring)
            li = i0 - (cx ÷ B) * B + ng
            lj = j0 - (cy ÷ B) * B + ng
            lk = k0 - (cz ÷ B) * B + ng
            for c3 in Int32(0):Int32(1), c2 in Int32(0):Int32(1), c1 in Int32(0):Int32(1)
                w = (c1 == 0 ? 1.0f0 - fx : fx) * (c2 == 0 ? 1.0f0 - fy : fy) *
                    (c3 == 0 ? 1.0f0 - fz : fz)
                idx = base + _lidx(li + c1, lj + c2, lk + c3, nd)
                _dadd!(dm, idx, mass * w, S)
            end
        end
    end
end

# per-particle-MASS variant (multi-mass DM, e.g. a MUSIC/CAMB zoom IC): pm[p] is
# the particle's mass in code units, scaled to a density by invdx3 = 1/dx_l³.
# Identical CIC registration to _pdeposit_k! otherwise.
#
# ADAPTIVE CLOUD (invmb > 0): a particle whose tier spacing d_p = ∛(m_p/ρ̄_dm)
# exceeds the cell (w = d_p·N > 1) deposits as a WIDTH-w TOP-HAT (CIC-registered,
# w capped at 3 → 4-cell span, which the ng=2 ring exactly accommodates) instead
# of a point CIC.  A heavy zoom-boundary particle then never deposits denser
# than its OWN tier's mean density (up to the cap) — the m_p/dx³ point-mass φ
# wells (the L2/L3 ∇φ spikes 20× the collapse core's; the kick ratchet) are
# removed AT THE SOURCE while the DM source stays complete at every level.
# invmb = 1/ρ̄_dm(code); 0 disables (exact old CIC — the BAM_PSPREAD gate).
@kernel function _pdeposit_mm_k!(dm, @Const(px), @Const(py), @Const(pz), @Const(pm),
                                 @Const(pkey), @Const(pslot), nkey::Int32,
                                 invdx3::Float32, invmb::Float32, N::Float32,
                                 B::Int32, ng::Int32,
                                 nd::Int32, stride::Int32, S::Float32)
    p = @index(Global)
    @inbounds begin
        gx = px[p] * N; gy = py[p] * N; gz = pz[p] * N
        cx = unsafe_trunc(Int32, gx); cy = unsafe_trunc(Int32, gy); cz = unsafe_trunc(Int32, gz)
        key = Int64(cx ÷ B) | (Int64(cy ÷ B) << 21) | (Int64(cz ÷ B) << 42)
        slot = _lookup_slot(pkey, pslot, nkey, key)
        if slot != Int32(0)
            m = pm[p] * invdx3
            base = (slot - Int32(1)) * stride
            wcl = invmb > 0.0f0 ? cbrt(max(pm[p] * invmb, 1.0f-30)) * N : 1.0f0
            if wcl <= 1.0f0
                hx = gx - 0.5f0; hy = gy - 0.5f0; hz = gz - 0.5f0
                i0 = unsafe_trunc(Int32, floor(hx)); fx = hx - Float32(i0)
                j0 = unsafe_trunc(Int32, floor(hy)); fy = hy - Float32(j0)
                k0 = unsafe_trunc(Int32, floor(hz)); fz = hz - Float32(k0)
                li = i0 - (cx ÷ B) * B + ng; lj = j0 - (cy ÷ B) * B + ng; lk = k0 - (cz ÷ B) * B + ng
                for c3 in Int32(0):Int32(1), c2 in Int32(0):Int32(1), c1 in Int32(0):Int32(1)
                    w = (c1 == 0 ? 1.0f0 - fx : fx) * (c2 == 0 ? 1.0f0 - fy : fy) *
                        (c3 == 0 ? 1.0f0 - fz : fz)
                    idx = base + _lidx(li + c1, lj + c2, lk + c3, nd)
                    _dadd!(dm, idx, m * w, S)
                end
            else
                w = min(wcl, 3.0f0); invw = 1.0f0 / w
                # per-axis overlap of the width-w top-hat [g−w/2, g+w/2] (cell
                # units, cell c spans [c, c+1]) — span ≤ 4 cells for w ≤ 3
                xlo = gx - 0.5f0 * w; ylo = gy - 0.5f0 * w; zlo = gz - 0.5f0 * w
                i0 = unsafe_trunc(Int32, floor(xlo))
                j0 = unsafe_trunc(Int32, floor(ylo))
                k0 = unsafe_trunc(Int32, floor(zlo))
                li = i0 - (cx ÷ B) * B + ng; lj = j0 - (cy ÷ B) * B + ng; lk = k0 - (cz ÷ B) * B + ng
                for c3 in Int32(0):Int32(3)
                    wz = (min(zlo + w, Float32(k0 + c3 + 1)) - max(zlo, Float32(k0 + c3))) * invw
                    wz <= 0.0f0 && continue
                    for c2 in Int32(0):Int32(3)
                        wy = (min(ylo + w, Float32(j0 + c2 + 1)) - max(ylo, Float32(j0 + c2))) * invw
                        wy <= 0.0f0 && continue
                        for c1 in Int32(0):Int32(3)
                            wx = (min(xlo + w, Float32(i0 + c1 + 1)) - max(xlo, Float32(i0 + c1))) * invw
                            wx <= 0.0f0 && continue
                            idx = base + _lidx(li + c1, lj + c2, lk + c3, nd)
                            _dadd!(dm, idx, m * wx * wy * wz, S)
                        end
                    end
                end
            end
        end
    end
end

# P20: RUN-AGGREGATED level deposit (see `_cic_top_run_k!`): R consecutive particles per work item; the block slot of the previous particle is
# reused while its block key is unchanged (saves the binary search) and the 8 CIC corner weights are summed in registers while the cell is the
# same.  Same per-particle weights / spreading rule as `_pdeposit_mm_k!`; only the Float32 summation order changes.  BAM_DEPRUN = R.
@inline function _pd_flush!(dm, idx0::Int32, nd::Int32, a0, a1, a2, a3, a4, a5, a6, a7)
    nn = nd * nd
    KA.@atomic dm[idx0] += a0
    KA.@atomic dm[idx0 + Int32(1)] += a1
    KA.@atomic dm[idx0 + nd] += a2
    KA.@atomic dm[idx0 + nd + Int32(1)] += a3
    KA.@atomic dm[idx0 + nn] += a4
    KA.@atomic dm[idx0 + nn + Int32(1)] += a5
    KA.@atomic dm[idx0 + nn + nd] += a6
    KA.@atomic dm[idx0 + nn + nd + Int32(1)] += a7
    return nothing
end
@kernel function _pdeposit_mm_run_k!(dm, @Const(px), @Const(py), @Const(pz), @Const(pm),
                                     @Const(pkey), @Const(pslot), nkey::Int32,
                                     invdx3::Float32, invmb::Float32, N::Float32,
                                     B::Int32, ng::Int32, nd::Int32, stride::Int32, n::Int32, S::Float32, ::Val{T}, ::Val{R}) where {T,R}
    # workgroup of T work items = T*R consecutive particles staged coalesced in shared memory (R odd), each work item sums its R particles
    lid = @index(Local, Linear); grp = @index(Group, Linear)
    sx = @localmem Float32 (T * R); sy = @localmem Float32 (T * R); sz = @localmem Float32 (T * R); sm = @localmem Float32 (T * R)
    base = (Int32(grp) - Int32(1)) * Int32(T * R)
    for j in Int32(0):Int32(R - 1)
        idx = base + j * Int32(T) + Int32(lid); s = j * Int32(T) + Int32(lid)
        @inbounds if idx <= n
            sx[s] = px[idx]; sy[s] = py[idx]; sz[s] = pz[idx]; sm[s] = pm[idx]
        else
            sx[s] = 0.0f0; sy[s] = 0.0f0; sz[s] = 0.0f0; sm[s] = 0.0f0
        end
    end
    @synchronize
    lid = @index(Local, Linear); base = (Int32(@index(Group, Linear)) - Int32(1)) * Int32(T * R)      # re-derived: the CPU backend splits the kernel at the barrier
    curkey = Int64(-1); slot = Int32(0)
    cur = Int32(-1)
    TD = eltype(dm); z0 = zero(TD)
    a0 = z0; a1 = z0; a2 = z0; a3 = z0; a4 = z0; a5 = z0; a6 = z0; a7 = z0
    @inbounds for i in Int32(1):Int32(R)
      sidx = (Int32(lid) - Int32(1)) * Int32(R) + i
      if base + sidx <= n
        gx = sx[sidx] * N; gy = sy[sidx] * N; gz = sz[sidx] * N
        pmp = sm[sidx]
        cx = unsafe_trunc(Int32, gx); cy = unsafe_trunc(Int32, gy); cz = unsafe_trunc(Int32, gz)
        key = Int64(cx ÷ B) | (Int64(cy ÷ B) << 21) | (Int64(cz ÷ B) << 42)
        if key != curkey
            curkey = key; slot = _lookup_slot(pkey, pslot, nkey, key)
        end
        if slot != Int32(0)
            m = pmp * invdx3
            bslot = (slot - Int32(1)) * stride
            wcl = invmb > 0.0f0 ? cbrt(max(pmp * invmb, 1.0f-30)) * N : 1.0f0
            if wcl <= 1.0f0
                hx = gx - 0.5f0; hy = gy - 0.5f0; hz = gz - 0.5f0
                i0 = unsafe_trunc(Int32, floor(hx)); fx = hx - Float32(i0)
                j0 = unsafe_trunc(Int32, floor(hy)); fy = hy - Float32(j0)
                k0 = unsafe_trunc(Int32, floor(hz)); fz = hz - Float32(k0)
                li = i0 - (cx ÷ B) * B + ng; lj = j0 - (cy ÷ B) * B + ng; lk = k0 - (cz ÷ B) * B + ng
                idx0 = bslot + _lidx(li, lj, lk, nd)
                if idx0 != cur
                    cur >= Int32(0) && _pd_flush!(dm, cur, nd, a0, a1, a2, a3, a4, a5, a6, a7)
                    cur = idx0
                    a0 = z0; a1 = z0; a2 = z0; a3 = z0; a4 = z0; a5 = z0; a6 = z0; a7 = z0
                end
                gx0 = 1.0f0 - fx; gy0 = 1.0f0 - fy; gz0 = 1.0f0 - fz
                a0 += _dterm(TD, m * (gx0 * gy0 * gz0), S); a1 += _dterm(TD, m * (fx * gy0 * gz0), S)
                a2 += _dterm(TD, m * (gx0 * fy * gz0), S);  a3 += _dterm(TD, m * (fx * fy * gz0), S)
                a4 += _dterm(TD, m * (gx0 * gy0 * fz), S);  a5 += _dterm(TD, m * (fx * gy0 * fz), S)
                a6 += _dterm(TD, m * (gx0 * fy * fz), S);   a7 += _dterm(TD, m * (fx * fy * fz), S)
            else
                w = min(wcl, 3.0f0); invw = 1.0f0 / w
                xlo = gx - 0.5f0 * w; ylo = gy - 0.5f0 * w; zlo = gz - 0.5f0 * w
                i0 = unsafe_trunc(Int32, floor(xlo))
                j0 = unsafe_trunc(Int32, floor(ylo))
                k0 = unsafe_trunc(Int32, floor(zlo))
                li = i0 - (cx ÷ B) * B + ng; lj = j0 - (cy ÷ B) * B + ng; lk = k0 - (cz ÷ B) * B + ng
                for c3 in Int32(0):Int32(3)
                    wz = (min(zlo + w, Float32(k0 + c3 + 1)) - max(zlo, Float32(k0 + c3))) * invw
                    wz <= 0.0f0 && continue
                    for c2 in Int32(0):Int32(3)
                        wy = (min(ylo + w, Float32(j0 + c2 + 1)) - max(ylo, Float32(j0 + c2))) * invw
                        wy <= 0.0f0 && continue
                        for c1 in Int32(0):Int32(3)
                            wx = (min(xlo + w, Float32(i0 + c1 + 1)) - max(xlo, Float32(i0 + c1))) * invw
                            wx <= 0.0f0 && continue
                            idx = bslot + _lidx(li + c1, lj + c2, lk + c3, nd)
                            _dadd!(dm, idx, m * wx * wy * wz, S)
                        end
                    end
                end
            end
        end
      end
    end
    cur >= Int32(0) && _pd_flush!(dm, cur, nd, a0, a1, a2, a3, a4, a5, a6, a7)
end

# fold ghost-ring deposits into the sibling owners (REVERSE of the ghost fill:
# read my ghost cells, atomically add into the neighbour's active cells)
@kernel function _rect_accum_rev_k!(F, @Const(jobs), @Const(cellstart),
                                    njobs::Int32, nd::Int32, stride::Int32)
    t = @index(Global)
    t0 = Int32(t) - Int32(1)
    b, ri, rj, rk = _job_decode(jobs, cellstart, njobs, t0)
    @inbounds begin
        di = jobs[b+3] + ri; dj = jobs[b+4] + rj; dk = jobs[b+5] + rk   # ghost (source now)
        si = jobs[b+6] + ri; sj = jobs[b+7] + rj; sk = jobs[b+8] + rk   # active (target now)
        gidx = (jobs[b+1] - Int32(1)) * stride + (dk * nd + dj) * nd + di + Int32(1)
        aidx = (jobs[b+2] - Int32(1)) * stride + (sk * nd + sj) * nd + si + Int32(1)
        v = F[gidx]
        !iszero(v) && (KA.@atomic F[aidx] += v)
    end
end

# ρ̄_dm(code) cache for the adaptive-cloud deposit (mass_code is run-constant)
const _RHODM = Ref(0.0)

"""
    deposit_particles_level!(hier, l, parts; mass_code) -> nothing

CIC-deposit the global particle SoA into level `l`'s `dm` pool at level-l
resolution.  `mass_code` = particle mass in code density·volume units — the
deposited field is a DENSITY: mass_code/dx_l³ per unit CIC weight.  Pass a scalar
`Real` for equal-mass DM, or a per-particle device `AbstractVector` for MULTI-MASS
DM (a zoom IC).  Ghost-ring deposits are folded into sibling owners; pool zeroed first.
"""
function deposit_particles_level!(hier::AMRHierarchy, l::Int, parts; mass_code)
    lev = hier.levels[l + 1]
    parts isa PSel && return _ps_deposit_level!(hier, l, parts)      # ADR-0009 S7: a streamed particle selection
    _isstreamed(lev) && (_isfine(hier, l) && _fine_guard(hier, lev, l); return _stream_deposit!(hier, l, parts; mass_code))
    isempty(lev.live) && return nothing
    _prof = haskey(ENV, "BAM_RGPROF"); _prof && KernelAbstractions.synchronize(lev.be); _t0 = time()
    _dm_prepare!(hier, l)
    lo = _plow(parts, _isfine(hier, l))
    for r in ptile_ranges(length(parts.px))               # stream: tile the deposit
        length(r) == 0 && continue
        _dm_deposit_views!(hier, l, view(parts.px, r), view(parts.py, r), view(parts.pz, r),
                           mass_code isa AbstractVector ? view(mass_code, r) : mass_code; mass_all = mass_code,
                           lo = _isfine(hier, l) ? _plowv(lo, r) : (nothing, nothing, nothing))
    end
    _prof && KernelAbstractions.synchronize(lev.be); _t1 = time()
    _dm_fold!(hier, l)
    _prof && (KernelAbstractions.synchronize(lev.be); println("  DEPOSIT l=$l n=$(length(parts.px)) live blocks=$(length(lev.live)) scatter=$(round(_t1 - _t0, digits=2)) s fold=$(round(time() - _t1, digits=2)) s tile=$(ptile_ranges(length(parts.px)) |> length) tiles"))
    return nothing
end

# the three parts of a level deposit (ADR-0009 S7: the streamed particle pass runs them tile by tile)
function _dm_prepare!(hier::AMRHierarchy, l::Int)
    lev = hier.levels[l + 1]
    haskey(lev.tabs, :pkey) || build_block_lookup!(hier, l)
    _depint_on() && (fill!(view(_dmi_acquire!(lev.be, l, lev.cap * lev.stride), 1:lev.cap * lev.stride), Int64(0)))
    # dm is lazy: first deposit on this level allocates it (levels that never
    # deposit — l > the driver's LDM cap — never pay the cap·stride f32 pool)
    length(lev.dm) < lev.cap * lev.stride &&
        (lev.dm = device_zeros(lev.be, Float32, (lev.cap * lev.stride,)))
    fill!(lev.dm, 0.0f0)
    return nothing
end
# `ctx` (M6, batched streamed sweeps): an explicit chunk context (dm Int64 scratch, pkey, pslot, nkey) replacing the level's own
# (the chunk Level's tables / the level scratch); the non-fine Int64 (BAM_DEPINT) path only
function _dm_deposit_views!(hier::AMRHierarchy, l::Int, pxr, pyr, pzr, mass_r; mass_all = mass_r, lo = (nothing, nothing, nothing), ctx = nothing)
    lev = hier.levels[l + 1]
    ctx === nothing || (_isfine(hier, l) && error("batched particle sweep: fine levels unsupported"))
    if _isfine(hier, l)
        dmf = _depint_on() ? _dmi_get(lev.be, l, lev.cap * lev.stride) : lev.dm
        cntf = length(pxr); cntf == 0 && return nothing
        get(ENV, "BAM_PSPREAD", "0") == "1" && error("BAM_PSPREAD=1 is not supported at fine particle levels (l >= $(_pfine_l0(hier)))")
        Nf = Float32(hier.nbase[1] * exp2(l))
        if mass_r isa AbstractVector
            pmv = mass_r; m0 = Float32(1.0 / level_dx(hier, l)^3)
        else
            pmv = nothing; m0 = Float32(mass_r / level_dx(hier, l)^3)
        end
        _pdeposit_f_k!(lev.be)(dmf, pxr, pyr, pzr, lo[1], lo[2], lo[3], pmv, m0, lev.tabs[:pkey], lev.tabs[:pslot], Int32(length(lev.live)), Nf,
                               Int32(hier.B), Int32(lev.ng), Int32(lev.nd), Int32(lev.stride), _depint_S(); ndrange = cntf)
        return nothing
    end
    pkey_ = ctx === nothing ? lev.tabs[:pkey] : ctx.pkey
    pslot_ = ctx === nothing ? lev.tabs[:pslot] : ctx.pslot
    eltype(pkey_) === Int64 || error("level $l uses a wide block key but is below BAM_PFINE ($(_pfine_l0(hier)))")
    dmt = ctx !== nothing ? ctx.dm : _depint_on() ? _dmi_get(lev.be, l, lev.cap * lev.stride) : lev.dm       # accumulation target (Int64 fixed point or legacy Float32)
    S = _depint_S()
    cnt = length(pxr)
    cnt == 0 && return nothing
    N = Float32(hier.nbase[1] * exp2(l))
    nkey = ctx === nothing ? Int32(length(lev.live)) : ctx.nkey
    if mass_r isa AbstractVector                          # multi-mass DM (per particle)
        invdx3 = Float32(1.0 / level_dx(hier, l)^3)
        # BAM_PSPREAD=1: adaptive top-hat cloud for heavy particles (see
        # _pdeposit_mm_k!); invmb = 1/ρ̄_dm(code) (box volume = 1)
        invmb = 0.0f0
        if get(ENV, "BAM_PSPREAD", "0") == "1"
            mass_all isa AbstractVector && length(mass_all) == 0 && _RHODM[] == 0.0 &&
                error("BAM_PSPREAD=1 is not supported with streamed particles")
            _RHODM[] == 0.0 && (_RHODM[] = Float64(sum(mass_all)))
            invmb = Float32(_RHODM[] > 0 ? 1.0 / _RHODM[] : 0.0)
        end
        if DEPRUN[] > 1
            T = DEPRUN_T
            _pdeposit_mm_run_k!(lev.be, T)(dmt, pxr, pyr, pzr, mass_r,
                                           pkey_, pslot_, nkey, invdx3,
                                           invmb, N,
                                           Int32(hier.B), Int32(lev.ng), Int32(lev.nd),
                                           Int32(lev.stride), Int32(cnt), S, Val(T), Val(15); ndrange = cld(cnt, T * 15) * T)
        else
            _pdeposit_mm_k!(lev.be)(dmt, pxr, pyr, pzr, mass_r,
                                    pkey_, pslot_, nkey, invdx3,
                                    invmb, N,
                                    Int32(hier.B), Int32(lev.ng), Int32(lev.nd),
                                    Int32(lev.stride), S; ndrange = cnt)
        end
    else
        ρ1 = Float32(mass_r / level_dx(hier, l)^3)
        _pdeposit_k!(lev.be)(dmt, pxr, pyr, pzr,
                             pkey_, pslot_, nkey, ρ1, N,
                             Int32(hier.B), Int32(lev.ng), Int32(lev.nd),
                             Int32(lev.stride), S; ndrange = cnt)
    end
    return nothing
end
function _dm_fold!(hier::AMRHierarchy, l::Int)
    lev = hier.levels[l + 1]
    sib = _tabt(lev, :sib)
    if sib.total > 0
        dmt = _depint_on() ? _dmi_get(lev.be, l, lev.cap * lev.stride) : lev.dm
        _rect_accum_rev_k!(lev.be)(dmt, sib.jobs, sib.cellstart,
                                   Int32(sib.njobs), Int32(lev.nd),
                                   Int32(lev.stride); ndrange = sib.total)
    end
    if _depint_on()                 # one conversion Int64 → Float32 into lev.dm (the scratch keeps the integers for the streamed export)
        n = lev.cap * lev.stride
        _dm_i2f_k!(lev.be)(lev.dm, _dmi_get(lev.be, l, n), 1.0f0 / _depint_S(), _dmi_flag(lev.be); ndrange = n)
        _DMI_KEEP[] == 0 && _dmi_release!(lev.be, l)
    end
    return nothing
end

# PC-inject the parent's dm density into every interior cell of level l
# (child cell ← the parent cell containing it; density is intensive, so
# injection conserves the enclosed mass exactly).
@kernel function _dm_inject_k!(dmc, @Const(dmp), @Const(live_d), @Const(par_d),
                               @Const(off_d), B::Int32, ng::Int32, nd::Int32,
                               stride::Int32)
    t = @index(Global)
    t0 = Int32(t) - Int32(1)
    B3 = B * B * B
    bi = t0 ÷ B3; c = t0 % B3
    @inbounds begin
        slot = live_d[bi + Int32(1)]
        ps   = par_d[bi + Int32(1)]
        i = c % B; j = (c ÷ B) % B; k = c ÷ (B * B)
        pi_ = ng + off_d[3*bi+Int32(1)] + (i >> Int32(1))
        pj_ = ng + off_d[3*bi+Int32(2)] + (j >> Int32(1))
        pk_ = ng + off_d[3*bi+Int32(3)] + (k >> Int32(1))
        dmc[(slot - Int32(1)) * stride + _lidx(i + ng, j + ng, k + ng, nd)] =
            dmp[(ps - Int32(1)) * stride + _lidx(pi_, pj_, pk_, nd)]
    end
end

"""
    dm_from_parent!(hier, l) -> nothing

Fill level `l`'s `dm` pool by piecewise-constant injection from the parent's
`dm` (which must already hold this substep's deposit or its own injection).
This is the deep-level DM source when `l` exceeds the DM sampling scale
(Enzo `MaximumGravityRefinementLevel`): with fewer than ~1 particle per cell
a raw CIC deposit is a flickering point-mass comb — ρ_spike = m_p/dx_l³
grows ×8 per level (haloA: one 10 M⊙ fine particle in an L8 cell deposits
ρ_code ≈ 6e6, rivaling the gas core) — whose ∇φ two-body kicks bypass every
hydro guard and ratchet particle+gas velocities.  Injecting the coarser,
well-sampled field keeps ∇²φ = coef·(gas + DM − ρ̄) complete at every level
(the vacuum-minus-mean repulsion bug needs the DM SOURCE PRESENT — this
supplies it at its physically meaningful resolution).
"""
function _dminj_host(lev)
    nlive = length(lev.live)
    par = Vector{Int32}(undef, nlive); off = Vector{Int32}(undef, 3 * nlive)
    for (n_, s) in enumerate(lev.live)
        m = lev.meta[s]
        par[n_] = m.parent
        off[3*(n_-1)+1] = Int32(m.offset[1])
        off[3*(n_-1)+2] = Int32(m.offset[2])
        off[3*(n_-1)+3] = Int32(m.offset[3])
    end
    return par, off
end

function dm_from_parent!(hier::AMRHierarchy, l::Int)
    @assert l >= 1
    lev = hier.levels[l + 1]; plev = hier.levels[l]
    _isstreamed(lev) && return _stream_dm_from_parent!(hier, l)       # ADR-0009 S7
    isempty(lev.live) && return nothing
    @assert length(plev.dm) >= plev.cap * plev.stride "parent dm pool not deposited"
    length(lev.dm) < lev.cap * lev.stride &&
        (lev.dm = device_zeros(lev.be, Float32, (lev.cap * lev.stride,)))
    nlive = length(lev.live)
    # ADR-0009 S1 (:cache): parent/offset tables are topology-keyed (deleted by build_level_tables!)
    inj = overlap(:cache) ? get(lev.tabs, :dminj, nothing) : nothing
    if inj === nothing
        par, off = _dminj_host(lev)
        inj = (to_device(lev.be, par, Int32), to_device(lev.be, off, Int32))
        overlap(:cache) && (lev.tabs[:dminj] = inj)
    end
    par_d, off_d = inj
    _dm_inject_k!(lev.be)(lev.dm, plev.dm, lev.live_d, par_d, off_d,
                          Int32(lev.B), Int32(lev.ng), Int32(lev.nd),
                          Int32(lev.stride); ndrange = nlive * lev.B^3)
    return nothing
end

# ── FINE levels (l >= _pfine_l0): double-float positions ─────────────────────────────────────────────────────────────────────────
# Float32 positions in box units have a quantum of 2^-24 on [0.5, 1): at level l (cell = 2^-(log2 nbase + l)) that is 2^(l + log2 nbase - 24) cells, i.e. >= 1 cell from
# level 17 at nbase = 128.  The compensated drift already carries the low part (true position = px + cx, error-free two-sum), so these kernels form the cell index and the
# CIC fractions in Float64 from the pair: g = (px + cx) * N (exact: 24 + 24 bits < 53; N is an exact power of two times nbase).  `lx` may be `nothing` (no low part: the
# Float32 position, quantised).  Keys are generic over the table's element type (Int64 / Int128).  The legacy kernels above/below are untouched (bit-identical at l <= 17).
@inline _fpos(h::Float32, ::Nothing, p, N::Float32) = Float64(h) * Float64(N)
@inline _fpos(h::Float32, lo, p, N::Float32) = (Float64(h) + Float64(lo[p])) * Float64(N)
@inline _fmass(::Nothing, p, m0::Float32) = m0
@inline _fmass(pm, p, m0::Float32) = pm[p] * m0
@inline _fcic(g::Float64) = (h = g - 0.5; i0 = unsafe_trunc(Int32, floor(h)); (i0, Float32(h - Float64(i0))))

@kernel function _pdeposit_f_k!(dm, @Const(px), @Const(py), @Const(pz), lx, ly, lz, pm, m0::Float32,
                                @Const(pkey), @Const(pslot), nkey::Int32, N::Float32,
                                B::Int32, ng::Int32, nd::Int32, stride::Int32, S::Float32)
    p = @index(Global)
    @inbounds begin
        gx = _fpos(px[p], lx, p, N); gy = _fpos(py[p], ly, p, N); gz = _fpos(pz[p], lz, p, N)
        cx = unsafe_trunc(Int32, floor(gx)); cy = unsafe_trunc(Int32, floor(gy)); cz = unsafe_trunc(Int32, floor(gz))
        key = _mkkey(eltype(pkey), cx ÷ B, cy ÷ B, cz ÷ B)
        slot = _lookup_slot(pkey, pslot, nkey, key)
        if slot != Int32(0) && cx >= Int32(0) && cy >= Int32(0) && cz >= Int32(0)
            m = _fmass(pm, p, m0)
            base = (slot - Int32(1)) * stride
            i0, fx = _fcic(gx); j0, fy = _fcic(gy); k0, fz = _fcic(gz)
            li = i0 - (cx ÷ B) * B + ng; lj = j0 - (cy ÷ B) * B + ng; lk = k0 - (cz ÷ B) * B + ng
            for c3 in Int32(0):Int32(1), c2 in Int32(0):Int32(1), c1 in Int32(0):Int32(1)
                w = (c1 == 0 ? 1.0f0 - fx : fx) * (c2 == 0 ? 1.0f0 - fy : fy) * (c3 == 0 ? 1.0f0 - fz : fz)
                idx = base + _lidx(li + c1, lj + c2, lk + c3, nd)
                _dadd!(dm, idx, m * w, S)
            end
        end
    end
end

# a = -grad(phi) at the particle from one level's pool (order 2: inv = 1/2h; order 4: inv = 1/12h), fine → coarse via `done`
@kernel function _pgather_f_k!(ax, ay, az, done, @Const(px), @Const(py), @Const(pz), lx, ly, lz, @Const(phi),
                               @Const(pkey), @Const(pslot), nkey::Int32, N::Float32, inv::Float32, order::Int32,
                               B::Int32, ng::Int32, nd::Int32, stride::Int32)
    p = @index(Global)
    @inbounds if done[p] == UInt8(0)
        gx = _fpos(px[p], lx, p, N); gy = _fpos(py[p], ly, p, N); gz = _fpos(pz[p], lz, p, N)
        cx = unsafe_trunc(Int32, floor(gx)); cy = unsafe_trunc(Int32, floor(gy)); cz = unsafe_trunc(Int32, floor(gz))
        key = _mkkey(eltype(pkey), cx ÷ B, cy ÷ B, cz ÷ B)
        slot = _lookup_slot(pkey, pslot, nkey, key)
        if slot != Int32(0) && cx >= Int32(0) && cy >= Int32(0) && cz >= Int32(0)
            base = (slot - Int32(1)) * stride
            i0, fx = _fcic(gx); j0, fy = _fcic(gy); k0, fz = _fcic(gz)
            li = i0 - (cx ÷ B) * B + ng; lj = j0 - (cy ÷ B) * B + ng; lk = k0 - (cz ÷ B) * B + ng
            aax = 0.0f0; aay = 0.0f0; aaz = 0.0f0
            s1 = Int32(1); s2 = nd; s3 = nd * nd
            for c3 in Int32(0):Int32(1), c2 in Int32(0):Int32(1), c1 in Int32(0):Int32(1)
                w = (c1 == 0 ? 1.0f0 - fx : fx) * (c2 == 0 ? 1.0f0 - fy : fy) * (c3 == 0 ? 1.0f0 - fz : fz)
                idx = base + _lidx(li + c1, lj + c2, lk + c3, nd)
                if order == Int32(4)
                    aax -= w * (8.0f0 * (Float32(phi[idx + s1]) - Float32(phi[idx - s1])) - (Float32(phi[idx + 2 * s1]) - Float32(phi[idx - 2 * s1]))) * inv
                    aay -= w * (8.0f0 * (Float32(phi[idx + s2]) - Float32(phi[idx - s2])) - (Float32(phi[idx + 2 * s2]) - Float32(phi[idx - 2 * s2]))) * inv
                    aaz -= w * (8.0f0 * (Float32(phi[idx + s3]) - Float32(phi[idx - s3])) - (Float32(phi[idx + 2 * s3]) - Float32(phi[idx - 2 * s3]))) * inv
                else
                    aax -= w * (Float32(phi[idx + s1]) - Float32(phi[idx - s1])) * inv
                    aay -= w * (Float32(phi[idx + s2]) - Float32(phi[idx - s2])) * inv
                    aaz -= w * (Float32(phi[idx + s3]) - Float32(phi[idx - s3])) * inv
                end
            end
            ax[p] = aax; ay[p] = aay; az[p] = aaz
            done[p] = UInt8(1)
        end
    end
end

@kernel function _plevel_f_k!(plev, @Const(px), @Const(py), @Const(pz), lx, ly, lz,
                              @Const(pkey), @Const(pslot), nkey::Int32, N::Float32, B::Int32, lid::UInt8)
    p = @index(Global)
    @inbounds if plev[p] == UInt8(0xff)
        gx = _fpos(px[p], lx, p, N); gy = _fpos(py[p], ly, p, N); gz = _fpos(pz[p], lz, p, N)
        cx = unsafe_trunc(Int32, floor(gx)); cy = unsafe_trunc(Int32, floor(gy)); cz = unsafe_trunc(Int32, floor(gz))
        key = _mkkey(eltype(pkey), cx ÷ B, cy ÷ B, cz ÷ B)
        (_lookup_slot(pkey, pslot, nkey, key) != Int32(0) && cx >= Int32(0) && cy >= Int32(0) && cz >= Int32(0)) && (plev[p] = lid)
    end
end

"The low parts (cx, cy, cz) of a particle container, or `nothing` (uncompensated store).  Warns once when a fine level has none."
function _plow(parts, fine::Bool)
    hasproperty(parts, :cx) && return (parts.cx, parts.cy, parts.cz)
    fine && @warn "fine particle level (BAM_PLMAX > 21-bit bound) without the compensated low parts cx/cy/cz: positions are Float32-quantised" maxlog = 1
    return (nothing, nothing, nothing)
end
_plowv(lo, r) = lo[1] === nothing ? lo : (view(lo[1], r), view(lo[2], r), view(lo[3], r))
_fine_guard(hier, lev, l) = (_isstreamed(lev) && error("BAM_PLMAX: streamed grid level $l is beyond the 21-bit particle path (unsupported)"); nothing)

# gather a = −∇φ at particle positions from ONE level's φ pool; particles whose
# containing cell has no block here keep `done = 0` for the next (coarser) level.
@kernel function _pgather_k!(ax, ay, az, done,
                             @Const(px), @Const(py), @Const(pz), @Const(phi),
                             @Const(pkey), @Const(pslot), nkey::Int32,
                             N::Float32, inv2h::Float32, B::Int32, ng::Int32,
                             nd::Int32, stride::Int32)
    p = @index(Global)
    @inbounds if done[p] == UInt8(0)
        gx = px[p] * N; gy = py[p] * N; gz = pz[p] * N
        cx = unsafe_trunc(Int32, gx); cy = unsafe_trunc(Int32, gy)
        cz = unsafe_trunc(Int32, gz)
        key = Int64(cx ÷ B) | (Int64(cy ÷ B) << 21) | (Int64(cz ÷ B) << 42)
        slot = _lookup_slot(pkey, pslot, nkey, key)
        if slot != Int32(0)
            base = (slot - Int32(1)) * stride
            hx = gx - 0.5f0; hy = gy - 0.5f0; hz = gz - 0.5f0
            i0 = unsafe_trunc(Int32, floor(hx)); fx = hx - Float32(i0)
            j0 = unsafe_trunc(Int32, floor(hy)); fy = hy - Float32(j0)
            k0 = unsafe_trunc(Int32, floor(hz)); fz = hz - Float32(k0)
            li = i0 - (cx ÷ B) * B + ng; lj = j0 - (cy ÷ B) * B + ng
            lk = k0 - (cz ÷ B) * B + ng
            aax = 0.0f0; aay = 0.0f0; aaz = 0.0f0
            for c3 in Int32(0):Int32(1), c2 in Int32(0):Int32(1), c1 in Int32(0):Int32(1)
                w = (c1 == 0 ? 1.0f0 - fx : fx) * (c2 == 0 ? 1.0f0 - fy : fy) *
                    (c3 == 0 ? 1.0f0 - fz : fz)
                idx = base + _lidx(li + c1, lj + c2, lk + c3, nd)
                aax -= w * (Float32(phi[idx + Int32(1)]) - Float32(phi[idx - Int32(1)])) * inv2h
                aay -= w * (Float32(phi[idx + nd])       - Float32(phi[idx - nd]))       * inv2h
                aaz -= w * (Float32(phi[idx + nd*nd])    - Float32(phi[idx - nd*nd]))    * inv2h
            end
            ax[p] = aax; ay[p] = aay; az[p] = aaz
            done[p] = UInt8(1)
        end
    end
end

# FD4 variant (P10c): a = -(1/12h) [8 (phi_{+1} - phi_{-1}) - (phi_{+2} - phi_{-2})] at the CIC corner cells, then trilinear.  Needs 3 ghost layers (ng >= 3).
@kernel function _pgather4_k!(ax, ay, az, done,
                              @Const(px), @Const(py), @Const(pz), @Const(phi),
                              @Const(pkey), @Const(pslot), nkey::Int32,
                              N::Float32, inv12h::Float32, B::Int32, ng::Int32,
                              nd::Int32, stride::Int32)
    p = @index(Global)
    @inbounds if done[p] == UInt8(0)
        gx = px[p] * N; gy = py[p] * N; gz = pz[p] * N
        cx = unsafe_trunc(Int32, gx); cy = unsafe_trunc(Int32, gy)
        cz = unsafe_trunc(Int32, gz)
        key = Int64(cx ÷ B) | (Int64(cy ÷ B) << 21) | (Int64(cz ÷ B) << 42)
        slot = _lookup_slot(pkey, pslot, nkey, key)
        if slot != Int32(0)
            base = (slot - Int32(1)) * stride
            hx = gx - 0.5f0; hy = gy - 0.5f0; hz = gz - 0.5f0
            i0 = unsafe_trunc(Int32, floor(hx)); fx = hx - Float32(i0)
            j0 = unsafe_trunc(Int32, floor(hy)); fy = hy - Float32(j0)
            k0 = unsafe_trunc(Int32, floor(hz)); fz = hz - Float32(k0)
            li = i0 - (cx ÷ B) * B + ng; lj = j0 - (cy ÷ B) * B + ng
            lk = k0 - (cz ÷ B) * B + ng
            aax = 0.0f0; aay = 0.0f0; aaz = 0.0f0
            s1 = Int32(1); s2 = nd; s3 = nd * nd
            for c3 in Int32(0):Int32(1), c2 in Int32(0):Int32(1), c1 in Int32(0):Int32(1)
                w = (c1 == 0 ? 1.0f0 - fx : fx) * (c2 == 0 ? 1.0f0 - fy : fy) *
                    (c3 == 0 ? 1.0f0 - fz : fz)
                idx = base + _lidx(li + c1, lj + c2, lk + c3, nd)
                aax -= w * (8.0f0 * (Float32(phi[idx + s1]) - Float32(phi[idx - s1])) - (Float32(phi[idx + 2 * s1]) - Float32(phi[idx - 2 * s1]))) * inv12h
                aay -= w * (8.0f0 * (Float32(phi[idx + s2]) - Float32(phi[idx - s2])) - (Float32(phi[idx + 2 * s2]) - Float32(phi[idx - 2 * s2]))) * inv12h
                aaz -= w * (8.0f0 * (Float32(phi[idx + s3]) - Float32(phi[idx - s3])) - (Float32(phi[idx + 2 * s3]) - Float32(phi[idx - 2 * s3]))) * inv12h
            end
            ax[p] = aax; ay[p] = aay; az[p] = aaz
            done[p] = UInt8(1)
        end
    end
end

"""
    gather_accel_particles!(hier, parts, ax, ay, az; lmax_dm = …) -> nothing

Fill `ax,ay,az` (device f32, particle-length) with −∇φ at each particle from
the FINEST level (≤ `lmax_dm`) whose block union covers it, walking fine →
coarse (level 0 covers everything in standalone hierarchies).  φ pools must be
solved and ghost-consistent.
"""
function gather_accel_particles!(hier::AMRHierarchy, parts, ax, ay, az;
                                 lmax_dm::Int = length(hier.levels) - 1, order::Int = 2, done = nothing, skip_streamed::Bool = false,
                                 lmin::Int = 0)
    order in (2, 4) || error("gather_accel_particles!: order must be 2 or 4")
    order == 4 && hier.ng < 3 && error("gather_accel_particles!(order = 4) needs ng >= 3 ghost layers (hierarchy has ng = $(hier.ng))")
    np = length(parts.px)
    # ADR-0009 S8: `done` may come in pre-marked (the particles a finer streamed level already gathered)
    done === nothing && (done = device_zeros(hier.be, UInt8, (np,)))            # np bytes — cheap, stays resident
    for l in min(lmax_dm, length(hier.levels) - 1, particle_lmax(hier)):-1:lmin
        lev = hier.levels[l + 1]
        isempty(lev.live) && continue
        (skip_streamed && _isstreamed(lev)) && continue       # ADR-0009 S8: gathered by the streamed-particle passes
        if _isstreamed(lev)                         # ADR-0009 S3: one pass over the chunks of a streamed level
            _isfine(hier, l) && _fine_guard(hier, lev, l)
            _stream_gather!(hier, l, parts, ax, ay, az, done; order)
            continue
        end
        haskey(lev.tabs, :pkey) || build_block_lookup!(hier, l)
        if _isfine(hier, l)
            lo = _plow(parts, true)
            stream_grav() && prefetch_grav!(lev)
            Nf = Float32(hier.nbase[1] * exp2(l)); nkf = Int32(length(lev.live))
            invf = order == 4 ? Float32(1.0 / (12.0 * level_dx(hier, l))) : Float32(1.0 / (2.0 * level_dx(hier, l)))
            for r in ptile_ranges(np)
                lr = _plowv(lo, r)
                _pgather_f_k!(lev.be)(view(ax, r), view(ay, r), view(az, r), view(done, r), view(parts.px, r), view(parts.py, r), view(parts.pz, r),
                                      lr[1], lr[2], lr[3], lev.phi, lev.tabs[:pkey], lev.tabs[:pslot], nkf, Nf, invf, Int32(order),
                                      Int32(hier.B), Int32(lev.ng), Int32(lev.nd), Int32(lev.stride); ndrange = length(r))
            end
            stream_grav() && evict_grav!(lev)
            continue
        end
        eltype(lev.tabs[:pkey]) === Int64 || error("level $l uses a wide block key but is below BAM_PFINE ($(_pfine_l0(hier)))")
        stream_grav() && prefetch_grav!(lev)   # optional: bulk-pull this level's φ (else driver faults it in)
        N = Float32(hier.nbase[1] * exp2(l))
        inv2h = Float32(1.0 / (2.0 * level_dx(hier, l)))
        nkey = Int32(length(lev.live))
        # level-outer / tile-inner: this level's φ stays resident while every
        # particle tile gathers from it, then evicts — good φ locality under
        # streaming; the particle SoA + accel stream a tile at a time.
        for r in ptile_ranges(np)
            (order == 4 ? _pgather4_k! : _pgather_k!)(lev.be)(view(ax, r), view(ay, r), view(az, r), view(done, r),
                                view(parts.px, r), view(parts.py, r), view(parts.pz, r),
                                lev.phi, lev.tabs[:pkey], lev.tabs[:pslot], nkey, N, order == 4 ? Float32(1.0 / (12.0 * level_dx(hier, l))) : inv2h,
                                Int32(hier.B), Int32(lev.ng), Int32(lev.nd),
                                Int32(lev.stride); ndrange = length(r))
        end
        stream_grav() && evict_grav!(lev)
    end
    return nothing
end

# ── KDK push of the global SoA ────────────────────────────────────────────────
@kernel function _pkick_k!(vx, vy, vz, @Const(ax), @Const(ay), @Const(az), dt::Float32)
    p = @index(Global)
    @inbounds begin
        vx[p] += ax[p] * dt; vy[p] += ay[p] * dt; vz[p] += az[p] * dt
    end
end

@kernel function _pdrift_k!(px, py, pz, @Const(vx), @Const(vy), @Const(vz),
                            dtinvbox::Float32)
    p = @index(Global)
    @inbounds begin
        px[p] = mod(px[p] + vx[p] * dtinvbox, 1.0f0)
        py[p] = mod(py[p] + vy[p] * dtinvbox, 1.0f0)
        pz[p] = mod(pz[p] + vz[p] * dtinvbox, 1.0f0)
    end
end

# ADR-0008 P11: compensated (double-float) drift.  Positions are Float32 FRACTIONS of the domain; in a deep zoom the domain spans 4e4 fine-tier spacings x 2^4 ulp, so a per-step increment of
# 0.005-0.01 spacing is 0.1-0.2 ulp and plain `px += v c` stalls (round-to-nearest loses it every step).  `cx` carries the low part, true position = px + cx (two-sum, error-free for |px| >= |y|).
@inline function _cdrift(h::Float32, l::Float32, d::Float32)
    y = d + l
    t = h + y
    l2 = y - (t - h)
    if t >= 1.0f0
        t -= 1.0f0
    elseif t < 0.0f0
        t += 1.0f0
        t >= 1.0f0 && (t = prevfloat(1.0f0))
    end
    return t, l2
end
@kernel function _pdrift_kc!(px, py, pz, cx, cy, cz, @Const(vx), @Const(vy), @Const(vz), dtinvbox::Float32)
    p = @index(Global)
    @inbounds begin
        px[p], cx[p] = _cdrift(px[p], cx[p], vx[p] * dtinvbox)
        py[p], cy[p] = _cdrift(py[p], cy[p], vy[p] * dtinvbox)
        pz[p], cz[p] = _cdrift(pz[p], cz[p], vz[p] * dtinvbox)
    end
end

"v += a·dt (device particle SoA + accel arrays); streamed a tile at a time."
function particles_kick!(hier, parts, ax, ay, az, dt)
    dtf = Float32(dt)
    for r in ptile_ranges(length(parts.px))
        _pkick_k!(hier.be)(view(parts.vx, r), view(parts.vy, r), view(parts.vz, r),
                           view(ax, r), view(ay, r), view(az, r), dtf; ndrange = length(r))
    end
    return nothing
end

"x += v·dt/box (positions box-normalized, periodic); streamed a tile at a time."
function particles_drift!(hier, parts, dt)
    c = Float32(dt / hier.box)
    comp = hasproperty(parts, :cx)
    for r in ptile_ranges(length(parts.px))
        if comp
            _pdrift_kc!(hier.be)(view(parts.px, r), view(parts.py, r), view(parts.pz, r),
                                 view(parts.cx, r), view(parts.cy, r), view(parts.cz, r),
                                 view(parts.vx, r), view(parts.vy, r), view(parts.vz, r), c; ndrange = length(r))
        else
            _pdrift_k!(hier.be)(view(parts.px, r), view(parts.py, r), view(parts.pz, r),
                                view(parts.vx, r), view(parts.vy, r), view(parts.vz, r),
                                c; ndrange = length(r))
        end
    end
    return nothing
end

# ── particle → finest-covering-level classification (subcycling partition) ────
@kernel function _plevel_k!(plev, @Const(px), @Const(py), @Const(pz),
                            @Const(pkey), @Const(pslot), nkey::Int32,
                            N::Float32, B::Int32, lid::UInt8)
    p = @index(Global)
    @inbounds if plev[p] == UInt8(0xff)
        cx = unsafe_trunc(Int32, px[p] * N); cy = unsafe_trunc(Int32, py[p] * N)
        cz = unsafe_trunc(Int32, pz[p] * N)
        key = Int64(cx ÷ B) | (Int64(cy ÷ B) << 21) | (Int64(cz ÷ B) << 42)
        _lookup_slot(pkey, pslot, nkey, key) != Int32(0) && (plev[p] = lid)
    end
end

"""
    particle_levels!(hier, parts, plev; lmax_dm = …) -> plev

Classify every particle by the FINEST level (≤ `lmax_dm`) whose block union
covers it, walking fine → coarse (level 0 covers everything in standalone
hierarchies).  `plev` is a device UInt8 array (particle length); overwritten.
The per-level index sets drive 2:1 subcycled kick/drift (RAMSES: a particle
belongs to exactly one level and moves on that level's timestep).
"""
function particle_levels!(hier::AMRHierarchy, parts, plev;
                          lmax_dm::Int = length(hier.levels) - 1)
    fill!(plev, 0xff)
    np = length(parts.px)
    for l in min(lmax_dm, length(hier.levels) - 1, particle_lmax(hier)):-1:0
        lev = hier.levels[l + 1]
        isempty(lev.live) && continue
        haskey(lev.tabs, :pkey) || build_block_lookup!(hier, l)
        N = Float32(hier.nbase[1] * exp2(l))
        nkey = Int32(length(lev.live))
        if _isfine(hier, l)
            lo = _plow(parts, true)
            for r in ptile_ranges(np)
                lr = _plowv(lo, r)
                _plevel_f_k!(lev.be)(view(plev, r), view(parts.px, r), view(parts.py, r), view(parts.pz, r), lr[1], lr[2], lr[3],
                                     lev.tabs[:pkey], lev.tabs[:pslot], nkey, N, Int32(hier.B), UInt8(l); ndrange = length(r))
            end
            continue
        end
        for r in ptile_ranges(np)
            _plevel_k!(lev.be)(view(plev, r), view(parts.px, r), view(parts.py, r),
                               view(parts.pz, r), lev.tabs[:pkey], lev.tabs[:pslot],
                               nkey, N, Int32(hier.B), UInt8(l); ndrange = length(r))
        end
    end
    return plev
end
