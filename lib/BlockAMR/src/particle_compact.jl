# particle_compact.jl — ADR-0009 S2 / ADR-0001: the COMPACT particle format (opt-in, validated).
#
# Particles sorted by owner block (particle_sort.jl) need no per-particle block id: the block is implied by the position in the SoA
# (the per-ordinal ranges).  A particle is then
#     position   3 x UInt16   offset in the finest covering block, in units of block/65536 (fixed point, ADR-0001); resolution
#                             B*dx_l/65536 = dx_l/4096 for B = 16 (finer than an f32 box-fraction in every block finer than level 3 at nbase 512)
#     velocity   3 x Float16  v / 2^e_b with ONE power-of-two exponent e_b (Int8) per block, chosen so max|v_b| / 2^e_b in [0.5, 1)
# = 12 B per particle (+ 1 B per block) against 28 B (6 x f32 + the compensation 3 x f32 -> 36 B with `compensated`).
#
# This file provides pack / unpack kernels and `compact_roundtrip!`, which replaces the live f32 state by exactly what the compact storage
# would hand back (the information-theoretic content of a streamed/compact SoA): the accuracy study of ADR-0009 S2 runs that every step.
# The unpacked position is rounded to the double-float pair (px, cx) so that no information beyond the 16-bit offset is lost or invented.

struct CompactParticles{U,F,E}
    qx::U; qy::U; qz::U               # UInt16 offsets
    vx::F; vy::F; vz::F               # Float16 scaled velocities
    e::E                              # Int8 exponent per ordinal (index ordinal + 1)
end

compact_bytes_per_particle() = 12

@kernel function _cpk_blockmax_k!(e, @Const(vx), @Const(vy), @Const(vz), @Const(cum), nord::Int32)
    o = @index(Global)                                    # ordinal o (1..nord): the (0-based) particles cum[o+1] .. cum[o+2]-1
    @inbounds begin
        lo = cum[o + 1] + Int32(1); hi = cum[o + 2]
        m = 0.0f0
        for p in lo:hi
            m = max(m, abs(vx[p]), abs(vy[p]), abs(vz[p]))
        end
        # exponent so that m / 2^ex <= 1 (f16 max 65504: the scaled values are in [-1, 1]); a zero block keeps 0
        ex = m > 0.0f0 ? Int32(ceil(log2(m))) : Int32(0)
        e[o] = Int8(clamp(ex, Int32(-100), Int32(100)))
    end
end

# per-ordinal block data: level and lattice coordinates (device, from the plan)
@kernel function _cpk_pack_k!(qx, qy, qz, svx, svy, svz, @Const(px), @Const(py), @Const(pz), @Const(cx), @Const(cy), @Const(cz),
                              @Const(vx), @Const(vy), @Const(vz), @Const(ordp), @Const(e), @Const(blev), @Const(bk),
                              nbase::Float64, B::Float64, usec::Bool)
    p = @index(Global)
    @inbounds begin
        o = ordp[p]
        if o == Int32(0)                                   # no block (should not happen inside the box): pass through at the box level
            qx[p] = UInt16(0); qy[p] = UInt16(0); qz[p] = UInt16(0)
        else
            Nl = nbase * exp2(Float64(blev[o]))
            ux = (Float64(px[p]) + (usec ? Float64(cx[p]) : 0.0)) * Nl / B - Float64(bk[3 * (o - 1) + 1])
            uy = (Float64(py[p]) + (usec ? Float64(cy[p]) : 0.0)) * Nl / B - Float64(bk[3 * (o - 1) + 2])
            uz = (Float64(pz[p]) + (usec ? Float64(cz[p]) : 0.0)) * Nl / B - Float64(bk[3 * (o - 1) + 3])
            qx[p] = UInt16(clamp(floor(ux * 65536.0), 0.0, 65535.0)); qy[p] = UInt16(clamp(floor(uy * 65536.0), 0.0, 65535.0)); qz[p] = UInt16(clamp(floor(uz * 65536.0), 0.0, 65535.0))
        end
        sc = o == Int32(0) ? 1.0f0 : exp2(-Float32(e[o]))
        svx[p] = Float16(vx[p] * sc); svy[p] = Float16(vy[p] * sc); svz[p] = Float16(vz[p] * sc)
    end
end

@kernel function _cpk_unpack_k!(px, py, pz, cx, cy, cz, vx, vy, vz, @Const(qx), @Const(qy), @Const(qz), @Const(svx), @Const(svy), @Const(svz),
                                @Const(ordp), @Const(e), @Const(blev), @Const(bk), nbase::Float64, B::Float64, usec::Bool, dopos::Bool, dovel::Bool)
    p = @index(Global)
    @inbounds begin
        o = ordp[p]
        if o != Int32(0)
            Nl = nbase * exp2(Float64(blev[o]))
            xx = (Float64(bk[3 * (o - 1) + 1]) + (Float64(qx[p]) + 0.5) / 65536.0) * B / Nl
            yy = (Float64(bk[3 * (o - 1) + 2]) + (Float64(qy[p]) + 0.5) / 65536.0) * B / Nl
            zz = (Float64(bk[3 * (o - 1) + 3]) + (Float64(qz[p]) + 0.5) / 65536.0) * B / Nl
            hx = Float32(xx); hy = Float32(yy); hz_ = Float32(zz)
            if dopos
                px[p] = hx; py[p] = hy; pz[p] = hz_
                if usec
                    cx[p] = Float32(xx - Float64(hx)); cy[p] = Float32(yy - Float64(hy)); cz[p] = Float32(zz - Float64(hz_))
                end
            end
            if dovel
                sc = exp2(Float32(e[o]))
                vx[p] = Float32(svx[p]) * sc; vy[p] = Float32(svy[p]) * sc; vz[p] = Float32(svz[p]) * sc
            end
        end
    end
end

# per-ordinal block level + lattice coordinates (host build, device upload), cached on the plan
function _compact_tables!(hier::AMRHierarchy, plan::PSortPlan)
    t = get(plan.tabs, :compact, nothing)
    t === nothing || return t
    be = hier.be
    blev = zeros(UInt8, plan.nord); bk = zeros(Int32, 3 * plan.nord)
    for l in 0:plan.lmaxp
        lev = hier.levels[l + 1]
        for s in lev.live
            o = Int(plan.ord_slot[l + 1][s]); o == 0 && continue
            blev[o] = UInt8(l)
            om = lev.meta[s].origin
            for d in 1:3; bk[3 * (o - 1) + d] = Int32(om[d] ÷ UInt128(hier.B)); end
        end
    end
    t = (blev = to_device(be, blev, UInt8), bk = to_device(be, bk, Int32))
    plan.tabs[:compact] = t
    return t
end

"""
    compact_pack(hz) -> CompactParticles

Pack the (sorted) particle state of `hz` into the compact format.  Needs `enable_psort!(hz; fetch_cum = true)` and a sort at the current
positions (`psort!(hz)`); the per-particle block ordinal of the last sort is used.
"""
function compact_pack(hz::HybridZoom)
    st = _PSORT[hz]; plan = st.plan; hier = hz.hier; be = hier.be; P = hz.parts
    (plan !== nothing && plan.np == length(P.px) && !isempty(plan.cum)) || error("compact_pack: sort first (enable_psort!(hz; fetch_cum = true); psort!(hz))")
    np = length(P.px); tabs = _compact_tables!(hier, plan)
    ordp = st.scratch[:ord_sorted]
    cumd = to_device(be, plan.cum, Int32)
    e = device_zeros(be, Int8, (plan.nord,))
    _cpk_blockmax_k!(be)(e, P.vx, P.vy, P.vz, cumd, Int32(plan.nord); ndrange = plan.nord)
    z16() = device_zeros(be, UInt16, (np,)); f16() = device_zeros(be, Float16, (np,))
    cs = CompactParticles(z16(), z16(), z16(), f16(), f16(), f16(), e)
    usec = hasproperty(P, :cx)
    cx = usec ? P.cx : P.px; cy = usec ? P.cy : P.py; cz = usec ? P.cz : P.pz
    _cpk_pack_k!(be)(cs.qx, cs.qy, cs.qz, cs.vx, cs.vy, cs.vz, P.px, P.py, P.pz, cx, cy, cz, P.vx, P.vy, P.vz, ordp, e, tabs.blev, tabs.bk,
                     Float64(hier.nbase[1]), Float64(hier.B), usec; ndrange = np)
    return cs
end

"Unpack `cs` into `hz`'s live state (positions as the double-float pair when the drift is compensated)."
function compact_unpack!(hz::HybridZoom, cs::CompactParticles; pos::Bool = true, vel::Bool = true)
    st = _PSORT[hz]; plan = st.plan; hier = hz.hier; be = hier.be; P = hz.parts
    np = length(P.px); tabs = _compact_tables!(hier, plan); ordp = st.scratch[:ord_sorted]
    usec = hasproperty(P, :cx)
    cx = usec ? P.cx : P.px; cy = usec ? P.cy : P.py; cz = usec ? P.cz : P.pz
    _cpk_unpack_k!(be)(P.px, P.py, P.pz, cx, cy, cz, P.vx, P.vy, P.vz, cs.qx, cs.qy, cs.qz, cs.vx, cs.vy, cs.vz, ordp, cs.e, tabs.blev, tabs.bk,
                       Float64(hier.nbase[1]), Float64(hier.B), usec, pos, vel; ndrange = np)
    return hz
end

"""
    compact_roundtrip!(hz; pos = true, vel = true) -> hz

Replace the live particle state by what the compact format stores (sorts first if the state is not at the current positions).
Used by the accuracy study (every step) and by the tests.
"""
function compact_roundtrip!(hz::HybridZoom; pos::Bool = true, vel::Bool = true)
    st = _PSORT[hz]
    (st.plan === nothing || st.plan.np != length(hz.parts.px)) && psort!(hz)
    compact_unpack!(hz, compact_pack(hz); pos, vel)
    return hz
end
