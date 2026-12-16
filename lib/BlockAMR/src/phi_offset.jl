# phi_offset.jl — per-level Float64 offset of the Float32 potential (M3a, l29 campaign).
#
# Float32 φ loses force accuracy deep in the hierarchy: the absolute |φ| at the core is O(10–20) while a level-l cell sees only δφ ≈ dx/r, so
# the Float32 ulp of the STORED value is a growing fraction of the force (relative force error 1.8e-4 at L24 → 6e-2 at L28 → 0.27 at L29;
# test_deepgeom).  Fix: level l stores φ_l RELATIVE to a Float64 scalar c_l,
#       φ_l^abs = c_l + φ_l^stored ,     c_0 = 0 ,
# so a level's stored values are O(patch variation) instead of O(|ln r|).  Every consumer reads φ through DIFFERENCES (kicks, particle gather,
# max_accel, the MG defect), so only the ring/prolongation sites change:
#       ring_l = prolong(φ_{l-1}^stored) + (c_{l-1} − c_l)                     (Δ_l; one Float32 scalar added after the trilinear / PC prolongation)
# The discrete problem is unchanged (an additive constant on the Dirichlet data shifts the solution by that constant).
#
# State: `lev.tabs[:phioff] :: PhiOff` (shared BY REFERENCE with the chunk / window sublevels of a streamed level).  c_l is chosen when the
# level first needs it (regrid seed / first solve) as c_{l-1} + (the parent's stored φ at the first live block's centre) and re-based at every
# regrid (`phi_off_rebase!`: stored −= v, c += v) so the stored values stay O(0) as the potential deepens.
#
# BAM_PHI_OFFSET=1 enables the choice of NONZERO c_l (default OFF: c_l := c_{l-1} = 0 everywhere ⇒ Δ ≡ 0, the plain kernels are launched, bitwise identical
# to the pre-offset code).  A level whose state is already set (checkpoint / earlier ON) keeps its frame whatever the switch says.
mutable struct PhiOff
    c   :: Float64
    set :: Bool
end

const _PHI_OFFSET = Ref(-1)                       # -1: read BAM_PHI_OFFSET lazily
phi_offset_on() = (_PHI_OFFSET[] < 0 && (_PHI_OFFSET[] = get(ENV, "BAM_PHI_OFFSET", "0") == "1" ? 1 : 0); _PHI_OFFSET[] == 1)
set_phi_offset!(on::Bool) = (_PHI_OFFSET[] = on ? 1 : 0; nothing)

const _PHIOFF_LOCK = ReentrantLock()      # chunk passes run on several threads: the first touch of a level's record must not race on lev.tabs
function _phioff(lev)
    return lock(_PHIOFF_LOCK) do
        get!(() -> PhiOff(0.0, lev.l == 0), lev.tabs, :phioff)::PhiOff
    end
end
phi_offset(lev) = (r = _phioff(lev); r.c)
"Frame of one level for a checkpoint: (c, set)."
phi_off_state(lev) = (r = _phioff(lev); (r.c, r.set))
function phi_off_restore!(lev, c::Real, set::Bool)
    r = _phioff(lev); r.c = Float64(c); r.set = lev.l == 0 ? true : set; return nothing
end
# a sublevel (stream chunk / parent window) of `tmpl` shares its offset record
_phi_share!(sub, tmpl) = (sub.tabs[:phioff] = _phioff(tmpl); sub.tabs[:phisrc] = get(tmpl.tabs, :phisrc, tmpl); sub)

"Float32 ring shift Δ_l = c_{l-1} − c_l (0 if either frame is unset: nothing was ever offset)."
function _phi_delta(lev, plev)
    lev.l >= 1 || return 0.0f0
    r = _phioff(lev); rp = _phioff(plev)
    (r.c == 0.0 && rp.c == 0.0) && return 0.0f0
    (r.set && rp.set) || error("φ offset used before it was established (level $(lev.l)); call phi_off_ensure!")
    return Float32(rp.c - r.c)
end

@kernel function _rect_prolong_tl_off_k!(dst, @Const(src), @Const(jobs), @Const(cellstart),
                                         njobs::Int32, nd::Int32, stride::Int32, Δ::Float32)
    t = @index(Global)
    t0 = Int32(t) - Int32(1)
    b, ri, rj, rk = _job_decode(jobs, cellstart, njobs, t0)
    @inbounds begin
        di = jobs[b+3] + ri; dj = jobs[b+4] + rj; dk = jobs[b+5] + rk
        pi_ = jobs[b+6] + ((ri + jobs[b+12]) >> 0x01)
        pj_ = jobs[b+7] + ((rj + jobs[b+13]) >> 0x01)
        pk_ = jobs[b+8] + ((rk + jobs[b+14]) >> 0x01)
        d1 = ((ri + jobs[b+12]) & Int32(1)) == Int32(0) ? Int32(-1) : Int32(1)
        d2 = ((rj + jobs[b+13]) & Int32(1)) == Int32(0) ? Int32(-1) : Int32(1)
        d3 = ((rk + jobs[b+14]) & Int32(1)) == Int32(0) ? Int32(-1) : Int32(1)
        sbase = (jobs[b+2] - Int32(1)) * stride
        g(a, bq, cq) = Float32(src[sbase + ((pk_ + cq * d3) * nd + (pj_ + bq * d2)) * nd + (pi_ + a * d1) + Int32(1)])
        w(q) = q == Int32(0) ? 0.75f0 : 0.25f0
        acc = 0.0f0
        for cq in Int32(0):Int32(1), bq in Int32(0):Int32(1), aq in Int32(0):Int32(1)
            acc += w(aq) * w(bq) * w(cq) * g(aq, bq, cq)
        end
        dst[(jobs[b+1] - Int32(1)) * stride + (dk * nd + dj) * nd + di + Int32(1)] = acc + Δ
    end
end

@kernel function _rect_prolong_pc_off_k!(dst, @Const(src), @Const(jobs), @Const(cellstart),
                                         njobs::Int32, nd::Int32, stride::Int32, Δ::Float32)
    t = @index(Global)
    t0 = Int32(t) - Int32(1)
    b, ri, rj, rk = _job_decode(jobs, cellstart, njobs, t0)
    @inbounds begin
        di = jobs[b+3] + ri; dj = jobs[b+4] + rj; dk = jobs[b+5] + rk
        si = jobs[b+6] + ((ri + jobs[b+12]) >> 0x01)
        sj = jobs[b+7] + ((rj + jobs[b+13]) >> 0x01)
        sk = jobs[b+8] + ((rk + jobs[b+14]) >> 0x01)
        sidx = (jobs[b+2] - Int32(1)) * stride + (sk * nd + sj) * nd + si + Int32(1)
        dst[(jobs[b+1] - Int32(1)) * stride + (dk * nd + dj) * nd + di + Int32(1)] = Float32(src[sidx]) + Δ
    end
end

"Dirichlet ring of φ: trilinear prolongation of the parent's stored φ + Δ (plain kernel when Δ = 0)."
function _phi_ring!(be, dst, src, pro::RectJobTable, nd, st, Δ::Float32)
    pro.total > 0 || return nothing
    if Δ == 0.0f0
        _rect_prolong_tl_k!(be)(dst, src, pro.jobs, pro.cellstart, Int32(pro.njobs), Int32(nd), Int32(st); ndrange = pro.total)
    else
        _rect_prolong_tl_off_k!(be)(dst, src, pro.jobs, pro.cellstart, Int32(pro.njobs), Int32(nd), Int32(st), Δ; ndrange = pro.total)
    end
    return nothing
end
"Piecewise-constant φ seed (interior / new-block seeding): parent's stored φ + Δ."
function _phi_seed!(be, tab::RectJobTable, dst, src, nd, st, Δ::Float32)
    tab.total == 0 && return nothing
    if Δ == 0.0f0
        _run_prolong!(be, tab, dst, src, src, 0.0f0, nd, st)
    else
        _rect_prolong_pc_off_k!(be)(dst, src, tab.jobs, tab.cellstart, Int32(tab.njobs), Int32(nd), Int32(st), Δ; ndrange = tab.total)
    end
    return nothing
end

# ── choosing / maintaining c_l ───────────────────────────────────────────────────────────────────────────────────────────────────
# parent's stored φ (Float64) at the centre of level l's first live block; 0 if it cannot be read (then c_l = c_{l-1}: plain behaviour)
function _phi_parent_sample(hier::AMRHierarchy, l::Int)
    lev = hier.levels[l + 1]; plev = hier.levels[l]
    lev = get(lev.tabs, :phisrc, lev); plev = get(plev.tabs, :phisrc, plev)      # a chunk / window sublevel (parent-first passes swap one into hier.levels): sample the REAL level, slots as registered
    (isempty(lev.live) || isempty(plev.live)) && return 0.0
    # the sampled block must not depend on the slot order (a streamed level is Morton-compacted, a resident one is not): the live block with the smallest (z, y, x) origin
    s = lev.live[1]; ko = (lev.meta[s].origin[3], lev.meta[s].origin[2], lev.meta[s].origin[1])
    for q in lev.live
        o = lev.meta[q].origin; k = (o[3], o[2], o[1])
        k < ko && (s = q; ko = k)
    end
    m = lev.meta[s]; p = Int(m.parent)
    (1 <= p <= length(plev.meta)) || return 0.0
    pm = plev.meta[p]; B = lev.B; nd = lev.nd; ng = lev.ng
    c = ntuple(3) do d
        Int((Int128(m.origin[d]) + B ÷ 2) ÷ 2 - Int128(pm.origin[d])) + ng
    end
    all(x -> 0 <= x < nd, c) || return 0.0
    packed = false      # M11: φ is never a packed class (frames incl. ghosts at every streamed level, packed parents too)
    idx = packed ? (p - 1) * B^3 + ((c[3] - ng) * B + (c[2] - ng)) * B + (c[1] - ng) + 1 : (p - 1) * lev.stride + (c[3] * nd + c[2]) * nd + c[1] + 1
    packed && !all(x -> ng <= x < ng + B, c) && return 0.0
    arr = if _isstreamed(plev)
        let ssp = _stream(plev), rs = get(ssp.shared, :pfring_src, nothing)
            rs === nothing ? get(ssp.host, :phi, nothing) : rs[2]      # during a parent-first child ring the host φ is the θ-interpolated stand-in: read the end-of-step φ, as the resident level does
        end
    elseif isempty(plev.phi)
        nothing
    else
        plev.phi
    end
    (arr === nothing || idx > length(arr)) && return 0.0
    v = Float64(Array(view(arr, idx:idx))[1])
    return isfinite(v) ? v : 0.0
end

"Establish level l's frame (idempotent): c_l = c_{l-1} + sample (ON) or c_{l-1} (OFF)."
function phi_off_ensure!(hier::AMRHierarchy, l::Int)
    l >= 1 || return nothing
    lev = hier.levels[l + 1]; r = _phioff(lev)
    r.set && return nothing
    isempty(lev.live) && return nothing
    phi_off_ensure!(hier, l - 1)
    rp = _phioff(hier.levels[l])
    r.c = rp.c
    phi_offset_on() && (r.c += Float64(Float32(_phi_parent_sample(hier, l))))
    r.set = true
    return nothing
end

"Re-base level l: stored φ −= v, c_l += v with v = the ring value (child frame) at the level's centre.  Keeps stored values O(patch variation) as φ deepens."
function phi_off_rebase!(hier::AMRHierarchy, l::Int)
    l >= 1 || return nothing
    lev = hier.levels[l + 1]
    isempty(lev.live) && (_phioff(lev).set = false; return nothing)    # an emptied level forgets its frame
    phi_off_ensure!(hier, l)
    phi_offset_on() || return nothing
    r = _phioff(lev); rp = _phioff(hier.levels[l])
    v = Float32(_phi_parent_sample(hier, l) + (rp.c - r.c))             # parent's value at this level's centre in the child frame
    (v == 0.0f0 || !isfinite(v)) && return nothing
    if _isstreamed(lev)
        ss = _stream(lev); proxy = _st_proxy!(ss, hier)
        _st_pass!(ss, Symbol[:phi], Symbol[:phi]; tag = :st_phirebase) do ch, cl
            vw = view(cl.phi, 1:ch.n * lev.stride); vw .-= v
        end
        proxy.levels[l + 1] = lev
        _st_sync!(ss.eng)
        for b in ss.fb[:phi]                              # the cross-chunk φ face buffers hold the neighbours' φ in the OLD frame: the next warm solve imports them as ghosts
            a = b isa HostFB ? b.host : b
            a .-= v
        end
    elseif !isempty(lev.phi)
        lev.phi .-= v
    else
        return nothing
    end
    r.c += Float64(v)
    return nothing
end
