# MUSIC2 GPU port, step 4e: HOST STREAMING of the block-sparse multigrid.
#
# Part 1 (this section): every per-level array of the sparse MG (u, f, usave, tLu, uprev; dense or tile storage) is a slot of the budgeted device cache of
# m2g_store.jl (pinned host memory authoritative, LRU eviction, async D2H with the store-race fix: a slot whose D2H is in flight is never freed).  `PagedVec` is
# the container: `v[i]` returns the DEVICE array (a `TA` for tile levels) of level slot i, pinned until the enclosing `MS.scoped` block ends.  The kernels, their
# order and their arithmetic are those of m2g_sparse.jl; only where the data lives changes (`twogrid_st!` = `M2GSP.twogrid!` with the level phases scoped).
# Part 2 (m2g_chunk.jl): tile-slab chunking of the finest level for levels that do not fit the device even alone.
module M2GST

using KernelAbstractions, CUDA, Printf, Mmap
const Main_ = parentmodule(@__MODULE__)
const M2GSP = Main_.M2GSP
const M2GIC = Main_.M2GIC
const MG = M2GIC.M2GMG
const MS = MG.M2GStore
import .M2GSP: TA, SLev, NB
import .MG: Geo, dims

# ------------------------------------------------------------------------------------------------------------------------------ cuda hooks (pinned host memory, copy streams)
mutable struct CudaHooks{S1,S2} <: MS.Hooks
    h2d::S1
    d2h::S2
    pairs::Vector{Tuple{CUDA.CuEvent,CUDA.CuEvent}}
    pinned_bytes::Int
    copy_s::Float64
    t_pin::Float64
end
CudaHooks() = CudaHooks(CUDA.CuStream(flags=CUDA.STREAM_NON_BLOCKING), CUDA.CuStream(flags=CUDA.STREAM_NON_BLOCKING), Tuple{CUDA.CuEvent,CUDA.CuEvent}[], 0, 0.0, 0.0)
MS.dev_alloc(::CudaHooks, T, dims) = CuArray{T}(undef, dims...)
MS.dev_free!(::CudaHooks, a) = CUDA.unsafe_free!(a)
function MS.host_alloc(h::CudaHooks, T, dims)
    t0 = time(); A = Array{T}(undef, dims...); CUDA.pin(A); h.pinned_bytes += sizeof(A); h.t_pin += time() - t0; A
end
MS.dev_zero!(::CudaHooks, a) = (fill!(a, 0); nothing)
MS.mark(::CudaHooks) = (e = CUDA.CuEvent(CUDA.EVENT_DISABLE_TIMING); CUDA.record(e, CUDA.stream()); e)
function _copy!(h, s, after, f)
    for e in after; CUDA.wait(e, s); end
    t0 = CUDA.CuEvent(); t1 = CUDA.CuEvent()
    CUDA.record(t0, s); f(s); CUDA.record(t1, s)
    length(h.pairs) < 4096 && push!(h.pairs, (t0, t1))
    return t1
end
MS.h2d!(h::CudaHooks, dev, host, after) = _copy!(h, h.h2d, after, s -> unsafe_copyto!(pointer(dev), pointer(host), length(dev); stream=s, async=true))
MS.d2h!(h::CudaHooks, host, dev, after) = _copy!(h, h.d2h, after, s -> unsafe_copyto!(pointer(host), pointer(dev), length(dev); stream=s, async=true))
MS.wait_compute!(::CudaHooks, ev) = (ev === nothing || CUDA.wait(ev, CUDA.stream()); nothing)
MS.ev_done(::CudaHooks, ev) = ev === nothing || CUDA.isdone(ev)
MS.ev_sync!(::CudaHooks, ev) = (ev === nothing || CUDA.synchronize(ev); nothing)
function MS.copy_time(h::CudaHooks)
    t = 0.0
    for (a, b) in h.pairs
        CUDA.isdone(b) || CUDA.synchronize(b)
        t += CUDA.elapsed(a, b)
    end
    empty!(h.pairs); h.copy_s += t
    return h.copy_s
end

# ------------------------------------------------------------------------------------------------------------------------------ PagedVec
"tile table of a sparse level on the device (allocated by `alloc_ta` normally; here without data)"
function ensure_tab!(be, s::SLev)
    if s.tabd === nothing
        s.tabd = KernelAbstractions.allocate(be, Int32, size(s.tab)...); copyto!(s.tabd, s.tab)
        lock(() -> (M2GSP.REG[objectid(s.tabd)] = s), M2GSP.REGLOCK)
    end
    return s.tabd
end
"TA over the 4-D tile storage `d4` of level slev `s`"
function ta_of(be, s::SLev, d4)
    ensure_tab!(be, s)
    return TA(d4, s.tabd, Int32(s.lo[1]), Int32(s.lo[2]), Int32(s.lo[3]), Int32(s.nt[1]), Int32(s.nt[2]), Int32(s.nt[3]), Int32(trailing_zeros(s.B)), Int32(length(s.it)), Int32(s.n[1]), Int32(s.n[2]), Int32(s.n[3]))
end

"a hierarchy (index i = level + 1) of cache slots; `sl[i]` = SLev (tile level) or nothing (dense padded box); `dims[i]` = slot dims (3-D: tile storage is (B, B, B*ntiles))"
struct PagedVec{T} <: AbstractVector{Any}
    lv::MS.LevelVec{T}
    be::Any
    sl::Vector{Any}
    dv::Vector{NTuple{3,Int}}
end
Base.size(v::PagedVec) = (length(v.sl),)
Base.IndexStyle(::Type{<:PagedVec}) = IndexLinear()
function wrap(v::PagedVec, i::Integer, a)
    s = v.sl[i]
    s === nothing && return a
    return ta_of(v.be, s, reshape(a, s.B, s.B, s.B, M2GSP.ntiles(s)))
end
Base.getindex(v::PagedVec, i::Integer) = wrap(v, i, v.lv[i])
MS.ro(v::PagedVec, i::Integer) = wrap(v, i, MS.ro(v.lv, i))
MS.scoped(f, v::PagedVec) = MS.scoped(f, v.lv.cache)
MS.discard!(v::PagedVec, i::Integer) = MS.discard!(v.lv, i)
MS.zero_levels!(v::PagedVec) = MS.zero_levels!(v.lv)
MS.host_get!(v::PagedVec, i::Integer) = MS.host_get!(v.lv, i)
MS.host_fill!(f, v::PagedVec, i::Integer) = MS.host_fill!(f, v.lv, i)

function make_paged(cache, be, name::Symbol, ::Type{T}, lmin, lmax, geo::Vector{Geo}, slev::Dict{Int,SLev}; dummy::Function=(L -> false)) where {T}
    sl = Any[]; dv = NTuple{3,Int}[]
    for L in 0:lmax
        if dummy(L)
            push!(sl, nothing); push!(dv, (1, 1, 1))
        elseif haskey(slev, L)
            s = slev[L]; push!(sl, s); push!(dv, (s.B, s.B, s.B * M2GSP.ntiles(s)))
        else
            push!(sl, nothing); push!(dv, dims(geo[L+1]))
        end
    end
    return PagedVec{T}(MS.LevelVec(cache, name, T, dv), be, sl, dv)
end

"""
    make_mgs_paged(be, cache, lmin, lmax, geos, slev; npre, npost) -> MG over PagedVecs (plain Float64 MG: role :full)

Same hierarchy as `M2GSP.make_mgs(be, Float64, ...; role=:full)`: u, f, uprev (all levels), usave[i] of level i-1 (the finest slot is a dummy), tLu dummy for tile levels.
"""
function make_mgs_paged(be, cache, lmin, lmax, geos::Dict{Int,Geo}, slev::Dict{Int,SLev}; npre=3, npost=3, chunked=false)
    chunkset = chunked isa Bool ? (chunked ? Set([lmax]) : Set{Int}()) : Set{Int}(chunked)
    geo = Geo[]
    for L in 0:lmax
        push!(geo, L < lmin ? Geo((1 << L, 1 << L, 1 << L), (0, 0, 0)) : geos[L])
    end
    T = Float64
    dm = L -> L in chunkset
    u = make_paged(cache, be, :u, T, lmin, lmax, geo, slev; dummy=dm)
    f = make_paged(cache, be, :f, T, lmin, lmax, geo, slev; dummy=dm)
    up = make_paged(cache, be, :uprev, T, lmin, lmax, geo, slev; dummy=dm)
    us = make_paged(cache, be, :usave, T, lmin, lmax, geo, slev; dummy=(L -> L == lmax || (L in chunkset && (L + 1) in chunkset)))      # usave slot of level L belongs to level L+1: host (ChunkLevel.usave) when both are chunked
    tl = make_paged(cache, be, :tLu, T, lmin, lmax, geo, slev; dummy=(L -> haskey(slev, L) && M2GSP.LISTS[]))
    return MG.MG{typeof(u),typeof(be)}(be, lmin, lmax, geo, u, f, us, tl, up, npre, npost, (nothing, nothing, nothing), Float32(180 / 222))
end

# ------------------------------------------------------------------------------------------------------------------------------ the V-cycle with scoped level phases
const SC = Ref{Any}(nothing)      # the cache of the running solve (scoped blocks)
sc(f) = MS.scoped(f, SC[])

"ghost-fill / smoothing workspaces shared by all tile levels: sizes from the SLev geometry (no array access)"
function prepare_defect_ws!(mg, slev::Dict{Int,SLev}; extra_nd::Int=0, chunked=false, extra_nz::Int=0)
    chunkset = chunked isa Bool ? (chunked ? Set([mg.lmax]) : Set{Int}()) : Set{Int}(chunked)
    be = mg.backend; key(s) = (objectid(mg), s)
    haskey(M2GSP.DEFSH, key(:d)) && return
    nd = extra_nd; nz = extra_nz; nzd = 0
    for l in mg.lmin+1:mg.lmax
        haskey(slev, l) || continue
        (l in chunkset) || (nd = max(nd, M2GSP.ntiles(slev[l]) * slev[l].B^3))
        if haskey(slev, l - 1); (l - 1) in chunkset && (l in chunkset) || (nz = max(nz, M2GSP.ntiles(slev[l-1]) * slev[l-1].B^3))
        else nzd = max(nzd, prod(dims(mg.geo[l]))); end
    end
    M2GSP.DEFSH[key(:d)] = KernelAbstractions.zeros(be, Float32, nd)
    M2GSP.DEFSH[key(:dl)] = KernelAbstractions.zeros(be, Float32, nd)
    M2GSP.DEFSH[key(:zp)] = KernelAbstractions.zeros(be, Float32, nz)
    M2GSP.DEFSH[key(:zpd)] = KernelAbstractions.zeros(be, Float32, nzd)
end

"interp_cf with a read-only parent (`ro`): the parent is not marked dirty"
function interp_cf_st!(mg, L; cubic::Bool=true)
    uf = mg.u[L+1]
    if uf isa TA
        uc = MS.ro(mg.u, L)
        M2GSP.interp_cf_ta!(mg, L, uf, uc; cubic)
    else
        MG.interp_cf!(mg, L)
    end
end

const LSTOP = Ref(0)      # FMG start only: V-cycles do not descend below this level (M2G_FMG_DEPTH = levels below the top level of each FMG V-cycle; 0 = full V-cycles)
const FMGD = Ref(parse(Int, get(ENV, "M2G_FMG_DEPTH", "0")))
function twogrid_st!(mg, L::Int, hook=nothing)
    M2GSP.lt_resume(mg, L)
    gf = mg.geo[L+1]
    h2 = exp2(-2.0 * L)
    nx, ny, nz = gf.n; ox, oy, oz = gf.off
    per = L <= mg.lmin
    be = mg.backend
    uf_ta = mg.u.sl[L+1] !== nothing
    tapath = uf_ta && M2GSP.LISTS[] && mg.u.sl[L+1].B == 16
    if hook !== nothing && hook.active(L)        # chunked level (m2g_chunk.jl)
        return hook.twogrid!(mg, L)
    end
    sc() do
        uf = mg.u[L+1]; ff = MS.ro(mg.f, L+1); uc = mg.u[L]; fc = mg.f[L]
        per && MG.make_periodic!(mg, uf, gf)
        M2GSP.smooth!(mg, L, mg.npre)
        if tapath
            il, ni = M2GSP.itl_of(be, uf); usave = mg.usave[L]
            M2GSP.launch(M2GSP.k_restrict_t!, be, ni * 512, uc, usave, uf, il, ox, oy, oz)
            M2GSP.interp_cf!(mg, L)
            T = eltype(uf)
            M2GSP.FCSMEM[] && be isa CUDA.CUDABackend ? M2GSP.launch_fcfuse_smem!(be, fc, ff, uf, uc, ox, oy, oz, T(h2)) : M2GSP.launch(M2GSP.k_fcfuse_t!, be, ni * 512, fc, ff, uf, uc, il, ox, oy, oz, T(h2))
            L == 1 && M2GSP.launch(M2GSP.k_set0!, be, 1, uc)
        else
            T = eltype(uf)
            M2GSP.restrict!(mg, uf, uc, gf)
            per ? MG.make_periodic!(mg, uc, mg.geo[L]) : M2GSP.interp_cf!(mg, L)
            tLu = mg.tLu[L]
            M2GSP.launch(M2GSP.k_tlu!, be, (nz ÷ 2, ny ÷ 2, nx ÷ 2), tLu, uf, ox, oy, oz, T(h2))
            M2GSP.restrict!(mg, ff, fc, gf)
            M2GSP.launch(M2GSP.k_fcupd!, be, (nz ÷ 2, ny ÷ 2, nx ÷ 2), fc, tLu, uc, uf, ox, oy, oz, T(h2))
            usave = mg.usave[L]
            M2GSP.cpy!(usave, uc)
            L == 1 && M2GSP.launch(M2GSP.k_set0!, be, 1, uc)
        end
    end
    tapath || MS.discard!(mg.tLu, L)      # tLu is a within-visit temporary: never written back, never uploaded
    M2GSP.lt_pause(mg, L); L == 1 || L - 1 < LSTOP[] || twogrid_st!(mg, L - 1, hook); M2GSP.lt_resume(mg, L)
    sc() do
        uf = mg.u[L+1]; uc = MS.ro(mg.u, L); usave = MS.ro(mg.usave, L)
        if tapath
            il, ni = M2GSP.itl_of(be, uf)
            M2GSP.launch(M2GSP.k_prolong_t!, be, ni * 4096, uf, uc, usave, il, ox, oy, oz, 2 * (nx ÷ 2), 2 * (ny ÷ 2), 2 * (nz ÷ 2))
        else
            M2GSP.launch(M2GSP.k_prolong_add!, be, (nz, ny, nx), uf, uc, usave, ox, oy, oz, 2 * (nx ÷ 2), 2 * (ny ÷ 2), 2 * (nz ÷ 2))
            per && MG.make_periodic!(mg, uf, gf)
        end
        M2GSP.smooth!(mg, L, mg.npost)
    end
    M2GSP.lt_pause(mg, L)
    return nothing
end

# psi stopping statistics per level (scoped); `uf` of the next finer level is only used through isdom (tile table), so a data-less stub is passed
function stub_ta(be, s::SLev)
    ensure_tab!(be, s)
    return ta_of(be, s, KernelAbstractions.zeros(be, Float64, 1, 1, 1, 1))
end
function psi_level(mg, L, stubs, hook=nothing)
    be = mg.backend
    g = mg.geo[L+1]; nx, ny, nz = g.n; h2 = exp2(-2.0 * L)
    hasf = L < mg.lmax
    gf = hasf ? mg.geo[L+2] : g
    if hook !== nothing && hook.active(L)
        return hook.psi(mg, L, stubs)
    end
    return sc() do
        u = MS.ro(mg.u, L+1); up = MS.ro(mg.uprev, L+1); f = MS.ro(mg.f, L+1)
        uf = hasf ? stubs[L+2] : u
        if u isa TA && M2GSP.LISTS[] && u.sh == 4
            il, ni = M2GSP.itl_of(be, u)
            sd = KernelAbstractions.zeros(be, Float64, ni * 256); su = similar(sd); sr = similar(sd); sf = similar(sd)
            M2GSP.launch(M2GSP.k_psi_t!, be, ni * 256, sd, su, sr, sf, u, up, f, uf, il, h2, gf.off[1], gf.off[2], gf.off[3], gf.n[1], gf.n[2], gf.n[3], hasf)
            Sd = Float64(sum(sd)); Su = Float64(sum(su)); r_ = (Su > 0 ? sqrt(Sd / Su) : 0.0, Float64(sum(sr)), Float64(sum(sf)))
            foreach(CUDA.unsafe_free!, (sd, su, sr, sf)); r_
        else
            sd = KernelAbstractions.zeros(be, Float64, nz, ny); su = similar(sd); sr = similar(sd); sf = similar(sd)
            M2GSP.launch(M2GSP.k_psi!, be, (nz, ny), sd, su, sr, sf, u, up, f, uf, h2, nx, gf.off[1], gf.off[2], gf.off[3], gf.n[1], gf.n[2], gf.n[3], hasf)
            Sd = M2GSP.fsum_(sd); Su = M2GSP.fsum_(su)
            (Su > 0 ? sqrt(Sd / Su) : 0.0, M2GSP.fsum_(sr), M2GSP.fsum_(sf))
        end
    end
end

"""
    solve_st!(mg, cache, stubs; hook, syncf, tag) -> (niter, err)

`M2GSP.solve_sp!` for a PagedVec hierarchy (plain Float64 MG, psi stopping rule, same cycle count / tolerances).  `hook` (m2g_chunk.jl) supplies the chunked finest level.
"""
const FMG = Ref(get(ENV, "M2G_FMG", "1") == "1")      # default on; M2G_FMG=0 = V-cycles from zero
"FMG initial guess of level L: u_L += (u_{L-1} - usave) on the processed tiles (usave = 0: injection of the parent solution)"
function fmg_init!(mg, L::Int, hook)
    be = mg.backend; gf = mg.geo[L+1]; ox, oy, oz = gf.off; nx, ny, nz = gf.n
    if hook !== nothing && hook.active(L); hook.fmg!(mg, L); return; end
    sc() do
        uf = mg.u[L+1]; uc = mg.u[L]; usave = mg.usave[L]
        if uf isa TA && M2GSP.LISTS[] && mg.u.sl[L+1].B == 16
            il, ni = M2GSP.itl_of(be, uf)
            M2GSP.launch(M2GSP.k_prolong_t!, be, ni * 4096, uf, uc, usave, il, ox, oy, oz, 2 * (nx ÷ 2), 2 * (ny ÷ 2), 2 * (nz ÷ 2))
        else
            M2GSP.launch(M2GSP.k_prolong_add!, be, (nz, ny, nx), uf, uc, usave, ox, oy, oz, 2 * (nx ÷ 2), 2 * (ny ÷ 2), 2 * (nz ÷ 2))
            L <= mg.lmin && MG.make_periodic!(mg, uf, gf)
        end
    end
end

function solve_st!(mg, cache, stubs; hook=nothing, hist=nothing, syncf=be -> KernelAbstractions.synchronize(be), tag="")
    SC[] = cache
    MG.FORCE_CALLS[] += 1
    fl = get(ENV, "M2G_FORCE", ""); force = isempty(fl) ? 0 : (v = parse.(Int, split(fl, ",")); MG.FORCE_CALLS[] <= length(v) ? v[MG.FORCE_CALLS[]] : 0)
    MS.zero_levels!(mg.u); MS.zero_levels!(mg.uprev)
    hook !== nothing && hook.zero!()
    ptol = parse(Float64, get(ENV, "M2G_PSI_TOL", "1e-6"))
    niter = 0; err = 0.0; res_prev = Inf; maxd_prev = 0.0; nbad = 0
    lmin = mg.lmin; lmax = mg.lmax
    if FMG[]     # step 4g: full-multigrid start (coarse to fine: u_L = injection of the coarse solution, one V-cycle topped at L), then the usual V-cycles from lmax
        tf0 = time()
        MS.zero_levels!(mg.usave)
        hook !== nothing && hook.zero_usave!()
        for Lt in lmin:lmax
            Lt > lmin && fmg_init!(mg, Lt, hook)
            LSTOP[] = FMGD[] > 0 ? max(lmin, Lt - FMGD[]) : 0
            twogrid_st!(mg, Lt, hook)
            LSTOP[] = 0
            syncf(mg.backend)
        end
        MS.untouched(cache) do
            for L in lmin:lmax
                (hook !== nothing && hook.active(L)) ? hook.cpy_prev!(L) : sc(() -> M2GSP.cpy!(mg.uprev[L+1], MS.ro(mg.u, L+1)))
            end
        end
        @printf("[fmg] %s solve %d: FMG start %.2f s\n", tag, MG.FORCE_CALLS[], time() - tf0); flush(stdout)
    end
    while true
        tc = time()
        twogrid_st!(mg, lmax, hook)
        syncf(mg.backend)
        tc = time() - tc
        niter += 1
        ps = MS.untouched(cache) do; [psi_level(mg, L, stubs, hook) for L in lmin:lmax]; end
        dps = [p[1] for p in ps]; maxd = maximum(dps)
        res = sqrt(sum(p -> p[2], ps) / sum(p -> p[3], ps))
        rho = niter > 1 && maxd_prev > 0 ? maxd / maxd_prev : 0.0
        @printf("[psi] %s solve %d cycle %2d max dpsi %.4e (L%d) res %.4e rho %.3f  cycle wall %.2f s\n", tag, MG.FORCE_CALLS[], niter, maxd, argmax(dps) + lmin - 1, res, rho, tc)
        flush(stdout)
        err = maxd
        if niter > 1
            nbad = res >= res_prev ? nbad + 1 : 0
            nbad >= 2 && error("Poisson stagnation (psi rule): composite residual did not decrease for two cycles (res=$res)")
        end
        res_prev = res; maxd_prev = maxd
        stopnow = false
        if force > 0 ? niter >= force : (niter >= 2 && maxd < ptol)
            stopnow = true
        elseif force == 0 && niter >= 15
            error("Poisson solver did not converge in 15 cycles (max dpsi $maxd)")
        end
        if !stopnow
            MS.untouched(cache) do
                for L in lmin:lmax
                    (hook !== nothing && hook.active(L)) ? hook.cpy_prev!(L) : sc(() -> M2GSP.cpy!(mg.uprev[L+1], MS.ro(mg.u, L+1)))
                end
            end
        end
        hist === nothing || push!(hist, [(sqrt(p[2] / max(p[3], eps())), p[1]) for p in ps])
        # the psi rule never returns unconverged: a forced cycle count (M2G_FORCE, bit-identity / timing tests only) must be allowed explicitly
        stopnow && maxd >= ptol && get(ENV, "M2G_ALLOW_UNCONVERGED", "0") != "1" && error("psi rule: solve stopped by M2G_FORCE with max dpsi $maxd >= tol $ptol (set M2G_ALLOW_UNCONVERGED=1 for forced-cycle tests)")
        stopnow && break
    end
    for L in lmax:-1:1
        if hook !== nothing && hook.active(L)
            hook.restrict_f!(mg, L)
        else
            sc(() -> M2GSP.restrict!(mg, MS.ro(mg.f, L+1), mg.f[L], mg.geo[L+1]))
        end
    end
    return niter, err
end

include(joinpath(@__DIR__, "m2g_chunk.jl"))

function release!(c)
    MS.drain!(c)
    for s in c.slots
        s.dev === nothing || (MS.dev_free!(c.hooks, s.dev); s.dev = nothing)
        s.host = nothing; s.pins = 0
    end
    c.used = 0; empty!(c.stack); empty!(c.slots)
    return nothing
end

end # module
