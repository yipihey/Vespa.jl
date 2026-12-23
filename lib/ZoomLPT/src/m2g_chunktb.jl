# MUSIC2 GPU port, step 4f: TEMPORAL BLOCKING of the chunked finest level (included into module M2GST by m2g_chunk.jl).
#
# The step-4e chunk loop re-uploads / downloads u, d, dl of every chunk for every colour pass of every sweep (~300 B/cell/cycle).  Here a smoothing VISIT (ghost fill,
# defect, nsweep red-black sweeps, u += dl) runs on one chunk with all its colour passes, so each chunk is uploaded once per visit.  The chunk holds the interior tiles of
# its processed z-layers [z0, z1] plus `H` layers of halo on each side and the ghost tiles of layers [z0-H-1, z1+H+1]; the halo cells are RECOMPUTED.  Dependency depth (tile
# layers, tiles couple through faces only; a ghost tile sees D tiles within one layer): per sweep  flux(ghost)  R  B  advance the invalid front by 1 (ghost) + 1 + 1 layers
# (R reads ghosts: +2 relative to the previous B, B reads R: +1), so the invalid front after the defect (1) and three sweeps (3 x 3) is 10 layers from the chunk's outer layer;
# dl is valid on [z0-2, z1+2] for H = 11.  Computed regions shrink pass by pass (lists per region radius r around [z0, z1]): d r<=9, R1 r<=9, B1 r<=8, R2 r<=6, B2 r<=5, R3 r<=3, B3 r<=2.
# u is updated on r <= 2 (needed by the ghost flux pass (4) and by the restriction), the processed tiles are written back.  Per cell exactly the arithmetic of the global
# sweep order => bit-identical to smooth_chunk!.
#
# Cycle at the finest level (twogrid_tb!):  A1 per chunk: visit (npre sweeps) + restrict of u into usave (the coarse u itself must stay the OLD one: the initial ghost fill of
# later chunks reads it);  apply usave -> uc on the covered cells;  A2 per chunk: ghost fill with the new uc + fcfuse (f_c);  coarse levels;  B per chunk: prolong on all held tiles +
# visit (npost sweeps) + ghost flux pass, write back u (processed) and the ghosts of layers [z0-1, z1+1].

struct TBChunk
    ch::Chunk
    z0::Int; z1::Int
    itz::Vector{Int}
    gtz::Vector{Int}
    gdn::UnitRange{Int}           # chunk-local ghost indices with tz in [z0-1, z1+1]
    lists::Dict{Int,Any}
end
mutable struct TBPlan
    chunks::Vector{TBChunk}
    H::Int
    ub2::Any; fb2::Any
    u2::Any          # second host u array: a visit reads halo tiles of the OLD u (the neighbouring chunk's result must not be visible), results go here, swapped after the loop
end

function make_tbplan(be, s::SLev, target::Int, H::Int)
    itz = Int[t[3] for t in s.it]; gtz = Int[t[3] for t in s.gt]
    zmin = minimum(itz); zmax = maximum(itz)
    cnt = zeros(Int, zmax - zmin + 1); for z in itz; cnt[z-zmin+1] += 1; end
    out = TBChunk[]
    function emit(pz0, pz1)
        p1 = searchsortedfirst(itz, pz0); p2 = searchsortedlast(itz, pz1)
        p1 > p2 && return
        i1 = searchsortedfirst(itz, pz0 - H); i2 = searchsortedlast(itz, pz1 + H)
        g1 = searchsortedfirst(gtz, pz0 - H - 1); g2 = searchsortedlast(gtz, pz1 + H + 1)
        ia = i1:i2; ga = g1:g2
        it_c = s.it[ia]; gt_c = s.gt[ga]; all_ = vcat(it_c, gt_c)
        lo = ntuple(q -> minimum(t[q] for t in all_), 3); hi = ntuple(q -> maximum(t[q] for t in all_), 3)
        nt = ntuple(q -> hi[q] - lo[q] + 1, 3)
        tab = zeros(Int32, nt[3], nt[2], nt[1])
        for (sl, t) in enumerate(all_); tab[t[3]-lo[3]+1, t[2]-lo[2]+1, t[1]-lo[1]+1] = sl; end
        pr = (p1-i1+1):(p2-i1+1)
        sc_ = SLev(s.B, s.n, it_c, gt_c, lo, nt, tab, nothing, nothing, Dict{Symbol,Any}(), 1:length(it_c))      # compute on ALL held interior tiles
        ch = Chunk(sc_, ia, ga, pr, p1:p2, length(it_c), length(gt_c))
        cgz = Int[t[3] for t in gt_c]
        if CELLRB[]      # layer-owned ghost write-back (first / last chunk open-ended)
            gd1 = pz0 <= zmin ? 1 : searchsortedfirst(cgz, pz0); gd2 = pz1 >= zmax ? length(cgz) : searchsortedlast(cgz, pz1)
        else
            gd1 = searchsortedfirst(cgz, pz0 - 1); gd2 = searchsortedlast(cgz, pz1 + 1)
        end
        push!(out, TBChunk(ch, pz0, pz1, Int[t[3] for t in it_c], cgz, gd1:gd2, Dict{Int,Any}()))
    end
    a = zmin; acc = 0
    for z in zmin:zmax
        acc += cnt[z-zmin+1]
        if acc >= target
            emit(a, z); a = z + 1; acc = 0
        end
    end
    a <= zmax && emit(a, zmax)
    return TBPlan(out, H, nothing, nothing, nothing)
end

"""
tile lists of the interior tiles with tz in [z0-r, z1+r]: il (4 x n: tx,ty,tz,slot); with `full` also the defect list (10 x n warp-list rows, colour 1 tiles then colour 2) and, on the
tile-wavefront path (CELLRB off), the two colour warp lists w1 / w2.  Step 4h: the 10-row lists are only built where used (the cell-level path needs one per chunk and radius 0 / rd):
a chunk of the L30 level has ~3e5 tiles, so all lists of all radii of all chunks would be several GB on the device.
"""
function tb_lists!(be, t::TBChunk, r::Int; full::Bool=false)
    key = full ? -r - 1 : r
    haskey(t.lists, key) && return t.lists[key]
    ch = t.ch; s = ch.s
    a = searchsortedfirst(t.itz, t.z0 - r); b = searchsortedlast(t.itz, t.z1 + r)
    sl_of(q) = (x = q[1] - s.lo[1] + 1; y = q[2] - s.lo[2] + 1; z = q[3] - s.lo[3] + 1; (x < 1 || x > s.nt[1] || y < 1 || y > s.nt[2] || z < 1 || z > s.nt[3]) ? 0 : Int(s.tab[z, y, x]))
    n = max(b - a + 1, 0)
    il = zeros(Int32, 4, max(n, 1))
    cols = (Int[], Int[])
    for sl in a:b
        tt = s.it[sl]; il[:, sl-a+1] .= (tt[1], tt[2], tt[3], sl)
        push!(cols[((tt[1] + tt[2] + tt[3]) & 1) + 1], sl)
    end
    up(h) = (d = KernelAbstractions.allocate(be, Int32, size(h)...); copyto!(d, h); d)
    if !(full || !CELLRB[])
        res = (il=up(il), n=n, w1=nothing, n1=length(cols[1]), w2=nothing, n2=length(cols[2]), full=nothing, nf=n)
        t.lists[key] = res; return res
    end
    mkw(v) = begin
        h = zeros(Int32, 10, max(length(v), 1))
        for (e, sl) in enumerate(v)
            tt = s.it[sl]
            h[1:4, e] .= (tt[1], tt[2], tt[3], sl)
            h[5, e] = sl_of((tt[1] - 1, tt[2], tt[3])); h[6, e] = sl_of((tt[1] + 1, tt[2], tt[3]))
            h[7, e] = sl_of((tt[1], tt[2] - 1, tt[3])); h[8, e] = sl_of((tt[1], tt[2] + 1, tt[3]))
            h[9, e] = sl_of((tt[1], tt[2], tt[3] - 1)); h[10, e] = sl_of((tt[1], tt[2], tt[3] + 1))
        end
        h
    end
    h1 = mkw(cols[1]); h2 = mkw(cols[2])
    res = (il=up(il), n=n, w1=CELLRB[] ? nothing : up(h1), n1=length(cols[1]), w2=CELLRB[] ? nothing : up(h2), n2=length(cols[2]), full=up(hcat(h1[:, 1:length(cols[1])], h2[:, 1:length(cols[2])])), nf=n)
    t.lists[key] = res
    return res
end

const TBT = Dict{String,Float64}()
tbt(name, t0) = (TBT[name] = get(TBT, name, 0.0) + time() - t0)

@kernel function k_applyrestrict!(V, us, v, il, ox, oy, oz)
    g = @index(Global)
    i0, j0, k0 = M2GSP.ccell(g, il)
    i2 = 2 * i0; j2 = 2 * j0; k2 = 2 * k0
    if M2GSP.isdom(v, i2, j2, k2)
        M2GSP.st!(V, i0 + ox, j0 + oy, k0 + oz, M2GSP.ld(us, i0 + ox, j0 + oy, k0 + oz))
    end
end

"upload the interior tiles of the chunk (u -> ub, f -> fb), ghost region of ub zeroed"
function tb_load!(h::ChunkLevel, ch::Chunk; f::Bool=true)
    n = ntile(ch) * B3
    zero_range!(h.ub, n)
    up!(h, h.ub, h.u, ch; ghost=false)
    f && up!(h, h.fb, h.f, ch; ghost=false)
end

function launch_defect!(be, d, uf, ff, a, ni, h2)
    ni > 0 || return
    bytes = M2GSP.SM_LD * 22 * 22 * sizeof(Float64)
    kk = CUDA.@cuda launch = false M2GSP.k_defect_smem!(d.d, uf.d, ff.d, a, ni, h2, Int(uf.nx), Int(uf.ny), Int(uf.nz))
    CUDA.attributes(kk.fun)[CUDA.FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES] = bytes
    kk(d.d, uf.d, ff.d, a, ni, h2, Int(uf.nx), Int(uf.ny), Int(uf.nz); threads=256, blocks=ni, shmem=bytes)
end
function launch_fcfuse!(be, fc, ff, uf, uc, a, ni, ox, oy, oz, h2)
    ni > 0 || return
    T = eltype(uf.d); bytes = M2GSP.SM_LD * 22 * 22 * sizeof(T)
    kk = CUDA.@cuda launch = false M2GSP.k_fcfuse_smem!(fc, ff.d, uf.d, uc, a, ni, ox, oy, oz, h2, Int(uf.nx), Int(uf.ny), Int(uf.nz))
    CUDA.attributes(kk.fun)[CUDA.FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES] = bytes
    kk(fc, ff.d, uf.d, uc, a, ni, ox, oy, oz, h2, Int(uf.nx), Int(uf.ny), Int(uf.nz); threads=256, blocks=ni, shmem=bytes)
end

# ------------------------------------------------------------------------------------------------------------------------------ step 4g: cell-level multicolour GS
# The 19-point operator couples a cell to its axis neighbours at +-1, +-2, +-3, so the colour c = (i+j+k) mod 4 makes every colour pass race-free AND free of same-colour reads
# (offsets +-1,+-2,+-3 are never 0 mod 4): each pass reads only the other three colours (reach 3 cells) and no in-tile wavefront is needed.  Same update formula
# dl <- dl + c0 (lap(dl) + d) with the frozen defect d, same pre/post sweep count, flux pass of dl between sweeps; only the cell visiting order differs from MUSIC's tile-wavefront GS.
# Dependency depth in CELLS (a colour pass: 3, the ghost flux pass: F, defect: 3, ghost fill of u: F) => halo of 4 tile layers instead of 11; the final ghost write-back is owned
# per z-layer ([z0, z1], first/last chunk open-ended), which needs the D layer z0-1 / z1+1 valid only (mfin cells).
const CELLRB = Ref(get(ENV, "M2G_CELLRB", "1") == "1")      # default on (needs the temporal-blocking path, M2G_TB_TILES>0); M2G_CELLRB=0 = exact MUSIC-order tile-wavefront GS
const CELLF = parse(Int, get(ENV, "M2G_CELLRB_F", "8"))
"layer radii per colour pass p = 1..4ns (cells m_p -> tile layers), defect radius, halo H"
function cellrb_plan(ns::Int; F::Int=CELLF, mfin::Int=5)
    P = 4ns; m = zeros(Int, P); m[P] = mfin
    for p in P:-1:2; m[p-1] = m[p] + (((p - 1) % 4 == 0) ? F : 3); end
    return (r=[cld(x, 16) for x in m], rd=cld(m[1], 16), H=cld(m[1] + 3 + F, 16), rf=cld(mfin, 16))
end
@kernel function k_gs_cell!(dl, d, il, color, c0)
    g = @index(Global)
    t = ((g - 1) >> 10) + 1; r = (g - 1) & 1023
    kq = r & 3; q = r >> 2; il_ = q >> 4; jl_ = q & 15
    kl = ((color - il_ - jl_) & 3) + 4 * kq
    i0 = Int(il[1, t]) * 16 + il_; j0 = Int(il[2, t]) * 16 + jl_; k0 = Int(il[3, t]) * 16 + kl
    if i0 < Int(dl.nx) && j0 < Int(dl.ny) && k0 < Int(dl.nz)
        M2GSP.st!(dl, i0, j0, k0, M2GSP.ld(dl, i0, j0, k0) + c0 * (M2GSP.lap_apply(Float32, dl, i0, j0, k0) + M2GSP.ld(d, i0, j0, k0)))
    end
end

"""
One smoothing visit on the loaded chunk: ghost fill from `uc` (read-only parent), defect, `nsweep` sweeps, u += dl on r <= 2.  Returns (uf TA).  The chunk's ub/fb are loaded.
`prolong` = (uc, usave, ox, oy, oz, nx2, ny2, nz2) applies the prolongation correction to all held tiles first.
"""
function tb_smooth!(mg, h::ChunkLevel, t::TBChunk, L::Int, nsweep::Int, uc, zp; prolong=nothing)
    be = h.be; ch = t.ch; h2 = exp2(-2.0 * L); c0 = Float32(180 / 1470); T32 = Float32; H = h.tb.H
    n = ntile(ch) * B3
    uf = ub_ta(h, ch); ff = fb_ta(h, ch); d = d_ta(h, ch)
    dlbuf = h.ft === Float32 ? view(h.fb, 1:n) : reinterpret(Float32, view(h.fb, 1:cld(n, 2)))        # dl shares the f buffer (f is consumed by the defect)
    dl = ta_of(h.be, ch.s, reshape(view(dlbuf, 1:n), 16, 16, 16, ntile(ch)))
    if prolong !== nothing
        ucp, usv, ox, oy, oz, nx2, ny2, nz2 = prolong
        LA = tb_lists!(be, t, H)
        LA.n > 0 && M2GSP.launch(M2GSP.k_prolong_t!, be, LA.n * 4096, uf, ucp, usv, LA.il, ox, oy, oz, nx2, ny2, nz2)
    end
    M2GSP.interp_cf_ta!(mg, L, uf, uc)
    zero_range!(h.wb, n)
    cp = CELLRB[] ? cellrb_plan(nsweep) : nothing
    Ld = tb_lists!(be, t, cp === nothing ? 3 * nsweep : cp.rd; full=true)
    launch_defect!(be, d, uf, ff, Ld.full, Ld.nf, h2)
    for sw in 1:nsweep
        if sw > 1
            M2GSP.flux_pass!(mg, L, dl, zp)
        else
            fill!(view(dlbuf, 1:n), 0f0)
        end
        if cp !== nothing
            for color in 0:3
                Lr = tb_lists!(be, t, cp.r[4*(sw-1)+color+1])
                Lr.n > 0 && M2GSP.launch(k_gs_cell!, be, Lr.n * 1024, dl, d, Lr.il, color, c0)
            end
            continue
        end
        for tc in 1:2
            r = (tc == 1 ? 3 : 2) + 3 * (nsweep - sw)
            Lr = tb_lists!(be, t, r)
            a, nl = tc == 1 ? (Lr.w1, Lr.n1) : (Lr.w2, Lr.n2)
            nl > 0 && M2GSP.launch_smem!(be, dl.d, d.d, a, nl, T32(1), c0, Int(dl.nx), Int(dl.ny), Int(dl.nz), Val(false))
        end
    end
    L2 = tb_lists!(be, t, cp === nothing ? 2 : cp.rf)
    L2.n > 0 && M2GSP.launch(M2GSP.k_addcorr_t!, be, L2.n * 4096, uf, dl, L2.il)
    return uf, ff
end

function down_u!(h::ChunkLevel, ch::Chunk, ub=h.ub)
    t0 = time(); n = length(ch.pr) * B3
    copyto!(h.tb.u2, (first(ch.pg) - 1) * B3 + 1, ub, (first(ch.pr) - 1) * B3 + 1, n); h.bytes_down += n * 8; h.t_down += time() - t0
end
const OVMODE = parse(Int, get(ENV, "M2G_TB_OVERLAP", "1"))
const OVERLAP = Ref(OVMODE > 0)
"""
Chunk loop with the copies overlapped with the kernels: while chunk i computes on the buffer set (ub, fb), chunk i+1 is uploaded into the second set (ub2, fb2) by a task (own CUDA stream) and
the results of chunk i-1 are downloaded by another task.  `body!(t)` computes on the loaded buffers (h.ub, h.fb); `post!(t, ub)` copies the results out of `ub`.
"""
function tb_loop!(h::ChunkLevel, chunks, body!, post!)
    be = h.be; tb = h.tb
    if !OVERLAP[]
        for t in chunks
            t0 = time(); tb_load!(h, t.ch); KernelAbstractions.synchronize(be); tbt("loop_load", t0)
            t0 = time(); body!(t); KernelAbstractions.synchronize(be); tbt("loop_body", t0)
            t0 = time(); post!(t, h.ub); KernelAbstractions.synchronize(be); tbt("loop_post", t0)
        end
        return
    end
    n = length(chunks); tb_load!(h, chunks[1].ch); dl = nothing
    for i in 1:n
        t = chunks[i]; pre = nothing
        if i < n
            tn = chunks[i+1]
            dl === nothing || wait(dl)            # the download of chunk i-1 reads the set that chunk i+1 is uploaded into (set parity i+1 == i-1)
            ubn = tb.ub2; fbn = tb.fb2
            if OVMODE == 3; tb_load_into!(h, tn.ch, ubn, fbn); CUDA.synchronize(); pre = Threads.@spawn nothing
            else pre = Threads.@spawn (tb_load_into!(h, tn.ch, ubn, fbn); CUDA.synchronize()); end
        end
        if get(ENV, "M2G_TB_DEBUG", "0") == "1"
            ch = t.ch; m = length(ch.ia) * B3
            du = Array(view(h.ub, 1:m)); hu = vec(view(h.u, :, :, :, ch.ia)); df = Array(view(h.fb, 1:m)); hf = vec(view(h.f, :, :, :, ch.ia))
            println("[tbdebug] chunk ", i, " u match ", du == hu, " f match ", df == hf, " zghost ", all(iszero, Array(view(h.ub, m+1:ntile(ch)*B3))))
        end
        body!(t); KernelAbstractions.synchronize(be)
        ubc = h.ub
        dl_prev = dl
        if OVMODE == 2
            post!(t, ubc); dl = nothing
        else
            dl = Threads.@spawn (post!(t, ubc); CUDA.synchronize())
        end
        if pre !== nothing
            wait(pre)
            h.ub, tb.ub2 = tb.ub2, h.ub; h.fb, tb.fb2 = tb.fb2, h.fb
        end
    end
    dl === nothing || wait(dl)
end
function tb_load_into!(h::ChunkLevel, ch::Chunk, ub, fb)
    n = ntile(ch) * B3
    zero_range!(ub, n)
    t0 = time(); m = length(ch.ia) * B3
    copyto!(ub, 1, h.u, (first(ch.ia) - 1) * B3 + 1, m); copyto!(fb, 1, h.f, (first(ch.ia) - 1) * B3 + 1, m)
    h.bytes_up += 2 * m * 8; h.t_up += time() - t0
end
function swap_u!(h::ChunkLevel)
    tb = h.tb; h.u, tb.u2 = tb.u2, h.u
end

function twogrid_tb!(mg, h::ChunkLevel, L::Int)
    be = h.be; gf = mg.geo[L+1]; h2 = exp2(-2.0 * L); ox, oy, oz = gf.off; nx, ny, nz = gf.n
    tb = h.tb; H = tb.H; hp = h.par !== nothing       # hp: the parent level is chunked too (host arrays, paged as slabs)
    zpbuf = M2GSP.DEFSH[(objectid(mg), :zp)]
    t00 = time()
    alloc_bufs!(h)
    # ---- A1: pre-smoothing visit + restriction into usave
    t0 = time()
    A1body(t, ucro, usave, zp) = begin
        uf, ff = tb_smooth!(mg, h, t, L, mg.npre, ucro, zp)
        L2 = tb_lists!(be, t, CELLRB[] ? 0 : 2)
        L2.n > 0 && M2GSP.launch(M2GSP.k_restrict_t!, be, L2.n * 512, usave, usave, uf, L2.il, ox, oy, oz)
    end
    if hp
        tb_loop!(h, tb.chunks, function (t)
                pc = par_chunk(h, t.ch.s); pup!(h, h.pu, h.par.u, pc); pup!(h, h.pus, h.usave, pc)
                ucv = pta(h, pc, h.pu); usv = pta(h, pc, h.pus)
                A1body(t, ucv, usv, M2GSP.ta_shared(ucv, zpbuf)); KernelAbstractions.synchronize(be)
                pdown!(h, h.usave, h.pus, pc)
            end, (t, ub) -> down_u!(h, t.ch, ub))
    else
        sc() do
            ucro = MS.ro(mg.u, L); usave = mg.usave[L]
            zp = M2GSP.ta_shared(ucro, zpbuf)
            tb_loop!(h, tb.chunks, t -> A1body(t, ucro, usave, zp), (t, ub) -> down_u!(h, t.ch, ub))
        end
    end
    swap_u!(h); KernelAbstractions.synchronize(be)
    tbt("A1", t0)
    t0 = time()
    if hp
        for t in tb.chunks
            pc = par_chunk(h, t.ch.s); pup!(h, h.pu, h.par.u, pc); pup!(h, h.pus, h.usave, pc)
            L2 = tb_lists!(be, t, CELLRB[] ? 0 : 2)
            L2.n > 0 && M2GSP.launch(k_applyrestrict!, be, L2.n * 512, pta(h, pc, h.pu), pta(h, pc, h.pus), ub_ta(h, t.ch), L2.il, ox, oy, oz)
            KernelAbstractions.synchronize(be); pdown!(h, h.par.u, h.pu, pc)
        end
    else
        sc() do
            uc = mg.u[L]; usave = mg.usave[L]
            for t in tb.chunks
                L2 = tb_lists!(be, t, CELLRB[] ? 0 : 2)
                L2.n > 0 && M2GSP.launch(k_applyrestrict!, be, L2.n * 512, uc, usave, ub_ta(h, t.ch), L2.il, ox, oy, oz)
            end
            KernelAbstractions.synchronize(be)
        end
    end
    tbt("apply", t0)
    # ---- A2: ghost fill with the new uc + fcfuse (old chunks with halo 2)
    t0 = time()
    A2body(t, uc, fc) = begin
        ch = t.ch; n = ntile(ch) * B3
        zero_range!(h.ub, n); uf = ub_ta(h, ch)
        # u of the processed tiles and the held halo: 2 layers around [z0, z1] are enough (ghost flux reads D within one tile of a ghost)
        tb_up_range!(h, t, 2)
        M2GSP.interp_cf_ta!(mg, L, uf, uc)
        up_range_f!(h, t, 0); ff = fb_ta(h, ch)
        L0 = tb_lists!(be, t, 0; full=true)
        launch_fcfuse!(be, fc, ff, uf, uc, L0.full, L0.nf, ox, oy, oz, h2)
    end
    if hp
        for t in tb.chunks
            pc = par_chunk(h, t.ch.s); pup!(h, h.pu, h.par.u, pc); pup!(h, h.pf, h.par.f, pc)
            A2body(t, pta(h, pc, h.pu), pta(h, pc, h.pf)); KernelAbstractions.synchronize(be)
            pdown!(h, h.par.f, h.pf, pc)
        end
    else
        sc() do
            uc = mg.u[L]; fc = mg.f[L]
            for t in tb.chunks; A2body(t, uc, fc); end
            KernelAbstractions.synchronize(be)
        end
    end
    tbt("A2", t0)
    tbt("A_total", t00)
    t0 = time()
    free_bufs!(h)
    M2GSP.lt_pause(mg, L); L == 1 || L - 1 < LSTOP[] || twogrid_st!(mg, L - 1, CHHOOK[]); M2GSP.lt_resume(mg, L)
    tbt("coarse", t0)
    alloc_bufs!(h)
    # ---- B: prolong + post-smoothing visit + ghost consistency
    t0 = time()
    Bbody(t, ucro, usave, zp) = begin
        uf, ff = tb_smooth!(mg, h, t, L, mg.npost, ucro, zp; prolong=(ucro, usave, ox, oy, oz, 2 * (nx ÷ 2), 2 * (ny ÷ 2), 2 * (nz ÷ 2)))
        M2GSP.flux_pass!(mg, L, uf, ucro)
    end
    Bpost(t, ub) = begin
        ch = t.ch
        down_u!(h, ch, ub)
        if !isempty(t.gdn)
            t1 = time(); ng = length(t.gdn)
            copyto!(h.tb.u2, (h.nit + first(ch.ga) - 1 + first(t.gdn) - 1) * B3 + 1, ub, (ch.nit + first(t.gdn) - 1) * B3 + 1, ng * B3)
            h.bytes_down += ng * B3 * 8; h.t_down += time() - t1
        end
    end
    if hp
        tb_loop!(h, tb.chunks, function (t)
                pc = par_chunk(h, t.ch.s); pup!(h, h.pu, h.par.u, pc); pup!(h, h.pus, h.usave, pc)
                ucv = pta(h, pc, h.pu); Bbody(t, ucv, pta(h, pc, h.pus), M2GSP.ta_shared(ucv, zpbuf))
            end, Bpost)
    else
        sc() do
            ucro = MS.ro(mg.u, L); usave = mg.usave[L]
            zp = M2GSP.ta_shared(ucro, zpbuf)
            tb_loop!(h, tb.chunks, t -> Bbody(t, ucro, usave, zp), Bpost)
        end
    end
    swap_u!(h); KernelAbstractions.synchronize(be)
    free_bufs!(h)
    tbt("B", t0)
    tbt("total_tb", t00)
end

# --- uploads of the A2 pass: u of the interior tiles with tz in [z0-r, z1+r] (+ghosts none), f of [z0-r, z1+r]
function tb_up_range!(h::ChunkLevel, t::TBChunk, r::Int)
    ch = t.ch
    a = searchsortedfirst(t.itz, t.z0 - r); b = searchsortedlast(t.itz, t.z1 + r)
    b < a && return
    t0 = time(); n = (b - a + 1) * B3
    copyto!(h.ub, (a - 1) * B3 + 1, h.u, (first(ch.ia) - 1 + a - 1) * B3 + 1, n); h.bytes_up += n * 8; h.t_up += time() - t0
end
function up_range_f!(h::ChunkLevel, t::TBChunk, r::Int)
    ch = t.ch
    a = searchsortedfirst(t.itz, t.z0 - r); b = searchsortedlast(t.itz, t.z1 + r)
    b < a && return
    t0 = time(); n = (b - a + 1) * B3
    copyto!(h.fb, (a - 1) * B3 + 1, h.f, (first(ch.ia) - 1 + a - 1) * B3 + 1, n); h.bytes_up += n * 8; h.t_up += time() - t0
end
