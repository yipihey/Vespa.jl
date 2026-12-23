# MUSIC2 GPU port, step 4d: block-wise noise + convolution + splice for the block-sparse levels (no dense level box).
#
# The dense path (musicconv.jl `music_conv`) convolves MUSIC's whole padded level patch: PANPHASIA noise of the patch, y = IFFT[FFT(noise) T(k) fftnorm],
# then the Fourier splice of the parent level's field into the low-k part of y.  For a sparse level L (tile set D_L of 16^3 tiles) this module does the same
# on cubic patches: the tiles are grouped into cores of S^3 cells (S/16 tiles per axis); the patch of a core is the core plus a convolution halo of Hc
# cells on every side (n = S + 2 Hc, cubic: PANPHASIA needs cubes); on it the SAME kernels run (GPU PANPHASIA noise of the patch geometry, _conv_k!, the splice
# with the coarse block under the patch = the parent's field gathered from its tiles, _splice_k!); the core cells of D_L are cropped out into the level's tile storage.
# Parent field = the parent level's convolved (unshifted) tile data (dense Poisson-box array for the first block-wise level); parent cells that are not stored
# (outside D_{L-1}) are filled with the mean of the available ones (they only matter in the wasted corners of a patch, > 64 cells from any needed tile).
# The cut_patch coarse-mean enforcement of MUSIC (a constant per level, whole patch) is applied over the tiles of D_L (`level_shifts!`).
module M2GConv

using KernelAbstractions, CUDA, FFTW, LinearAlgebra, Printf
import Panphasia
const KA = KernelAbstractions
const P = Panphasia
const Main_ = parentmodule(@__MODULE__)
const M2GSP = Main_.M2GSP
const M2GIC = Main_.M2GIC
const DD = Main_.DD
import .M2GSP: TA, SLev, alloc_ta, isdom
import .M2GIC.M2GMG: ld, NB

# ------------------------------------------------------------------------------------------------ kernels
"coarse block from a dense Poisson-box array (z,y,x), index clamped (replicate)"
@kernel function k_cg_dense!(cb, @Const(par), ox::Int, oy::Int, oz::Int, pnx::Int, pny::Int, pnz::Int)
    k, j, i = @index(Global, NTuple)
    ix = clamp(ox + i - 1, 0, pnx - 1); iy = clamp(oy + j - 1, 0, pny - 1); iz = clamp(oz + k - 1, 0, pnz - 1)
    @inbounds cb[k, j, i] = par[iz+1, iy+1, ix+1]
end
"coarse block from tile storage: NaN where the cell is not in an interior tile"
@kernel function k_cg_ta!(cb, par, ox::Int, oy::Int, oz::Int)
    k, j, i = @index(Global, NTuple)
    ix = ox + i - 1; iy = oy + j - 1; iz = oz + k - 1
    @inbounds cb[k, j, i] = isdom(par, ix, iy, iz) ? eltype(cb)(ld(par, ix, iy, iz)) : eltype(cb)(NaN)
end
@kernel function k_nanfill!(cb, c)
    t = @index(Global)
    @inbounds isnan(cb[t]) && (cb[t] = c)
end
"crop the core tiles of a patch into tile storage: lst rows (slot, x0, y0, z0) = tile origin inside the patch"
@kernel function k_crop!(d, @Const(y), @Const(lst))
    i, j, k, t = @index(Global, NTuple)
    @inbounds d[k, j, i, lst[1, t]] = y[lst[4, t]+k, lst[3, t]+j, lst[2, t]+i]
end
"per-tile sums over the cells of D_L inside the box of (parent value - f): sums[slot], counts[slot]"
@kernel function k_shift_sums!(sd, sn, fd, @Const(par), @Const(il), nx::Int, ny::Int, nz::Int, ox::Int, oy::Int, oz::Int)
    t = @index(Global)
    @inbounds begin
        tx = Int(il[1, t]); ty = Int(il[2, t]); tz = Int(il[3, t]); sl = Int(il[4, t])
        s = 0.0; c = 0
        for k in 0:15, j in 0:15, i in 0:15
            gx = tx * 16 + i; gy = ty * 16 + j; gz = tz * 16 + k
            if gx < nx && gy < ny && gz < nz
                p = Float64(ld(par, ox + (gx >> 1), oy + (gy >> 1), oz + (gz >> 1)))
                s += p - Float64(fd[k+1, j+1, i+1, sl]); c += 1
            end
        end
        sd[t] = s; sn[t] = c
    end
end
@kernel function k_addc!(d, c)
    t = @index(Global)
    @inbounds d[t] += eltype(d)(c)
end

# ------------------------------------------------------------------------------------------------ step 4g: PANPHASIA cell-field reuse across overlapping patches
# The nine cell-property fields of a cell depend on its absolute PANPHASIA coordinate only (the Legendre/Nyquist/spectral combination that is geometry dependent comes after), and
# the block-conv patches (S + 2 Hc = 192 cells) overlap 3.4x.  The fields are evaluated once per CUBE of Hc = 32 cells (patch origins are all = p_abs mod 32) and copied into the x-slabs of
# every patch that needs them through the `cells=` hook of Panphasia.level_noise (same bits: the cell evaluation is a pure function of the coordinate).  A cube lives from its first to its last
# use (cores are visited in sorted order), so only the shared edge planes stay resident.  Patches that wrap the periodic box fall back to the plain evaluation.
const CELLCACHE = Ref(get(ENV, "M2G_CELLCACHE", "0") == "1")
const CUBE = 32
@kernel function k_cube_put!(F, C, oz::Int, oy::Int, ox::Int)
    i, j, k = @index(Global, NTuple)
    for f in 1:9
        @inbounds F[f][oz+i, oy+j, ox+k] = C[f][i, j, k]
    end
end

"TA (device) holding the interior tiles of host tile storage `A` (B,B,B,ntot; slot order of `sP`) that overlap the cell box [cs, cs+nc)^3"
function host_coarse_ta(be, A::AbstractArray{Float32,4}, sP::SLev, cs, nc::Int)
    B = sP.B; tlo = ntuple(a -> fld(cs[a], B), 3); thi = ntuple(a -> fld(cs[a] + nc - 1, B), 3)
    nt = ntuple(a -> thi[a] - tlo[a] + 1, 3); nit = length(sP.it)
    tab = zeros(Int32, nt[3], nt[2], nt[1]); hs = Int[]
    for tz in tlo[3]:thi[3], ty in tlo[2]:thi[2], tx in tlo[1]:thi[1]
        x = tx - sP.lo[1] + 1; y = ty - sP.lo[2] + 1; z = tz - sP.lo[3] + 1
        (x < 1 || x > sP.nt[1] || y < 1 || y > sP.nt[2] || z < 1 || z > sP.nt[3]) && continue
        sl = Int(sP.tab[z, y, x]); (sl > 0 && sl <= nit) || continue
        push!(hs, sl); tab[tz-tlo[3]+1, ty-tlo[2]+1, tx-tlo[1]+1] = length(hs)
    end
    dat = Array{Float32}(undef, B, B, B, max(length(hs), 1))
    for (q, sl) in enumerate(hs); copyto!(view(dat, :, :, :, q), view(A, :, :, :, sl)); end
    d = KA.allocate(be, Float32, size(dat)...); copyto!(d, dat); td = KA.allocate(be, Int32, size(tab)...); copyto!(td, tab)
    return TA(d, td, Int32(tlo[1]), Int32(tlo[2]), Int32(tlo[3]), Int32(nt[1]), Int32(nt[2]), Int32(nt[3]), Int32(trailing_zeros(B)), Int32(length(hs)), Int32(sP.n[1]), Int32(sP.n[2]), Int32(sP.n[3]))
end

# ------------------------------------------------------------------------------------------------ the block loop
"""
    blk_conv(; backend, noisedir_meta=pm, meta, tabs, slev, lb, lmax, S, Hc, parent, noise_T, verbose) -> (out, stats)

`meta` = DD.noise_meta(dir) (Poisson boxes p_abs / p_off / p_n), `pm` = Panphasia.music_meta(dir), `tabs` = kernel tables, `slev[L]` = SLev of every block-wise level L in lb:lmax,
`parent[t]` = device Float32 (z,y,x) array of table t's FINAL dense level lb-1 (Poisson box).  Returns out[t][L] = TA{Float32} (tile storage in slot order of slev[L]).
"""
function blk_conv(; backend, pm, meta, tabs, slev::Dict{Int,SLev}, lb::Int, lmax::Int, S::Int, Hc::Int, parent, noise_T=Float64, verbose=true, geo, hostlev=Int[], hostalloc=nothing)
    nT = length(tabs); w = DD.KAWork(backend, Float32)
    dlt = [DD._dev(w, tb.lt) for tb in tabs]
    pe = P.Engine(backend); desc = P.Descriptor(pm.descriptor)
    (S % 16 == 0 && Hc % 2 == 0 && (S + 2Hc) % 4 == 0) || error("blk_conv: S multiple of 16, Hc even, S+2Hc multiple of 4")
    kt = S ÷ 16; n = S + 2Hc; jn = (n, n, n); nh = n ÷ 2 + 1
    out = [Dict{Int,Any}() for _ in 1:nT]
    stats = Dict{String,Float64}(); tad(k, t0) = (stats[k] = get(stats, k, 0.0) + time() - t0)
    L0 = meta.boxlength
    # plans / work arrays of one patch (reused over all patches of the run)
    x = KA.allocate(backend, Float32, jn...); pf = plan_rfft(x); X = KA.allocate(backend, ComplexF32, nh, n, n); Y = similar(X); F = similar(X)
    y = similar(x); pb = plan_brfft(Y, n)
    nc = n ÷ 2; cb = KA.allocate(backend, Float32, nc, nc, nc); C = KA.allocate(backend, ComplexF32, nc ÷ 2 + 1, nc, nc); pfc = plan_rfft(cb)
    tot_patch = 0
    for L in lb:lmax
        s = slev[L]; lv = meta.lev[L]; nl = Int64(1) << L; go = geo[L].off
        ishost = L in hostlev
        for t in 1:nT; out[t][L] = ishost ? hostalloc(Float32, s.B, s.B, s.B, M2GSP.ntiles(s)) : alloc_ta(backend, Float32, s); end
        cores = Dict{NTuple{3,Int},Vector{Int}}()
        for (sl, tl) in enumerate(s.it); push!(get!(cores, (fld(tl[1], kt), fld(tl[2], kt), fld(tl[3], kt)), Int[]), sl); end
        lx = ntuple(d -> n / 2.0^L * L0, 3); kfac = 2π / lx[1]; Nf = Float64(n)^3
        fftnorm = (2π)^1.5 / sqrt(lx[1] * lx[2] * lx[3]) / sqrt(Nf)
        t_lvl = time(); tn = 0.0; tc = 0.0
        plist = sort!(collect(cores); by=first)
        ncub = n ÷ CUBE; usecache = CELLCACHE[] && Hc % CUBE == 0 && S % CUBE == 0 && n % CUBE == 0
        cubelast = Dict{NTuple{3,Int64},Int}(); cubes = Dict{NTuple{3,Int64},Any}(); ncev = 0; nchit = 0; nclive = 0; ncmax = 0; tcells = 0.0
        a0of(cid) = ntuple(a -> mod(Int64(lv.p_abs[a]) + cid[a] * S - Hc, nl), 3)
        ckeys(a0) = [ntuple(a -> mod(a0[a] + CUBE * (a == 1 ? ix : a == 2 ? iy : iz), nl), 3) for iz in 0:ncub-1, iy in 0:ncub-1, ix in 0:ncub-1]
        if usecache
            for (pi_, (cid, _)) in enumerate(plist), key in ckeys(a0of(cid)); cubelast[key] = pi_; end
        end
        for (pi_, (cid, slots)) in enumerate(plist)
            c0 = ntuple(a -> cid[a] * S, 3)                              # core corner in Poisson-box cells (x, y, z)
            a0 = a0of(cid)                                               # absolute lattice start of the patch
            iseven(a0[1]) && iseven(a0[2]) && iseven(a0[3]) || error("blk_conv: odd patch origin")
            t0 = time()
            g = P.level_geom(desc, L; levelmin=pm.levelmin, levelmin_final=pm.levelmin_final, ileft=a0, n=jn, margin=0, shift=pm.shift)
            cellsf = nothing; pkeys = nothing
            if usecache && !P.wraps(g)
                pkeys = ckeys(a0)
                cellsf = function (F, x0, sx)
                    (x0 % CUBE == 0 && sx % CUBE == 0) || error("cell cache: slab not cube aligned")
                    tcc = time()
                    for iz in 0:ncub-1, iy in 0:ncub-1, ix in x0÷CUBE:(x0+sx)÷CUBE-1
                        key = pkeys[iz+1, iy+1, ix+1]
                        Cq = get(cubes, key, nothing)
                        if Cq === nothing
                            gc = P.level_geom(desc, L; levelmin=pm.levelmin, levelmin_final=pm.levelmin_final, ileft=key, n=(CUBE, CUBE, CUBE), margin=0, shift=pm.shift)
                            Cq = ntuple(_ -> KA.allocate(backend, Float64, CUBE, CUBE, CUBE), 9)
                            P.cell_fields!(Cq, pe, gc, 0, CUBE); cubes[key] = Cq; ncev += 1; nclive += 1; ncmax = max(ncmax, nclive)
                        else
                            nchit += 1
                        end
                        DD._launch!(k_cube_put!, backend, (CUBE, CUBE, CUBE), Tuple(F), Cq, iz * CUBE, iy * CUBE, (ix - x0 ÷ CUBE) * CUBE)
                    end
                    tcells += time() - tcc
                end
            end
            h = P.level_noise(pe, g; Tw=noise_T, device_gib=20, device_out=true, cells=cellsf)
            if pkeys !== nothing         # free the cubes whose last user is this patch
                for key in pkeys
                    if cubelast[key] == pi_ && haskey(cubes, key); foreach(KA.unsafe_free!, pop!(cubes, key)); nclive -= 1; end
                end
            end
            x .= h; DD._free!(h)
            mul!(X, pf, x); KA.synchronize(backend); tn += time() - t0; t0 = time()
            # crop list of this patch (core tile slots)
            lst = zeros(Int32, 4, length(slots))
            for (q, sl) in enumerate(slots); tl = s.it[sl]; lst[:, q] .= (ishost ? q : sl, Hc + 16 * (tl[1] - cid[1] * kt), Hc + 16 * (tl[2] - cid[2] * kt), Hc + 16 * (tl[3] - cid[3] * kt)); end
            dl = KA.allocate(backend, Int32, size(lst)...); copyto!(dl, lst)
            for t in 1:nT
                tb = tabs[t]
                DD._launch!(DD._conv_k!, backend, size(X), Y, X, n, n, n, kfac, fftnorm, dlt[t], tb.u0, tb.du, tb.n)
                mul!(y, pb, Y)
                # coarse block under the patch: parent Poisson cells (goff + (c0 - Hc)/2 ...), nc per axis
                cs = ntuple(a -> go[a] + (c0[a] - Hc) ÷ 2, 3)
                par = L == lb ? parent[t] : out[t][L-1]
                parhost = par isa Array ? host_coarse_ta(backend, par, slev[L-1], cs, nc) : nothing      # step 4h: host-staged parent level (chunked): only the tiles under this patch go to the device
                parhost === nothing || (par = parhost)
                if par isa TA
                    DD._launch!(k_cg_ta!, backend, (nc, nc, nc), cb, par, cs[1], cs[2], cs[3])
                    ok = .!isnan.(cb); cnt = count(ok); sm = sum(x -> isnan(x) ? 0.0 : Float64(x), cb)
                    cnt < length(cb) && DD._launch!(k_nanfill!, backend, length(cb), vec(cb), Float32(cnt > 0 ? sm / cnt : 0))
                else
                    pnz, pny, pnx = size(par)
                    DD._launch!(k_cg_dense!, backend, (nc, nc, nc), cb, par, cs[1], cs[2], cs[3], pnx, pny, pnz)
                end
                parhost === nothing || (KA.unsafe_free!(par.d); KA.unsafe_free!(par.tab))
                mul!(C, pfc, cb)
                mul!(F, pf, y)
                DD._launch!(DD._splice_k!, backend, size(F), F, C, n, n, n, nc, nc, nc, DD._splice_cinf())
                mul!(y, pb, F)
                DD._launch!(DD._scale_k!, backend, length(y), y, 1.0 / Nf)
                if ishost
                    stg = KA.zeros(backend, Float32, 16, 16, 16, length(slots))
                    DD._launch!(k_crop!, backend, (16, 16, 16, length(slots)), stg, y, dl)
                    H = Array(stg); KA.unsafe_free!(stg); ho = out[t][L]
                    Threads.@threads for q in 1:length(slots); copyto!(view(ho, :, :, :, slots[q]), view(H, :, :, :, q)); end
                else
                    DD._launch!(k_crop!, backend, (16, 16, 16, length(slots)), out[t][L].d, y, dl)
                end
            end
            KA.synchronize(backend); tc += time() - t0; tot_patch += 1
            DD._free!(dl)
        end
        verbose && @printf("[blkconv] L%d: %d tiles in %d cores, patch %d^3: noise %.2f s, conv+splice %.2f s (wall %.2f s)\n", L, length(s.it), length(cores), n, tn, tc, time() - t_lvl)
        usecache && verbose && @printf("[blkconv]   cell cache L%d: %d cubes evaluated, %d reused (%.2fx), live peak %d cubes (%.2f GiB)\n", L, ncev, nchit, (ncev + nchit) / max(ncev, 1), ncmax, ncmax * 9 * CUBE^3 * 8 / 2^30)
        stats["noise"] = get(stats, "noise", 0.0) + tn; stats["conv"] = get(stats, "conv", 0.0) + tc
    end
    stats["patches"] = tot_patch
    foreach(DD._free!, dlt)
    return out, stats
end

# ------------------------------------------------------------------------------------------------ MUSIC's cut_patch coarse-mean enforcement over the tiles of D_L
"""
    level_shift!(be, f::TA, s::SLev, par, goff, n) -> c

f += c with c = mean over the interior cells of D_L (inside the Poisson box n) of (parent value - f)  (parent = coarse field at the cell's parent: Poisson index goff + i/2).
"""
function level_shift!(be, f::TA, s::SLev, par, goff, n)
    il, ni = M2GSP.itl!(be, s)
    sd = KA.zeros(be, Float64, ni); sn = KA.zeros(be, Int, ni)
    DD._launch!(k_shift_sums!, be, ni, sd, sn, f.d, par, il, n[1], n[2], n[3], goff[1], goff[2], goff[3])
    KA.synchronize(be)
    a = Array(sd); b = Array(sn); c = 0.0; m = 0
    for q in eachindex(a); c += a[q]; m += b[q]; end
    c /= m
    DD._launch!(k_addc!, be, length(f.d), vec(f.d), c)
    return c
end
end # module
