# Step 4e sanity gate of a block-sparse L29 DM run against the block-local production ICs (deepzoom-ics/1: Float64 xrel / qrel, level-ascending, x-fastest order per level).
#   julia -t 24 --project=../p10 gate29.jl <prod ics.h5> <noise dir (meta.txt)> <xv dir of the run> <out.txt> [blocks per level=2000] [block size=256]
# Sampled: per level NBLK blocks of consecutive particles (x-lines) spread over the level -> dx statistics (rms diff / rms, rigid offset in Mpc/h and cells, |dx| quantiles in cells);
# per level one central z-plane of cells (contiguous in the file) -> 2-D power spectrum ratio mine/prod of dx_x (log k bins) and the rms of the partial divergence
# d_x dx_x + d_y dx_y smoothed over R cells (sigma(R) ratio), on the largest centred square window that is complete.
# Mine: displacement = boxlength * x (box units, covered cells 8-mean of the finest covering level as ics_write 'fine'); the rigid offset of level l is quoted relative to the coarsest level.
using HDF5: attributes
using HDF5, Printf, Statistics, FFTW, Mmap
include(joinpath(@__DIR__, "ics_common.jl"))
prod_ics = ARGS[1]; noisedir = ARGS[2]; xvdir = ARGS[3]; outp = ARGS[4]
NBLK = length(ARGS) >= 5 ? parse(Int, ARGS[5]) : 2000; BS = length(ARGS) >= 6 ? parse(Int, ARGS[6]) : 256
out = open(outp, "w"); lg(a...) = (s = string(a...); println(s); println(out, s); flush(out))
meta = read_m2g_meta(noisedir); L = meta.L; NB = 4
h = h5open(prod_ics, "r"); a = attributes(h)
ql = Int(read(a["q_ref_level"])); idx2 = parse.(Int128, split(read(a["q_ref_idx2"]), ',')); Lbox = Float64(read(a["boxlength"]))
lev = read(h["level"]); N = length(lev); levs = sort(unique(lev)); lmax = levs[end]
rng = Dict(l => findfirst(==(l), lev):findlast(==(l), lev) for l in levs)
lg("prod ics ", prod_ics, ": ", N, " particles, levels ", levs)
function tt_of(q::AbstractMatrix, l::Int)
    k = ql - l; nl = 2^l; dx = Lbox / nl; n = size(q, 2); tt = Matrix{Int}(undef, 3, n)
    for ax in 1:3
        if k >= 0; Ic, r = fldmod(idx2[ax], Int128(2)^(k + 1)); f = Float64(r) / Float64(Int128(2)^(k + 1)) else Ic = idx2[ax] * Int128(2)^(-k - 1); f = 0.0 end
        for e in 1:n; tt[ax, e] = Int(mod(Ic + round(Int, q[ax, e] / dx - 0.5 + f), nl)); end
    end
    return tt
end
qd = h["qrel"]; xd = h["xrel"]
# ---- sample indices
samp = Dict{Int,Vector{Int}}()
for l in levs
    r = rng[l]; nb = min(NBLK, max(1, length(r) ÷ BS)); starts = round.(Int, range(first(r), last(r) - BS + 1; length=nb))
    samp[l] = unique(vcat([collect(s:min(s + BS - 1, last(r))) for s in starts]...))
end
Q = Dict{Int,Matrix{Float64}}(); XR = Dict{Int,Matrix{Float64}}()
t0 = time()
for l in levs
    idx = samp[l]; n = length(idx); Q[l] = Matrix{Float64}(undef, 3, n); XR[l] = Matrix{Float64}(undef, 3, n)
    p = 1
    while p <= n
        q = p; while q < n && idx[q+1] == idx[q] + 1 && q - p < BS - 1; q += 1; end
        Q[l][:, p:q] = qd[:, idx[p]:idx[q]]; XR[l][:, p:q] = xd[:, idx[p]:idx[q]]; p = q + 1
    end
end
lg(@sprintf("read %d sample particles [%.1f s]", sum(length(v) for v in values(samp)), time() - t0))
# ---- mine at the sampled cells (x, 3 components)
Dm = Dict(l => zeros(3, length(samp[l])) for l in levs); TT = Dict(l => tt_of(Q[l], l) for l in levs)
for c in 0:2
    prev = nothing
    for l in sort(levs; rev=true)
        st = true_start(meta, l); pn = meta.lev[l].pn; nl = 2^l
        A = open_level(joinpath(xvdir, @sprintf("x_%d_L%02d", c, l)), pn; NB)
        if prev !== nothing && l <= lmax - 2
            pv, pst, ppn, pl = prev; A = fine_average(A, pv, st, pn, nl, pst, ppn, pl; NB)
        end
        tt = TT[l]
        Threads.@threads for e in 1:size(tt, 2)
            i = mod(tt[1, e] - st[1], nl); j = mod(tt[2, e] - st[2], nl); k = mod(tt[3, e] - st[3], nl)
            @inbounds Dm[l][c+1, e] = Lbox * Float64(lvget(A, i, j, k; NB))
        end
        prev = (A, st, pn, l)
    end
end
lg(@sprintf("gathered mine [%.1f s]", time() - t0))
# ---- dx statistics
qs = (0.5, 0.9, 0.99, 0.999); off0 = nothing
for l in levs
    dp = XR[l] .- Q[l]; dm = Dm[l]; ok = vec(all(isfinite.(dm); dims=1)); nbad = count(!, ok)
    dpo = dp[:, ok]; dmo = dm[:, ok]; d = dmo .- dpo; dxl = Lbox / 2.0^l
    off = vec(mean(d; dims=2)); global off0 === nothing && (global off0 = off)
    rel = off .- off0
    r = sqrt(mean(abs2, d)) / sqrt(mean(abs2, dpo)); r0 = sqrt(mean(abs2, d .- off)) / sqrt(mean(abs2, dpo))
    aa = sort(vec(sqrt.(sum(abs2, d .- off; dims=1)))) ./ dxl; qv = [aa[clamp(ceil(Int, q * length(aa)), 1, length(aa))] for q in qs]
    lg(@sprintf("level %2d: %8d sampled (%d NaN) | dx: rms diff/rms %.2e (offset removed %.2e), offset (%.2e %.2e %.2e) Mpc/h, rel. to coarsest = %.3f cells | |dx-off| q50/90/99/99.9 %% in cells: %s",
                l, length(aa), nbad, r, r0, off..., sqrt(sum(abs2, rel)) / dxl, join([@sprintf("%.1e", x) for x in qv], " ")))
end
# ---- plane spectra / sigma(R)
function plane(l)
    r = rng[l]; zf(e) = tt_of(qd[:, e:e], l)[3, 1]
    mid = (first(r) + last(r)) ÷ 2; z0 = zf(mid)
    lo = first(r); hi = mid; while lo < hi; m = (lo + hi) ÷ 2; zf(m) < z0 ? (lo = m + 1) : (hi = m); end; a0 = lo
    lo = mid; hi = last(r); while lo < hi; m = (lo + hi + 1) ÷ 2; zf(m) > z0 ? (hi = m - 1) : (lo = m); end; a1 = lo
    return a0:a1, z0
end
function spec2(f1, f2, W)     # binned 2-D power of f1 and f2, 6 log bins
    P1 = abs2.(fft(f1)); P2 = abs2.(fft(f2)); k = [sqrt(min(i - 1, W - i + 1)^2 + min(j - 1, W - j + 1)^2) for i in 1:W, j in 1:W]
    edges = [1.0, 2, 4, 8, 16, 32, W / 2 + 1]; res = Float64[]
    for b in 1:length(edges)-1
        m = (k .>= edges[b]) .& (k .< edges[b+1]); push!(res, sum(P2[m]) / sum(P1[m]))
    end
    return res
end
for l in levs
    l >= 23 || continue
    pr, z0 = plane(l); n = length(pr); n > 200000 && (pr = pr[1:200000]; n = length(pr))
    q = qd[:, pr]; xr = xd[:, pr]; tt = TT_ = tt_of(q, l); dp = xr .- q
    st = true_start(meta, l); pn = meta.lev[l].pn; nl = 2^l
    i0 = minimum(tt[1, :]); i1 = maximum(tt[1, :]); j0 = minimum(tt[2, :]); j1 = maximum(tt[2, :])
    nxp = i1 - i0 + 1; nyp = j1 - j0 + 1; nxp * nyp > 4e7 && continue
    Gp = fill(NaN, 2, nyp, nxp); Gm = fill(NaN, 2, nyp, nxp); Cnt = falses(nyp, nxp)
    # mine along the plane (component 0 and 1 of x)
    A = [open_level(joinpath(xvdir, @sprintf("x_%d_L%02d", c, l)), pn; NB) for c in 0:1]
    for e in 1:n
        ii = tt[1, e] - i0 + 1; jj = tt[2, e] - j0 + 1; Cnt[jj, ii] = true
        Gp[1, jj, ii] = dp[1, e]; Gp[2, jj, ii] = dp[2, e]
        i = mod(tt[1, e] - st[1], nl); j = mod(tt[2, e] - st[2], nl); k = mod(z0 - st[3], nl)
        for c in 1:2; Gm[c, jj, ii] = Lbox * Float64(lvget(A[c], i, j, k; NB)); end
    end
    # largest centred complete square window
    cx = (nxp + 1) ÷ 2; cy = (nyp + 1) ÷ 2; W = 256
    function complete(W); x0 = cx - W ÷ 2; y0 = cy - W ÷ 2; (x0 >= 1 && y0 >= 1 && x0 + W - 1 <= nxp && y0 + W - 1 <= nyp) && all(Cnt[y0:y0+W-1, x0:x0+W-1]); end
    while W >= 16 && !complete(W); W ÷= 2; end
    if W < 16; lg(@sprintf("level %2d plane z=%d: no complete window (plane %d x %d, %d cells)", l, z0, nxp, nyp, n)); continue; end
    x0 = cx - W ÷ 2; y0 = cy - W ÷ 2; dxl = Lbox / 2.0^l
    f1 = Gp[1, y0:y0+W-1, x0:x0+W-1] ./ dxl; f2 = Gm[1, y0:y0+W-1, x0:x0+W-1] ./ dxl
    f1 .-= mean(f1); f2 .-= mean(f2)
    pk = spec2(f1, f2, W)
    # partial divergence sigma(R): d_x dx_x + d_y dx_y (cells), top-hat over R cells
    function sigR(G, R)
        gx = G[1, y0:y0+W-1, x0:x0+W-1] ./ dxl; gy = G[2, y0:y0+W-1, x0:x0+W-1] ./ dxl
        dv = zeros(W - 2, W - 2); for jj in 2:W-1, ii in 2:W-1; dv[jj-1, ii-1] = (gx[jj, ii+1] - gx[jj, ii-1] + gy[jj+1, ii] - gy[jj-1, ii]) / 2; end
        m = W - 2 - R + 1; s = Float64[]; for jj in 1:R:m, ii in 1:R:m; push!(s, mean(@view dv[jj:jj+R-1, ii:ii+R-1])); end
        return std(s)
    end
    sg = [sigR(Gm, R) / sigR(Gp, R) for R in (2, 4, 8)]
    lg(@sprintf("level %2d plane z=%d window %d^2: P2(k) mine/prod in k bins [1,2,4,8,16,32,W/2): %s | sigma(R) mine/prod R=2,4,8 cells: %s", l, z0, W, join([@sprintf("%.4f", x) for x in pk], " "), join([@sprintf("%.4f", x) for x in sg], " ")))
end
lg("===== GATE DONE =====")
