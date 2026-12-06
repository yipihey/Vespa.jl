# Covered-cell study (step 1b): tier particles whose level-l cell is covered by the level-(l+1) MUSIC box vs not.
#   julia -t 16 --project=lib/ZoomLPT/scripts/p10 ics_covered.jl <dense ics.h5> <new ics.h5> <meta dir (noise dump)> <mask cells.h5> [out.txt]
# prints per level: particles, fraction covered by the (l+1) box and by the (l+1),(l+2),.. chain (depth >= 1,2,3); dx statistics of new-vs-dense
# split covered/uncovered (rms diff / rms dense, regression gain of new on dense, rigid mean offset); density P(k) ratio new/dense (level-24 CIC grid of ic_validate.jl)
# with the NEW displacements applied to all / only the covered / only the uncovered particles (the rest keep the dense positions).
using ZoomLPT, HDF5, FFTW, Statistics, Printf
const ZL = ZoomLPT
include(joinpath(@__DIR__, "ics_common.jl"))
out = length(ARGS) >= 5 ? open(ARGS[5], "w") : devnull
lg(args...) = (s = string(args...); println(s); println(out, s); flush(out))
denseP, newP, metaD, cellsP = ARGS[1:4]
meta = read_m2g_meta(metaD); d = dense_cells(denseP); A = ZL.read_deep_zoom_ics(denseP); B = ZL.read_deep_zoom_ics(newP)
N = d.N; lmax = d.levs[end]; L = 16384.0
depth = cover_depth(meta, d)
lg("particles ", N, "; covered = all 8 children inside the level-(l+1) Poisson interior; depth = number of consecutive finer boxes covering the cell")
lg("level | n | frac depth>=1 | >=2 | >=3 | dx new-vs-dense (covered / uncovered): rms diff/rms, gain, rigid[Mpc/h] x3")
dA = A.xrel .- A.q; dB = B.xrel .- B.q
function stat(ids)
    isempty(ids) && return "      -"
    a = dA[:, ids]; b = dB[:, ids]; ma = vec(mean(a; dims=2)); mb = vec(mean(b; dims=2)); fa = a .- ma; fb = b .- mb
    gain = sum(fa .* fb) / sum(abs2, fa); r = sqrt(mean(abs2, fb .- fa)) / sqrt(mean(abs2, fa))
    @sprintf("rms %.2e gain %.4f rigid (%+.1e %+.1e %+.1e)", r, gain, (mb .- ma)...)
end
for l in d.levs
    id = findall(==(l), d.lev); n = length(id); f(m) = count(e -> depth[e] >= m, id) / n
    cov = filter(e -> depth[e] >= 1, id); unc = filter(e -> depth[e] == 0, id)
    lg(@sprintf("L%d | %9d | %.3f | %.3f | %.3f | cov: %s | unc: %s", l, n, f(1), f(2), f(3), stat(cov), stat(unc)))
end
# ---- P(k) of the CIC density contrast on the level-24 grid over the mask bbox (as ic_validate.jl), hybrid position sets
dm = L / 2.0^24
cells = h5open(h -> Int.(read(h["cells"])), cellsP); lo = vec(minimum(cells; dims=2)) .- 8; hi = vec(maximum(cells; dims=2)) .+ 8
n3 = Tuple(hi .- lo .+ 1); Nn = maximum(n3); n3 = (Nn, Nn, Nn)
XA = A.x_c0 .+ A.xrel; XB = B.x_c0 .+ B.xrel
function cic(X, V)
    ρ = zeros(n3...); org = lo .* dm
    for e in 1:size(X, 2)
        g = ntuple(a -> (X[a, e] - org[a]) / dm - 0.5, 3); i0 = ntuple(a -> floor(Int, g[a]), 3); fr = ntuple(a -> g[a] - i0[a], 3)
        all(a -> 1 <= i0[a] && i0[a] + 1 <= n3[a], 1:3) || continue
        for dz in 0:1, dy in 0:1, dx in 0:1
            ρ[i0[1]+dx, i0[2]+dy, i0[3]+dz] += (dx == 0 ? 1 - fr[1] : fr[1]) * (dy == 0 ? 1 - fr[2] : fr[2]) * (dz == 0 ? 1 - fr[3] : fr[3]) * V[e]
        end
    end
    ρ ./ dm^3
end
hann(m) = [sin(π * (i - 0.5) / m)^2 for i in 1:m]; w = hann(Nn) .* reshape(hann(Nn), 1, :) .* reshape(hann(Nn), 1, 1, :)
kf = 2π / (Nn * dm); knyq = π / dm; fx(i) = i - 1 > Nn ÷ 2 ? i - 1 - Nn : i - 1
nb = 12; edges = exp.(range(log(2kf), log(0.9knyq); length=nb + 1))
function pk(F1, F2)
    p1 = zeros(nb); p2 = zeros(nb); pc = zeros(nb)
    for k3 in 1:Nn, k2 in 1:Nn, k1 in 1:size(F1, 1)
        kk = kf * sqrt(fx(k1)^2 + fx(k2)^2 + fx(k3)^2); (kk >= edges[1] && kk < edges[end]) || continue
        j = clamp(searchsortedlast(edges, kk), 1, nb); p1[j] += abs2(F1[k1, k2, k3]); p2[j] += abs2(F2[k1, k2, k3]); pc[j] += real(F1[k1, k2, k3] * conj(F2[k1, k2, k3]))
    end
    p1, p2, pc
end
δ(X) = (r = cic(X, A.V); r ./ mean(r) .- 1)
FA = rfft(δ(XA) .* w)
iscov = depth .>= 1
sets = (("all", trues(N)), ("covered only", iscov), ("uncovered only", .!iscov))
res = Dict{String,Any}()
for (nm, sel) in sets
    X = copy(XA); X[:, sel] .= XB[:, sel]; res[nm] = pk(FA, rfft(δ(X) .* w))
end
lg("P(k) ratio P_hybrid/P_dense (hybrid = new displacements on the subset, dense elsewhere) and r(k)")
lg(@sprintf("  %-10s %-18s %-18s %-18s", "k[h/Mpc]", "all", "covered only", "uncovered only"))
for j in 1:nb
    s = @sprintf("  %9.3e", sqrt(edges[j] * edges[j+1]))
    for (nm, _) in sets; p1, p2, pc = res[nm]; s *= @sprintf("  %.4f r=%.4f  ", p2[j] / p1[j], pc[j] / sqrt(p1[j] * p2[j])); end
    lg(s)
end
close(out)
