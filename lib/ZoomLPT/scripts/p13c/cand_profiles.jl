# profiles D*mean delta(<r) for the ranked candidates + nearest larger patch (diagnostic for the choice)
using HDF5, Printf, Statistics, LinearAlgebra, ZoomLPT
const PP = ZoomLPT.PeakPatch
OUT = "/zpool/nvme/data/tabel_scratch/deepzoom/p13c"; dx = 2.0^-9; L = 1024dx
δ = h5open(f -> Float32.(f["delta"][2:1025, 2:1025, 1:1024]), "/zpool/nvme/data/tabel_scratch/deepzoom/p13b/search1024/search_patch.h5", "r")
pyr = PP.sphere_pyramid(δ); D = 0.07492
function sm(c, s)
    lev = 1; while lev < length(pyr) && (L / size(pyr[lev+1], 1)) <= s / 5; lev += 1; end
    A = pyr[lev]; n = size(A, 1); hc = L / n; r = ceil(Int, s / hc) + 1; ci = ntuple(d -> floor(Int, c[d] / hc), 3); tot = 0.0; cnt = 0; full = 0
    for dk in -r:r, dj in -r:r, di in -r:r
        x = (di + 0.5 - (c[1] / hc - ci[1])) * hc; y = (dj + 0.5 - (c[2] / hc - ci[2])) * hc; z = (dk + 0.5 - (c[3] / hc - ci[3])) * hc
        x * x + y * y + z * z <= s * s || continue
        full += 1; i, j, k = ci[1] + di + 1, ci[2] + dj + 1, ci[3] + dk + 1
        (1 <= i <= n && 1 <= j <= n && 1 <= k <= n) || continue; tot += A[i, j, k]; cnt += 1
    end
    (cnt == 0 ? NaN : tot / cnt, cnt / full)
end
f = h5open(joinpath(OUT, "catalogue13c.h5"), "r")
q = read(f["q"]); R = read(f["R"]); M = read(f["M_Msun"]); zc = read(f["zc"]); nu = read(f["nu_univ"]); dl = read(f["dlarger"]); iso = read(f["isolated"]); dF = read(f["dface_cells"]); rk = read(f["ranked"]); cz = read(f["condz"])
RL = 0.0126
# all ranked candidates passing earlier cuts: recompute pool = indices with finite env (cand) ; use the top 30 ranked
println("rank idx M nu zc dlarger dface | y(r) at r/R_L = 2 3 5 8 12 16 20 25 30 40 | nearest larger patch: R, M, distance kpc")
for (r, i) in enumerate(rk[1:min(30, end)])
    ys = [D * sm(q[:, i], s * RL)[1] for s in (2, 3, 5, 8, 12, 16, 20, 25, 30, 40)]
    # nearest larger accepted patch
    d = [norm(q[:, j] - q[:, i]) for j in 1:size(q, 2)]; big = findall(j -> R[j] > R[i], 1:size(q, 2)); j = big[argmin(d[big])]
    @printf("%2d %6d %.2e %.2f %.2f dl=%.2f face=%4.0f | %s | R_a=%.1f kpc M_a=%.1e d=%.1f kpc\n", r, i, M[i], nu[i], zc[i], dl[i], dF[i], join([@sprintf("%.2f", y) for y in ys], " "), R[j] * 1e3, M[j], d[j] * 1e3)
end
