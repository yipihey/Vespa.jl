# quick estimate of r_tau(0.4, z_end=15) around the chosen target from the search patch (spheres clipped at the patch faces) -- layout design input only; the final r_tau comes from the MUSIC-embedded field (prepare13c stage rtau).
using HDF5, Printf, TOML, Statistics, ZoomLPT
const PP = ZoomLPT.PeakPatch
OUT = "/zpool/nvme/data/tabel_scratch/deepzoom/p13c"; tg = TOML.parsefile(joinpath(OUT, "target13c.toml")); dx = 2.0^-9; L = 1024dx
δ = h5open(f -> Float32.(f["delta"][2:1025, 2:1025, 1:1024]), "/zpool/nvme/data/tabel_scratch/deepzoom/p13b/search1024/search_patch.h5", "r")
pyr = PP.sphere_pyramid(δ); c = Float64.(tg["q_crop_hMpc"]); D = 0.07492
function sm(c, s)
    lev = 1; while lev < length(pyr) && (L / size(pyr[lev+1], 1)) <= s / 5; lev += 1; end
    A = pyr[lev]; n = size(A, 1); hc = L / n; r = ceil(Int, s / hc) + 1; ci = ntuple(d -> floor(Int, c[d] / hc), 3); tot = 0.0; cnt = 0; full = 0
    for dk in -r:r, dj in -r:r, di in -r:r
        x = (di + 0.5 - (c[1] / hc - ci[1])) * hc; y = (dj + 0.5 - (c[2] / hc - ci[2])) * hc; z = (dk + 0.5 - (c[3] / hc - ci[3])) * hc
        x * x + y * y + z * z <= s * s || continue
        full += 1; i, j, k = ci[1] + di + 1, ci[2] + dj + 1, ci[3] + dk + 1
        (1 <= i <= n && 1 <= j <= n && 1 <= k <= n) || continue; tot += A[i, j, k]; cnt += 1
    end
    (tot / cnt, cnt / full)
end
RL = tg["R_L_of_M_hMpc"]
for s in (1, 2, 3, 5, 8, 12, 16, 20, 25, 30, 35, 40, 45, 50, 60, 70, 80)
    m, f = sm(c, s * RL); @printf("r = %3d R_L = %7.1f kpc/h : mean delta(D=1) = %7.3f  y = D*mean = %.3f  (sphere inside patch: %.2f)\n", s, s * RL * 1e3, m, D * m, f)
end
