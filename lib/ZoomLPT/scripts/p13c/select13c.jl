# P13c task 1b: patch catalogue of the scan (z_end = 15, barrier_scale = 0.8), boundary masking, selection of the target, top-5 table.
#   julia -t 16 --project=lib/ZoomLPT/scripts/p10 select13c.jl
using ZoomLPT, HDF5, Printf, Statistics, LinearAlgebra, TOML, Dates
const ZL = ZoomLPT; const PP = ZL.PeakPatch
const OUT = "/zpool/nvme/data/tabel_scratch/deepzoom/p13c"
include(joinpath(@__DIR__, "..", "p13b", "common13.jl")); include(joinpath(@__DIR__, "..", "p13b", "lin13.jl"))
logio = open(joinpath(OUT, "select13c.log"), "w"); say(args...) = (s = string(args...); println(s); println(logio, s); flush(logio))
Zend = 15.0; BSCALE = 0.8; MTARGET = 1e6; Om = COSMO13.Omega_m; hh = H13
bg, lt = load_lin13(); a_s = 1 / 201.0; Dm = 0.00633891
function growth_k(k)
    lna = collect(range(log(a_s), 0.0; length = 240))
    PP.GrowthTable(lna, [log(Dm * ZL.lin_T(lt, :m, k, exp(l)) / ZL.lin_T(lt, :m, k, a_s)) for l in lna])
end
RL0 = rl_of_mass(MTARGET)
tables = Dict("allmatter_k200" => growth_k(2.5 / RL0), "allmatter_k100" => growth_k(100.0), "allmatter_k1000" => growth_k(1000.0), "lcdm" => PP.GrowthTable(Om))
# ---- universe sigma(R), cross-correlations (D = 1 units)
kt = exp.(lt.lnk[:m]); Tm = ZL.lin_T.(Ref(lt), :m, kt, a_s)
W(x) = x < 1e-3 ? 1.0 : 3 * (sin(x) - x * cos(x)) / x^3
D2(k, T) = COSMO13.A_s * (k / (0.05 / hh))^(COSMO13.nspec - 1) * T^2
function xi(R1, R2)
    s = 0.0
    for i in 1:length(kt)-1
        f1 = D2(kt[i], Tm[i]) * W(kt[i] * R1) * W(kt[i] * R2); f2 = D2(kt[i+1], Tm[i+1]) * W(kt[i+1] * R1) * W(kt[i+1] * R2)
        s += 0.5 * (f1 + f2) * log(kt[i+1] / kt[i])
    end
    s / Dm^2
end
sigU(R) = sqrt(xi(R, R))
# ---- scan
f = h5open(joinpath(OUT, "scan13c.h5"), "r")
radii = read(f["radii"]); L = read(HDF5.attributes(f)["L"]); N = Int(read(HDF5.attributes(f)["N"])); dx = read(HDF5.attributes(f)["dx"])
pos = read(f["pos"]); hs = read(f["h"]); Tt = read(f["T"]); kidx = read(f["kidx"]); sigp = read(f["sigma_patch"]); Qs = read(f["Qs"]); meantr = read(f["mean_tr"]); hthr = read(HDF5.attributes(f)["hthr"]); close(f)
nR = length(radii)
say(@sprintf("scan: %d radii %.2f..%.2f cells, %d candidates", nR, radii[1] / dx, radii[end] / dx, length(hs)))
say("sigma(R): universe vs patch rms about the patch mean (cells | R kpc/h | sigma_univ | sigma_patch):")
for r in 1:6:nR
    sp = sqrt(max(sigp[r]^2 - meantr[r]^2, 0)); say(@sprintf("   %6.1f  %7.2f  %7.3f  %7.3f  (ratio %.3f)", radii[r] / dx, radii[r] * 1e3, sigU(radii[r]), sp, sp / sigU(radii[r])))
end
# ---- boundary mask
MARG = 4.0; Rmax_c = radii[end] / dx; TGT_FACE = 2 * Rmax_c + 16
dface(p) = minimum(min(p[d] / dx, N - p[d] / dx) for d in 1:3)
keep = [i for i in eachindex(hs) if dface(pos[:, i]) >= radii[kidx[i]] / dx + MARG]
say(@sprintf("boundary mask: candidates with distance to every face >= R + %.0f cells kept: %d of %d (target further requires >= 2 R_max + 16 = %.0f cells from every face; R_max = %.1f cells)", MARG, length(keep), length(hs), TGT_FACE, Rmax_c))
mk(keep) = PP.PatchScan(Float64(L), N, radii, copy(sigp), Qs, Int.(kidx[keep]), [Tuple(pos[:, i]) for i in keep], hs[keep], [Tuple(Tt[:, i]) for i in keep], hthr, Dict{String,Float64}())
scan = mk(keep)
# ---- environment: non-wrapping sphere means from the block-averaged delta (no periodic images)
delta = h5open(f2 -> Float32.(f2["delta"][2:1025, 2:1025, 1:1024]), "/zpool/nvme/data/tabel_scratch/deepzoom/p13b/search1024/search_patch.h5", "r")
pyr = PP.sphere_pyramid(delta); delta = nothing
function sphere_mean_nw(c, s)            # c, s in h^-1 Mpc; cells outside the patch are skipped; returns (mean, covered fraction)
    lev = 1; while lev < length(pyr) && (L / size(pyr[lev+1], 1)) <= s / 5; lev += 1; end
    A = pyr[lev]; n = size(A, 1); hc = L / n; r = ceil(Int, s / hc) + 1
    ci = ntuple(d -> floor(Int, c[d] / hc), 3); tot = 0.0; cnt = 0; full = 0
    for dk in -r:r, dj in -r:r, di in -r:r
        x = (di + 0.5 - (c[1] / hc - ci[1])) * hc; y = (dj + 0.5 - (c[2] / hc - ci[2])) * hc; z = (dk + 0.5 - (c[3] / hc - ci[3])) * hc
        x * x + y * y + z * z <= s * s || continue
        full += 1; (i, j, k) = (ci[1] + di + 1, ci[2] + dj + 1, ci[3] + dk + 1)
        (1 <= i <= n && 1 <= j <= n && 1 <= k <= n) || continue
        tot += A[i, j, k]; cnt += 1
    end
    return cnt == 0 ? (NaN, 0.0) : (tot / cnt, cnt / full)
end
# ---- catalogues for each growth table
function catalogue(gname)
    g = tables[gname]
    p = PP.find_patches(scan, Zend; growth = g, Ωm = Om, excl = 1.0, pyr = nothing, barrier_scale = BSCALE)
    return p
end
pm = catalogue("allmatter_k200")
say(@sprintf("catalogue (all-matter Deff at k = %.0f h/Mpc, z_end = %g, barrier_scale %.2f): %d patches (%d rejected by exclusion), max M = %.3g Msun/h, isolated %d", 2.5 / RL0, Zend, BSCALE, length(pm), pm.nrejected, maximum(pm.M), count(pm.isolated)))
Mmsun = pm.M ./ hh
sU = [sigU(R) for R in pm.R]; nuU = pm.delta ./ sU
dF = [dface(pm.q[:, i]) for i in 1:length(pm)]
env = zeros(4, length(pm))      # env5, env20, cond-z (20 R_p), uncond-z, coverage
cz = zeros(length(pm)); uz = zeros(length(pm)); e5 = zeros(length(pm)); e20 = zeros(length(pm)); cov20 = zeros(length(pm)); ce20 = zeros(length(pm))
cand = [i for i in 1:length(pm) if dF[i] >= TGT_FACE && 1e6 / 1.5 <= Mmsun[i] <= 1e6 * 1.5]
for i in cand
    R = pm.R[i]; q = pm.q[:, i]
    e5[i], _ = sphere_mean_nw(q, 5R); e20[i], cov20[i] = sphere_mean_nw(q, 20R)
    s20 = sigU(20R); x = xi(R, 20R); sR2 = sU[i]^2
    ce20[i] = pm.delta[i] * x / sR2; cz[i] = (e20[i] - ce20[i]) / sqrt(max(s20^2 - x^2 / sR2, 1e-12)); uz[i] = e20[i] / s20
end
say(@sprintf("patches with M in [%.2g, %.2g] Msun and >= %.0f cells from every face: %d", 1e6 / 1.5, 1e6 * 1.5, TGT_FACE, length(cand)))
ch1 = [i for i in cand if 2.8 <= nuU[i] <= 3.2]; say("  and nu (universe sigma) in [2.8, 3.2]: ", length(ch1))
ch2 = [i for i in ch1 if 16 <= pm.zc[i] <= 19]; say("  and z_c in [16, 19]: ", length(ch2))
ch3 = [i for i in ch2 if pm.isolated[i] && pm.dlarger[i] >= 2.0]; say("  and isolated (no larger patch overlapping, nearest larger patch >= 2 of its radii): ", length(ch3))
ch4 = [i for i in ch3 if cov20[i] >= 0.9 && abs(cz[i]) <= 1.5]; say("  and environment typical (|conditional z of the 20 R_p mean| <= 1.5, sphere >= 90 % inside the patch): ", length(ch4))
zc_hist = [pm.zc[i] for i in ch1]; isempty(zc_hist) || say(@sprintf("  (z_c of the nu in [2.8,3.2] set: min %.2f median %.2f max %.2f)", minimum(zc_hist), median(zc_hist), maximum(zc_hist)))
pool = isempty(ch4) ? ch3 : ch4
isempty(pool) && (pool = ch2)
isempty(pool) && (pool = ch1)
score(i) = ((log(Mmsun[i]) - log(1e6)) / log(1.5))^2 + ((nuU[i] - 3) / 0.2)^2 + ((pm.zc[i] - 17.5) / 1.5)^2 + (cz[i] / 1.5)^2
ord = sort(pool; by = score)
say("\nCHOICE RULE: among isolated, typical-environment patches passing all cuts, minimise chi2 = (ln(M/1e6)/ln 1.5)^2 + ((nu-3)/0.2)^2 + ((z_c-17.5)/1.5)^2 + (cond. env z/1.5)^2")
say("TOP 5 CANDIDATES (z_end = 15, b = 0.8):")
say("  rank  idx    M[Msun]   R_p[kpc/h]  nu    z_c   delta_R(D=1)  lam1,lam2,lam3(T_R)      isolated  dlarger  env5   env20  cond-z  uncond-z  face[cells]   chi2   q[Mpc/h]")
for (r, i) in enumerate(ord[1:min(5, end)])
    say(@sprintf("  %d  %5d  %.3e  %7.2f  %5.2f  %5.2f  %7.2f   %6.2f %6.2f %6.2f   %s  %6.2f  %6.2f %6.2f  %5.2f  %5.2f  %6.0f  %6.2f  (%.5f, %.5f, %.5f)", r, i, Mmsun[i], pm.R[i] * 1e3, nuU[i], pm.zc[i], pm.delta[i], pm.lam[:, i]..., pm.isolated[i], pm.dlarger[i], e5[i], e20[i], cz[i], uz[i], dF[i], score(i), pm.q[:, i]...))
end
# ---- robustness of the chosen candidates against the growth law (z_c) and the finder variants
for (r, i) in enumerate(ord[1:min(5, end)])
    s = String[]
    for gn in ("allmatter_k100", "allmatter_k1000", "lcdm")
        p2 = catalogue(gn); d = [norm(p2.q[:, j] - pm.q[:, i]) for j in 1:length(p2)]; j = argmin(d)
        push!(s, @sprintf("%s: nearest patch at %.2f R_p, M %.2e, z_c %.2f, isolated %s", gn, d[j] / pm.R[i], p2.M[j] / hh, p2.zc[j], p2.isolated[j]))
    end
    say(@sprintf("  candidate %d: ", r), join(s, " | "))
end
isempty(ord) && error("no candidate")
# ---- write catalogue + chosen target
h5open(joinpath(OUT, "catalogue13c.h5"), "w") do ff
    ff["q"] = pm.q; ff["R"] = pm.R; ff["M_Msun"] = Mmsun; ff["zc"] = pm.zc; ff["nu_univ"] = nuU; ff["delta"] = pm.delta; ff["lam"] = pm.lam; ff["evec"] = pm.evec; ff["isolated"] = UInt8.(pm.isolated); ff["dlarger"] = pm.dlarger; ff["dface_cells"] = dF
    ff["env5"] = e5; ff["env20"] = e20; ff["condz"] = cz; ff["uncondz"] = uz; ff["ranked"] = ord
end
i = ord[1]
function ladder_dex(R); R; end
# lattice position (true box frame): origin_idx + (cell index) at level 23; the crop starts at patch cell (2,2,1)
org = h5open(f3 -> Int64.(read(HDF5.attributes(f3)["origin_idx"])), "/zpool/nvme/data/tabel_scratch/deepzoom/p13b/search1024/search_patch.h5", "r")
q_loc = pm.q[:, i]                                           # h^-1 Mpc from the crop corner
cell_f = q_loc ./ dx                                         # continuous cell coordinate in the crop (cell n covers [n, n+1))
crop0 = org .+ Int64[1, 1, 0]                                # true lattice index of crop cell (0,0,0) at level 23
q_true = (Float64.(crop0) .+ cell_f) .* dx                   # h^-1 Mpc, true box frame
say(@sprintf("\nCHOSEN: candidate index %d, M = %.3e Msun, R_p = %.3f kpc/h, nu = %.2f, z_c = %.2f; q (crop frame) = %s Mpc/h; true box frame q = %s Mpc/h; lattice (level 23) = %s", i, Mmsun[i], pm.R[i] * 1e3, nuU[i], pm.zc[i], string(round.(q_loc, digits = 6)), string(round.(q_true, digits = 6)), string(round.(Float64.(crop0) .+ cell_f, digits = 2))))
open(joinpath(OUT, "target13c.toml"), "w") do io
    TOML.print(io, Dict("rule" => "chi2 minimum among isolated typical-environment patches (see select13c.log)", "idx" => i, "M_Msun" => Mmsun[i], "R_p_hMpc" => pm.R[i], "R_L_hMpc" => rl_of_mass(1e6), "R_L_of_M_hMpc" => rl_of_mass(Mmsun[i]),
                         "nu_sigma" => nuU[i], "z_c" => pm.zc[i], "delta_R_D1" => pm.delta[i], "lam" => pm.lam[:, i], "evec" => vec(pm.evec[:, :, i]), "env5" => e5[i], "env20" => e20[i], "condz" => cz[i], "uncondz" => uz[i],
                         "q_crop_hMpc" => q_loc, "q_hMpc" => q_true, "crop_origin_idx_level23" => crop0, "dface_cells" => dF[i], "dlarger" => pm.dlarger[i], "isolated" => pm.isolated[i], "zend" => Zend, "barrier_scale" => BSCALE))
end
