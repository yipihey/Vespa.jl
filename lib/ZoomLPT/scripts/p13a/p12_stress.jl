# P13a (d): P12 microhalo stress test.  Level-27 MUSIC delta patch (zstart = 1000, normalised to D(z=28) = 1 with the run's own dgrowth.csv), embedded in a zero-padded,
# edge-tapered cube (isolated approximation; outside tides missing).  julia --project=../p10 -t16 p12_stress.jl [level=27]
include("common.jl")
using CUDA, DelimitedFiles, LinearAlgebra
ZL = ZoomLPT
lev = length(ARGS) >= 1 ? parse(Int, ARGS[1]) : 27
P12 = "/zpool/nvme/data/tabel_scratch/deepzoom/p12/run1"; RL = 1.2e-6; Lbox = 1024.0
dg = readdlm(joinpath(P12, "dgrowth.csv"), ','; skipstart = 1)
D28 = dg[findfirst(==(28.0), dg[:, 1]), 2]; keep = dg[:, 1] .>= 20
zz = dg[keep, 1]; DD = dg[keep, 2] ./ D28
g = PP.GrowthTable(collect(-log.(1 .+ zz)), collect(log.(DD)))
say("D(z=28)/D(1000) = $D28 ; D(40) = $(PP.growth_at(g, 40.0)) (rel. to z=28)")
# geometry of the level cube (true start index), as in DeepDisp.read_deep
h5 = joinpath(P12, "music_inside/ic.hdf5")
shift = ZL.music_domain_shift(joinpath(P12, "music_inside/music.conf_log.txt"))
offs, lens = h5open(h5) do f
    ([Int64.(read(f["header/grid_off_$d"])) for d in "xyz"], [Int64.(read(f["header/grid_len_$d"])) for d in "xyz"])
end
cur = zeros(Int64, 3); st = nothing
for (ii, l) in enumerate(9:30)
    for d in 1:3; cur[d] = l == 9 ? 0 : 2 * (cur[d] + offs[d][ii]); end
    l == lev && (global st = Tuple(mod(cur[d] - shift[d] * Int64(2)^(l - 9), Int64(2)^l) for d in 1:3))
end
cell = Lbox / 2^lev
qref = h5open(f -> read_attribute(f, "q_ref"), joinpath(P12, "ics.h5"), "r")
a = h5open(f -> read(f["level_$(lpad(lev, 3, '0'))_DM_rho"]), h5, "r"); a = permutedims(a, (3, 2, 1))[5:end-4, 5:end-4, 5:end-4]
n = size(a, 1); say("level $lev cube $n^3, cell = $(cell/RL) R_L, box $(n*cell/RL) R_L, start $st")
tpos = [mod(qref[d] - st[d] * cell, Lbox) for d in 1:3]; say("target in cube: $(tpos ./ cell) cells (cube is $n)")
δ = Float32.(a .- sum(a) / length(a)) .* Float32(D28)
# edge taper (cosine over 12 % of n) and zero padding to 2n
tp = max(8, round(Int, 0.12n)); w = [sin(π / 2 * min(1.0, (min(i, n - i + 1) - 0.5) / tp))^2 for i in 1:n]
δ .*= reshape(w, :, 1, 1) .* reshape(w, 1, :, 1) .* reshape(w, 1, 1, :)
Np = 2n; pad = (Np - n) ÷ 2
δp = zeros(Float32, Np, Np, Np); δp[pad+1:pad+n, pad+1:pad+n, pad+1:pad+n] .= δ
L = Np * cell; tpos_p = tpos .+ pad * cell
say("σ(cell scale) of delta(D=1 at z=28): $(std(δ))")
tab = PP.default_table(); h = cell
radii = PP.ladder(4h, 100h; per_decade = 30)
eng = StreamFFT.Engine(Float32; budget = 30 * 2^30, host_budget = 400 * 2^30, path = :A)
t = @elapsed scan = PP.scan_peaks(δp, L, radii; growth = g, zmin = 20.0, table = tab, engine = eng, nbatch = 3)
say(@sprintf("scan %.1f s, %d candidates", t, length(scan.h)))
# traced particles of the actual collapse (z = 28, within 3 R_L of the density peak): q relative to q_c [Mpc/h]
qa = h5open(f -> read(f["q"]), joinpath(OUT, "p12_traced_z028_r3.h5"), "r"); size(qa, 1) == 3 || (qa = permutedims(qa))           # 3 x n, relative to q_c [Mpc/h]
cen = vec(mean(qa; dims = 2)); ra = sqrt.(vec(sum(abs2, qa; dims = 1)))
say(@sprintf("actual region: %d particles, centroid offset from q_c = %.1f R_L, median |q| = %.1f R_L, 90%% %.1f R_L", size(qa, 2), norm(cen) / RL, median(ra) / RL, quantile(ra, 0.9) / RL))
pyr = nothing
# linear tide at the target and at the actual-region centroid for every ladder radius: delta_R, l1>=l2>=l3, ZA first-axis collapse z (D l1 = 1), ellipsoid third-axis z_c
function tide_at(pos_p)
    println("\n  R[R_L]   cells   delta_R(D28)   l1      l2      l3     z_ZA(first axis)   z_c(3rd axis, ellipsoid)")
    for R in PP.ladder(4h, 100h; per_decade = 6)
        Q = PP._Qof(R, Np, L, 2.5, 16); st = Np ÷ Q
        Ts = [zeros(Float32, Q, Q, Q) for _ in 1:6]
        outs = [StreamFFT.Out(Ts[c]; mult = StreamFFT.Mult(:tide, a1, a2; win = R), Q = (Q, Q, Q)) for (c, (a1, a2)) in enumerate(((1, 1), (2, 2), (3, 3), (1, 2), (1, 3), (2, 3)))]
        StreamFFT.spectral_apply!(eng, δp, outs; P = (Np, Np, Np), h = h)
        i = ntuple(k -> clamp(round(Int, pos_p[k] / (st * h) ), 1, Q), 3)
        best = (0.0, (0.0, 0.0, 0.0), (1, 1, 1))
        for di in -1:1, dj in -1:1, dk in -1:1                    # best lambda1 in the 3^3 Q-cells around
            ii = (mod1(i[1] + di, Q), mod1(i[2] + dj, Q), mod1(i[3] + dk, Q))
            ev = PP.eig3sym(Ts[1][ii...], Ts[2][ii...], Ts[3][ii...], Ts[4][ii...], Ts[5][ii...], Ts[6][ii...])
            ev[1] > best[1] && (best = (ev[1], ev, ii))
        end
        ev = best[2]; ii = best[3]
        hh = PP.collapse_h(tab.lg, tab.n, Ts[1][ii...], Ts[2][ii...], Ts[3][ii...], Ts[4][ii...], Ts[5][ii...], Ts[6][ii...])
        zza = ev[1] > 0 ? PP.z_of_D(g, 1 / ev[1]) : NaN; zc = hh > 0 ? PP.z_of_D(g, 1 / hh) : NaN
        @printf("  %7.1f  %5.1f  %10.3f  %7.3f %7.3f %7.3f   %8.1f           %8.1f\n", R / RL, R / h, ev[1] + ev[2] + ev[3], ev[1], ev[2], ev[3], zza, zc)
    end
end
println("\n== linear tide at the target q_c (best lambda_1 within +-1 coarse cell) =="); tide_at(tpos_p)
println("\n== linear tide at the centroid of the actual Lagrangian region =="); tide_at(tpos_p .+ mean(qa; dims = 2)[:, 1])
for bs in (1.0, 0.84, 0.8)
    pat = PP.find_patches(scan, 28.0; growth = g, Ωm = 0.3085, barrier_scale = bs)
    println("\n== barrier_scale $bs: $(length(pat)) patches at z_end = 28 ==")
    isempty(pat.R) && continue
    d = [norm(pat.q[:, j] .- tpos_p) for j in 1:length(pat.R)]
    cen_abs = tpos_p .+ cen
    dc = [norm(pat.q[:, j] .- cen_abs) for j in 1:length(pat.R)]
    j = argmin(d); jc = argmin(dc)
    for (lab, jj) in (("nearest to q_c", j), ("nearest to actual centroid", jc), ("largest", argmax(pat.R)))
        @printf("  %-28s R_p = %.1f R_L (%.1f cells)  M = %.3g Msun/h  z_c = %.1f  nu = %.2f  |q-q_c| = %.1f R_L  |q-centroid| = %.1f R_L (%.2f R_p)  lam = %s  isolated %s\n", lab, pat.R[jj] / RL, pat.R[jj] / h, pat.M[jj], pat.zc[jj], pat.nu[jj],
                norm(pat.q[:, jj] .- tpos_p) / RL, norm(pat.q[:, jj] .- cen_abs) / RL, norm(pat.q[:, jj] .- cen_abs) / pat.R[jj], round.(pat.lam[:, jj]; digits = 2), pat.isolated[jj])
    end
    # predicted infall region for the patch nearest the actual centroid
    qc = pat.q[:, jc]; Rp = pat.R[jc]
    eng2 = StreamFFT.Engine(Float32; budget = 18 * 2^30, host_budget = 400 * 2^30)
    pr = PP.predict_infall(δp, L, qc, Rp, 28.0; growth = g, order = 2, region_factor = 3.0, engine = eng2)
    nn = pr.n; hc = pr.hcell
    sel = Set(Tuple(ci) for ci in pr.idx); hit = 0
    for m in 1:size(qa, 2)
        x = tpos_p .+ qa[:, m]; c = ntuple(k -> mod(floor(Int, x[k] / hc), nn) + 1, 3); c in sel && (hit += 1)
    end
    rp = sqrt.(vec(sum(abs2, pr.qrel; dims = 1)))
    @printf("  infall region (patch nearest centroid, R_p = %.1f R_L): %d cells = %.3g R_L^3 ; recall of actual particles %.3f ; predicted |q-qc| pct50/90 = %.1f / %.1f R_L ; actual |q - centroid| pct50/90 = %.1f / %.1f R_L\n",
            Rp / RL, pr.nsel, pr.nsel * hc^3 / RL^3, hit / size(qa, 2), quantile(rp, 0.5) / RL, quantile(rp, 0.9) / RL,
            quantile(sqrt.(vec(sum(abs2, qa .- cen; dims = 1))), 0.5) / RL, quantile(sqrt.(vec(sum(abs2, qa .- cen; dims = 1))), 0.9) / RL)
end
