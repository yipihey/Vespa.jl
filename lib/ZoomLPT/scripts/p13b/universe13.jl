# P13b task 1: the universe.  (a) descriptor / box mapping, (b) MUSIC2-deep acceptance + amplitude check of the unigrid field against CLASS, (c) non-power-of-two box audit.
#   julia -t 4 --project=lib/ZoomLPT/scripts/p10 universe13.jl
using ZoomLPT, FFTW, HDF5, Printf, Statistics, DelimitedFiles
const ZL = ZoomLPT
include(joinpath(@__DIR__, "common13.jl"))
FFTW.set_num_threads(1)
d = MusicLib.parse_panphasia_descriptor(DESC13)
@printf("descriptor %s\n  level %d origin %s side %d -> the S%d cube at octree level %d is the BOX of %.1f h^-1Mpc; MUSIC level l <-> PANPHASIA level %d + l (levelmax <= %d for PANPHASIA depth 50)\n", DESC13, d.level, string(d.origin), d.side, d.side, d.level, BOX13, d.level, 50 - d.level)
@printf("  L/2^l = 2^(14-l) exactly representable; level 9 root cell %.6f, level 23 %.10e, level 25 %.10e h^-1Mpc\n", BOX13 / 2^9, BOX13 / 2^23, BOX13 / 2^25)
for l in (9, 23, 25, 30); dx = BOX13 / 2.0^l; @assert dx * 2.0^l == BOX13 && Float32(dx) * 2.0f0^l == Float32(BOX13); end
wd = joinpath(P13ROOT, "test", get(ENV, "U7DIR", "u7_zt200"))
# --- amplitude: unigrid level-7 field vs CLASS(z = 200)
cdir = joinpath(P13ROOT, "class")
function readtk(path)
    z = NaN; rows = Vector{Vector{Float64}}()
    for l in eachline(path)
        startswith(l, "# Transfer") && occursin("redshift z=", l) && (z = parse(Float64, split(l, "z=")[end]))
        (isempty(strip(l)) || startswith(l, "#")) && continue
        push!(rows, parse.(Float64, split(l)))
    end
    z, reduce(hcat, rows)'
end
files = filter(f -> endswith(f, "_tk.dat"), readdir(cdir; join=true)); tk = [readtk(f) for f in files]
i200 = argmin([abs(t[1] - 200) for t in tk]); z200, T = tk[i200]; @printf("CLASS table z = %.4f, %d k nodes\n", z200, size(T, 1))
k = T[:, 1]; fb = COSMO13.Omega_b / (COSMO13.Omega_m - 0.00140378)     # Omega_b/(Omega_c+Omega_b), Omega_nu = 1.40378e-3 (MUSIC log)
dc = -T[:, 4]; db = -T[:, 3]; dtot = -T[:, 7]; dm = (1 - fb) .* dc .+ fb .* db
As = COSMO13.A_s; ns = COSMO13.nspec; kp = 0.05 / H13
PR(kk) = 2π^2 / kk^3 * As * (kk / kp)^(ns - 1)               # [ (Mpc/h)^3 ], k in h/Mpc
logi(x, y, kk) = exp(let i = clamp(searchsortedlast(x, log(kk)), 1, length(x) - 1); t = (log(kk) - x[i]) / (x[i+1] - x[i]); (1 - t) * log(abs(y[i])) + t * log(abs(y[i+1])) end)
Pc(y, kk) = PR(kk) * logi(log.(k), y, kk)^2
m = ZL.read_music_generic(joinpath(wd, "ic.hdf5"); boxlength=BOX13, fields=(:delta,)); lev = m.levels[1]; δ = lev.fields[:delta]; N = size(δ, 1)
Dm = ZL.music_dplus_start(joinpath(wd, "music.conf_log.txt"))
δk = rfft(δ); kf = 2π / BOX13
kfull = [i <= N ÷ 2 ? i : i - N for i in 0:N-1]
nb = 24; edges = exp.(range(log(kf * 0.99), log(kf * N / 2), length=nb + 1)); acc = zeros(nb); cnt = zeros(nb); kav = zeros(nb)
for iz in 1:N, iy in 1:N, ix in 1:N÷2+1
    kk = kf * sqrt((ix - 1)^2 + kfull[iy]^2 + kfull[iz]^2); kk == 0 && continue
    b = searchsortedlast(edges, kk); (1 <= b <= nb) || continue
    w = (ix == 1 || ix == N ÷ 2 + 1) ? 1.0 : 2.0
    acc[b] += w * abs2(δk[ix, iy, iz]); cnt[b] += w; kav[b] += w * kk
end
Pmeas = acc ./ cnt .* (BOX13 / N^2)^3 ./ N^0 ; kav ./= cnt         # P = |dk|^2 V / N^6 * ... : |FFT|^2 * (L/N^2)^3
@printf("MUSIC D+_start = %.8f (matter+Lambda, ZeroRadiation); measured rms delta(unigrid L7) = %.5e\n", Dm, std(δ))
println("  k [h/Mpc]    P_MUSIC/P_CLASS(d_cdm)  (d_b)   (d_m = cdm+b)  (d_tot)    modes")
out = Float64[]
for b in 1:nb
    cnt[b] < 200 && continue
    r = [Pmeas[b] / Pc(y, kav[b]) for y in (dc, db, dm, dtot)]
    @printf("  %.3e   %.4f  %.4f  %.4f  %.4f   %d\n", kav[b], r..., cnt[b]); b >= 3 && b <= 20 && push!(out, r[3], r[4], r[1])
end
rr = reshape(out, 3, :)
@printf("weighted-mean ratio (all bins): d_m %.4f  d_tot %.4f  d_cdm %.4f\n", mean(rr[1, :]), mean(rr[2, :]), mean(rr[3, :]))
