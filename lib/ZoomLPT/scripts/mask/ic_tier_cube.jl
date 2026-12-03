# ic-l29: per-tier comparison of two IC exports with identical particle sets (dense vs block-local).  usage: julia -t 8 --project=../p10 ic_tier_compare.jl <run_old.toml> <run_new.toml> <mask cells.h5> [out.txt]
# (a) per tier: rms(dx_new - dx_old)/rms(dx_old) and the same for p; (b) P(k) ratio and r(k) of div(dx) on the tier's own lattice (largest fully populated cube around the tier centre, Hann);
# (c) CIC density P(k)/r(k) on the level-24 grid of validate.jl, with all particles, with t0-t5 only and with t0-t4 only.
using ZoomLPT, TOML, HDF5, FFTW, Statistics, Printf, Random
const ZL = ZoomLPT; cA = TOML.parsefile(ARGS[1]); cB = TOML.parsefile(ARGS[2]); out = length(ARGS) >= 4 ? open(ARGS[4], "w") : devnull
lg(args...) = (s = string(args...); println(s); println(out, s); flush(out))
A = ZL.read_deep_zoom_ics(cA["ics"]); B = ZL.read_deep_zoom_ics(cB["ics"]); L = 16384.0
tier = h5open(h -> Int.(read(h["tier"])), cA["tiers"]); rms(x) = sqrt(mean(abs2, x))
dA = A.xrel .- A.q; dB = B.xrel .- B.q; X = A.q .+ A.q_c
lg("tier level | cube | whole-tier dx rel diff | in cube: dx rel diff, HP(k>kN/8) rms old/new/diff, div(dx) P_new/P_old,r in bands [kN/32-kN/16) [kN/16-kN/8) [kN/8-kN/4) [kN/4-kN/2)")
for t in 0:3
    id = findall(==(t), tier); l = A.level[id[1]]; dxl = L / 2.0^l; rdx = rms(dB[:, id] .- dA[:, id]) / rms(dA[:, id])
    ijk = floor.(Int, X[:, id] ./ dxl); lo = vec(minimum(ijk; dims=2)); hi = vec(maximum(ijk; dims=2)); nb = Tuple(hi .- lo .+ 1)
    occ = zeros(Int32, nb); for e in 1:length(id); occ[ijk[1, e]-lo[1]+1, ijk[2, e]-lo[2]+1, ijk[3, e]-lo[3]+1] += 1; end
    C = zeros(Int32, nb .+ 1); C[2:end, 2:end, 2:end] = cumsum(cumsum(cumsum(occ; dims=1); dims=2); dims=3)
    vol(a, b) = C[b[1]+1, b[2]+1, b[3]+1] - C[a[1], b[2]+1, b[3]+1] - C[b[1]+1, a[2], b[3]+1] - C[b[1]+1, b[2]+1, a[3]] + C[a[1], a[2], b[3]+1] + C[a[1], b[2]+1, a[3]] + C[b[1]+1, a[2], a[3]] - C[a[1], a[2], a[3]]
    best = 0; bc = [0, 0, 0]; rng = Random.MersenneTwister(1)
    for trial in 1:4000
        e = rand(rng, 1:length(id)); c = [ijk[1, e] - lo[1] + 1, ijk[2, e] - lo[2] + 1, ijk[3, e] - lo[3] + 1]
        for hw in 48:-1:max(best + 1, 6); a = c .- hw; b = c .+ hw .- 1; (all(a .>= 1) && all(b .<= nb)) || continue; if vol(a, b) == (2hw)^3; best = hw; bc = c; break; end; end
    end
    if best == 0; lg(@sprintf("t%d L%d | none | dx %.2e", t, l, rdx)); continue; end
    n = 2best; a = bc .- best; sel = Dict{Tuple{Int,Int,Int},Int}(); for e in 1:length(id); sel[(ijk[1, e] - lo[1] + 1, ijk[2, e] - lo[2] + 1, ijk[3, e] - lo[3] + 1)] = id[e]; end
    fa = [zeros(n, n, n) for _ in 1:3]; fb = [zeros(n, n, n) for _ in 1:3]
    for i in 1:n, j in 1:n, k in 1:n; g = sel[(a[1] + i - 1, a[2] + j - 1, a[3] + k - 1)]; for c in 1:3; fa[c][i, j, k] = dA[c, g]; fb[c][i, j, k] = dB[c, g]; end; end
    han = [sin(π * (i - 0.5) / n)^2 for i in 1:n]; W = han .* reshape(han, 1, :) .* reshape(han, 1, 1, :); mm = [i <= n ÷ 2 ? i : i - n for i in 0:n-1]; k1 = 2π .* mm ./ (n * dxl); kN = π / dxl
    kk = [sqrt(k1[i]^2 + k1[j]^2 + k1[k]^2) for i in 1:n, j in 1:n, k in 1:n]
    function dv(f); F = [fft(x .* W) for x in f]; [im * (k1[i] * F[1][i, j, k] + k1[j] * F[2][i, j, k] + k1[k] * F[3][i, j, k]) for i in 1:n, j in 1:n, k in 1:n]; end
    function hp(f); out = 0.0; for x in f; F = fft(x .* W); F[kk .< kN / 8] .= 0; out += sum(abs2, ifft(F)) / length(F); end; sqrt(out); end
    hpA = hp(fa); hpB = hp(fb); hpD = hp([fb[c] .- fa[c] for c in 1:3]); rcube = sqrt(sum(rms(fb[c] .- fa[c])^2 for c in 1:3) / sum(rms(fa[c])^2 for c in 1:3))
    Da = dv(fa); Db = dv(fb); bands = ((kN / 32, kN / 16), (kN / 16, kN / 8), (kN / 8, kN / 4), (kN / 4, kN / 2)); pr = String[]
    for (lo_, hi_) in bands; m = (kk .>= lo_) .& (kk .< hi_); pa = sum(abs2, Da[m]); pb = sum(abs2, Db[m]); pc = real(sum(Da[m] .* conj.(Db[m]))); push!(pr, @sprintf("%.3f,%.3f", pb / pa, pc / sqrt(pa * pb))); end
    lg(@sprintf("t%d L%d | %d^3 | tier dx %.2e | cube dx %.2e, HP rms %.2e / %.2e / diff %.2e | %s", t, l, n, rdx, rcube, hpA, hpB, hpD, join(pr, "  ")))
end
close(out)
