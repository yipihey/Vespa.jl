# ic-l29: per-tier comparison of two IC exports with identical particle sets (dense vs block-local).  usage: julia -t 8 --project=../p10 ic_tier_compare.jl <run_old.toml> <run_new.toml> <mask cells.h5> [out.txt]
# (a) per tier: rms(dx_new - dx_old)/rms(dx_old) and the same for p; (b) P(k) ratio and r(k) of div(dx) on the tier's own lattice (largest fully populated cube around the tier centre, Hann);
# (c) CIC density P(k)/r(k) on the level-24 grid of validate.jl, with all particles, with t0-t5 only and with t0-t4 only.
using ZoomLPT, TOML, HDF5, FFTW, Statistics, Printf
const ZL = ZoomLPT; cA = TOML.parsefile(ARGS[1]); cB = TOML.parsefile(ARGS[2]); out = length(ARGS) >= 4 ? open(ARGS[4], "w") : devnull
lg(args...) = (s = string(args...); println(s); println(out, s); flush(out))
A = ZL.read_deep_zoom_ics(cA["ics"]); B = ZL.read_deep_zoom_ics(cB["ics"]); L = 16384.0
tier = h5open(h -> Int.(read(h["tier"])), cA["tiers"]); rms(x) = sqrt(mean(abs2, x))
dA = A.xrel .- A.q; dB = B.xrel .- B.q; X = A.q .+ A.q_c
lg("tier  level  particles | dx rel diff | p rel diff | cube side | div(dx): P_new/P_old , r(k) in k bands [kN/16-kN/8) [kN/8-kN/4) [kN/4-kN/2) (kN = lattice Nyquist)")
for t in sort(unique(tier))
    id = findall(==(t), tier); lv = sort(unique(A.level[id])); l = lv[argmax([count(==(x), A.level[id]) for x in lv])]; dxl = L / 2.0^l
    rdx = rms(dB[:, id] .- dA[:, id]) / rms(dA[:, id]); rp = rms(B.prel[:, id] .- A.prel[:, id]) / rms(A.prel[:, id])
    idl = id[A.level[id] .== l]; ijk = floor.(Int, X[:, idl] ./ dxl); lo = vec(minimum(ijk; dims=2)); hi = vec(maximum(ijk; dims=2)); nb = Tuple(hi .- lo .+ 1)
    occ = zeros(Int32, nb); idx = Array{Int32,1}(undef, length(idl))
    for e in 1:length(idl); occ[ijk[1, e]-lo[1]+1, ijk[2, e]-lo[2]+1, ijk[3, e]-lo[3]+1] += 1; end
    C = zeros(Int32, nb .+ 1); C[2:end, 2:end, 2:end] = cumsum(cumsum(cumsum(occ; dims=1); dims=2); dims=3)
    vol(a, b) = (s = 0; for (i, j, k, sg) in ((b[1], b[2], b[3], 1), (a[1] - 1, b[2], b[3], -1), (b[1], a[2] - 1, b[3], -1), (b[1], b[2], a[3] - 1, -1), (a[1] - 1, a[2] - 1, b[3], 1), (a[1] - 1, b[2], a[3] - 1, 1), (b[1], a[2] - 1, a[3] - 1, 1), (a[1] - 1, a[2] - 1, a[3] - 1, -1)); s += sg * C[i+1, j+1, k+1]; end; s)
    cen = round.(Int, vec(mean(ijk; dims=2))) .- lo .+ 1; best = 0
    for hw in 64:-1:4; a = cen .- hw; b = cen .+ hw .- 1; (all(a .>= 1) && all(b .<= nb)) || continue; vol(a, b) == (2hw)^3 && (best = hw; break); end
    if best == 0; lg(@sprintf("t%d  L%d  %9d | dx %.2e | p %.2e | no populated cube found around the centre", t, l, length(id), rdx, rp)); continue; end
    n = 2best; a = cen .- best; ia = zeros(Int, n, n, n); sel = Dict{Tuple{Int,Int,Int},Int}(); for e in 1:length(idl); sel[(ijk[1, e] - lo[1] + 1, ijk[2, e] - lo[2] + 1, ijk[3, e] - lo[3] + 1)] = e; end
    fa = [zeros(n, n, n) for _ in 1:3]; fb = [zeros(n, n, n) for _ in 1:3]
    for i in 1:n, j in 1:n, k in 1:n; e = sel[(a[1] + i - 1, a[2] + j - 1, a[3] + k - 1)]; g = idl[e]; for c in 1:3; fa[c][i, j, k] = dA[c, g]; fb[c][i, j, k] = dB[c, g]; end; end
    han = [sin(π * (i - 0.5) / n)^2 for i in 1:n]; W = han .* reshape(han, 1, :) .* reshape(han, 1, 1, :); mm = [i <= n ÷ 2 ? i : i - n for i in 0:n-1]; k1 = 2π .* mm ./ (n * dxl); kN = π / dxl
    function dv(f); F = [fft(x .* W) for x in f]; [im * (k1[i] * F[1][i, j, k] + k1[j] * F[2][i, j, k] + k1[k] * F[3][i, j, k]) for i in 1:n, j in 1:n, k in 1:n]; end
    Da = dv(fa); Db = dv(fb); kk = [sqrt(k1[i]^2 + k1[j]^2 + k1[k]^2) for i in 1:n, j in 1:n, k in 1:n]
    bands = ((kN / 16, kN / 8), (kN / 8, kN / 4), (kN / 4, kN / 2)); pr = String[]
    for (lo_, hi_) in bands; m = (kk .>= lo_) .& (kk .< hi_); pa = sum(abs2, Da[m]); pb = sum(abs2, Db[m]); pc = real(sum(Da[m] .* conj.(Db[m]))); push!(pr, @sprintf("%.3f,%.3f", pb / pa, pc / sqrt(pa * pb))); end
    lg(@sprintf("t%d  L%d  %9d | dx %.2e | p %.2e | %d^3 | %s", t, l, length(id), rdx, rp, n, join(pr, "  ")))
end
# (c) CIC estimator (as validate.jl) with particle subsets
dm = L / 2.0^24; cells = h5open(h -> Int.(read(h["cells"])), ARGS[3]); lo = vec(minimum(cells; dims=2)) .- 8; hi = vec(maximum(cells; dims=2)) .+ 8; N = maximum(hi .- lo .+ 1); nn = (N, N, N)
function cic(ic, mask)
    Xa = ic.x_c0 .+ ic.xrel; ρ = zeros(nn...); org = lo .* dm
    for e in findall(mask)
        g = ntuple(a -> (Xa[a, e] - org[a]) / dm - 0.5, 3); i0 = ntuple(a -> floor(Int, g[a]), 3); f = ntuple(a -> g[a] - i0[a], 3)
        all(a -> 1 <= i0[a] && i0[a] + 1 <= nn[a], 1:3) || continue
        for dz in 0:1, dy in 0:1, dx in 0:1; w = (dx == 0 ? 1 - f[1] : f[1]) * (dy == 0 ? 1 - f[2] : f[2]) * (dz == 0 ? 1 - f[3] : f[3]); ρ[i0[1]+dx, i0[2]+dy, i0[3]+dz] += w * ic.V[e]; end
    end; ρ ./ dm^3
end
han = [sin(π * (i - 0.5) / N)^2 for i in 1:N]; Wg = han .* reshape(han, 1, :) .* reshape(han, 1, 1, :); kf = 2π / (N * dm); knyq = π / dm; fx(i) = i - 1 > N ÷ 2 ? i - 1 - N : i - 1
nbn = 12; edges = exp.(range(log(2kf), log(0.9knyq); length=nbn + 1))
function pk(FA, FB)
    pa = zeros(nbn); pb = zeros(nbn); pc = zeros(nbn)
    for k3 in 1:N, k2 in 1:N, k1 in 1:size(FA, 1)
        kk = kf * sqrt(fx(k1)^2 + fx(k2)^2 + fx(k3)^2); (kk >= edges[1] && kk < edges[end]) || continue; j = clamp(searchsortedlast(edges, kk), 1, nbn)
        pa[j] += abs2(FA[k1, k2, k3]); pb[j] += abs2(FB[k1, k2, k3]); pc[j] += real(FA[k1, k2, k3] * conj(FB[k1, k2, k3]))
    end; (pb ./ pa, pc ./ sqrt.(pa .* pb))
end
for (nm, mask) in (("all tiers", trues(length(tier))), ("t0-t5 only", tier .<= 5), ("t0-t4 only", tier .<= 4), ("t0-t2 only", tier .<= 2))
    ρA = cic(A, mask); ρB = cic(B, mask); dA_ = ρA ./ mean(ρA) .- 1; dB_ = ρB ./ mean(ρB) .- 1; (rat, rr) = pk(rfft(dA_ .* Wg), rfft(dB_ .* Wg))
    lg("CIC density, ", nm, ":  k[h/Mpc]=", join([@sprintf("%.0f", sqrt(edges[j] * edges[j+1])) for j in 1:nbn], " "))
    lg("   P_new/P_old = ", join([@sprintf("%.2f", x) for x in rat], " ")); lg("   r(k)        = ", join([@sprintf("%.2f", x) for x in rr], " "))
end
close(out)
