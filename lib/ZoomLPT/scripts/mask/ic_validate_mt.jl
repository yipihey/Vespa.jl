# ic-l29: DM sanity of a mask-tier IC set against the level-24 ICs of the same phases.   julia --project=../p10 ic_validate.jl <run24.toml> <runM.toml> <mask cells.h5> [out.txt]
# * mass: total volume (mass) of the particles in every coarse (level-24) cell of the mask region: new = old to round-off; per-tier particle counts and masses
# * P(k): CIC density contrast of both sets on the level-24 lattice over the mask's bounding box (Hann window); ratio P_new/P_old and cross-correlation r(k) (same phases => r ~ 1)
# * mass function: fraction of the mask-region mass above the collapse threshold in the top-hat smoothed linear density at several radii (Press-Schechter F(>nu, M)), old vs new
using ZoomLPT, TOML, HDF5, FFTW, Statistics, Printf
const ZL = ZoomLPT
cA = TOML.parsefile(ARGS[1]); cB = TOML.parsefile(ARGS[2]); out = length(ARGS) >= 4 ? open(ARGS[4], "w") : devnull
lg(args...) = (s = string(args...); println(s); println(out, s); flush(out))
STR = parse(Int, get(ENV, "IC_STRIDE", "1"))      # subsample: every STR-th particle with its volume x STR (an unbiased CIC estimate; the exact mass check is not repeated)
using Random; const KEEP = Ref{Any}(nothing)
function sub(ic); rng = MersenneTwister(11); keep = STR == 1 ? collect(1:length(ic.V)) : findall(rand(rng, length(ic.V)) .< 1 / STR); KEEP[] = keep      # RANDOM subsample (a strided one aliases with the lattice raster order)
    (; xrel=ic.xrel[:, keep], x_c0=ic.x_c0, V=ic.V[keep] .* STR, q=ic.q[:, keep], q_c=ic.q_c, keep); end
icA = sub(ZL.read_deep_zoom_ics(cA["ics"])); icB = sub(ZL.read_deep_zoom_ics(cB["ics"]))
L = 16384.0; lvl = 24; dm = L / 2.0^lvl
cells = h5open(h -> Int.(read(h["cells"])), ARGS[3]); lo = vec(minimum(cells; dims=2)) .- 8; hi = vec(maximum(cells; dims=2)) .+ 8
n = Tuple(hi .- lo .+ 1); N = maximum(n); n = (N, N, N); lg("grid ", n, " cells of ", dm * 1e3, " kpc/h; mask cells ", size(cells, 2))
absx(ic) = ic.x_c0 .+ ic.xrel
mass_in_cells(ic) = begin
    X = ic.q .+ ic.q_c   # LAGRANGIAN positions (a coarse cell's mass is exactly its volume if the tiers tile it)
    M = Dict{NTuple{3,Int},Float64}()
    for e in 1:size(X, 2)
        t = (floor(Int, X[1, e] / dm), floor(Int, X[2, e] / dm), floor(Int, X[3, e] / dm)); M[t] = get(M, t, 0.0) + ic.V[e]
    end; M
end
function cic(ic)      # threaded over particle chunks, one small grid per chunk (the serial loop over 1.4e9 particles was > 40 min)
    X = absx(ic); org = lo .* dm; nch = Threads.nthreads() * 4; ne = size(X, 2); parts = Vector{Array{Float64,3}}(undef, nch)
    Threads.@threads for ch in 1:nch
        ρ = zeros(n...)
        for e in (1 + div((ch - 1) * ne, nch)):div(ch * ne, nch)
            g = ntuple(a -> (X[a, e] - org[a]) / dm - 0.5, 3); i0 = ntuple(a -> floor(Int, g[a]), 3); f = ntuple(a -> g[a] - i0[a], 3)
            all(a -> 1 <= i0[a] && i0[a] + 1 <= n[a], 1:3) || continue
            for dz in 0:1, dy in 0:1, dx in 0:1
                w = (dx == 0 ? 1 - f[1] : f[1]) * (dy == 0 ? 1 - f[2] : f[2]) * (dz == 0 ? 1 - f[3] : f[3])
                ρ[i0[1]+dx, i0[2]+dy, i0[3]+dz] += w * ic.V[e]
            end
        end
        parts[ch] = ρ
    end
    return reduce(+, parts) ./ dm^3
end
tierA = h5open(h -> Int.(read(h["tier"])), cA["tiers"]); tierB = h5open(h -> Int.(read(h["tier"])), cB["tiers"])
for (nm, t, ic) in (("old", tierA, icA), ("new", tierB, icB))
    lg("particles per tier (", nm, "): ", join([@sprintf("t%d:%d(V %.3e)", j, count(==(j), t), sum(ic.V[(t .== j)[ic.keep]])) for j in sort(unique(t))], " "))
end
ρA = cic(icA); ρB = cic(icB); δA = ρA ./ mean(ρA) .- 1; δB = ρB ./ mean(ρB) .- 1
hann(m) = [sin(π * (i - 0.5) / m)^2 for i in 1:m]; w = hann(N) .* reshape(hann(N), 1, :) .* reshape(hann(N), 1, 1, :)
FA = rfft(δA .* w); FB = rfft(δB .* w); kf = 2π / (N * dm); knyq = π / dm
fx(i) = i - 1 > N ÷ 2 ? i - 1 - N : i - 1
nb = 12; edges = exp.(range(log(2kf), log(0.9knyq); length=nb + 1)); pa = zeros(nb); pb = zeros(nb); pc = zeros(nb); cnt = zeros(Int, nb)
for k3 in 1:N, k2 in 1:N, k1 in 1:size(FA, 1)
    kk = kf * sqrt(fx(k1)^2 + fx(k2)^2 + fx(k3)^2); (kk >= edges[1] && kk < edges[end]) || continue
    j = clamp(searchsortedlast(edges, kk), 1, nb); pa[j] += abs2(FA[k1, k2, k3]); pb[j] += abs2(FB[k1, k2, k3]); pc[j] += real(FA[k1, k2, k3] * conj(FB[k1, k2, k3])); cnt[j] += 1
end
lg("P(k) of the CIC density contrast over the mask bounding box (level-24 cell grid, Hann):   k[h/Mpc]  P_new/P_old  r(k)  modes")
for j in 1:nb; lg(@sprintf("  %9.3e  %.4f  %.4f  %d", sqrt(edges[j] * edges[j+1]), pb[j] / pa[j], pc[j] / sqrt(pa[j] * pb[j]), cnt[j])); end
# mass function: Press-Schechter-like F(>nu) with top-hat smoothed delta on the grid (periodic FFT of the windowed field); same threshold for both
dlt(R, F) = (m = zeros(size(F)); for k3 in 1:N, k2 in 1:N, k1 in 1:size(F, 1); kk = kf * sqrt(fx(k1)^2 + fx(k2)^2 + fx(k3)^2); x = kk * R; m[k1, k2, k3] = x < 1e-6 ? 1.0 : 3 * (sin(x) - x * cos(x)) / x^3; end;
             irfft(F .* m, N))
lg("top-hat smoothed density: sigma(R) and fraction of mass above 1.5 sigma(L24) (inner half box), old vs new, R in kpc/h")
inner = (N ÷ 4):(3N ÷ 4)
for Rk in (3.0, 5.0, 8.0, 12.0)
    a = dlt(Rk * 1e-3, rfft(δA)); b = dlt(Rk * 1e-3, rfft(δB)); sa = std(a[inner, inner, inner]); sb = std(b[inner, inner, inner]); th = 1.5 * sa
    lg(@sprintf("  R %5.1f  sigma old %.5e new %.5e (ratio %.4f)  F(>1.5 sigma_old) old %.4f new %.4f   corr(old,new) %.4f", Rk, sa, sb, sb / sa, mean(a[inner, inner, inner] .> th), mean(b[inner, inner, inner] .> th), cor(vec(a[inner, inner, inner]), vec(b[inner, inner, inner]))))
end
close(out)
