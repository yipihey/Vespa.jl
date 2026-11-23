# dm_core_diag.jl <gas snap.jls | B snap.h5> [center x y z in box units] : DM core diagnostics (gas_smoke.md s11).  julia --project=../p10
# prints: R200/M200, DM overdensity profile delta_DM(r) (mass-weighted, tier-0 + coarse), tier-0 particles per leaf cell by level inside 0.1/0.3 R200 (gas snapshots only).
using Serialization, Printf, HDF5, Statistics
path = ARGS[1]; isgas = endswith(path, ".jls")
if isgas
    s = deserialize(path); L = s.L; fcv = s.fc; X = [Float64.(s.px), Float64.(s.py), Float64.(s.pz)]; V = Float64.(s.V) ./ fcv; Om = s.Omega_m; h = s.h; zz = s.z
    c0 = collect(s.core.c)
else
    f = h5open(path); L = 1.5; V = read(f["V"]); xr = read(f["xrel"]); X = [Float64.(xr[a, :]) ./ L for a in 1:3]; zz = read_attribute(f, "z"); Om = 0.3084961; h = 0.6766; c0 = [0.0, 0.0, 0.0]; s = nothing
end
function shrink(c, r0, w; nmin = 200)
    r = r0
    while true
        m = (X[1] .- c[1]) .^ 2 .+ (X[2] .- c[2]) .^ 2 .+ (X[3] .- c[3]) .^ 2 .< r^2
        count(m) < nmin && return c, r
        c = [sum(w[m] .* p[m]) / sum(w[m]) for p in X]; r *= 0.9
    end
end
c, _ = shrink(c0, isgas ? 0.012 : 0.03, V)
dp = sqrt.((X[1] .- c[1]) .^ 2 .+ (X[2] .- c[2]) .^ 2 .+ (X[3] .- c[3]) .^ 2); o = sortperm(dp); dsr = dp[o]; cmm = cumsum(V[o]) ./ L^3
rr = cmm[201:end] ./ (4π / 3 .* max.(dsr[201:end], 1e-12) .^ 3); j0 = findfirst(>=(200.0), rr); bel = findfirst(<(200.0), rr[j0:end]); N200 = 200 + j0 + (bel === nothing ? length(rr) - j0 : bel - 2)
R200 = dsr[N200]; M200 = cmm[N200]; Mu = Om * 2.775366e11 * L^3 / h
@printf("z=%.3f M200m=%.3e Msun R200=%.3f ckpc/h (%.3e box) N200=%d\n", zz, M200 * Mu, R200 * L * 1000, R200, N200)
# DM overdensity profile: mass in shells (units of mean total matter density) at fixed R200 fractions, and cumulative mean inside
Vo = V[o]; cum = cumsum(Vo)
println("r/R200   r[ckpc/h]   delta_DM(shell)   delta_DM(<r)   Ntot(<r)")
for fr in (0.01, 0.02, 0.03, 0.05, 0.1, 0.2, 0.3, 0.5, 1.0)
    r2 = fr * R200; r1 = r2 / 1.26; i2 = searchsortedlast(dsr, r2); i1 = searchsortedlast(dsr, r1); i2 == 0 && continue
    sh = (cum[i2] - (i1 > 0 ? cum[i1] : 0.0)) / L^3 / (4π / 3 * (r2^3 - r1^3)); inn = cum[i2] / L^3 / (4π / 3 * r2^3)
    @printf("%.3f  %9.3f  %12.1f  %12.1f  %d\n", fr, r2 * L * 1000, sh, inn, i2)
end
if isgas
    vmin = minimum(s.V); t0 = findall(==(vmin), s.V); println("tier-0 particles total ", length(t0), "  within 0.1/0.3 R200: ", count(i -> dp[i] < 0.1 * R200, t0), " ", count(i -> dp[i] < 0.3 * R200, t0))
    cells = s.cells
    for (lab, fr) in (("r<0.1 R200", 0.1), ("r<0.3 R200", 0.3), ("r<1.0 R200", 1.0))
        println("leaf cells in ", lab, ": level  ncell  <tier0/cell>  median  frac(>4)  frac(>8)   [thr n=NREF at every level]")
        for ce in cells
            dx = ce.dx; sel = [i for i in eachindex(ce.X) if sqrt((ce.X[i] - c[1])^2 + (ce.Y[i] - c[2])^2 + (ce.Z[i] - c[3])^2) < fr * R200]
            isempty(sel) && continue
            idx = Dict{NTuple{3,Int},Int}(); for i in sel; idx[(floor(Int, ce.X[i] / dx), floor(Int, ce.Y[i] / dx), floor(Int, ce.Z[i] / dx))] = i; end
            cnt = zeros(Int, length(sel)); kk = Dict(k => n for (n, k) in enumerate(keys(idx)))
            for i in t0
                k = (floor(Int, X[1][i] / dx), floor(Int, X[2][i] / dx), floor(Int, X[3][i] / dx)); haskey(kk, k) && (cnt[kk[k]] += 1)
            end
            @printf("   L%-2d  %7d  %8.2f  %6.1f  %.3f  %.3f\n", ce.l, length(sel), mean(cnt), median(cnt), mean(cnt .> 4), mean(cnt .> 8))
        end
    end
end
