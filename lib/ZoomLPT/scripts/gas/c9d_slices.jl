# c9d_slices.jl  <snap.jls> <out.h5>  -- sample AMR leaf-cell dump (run_gas.jl write_snapshot) onto uniform slice images through the densest cell,
# three orthogonal planes x three zoom widths, + halo / clump numbers.  Plotting: c9d_plot.py.  CPU only.
using Serialization, HDF5, Printf, LinearAlgebra, Statistics
snap = deserialize(ARGS[1]); outh5 = ARGS[2]
L = snap.L; Mpc2kpc = 1000.0; box_kpch = L * Mpc2kpc            # comoving kpc/h per box unit
cells = snap.cells; cp = collect(snap.cpeak)
npx = 400; widths = parse.(Float64, split(get(ENV, "WIDTHS", "20,2,0.2"), ","))   # kpc/h comoving
# ---- DM halo centre and M200m (FIXED: c9d first version centred on the densest GAS cell, which sits ~90 ckpc/h from the DM halo among coarse-tier particles,
# and gave a spurious 1.3e6 Msun).  Now the P16 finder (run16.jl halo_track / analyze16.py): shrinking sphere (0.9, nmin 200) started at the tier-0 core
# centre snap.core.c, particle weights w = V/fc (every tier, "DM carries all matter", rho_bar_m comoving), first outward crossing of 200 rho_bar_m.
# The gas dump only covers SNAPR around the gas peak, so gas inside R200 of the DM halo is not available; the DM-only (V/fc) mass already carries the baryons.
px, py, pz, Vp = Float64.(snap.px), Float64.(snap.py), Float64.(snap.pz), Float64.(snap.V)
Vall = Vp ./ snap.fc; Vmin = minimum(Vp)
function shrink(c, r0, w; nmin = 200)
    r = r0
    while true
        m = (px .- c[1]) .^ 2 .+ (py .- c[2]) .^ 2 .+ (pz .- c[3]) .^ 2 .< r^2
        count(m) < nmin && return c, r
        c = [sum(w[m] .* p[m]) / sum(w[m]) for p in (px, py, pz)]; r *= 0.9
    end
end
cdm, rsh = shrink(collect(snap.core.c), 0.012, Vall)
dp = sqrt.((px .- cdm[1]) .^ 2 .+ (py .- cdm[2]) .^ 2 .+ (pz .- cdm[3]) .^ 2); o = sortperm(dp); dsr = dp[o]; cmm = cumsum(Vall[o]) ./ L^3
rho_enc = cmm ./ (4π / 3 .* max.(dsr, 1e-12) .^ 3); rr = rho_enc[201:end]; j0 = findfirst(>=(200.0), rr)
R200 = NaN; M200 = NaN; N200 = 0
if j0 !== nothing
    bel = findfirst(<(200.0), rr[j0:end]); N200 = 200 + j0 + (bel === nothing ? length(rr) - j0 : bel - 2); R200 = dsr[N200]; M200 = cmm[N200]
end
Mu = snap.Omega_m * 2.775366e11 * L^3                           # Msun/h per unit of mean-matter box mass
M200_h = M200 * Mu; M200_phys = M200_h / snap.h; R200_ckpch = R200 * box_kpch
ncoarse = isnan(R200) ? -1 : count((Vp .> 1.5 * Vmin) .& (dp .< R200))
@printf("DM centre %s (shrink r %.2e; |centre - tier-0 core| %.2e, |gas peak - DM centre| = %.1f ckpc/h), M200m = %.3e Msun/h = %.3e Msun, N200 = %d, R200 = %.4f ckpc/h (%.4f pkpc), coarse(non-tier-0) in R200: %d\n",
        cdm, rsh, norm(cdm .- collect(snap.core.c)), norm(cdm .- cp) * box_kpch, M200_h, M200_phys, N200, R200_ckpch, R200_ckpch / snap.h / (1 + snap.z), ncoarse)
hasproperty(snap, :contam) && @printf("TIER-0 REGION (centre %s, R = %.1f ckpc/h): the dump / peak / clump below are IN the region; dense gas OUTSIDE it: n_H,max = %.3e cm^-3 at (%.4f %.4f %.4f)%s\n",
        snap.region.center, snap.region.radius * box_kpch, snap.contam.nH, snap.contam.c..., snap.contam.nH > 1e3 && snap.contam.nH > 0.1 * snap.nHmax ? "  ** CONTAMINATION WARNING **" : "")
@printf("DM core (run-time diagnostic): rho10 = %.1f  r10 = %.3e\n", snap.core.ρ10, snap.core.r10)
# gas mass in code units: rho_code * dx^3 with rho_code = fb * rho/mean_b (mean total density = 1)
gx = vcat((c.X for c in cells)...); gy = vcat((c.Y for c in cells)...); gz = vcat((c.Z for c in cells)...)
gdx = vcat((fill(c.dx, length(c.X)) for c in cells)...); grho = vcat((Float64.(c.rho) for c in cells)...); gT = vcat((Float64.(c.T) for c in cells)...)
gh2 = vcat((Float64.(c.xH2) for c in cells)...); glev = vcat((fill(c.l, length(c.X)) for c in cells)...)
gm = snap.fb .* grho .* gdx .^ 3
# ---- clump: connected rho > 0.1 rho_max (A) and connected n_H > 1e3 (B) containing the peak ----
nH = snap.nHm .* grho; ipk = argmax(grho)
function component(sel)
    idx = findall(sel); isempty(idx) && return Int[]
    h = maximum(gdx[idx]); key(i, j, k) = (i, j, k); bucket = Dict{NTuple{3,Int},Vector{Int}}()
    for n in idx; push!(get!(bucket, (floor(Int, gx[n] / h), floor(Int, gy[n] / h), floor(Int, gz[n] / h)), Int[]), n); end
    seen = Set{Int}([ipk]); stack = [ipk]
    while !isempty(stack)
        n = pop!(stack); b = (floor(Int, gx[n] / h), floor(Int, gy[n] / h), floor(Int, gz[n] / h))
        for di in -1:1, dj in -1:1, dk in -1:1
            for m in get(bucket, (b[1] + di, b[2] + dj, b[3] + dk), Int[])
                m in seen && continue
                t = 1.0001 * (gdx[n] + gdx[m]) / 2
                (abs(gx[n] - gx[m]) <= t && abs(gy[n] - gy[m]) <= t && abs(gz[n] - gz[m]) <= t) && (push!(seen, m); push!(stack, m))
            end
        end
    end
    return collect(seen)
end
kB = 1.380649e-16; mH = 1.6735e-24; G = 6.674e-8; Msun = 1.989e33; XH = 0.76
function clumpstats(sel, name; rho_edge_over_max = 0.1)
    cn = component(sel); isempty(cn) && return nothing
    m = gm[cn]; Mc = sum(m) * Mu / snap.h                            # Msun
    cen = [sum(m .* g[cn]) / sum(m) for g in (gx, gy, gz)]
    Tw = sum(m .* gT[cn]) / sum(m); nHw = sum(m .* nH[cn]) / sum(m); h2w = sum(m .* gh2[cn]) / sum(m)
    cs = sqrt(kB * Tw / (1.22 * mH))                                # isothermal sound speed [cm/s]
    rho_mean = nHw * mH / XH; rho_edge = rafter = rho_edge_over_max * maximum(grho) * snap.nHm * mH / XH
    MJ = (π^2.5 / 6) * cs^3 / (G^1.5 * sqrt(rho_mean)) / Msun       # Jeans mass at mean clump density
    MBE = 1.18 * cs^3 / (G^1.5 * sqrt(rho_edge)) / Msun               # Bonnor-Ebert mass for external density = edge density
    off = (cen .- cdm) .* box_kpch
    @printf("CLUMP %s: %d cells, M_gas = %.3e Msun, <T>_m = %.1f K, <n_H>_m = %.3e, <xH2>_m = %.2e, M_J = %.3e Msun, M_BE = %.3e Msun, centroid offset from DM centre = %.5f ckpc/h = %.4f R200 (peak: %.5f ckpc/h)\n",
            name, length(cn), Mc, Tw, nHw, h2w, MJ, MBE, norm(off), norm(off) / R200_ckpch, norm([cp[i] - cdm[i] for i in 1:3]) * box_kpch)
    return (; n = length(cn), Mc, Tw, nHw, h2w, MJ, MBE, off = norm(off), offR200 = norm(off) / R200_ckpch, cen)
end
cA = clumpstats(grho .> 0.1 * maximum(grho), "A (rho>0.1 rho_max)"); cB = clumpstats(nH .> 1e3, "B (n_H>1e3 contour)")
cC = clumpstats((grho .> 0.1 * maximum(grho)) .& (nH .> 1e3), "A&B")
# ---- slices ----
nlev = maximum(glev) + 1
keyf(i, j, k) = Int64(i) + (Int64(j) << 21) + (Int64(k) << 42)
tabs = Dict{Int,Dict{Int64,Int}}()
for c in cells
    d = Dict{Int64,Int}(); off = findfirst(==(c.l), glev)
    for n in eachindex(c.X); d[keyf(floor(Int, c.X[n] / c.dx), floor(Int, c.Y[n] / c.dx), floor(Int, c.Z[n] / c.dx))] = off + n - 1; end
    tabs[c.l] = d
end
levs = sort(collect(keys(tabs)); rev = true); dxs = Dict(c.l => c.dx for c in cells)
planes = ((2, 3, 1), (1, 3, 2), (1, 2, 3))                      # (horizontal axis, vertical axis, normal axis): x-slice shows (y,z), y-slice (x,z), z-slice (x,y)
planes = ((2, 3, 1), (1, 3, 2), (1, 2, 3))
fields = (("nH", nH), ("T", gT), ("xH2", gh2), ("xHD", vcat((Float64.(c.xHD) for c in cells)...)))
if hasproperty(cells[1], :vx)           # |v_gas| [km/s] in the run's frame (code velocity v~ = a v/(100 L)); baryon-frame runs: relative to the gas bulk, else to the table frame (incl. the stream)
    kms = 100 * L / (1 / (1 + snap.z))
    fields = (fields..., ("vmag", vcat((kms .* sqrt.(Float64.(c.vx) .^ 2 .+ Float64.(c.vy) .^ 2 .+ Float64.(c.vz) .^ 2) for c in cells)...)))
end
h5open(outh5, "w") do f
    for (zi, w) in enumerate(widths), (pi_, (ax1, ax2, axn)) in enumerate(planes)
        half = w / 2 / box_kpch; us = range(-half, half, length = npx + 1); us = (us[1:end-1] .+ us[2:end]) ./ 2
        idxim = zeros(Int, npx, npx)                            # image[row = vertical, col = horizontal]
        for r in 1:npx, c in 1:npx
            p = copy(cp); p[ax1] += us[c]; p[ax2] += us[r]
            for l in levs
                dx = dxs[l]; n = get(tabs[l], keyf(floor(Int, p[1] / dx), floor(Int, p[2] / dx), floor(Int, p[3] / dx)), 0)
                n != 0 && (idxim[r, c] = n; break)
            end
        end
        for (nm, arr) in fields; img = [i == 0 ? NaN : Float32(arr[i]) for i in idxim]; f["z$(zi)/p$(pi_)/$(nm)"] = img; end
        f["z$(zi)/p$(pi_)/level"] = [i == 0 ? -1 : glev[i] for i in idxim]
        @printf("zoom %.1f plane %d: %.1f%% covered, finest level %d\n", w, pi_, 100 * count(!=(0), idxim) / length(idxim), maximum(glev[idxim[idxim .!= 0]]; init = -1))
    end
    a = attributes(f)
    a["z"] = snap.z; a["nHmax"] = snap.nHmax; a["M200_msun"] = M200_phys; a["M200_msun_h"] = M200_h; a["R200_ckpch"] = R200_ckpch; a["R200_pkpc"] = R200_ckpch / snap.h / (1 + snap.z)
    a["dm_centre_offset_kpch"] = collect((cdm .- cp) .* box_kpch); a["vbc"] = collect(snap.vbc_kms); a["widths_kpch"] = widths; a["vbc_now"] = snap.vbc_now; a["step"] = snap.step
    a["planes"] = [collect(p) for p in planes] |> x -> reduce(hcat, x)
    for (nm, c) in (("A", cA), ("B", cB), ("C", cC)); c === nothing && continue; a["clump$(nm)"] = Float64[c.Mc, c.Tw, c.nHw, c.h2w, c.MJ, c.MBE, c.off, c.offR200, c.n]; end
    a["T_peak"] = Float64(gT[ipk]); a["xH2_peak"] = Float64(gh2[ipk]); a["dx_peak_kpch"] = gdx[ipk] * box_kpch; a["dx_levels_kpch"] = [dxs[l] * box_kpch for l in sort(collect(keys(dxs)))]; a["levels"] = sort(collect(keys(dxs)))
end
println("wrote ", outh5)
