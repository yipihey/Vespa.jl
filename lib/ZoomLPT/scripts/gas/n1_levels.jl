# n1_levels.jl <snap.jls> <out.h5> [LCAP=17] -- AMR level / lamJ/dx / nH slices through the densest cell (0.2, 2, 20 ckpc/h, 3 planes) + boundary geometry + refinement-deficit stats.  CPU only.
using Serialization, HDF5, Printf, LinearAlgebra
snap = deserialize(ARGS[1]); outh5 = ARGS[2]; LCAP = length(ARGS) > 2 ? parse(Int, ARGS[3]) : 17; NJ = 32.0
L = snap.L; K = L * 1000.0; cells = snap.cells; cp = collect(snap.cpeak)
kB = 1.380649e-16; mH = 1.6735e-24; G = 6.674e-8; XH = 0.76; gam = 5/3
gx = vcat((c.X for c in cells)...); gy = vcat((c.Y for c in cells)...); gz = vcat((c.Z for c in cells)...)
gdx = vcat((fill(c.dx, length(c.X)) for c in cells)...); grho = vcat((Float64.(c.rho) for c in cells)...); gT = vcat((Float64.(c.T) for c in cells)...)
glev = vcat((fill(c.l, length(c.X)) for c in cells)...); nH = snap.nHm .* grho
# lamJ/dx: lam = sqrt(pi*cs^2/(G rho_gas)), cs^2 = gamma kT/(mu mH); dx comoving->physical via a; lamJ/dx ratio uses physical dx = a*dx*K kpc/h/h ...
a = snap.a; dxcm = gdx .* L .* 3.0856775814913673e24 ./ snap.h .* a        # box unit -> physical cm (L in Mpc/h)
lam = sqrt.(pi .* gam .* kB .* gT ./ (1.22 * mH) ./ (G .* nH .* mH ./ XH)); ljd = lam ./ dxcm
@printf("calibration: min lamJ/dx at cap level %d (mine) = %.2f\n", LCAP, minimum(vcat(ljd[glev .== LCAP], Inf)))
ipk = argmax(grho); reg = snap.region; tc = collect(snap.core.c); rc = collect(reg.center)
d_reg = norm(cp .- rc) * K; d_tgt = norm(cp .- tc) * K; RT = 1.0 * snap.RL * 1000.0   # TGTR=1.0 R_L (RL given in Mpc/h)
@printf("peak: n_H %.3e level %d dx %.3e ckpc/h lamJ/dx %.2f | dist to Jeans-region centre %.2f (R %.1f => %.2f from edge) | to target centre %.2f (R_T %.1f => %.2f from edge) | tier-0 env r_env %.1f (centre = region centre, %.2f from edge)\n",
        nH[ipk], glev[ipk], gdx[ipk] * K, ljd[ipk], d_reg, reg.radius * K, reg.radius * K - d_reg, d_tgt, RT, RT - d_tgt, reg.r_env * K, reg.r_env * K - d_reg)
# deficit within 10 lamJ_phys (comoving: lam/a) of the peak
rr = sqrt.((gx .- cp[1]) .^ 2 .+ (gy .- cp[2]) .^ 2 .+ (gz .- cp[3]) .^ 2) .* L .* 3.0856775814913673e24 ./ snap.h .* a  # physical cm
lamp = lam[ipk]; near = rr .< 10 * lamp
@printf("lamJ(peak) = %.3e cm = %.3f pc physical = %.3f ckpc/h comoving; cells within 10 lamJ: %d\n", lamp, lamp / 3.0857e18, lamp / a / 3.0857e21 * snap.h, count(near))
def = near .& (ljd .< NJ)
for l in sort(unique(glev[near]))
    m = near .& (glev .== l); d = def .& (glev .== l); nd = count(d)
    @printf("  level %2d: %8d cells within 10 lamJ, %7d with lamJ/dx<%.0f%s  min lamJ/dx %.1f   max dist-from-peak of deficit cells %.2f lamJ\n", l, count(m), nd, NJ, l == LCAP ? " (AT CAP)" : "", minimum(ljd[m]), nd > 0 ? maximum(rr[d]) / lamp : 0.0)
end
ndbc = count(def .& (glev .< LCAP)); @printf("deficit cells BELOW the cap within 10 lamJ: %d (of %d deficit); of these inside Jeans region %d, density > floor-only cells %d\n", ndbc, count(def),
    count(def .& (glev .< LCAP) .& (sqrt.((gx .- rc[1]) .^ 2 .+ (gy .- rc[2]) .^ 2 .+ (gz .- rc[3]) .^ 2) .< reg.radius)), count(def .& (glev .< LCAP) .& (nH .> 30 * snap.nHm)))
for w in (0.2, 2.0, 20.0)
    m = (abs.(gx .- cp[1]) .* K .< w / 2) .& (abs.(gy .- cp[2]) .* K .< w / 2) .& (abs.(gz .- cp[3]) .* K .< w / 2)
    @printf("  box %.1f ckpc/h around peak: cells per level %s; min lamJ/dx per level %s\n", w, join(["$l:$(count(m .& (glev .== l)))" for l in sort(unique(glev[m]))], " "),
            join(["$l:$(round(minimum(ljd[m .& (glev .== l)]), digits = 1))" for l in sort(unique(glev[m]))], " "))
end
# slices
keyf(i, j, k) = Int64(i) + (Int64(j) << 21) + (Int64(k) << 42)
tabs = Dict{Int,Dict{Int64,Int}}(); noff = 0
for c in cells
    d = Dict{Int64,Int}(); for n in eachindex(c.X); d[keyf(floor(Int, c.X[n] / c.dx), floor(Int, c.Y[n] / c.dx), floor(Int, c.Z[n] / c.dx))] = noff + n; end
    tabs[c.l] = d; global noff += length(c.X)
end
levs = sort(collect(keys(tabs)); rev = true); dxs = Dict(c.l => c.dx for c in cells)
planes = ((2, 3, 1), (1, 3, 2), (1, 2, 3)); npx = 400; widths = [20.0, 2.0, 0.2]
h5open(outh5, "w") do f
    for (zi, w) in enumerate(widths), (pi_, (ax1, ax2, axn)) in enumerate(planes)
        half = w / 2 / K; us = range(-half, half, length = npx + 1); us = (us[1:end-1] .+ us[2:end]) ./ 2
        idxim = zeros(Int, npx, npx)
        Threads.@threads for r in 1:npx
            for c in 1:npx
                p = copy(cp); p[ax1] += us[c]; p[ax2] += us[r]
                for l in levs
                    dx = dxs[l]; n = get(tabs[l], keyf(floor(Int, p[1] / dx), floor(Int, p[2] / dx), floor(Int, p[3] / dx)), 0)
                    n != 0 && (idxim[r, c] = n; break)
                end
            end
        end
        g(arr) = [i == 0 ? NaN32 : Float32(arr[i]) for i in idxim]
        f["z$(zi)/p$(pi_)/nH"] = g(nH); f["z$(zi)/p$(pi_)/ljd"] = g(ljd); f["z$(zi)/p$(pi_)/T"] = g(gT); f["z$(zi)/p$(pi_)/level"] = [i == 0 ? -1 : glev[i] for i in idxim]
        @printf("zoom %.1f plane %d: %.1f%% covered\n", w, pi_, 100 * count(!=(0), idxim) / length(idxim))
    end
    a_ = attributes(f); a_["z"] = snap.z; a_["nHmax"] = snap.nHmax; a_["lcap"] = LCAP; a_["widths_kpch"] = widths; a_["planes"] = reduce(hcat, [collect(p) for p in planes])
    a_["reg_off"] = (rc .- cp) .* K; a_["reg_R"] = reg.radius * K; a_["tgt_off"] = (tc .- cp) .* K; a_["tgt_R"] = RT; a_["env_R"] = reg.r_env * K
end
println("wrote ", outh5)
