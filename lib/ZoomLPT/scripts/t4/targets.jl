# WP-L step 3: FoF (b = 0.2, grid-linked, scripts/t2a/fof.jl = t4scout/fof.jl on positions) of the parent z = 20 snapshot and target selection:
#   2 halos of 1-3e5 Msun and 2 of 0.8-2e6 Msun; in each bin the candidates with the LARGEST distance to any MORE MASSIVE halo (Eulerian, z = 20 COM).
# Writes WL/targets.h5, WL/halos_z20.h5 (catalog) and WL/targets_candidates.csv.
# usage: julia -t 8 --project=lib/ZoomLPT/scripts/t4 targets.jl
using HDF5, Printf, Statistics, Dates
include(joinpath(@__DIR__, "common.jl")); include(joinpath(@__DIR__, "fof.jl")); include(joinpath(@__DIR__, "metrics.jl"))
const MP_MSUN = MP_HMSUN / HLITTLE                         # Msun per particle
pos = h5open(f -> read(f["pos"]), joinpath(WL, "parent", "snap_z20.0.h5"), "r")
t = @elapsed (halos, npairs) = fof_halos(pos, L_BOX, NP; b = 0.2, minnp = 32)
nps = length.(halos)
@printf "FoF z=20: %d halos >= 32 particles (%.1f s); largest %d (%.3g Msun); n>=100: %d, n>=1000: %d; particle mass %.2f Msun\n" length(halos) t nps[1] nps[1] * MP_MSUN count(>=(100), nps) count(>=(1000), nps) MP_MSUN
# halo centres (periodic COM of the members, z = 20) and Lagrangian centres
function com_of(h)
    ref = Float64.(pos[:, Int(h[1])]); s = zeros(3)
    for p in h, k in 1:3; s[k] += minimg(Float64(pos[k, Int(p)]) - ref[k], L_BOX); end
    return mod.(ref .+ s ./ length(h), L_BOX)
end
lq(e) = (((e - 1) % NP) + 0.5) * H_MESH, ((((e - 1) ÷ NP) % NP) + 0.5) * H_MESH, (((e - 1) ÷ NP^2) + 0.5) * H_MESH
function qcentre(ids)          # periodic mean of the Lagrangian lattice positions (iterated min-image mean)
    Q = Float64[lq(Int(e))[k] for k in 1:3, e in ids]
    c = Q[:, 1]
    for _ in 1:3; c = c .+ vec(mean(minimg_vec(Q, c, L_BOX); dims = 2)); end
    return mod.(c, L_BOX), Q
end
com = hcat([com_of(h) for h in halos]...)
qcs = hcat([qcentre(h)[1] for h in halos]...)
# isolation: distance to the nearest strictly more massive halo
iso = fill(Inf, length(halos)); isoL = fill(Inf, length(halos)); nb = zeros(Int, length(halos))
for i in eachindex(halos), j in eachindex(halos)
    nps[j] > nps[i] || continue
    d = sqrt(sum(k -> minimg(com[k, i] - com[k, j], L_BOX)^2, 1:3))
    dL = sqrt(sum(k -> minimg(qcs[k, i] - qcs[k, j], L_BOX)^2, 1:3))
    d < iso[i] && (iso[i] = d; nb[i] = nps[j])
    isoL[i] = min(isoL[i], dL)
end
bins = [("A", 1e5, 3e5), ("B", 8e5, 2e6)]
sel = Int[]; names = String[]
open(joinpath(WL, "targets_candidates.csv"), "w") do io
    println(io, "bin,rank,Np,M_Msun,iso_euler,iso_lagr,Np_nearest_more_massive")
    for (bn, lo, hi) in bins
        cand = [i for i in eachindex(halos) if lo <= nps[i] * MP_MSUN <= hi]
        order = sort(cand; by = i -> -iso[i])
        @printf "bin %s (%.1e-%.1e Msun): %d candidates (Np %d-%d)\n" bn lo hi length(cand) minimum(nps[cand]) maximum(nps[cand])
        for i in order; @printf io "%s,%d,%d,%.4g,%.5f,%.5f,%d\n" bn i nps[i] nps[i] * MP_MSUN iso[i] isoL[i] nb[i]; end
        for (k, i) in enumerate(order[1:2]); push!(sel, i); push!(names, "$(bn)$(k)"); end
    end
end
h5open(joinpath(WL, "halos_z20.h5"), "w") do f
    f["Np"] = nps; f["com"] = com; f["q_c"] = qcs; f["iso_euler"] = iso; f["iso_lagr"] = isoL
    attrs(f)["description"] = "FoF b=0.2 halos with >= 32 particles in the parent z = 20 snapshot, sorted by size; com = periodic COM (z=20), q_c = Lagrangian centre"
end
h5open(joinpath(WL, "targets.h5"), "w") do h
    a = attrs(h)
    a["description"] = "T4 targets (WP-L): FoF b=0.2 halos of the parent z=20 snapshot. ids = member particles (1-based lattice index e = i + N(j-1) + N^2(k-1)); q_c = periodic mean of the cell-centred Lagrangian lattice positions; R_L_vol = (3 Np Vp/4pi)^(1/3); R_L_90 = 90th percentile |q-q_c|."
    a["L"] = L_BOX; a["N"] = NP; a["h_mesh"] = H_MESH; a["particle_mass_Msun"] = MP_MSUN; a["Omega_m"] = OMEGA_M; a["h"] = HLITTLE
    a["fof_b"] = 0.2; a["fof_minnp"] = 32; a["n_fof_halos"] = length(halos); a["created"] = string(now())
    for (n, i) in zip(names, sel)
        ids = halos[i]
        qc, Q = qcentre(ids)
        rq = vec(sqrt.(sum(abs2, minimg_vec(Q, qc, L_BOX); dims = 1)))
        g = create_group(h, n)
        g["ids"] = Int32.(ids); g["q_c"] = qc; g["com_z20"] = com[:, i]
        ga = attrs(g)
        ga["Np"] = nps[i]; ga["M_Msun"] = nps[i] * MP_MSUN; ga["R_L_vol"] = (3 * nps[i] * H_MESH^3 / (4π))^(1 / 3)
        ga["R_L_90"] = quantile(rq, 0.9); ga["r_max"] = maximum(rq); ga["rank_in_fof"] = i
        ga["iso_euler"] = iso[i]; ga["iso_lagr"] = isoL[i]; ga["Np_nearest_more_massive"] = nb[i]
        @printf "%s: rank %d Np=%d M=%.3e Msun  R_L(vol)=%.5f R_L(90)=%.5f rmax=%.5f  iso(E)=%.4f iso(L)=%.4f (nearest more massive: %d p)  q_c=(%.4f,%.4f,%.4f)\n" n i nps[i] nps[i] * MP_MSUN ga["R_L_vol"] ga["R_L_90"] ga["r_max"] iso[i] isoL[i] nb[i] qc...
    end
end
