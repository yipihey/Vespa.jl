# P10 step 3a: FoF (b = 0.2) of the 1024^3 parent at z = 20 (particles in NGP cells with >= 4 particles only, which contain every FoF-halo core; the mass of a halo is
# therefore a lower bound by the edge particles, a few %), halo catalogue, isolation, and r_tau(0.4, z) from the linear field about the Lagrangian centre.
# usage: julia -t 16 --project=lib/ZoomLPT/scripts/p10 targets10.jl [parent_dir]
using HDF5, Printf, Statistics, Mmap, Dates, ZoomLPT
include(joinpath(@__DIR__, "common10.jl")); include(joinpath(@__DIR__, "..", "t4", "fof.jl")); include(joinpath(@__DIR__, "..", "t4", "metrics.jl"))
pdir = length(ARGS) >= 1 ? ARGS[1] : joinpath(WL, "parent")
n = NP^3
MP_MSUN = MP_HMSUN / HLITTLE
pos = Mmap.mmap(joinpath(pdir, "snap_z20.0.pos.f32"), Matrix{Float32}, (3, n))
t0 = time()
cnt = zeros(UInt8, n)
let cs = L_BOX / NP
    for j in 1:n
        i = min(NP - 1, floor(Int, pos[1, j] / cs)); jj = min(NP - 1, floor(Int, pos[2, j] / cs)); k = min(NP - 1, floor(Int, pos[3, j] / cs))
        e = i + 1 + NP * jj + NP^2 * k
        cnt[e] < 0xff && (cnt[e] += 0x01)
    end
end
sel = Int[]
let cs = L_BOX / NP
    for j in 1:n
        i = min(NP - 1, floor(Int, pos[1, j] / cs)); jj = min(NP - 1, floor(Int, pos[2, j] / cs)); k = min(NP - 1, floor(Int, pos[3, j] / cs))
        cnt[i + 1 + NP * jj + NP^2 * k] >= 4 && push!(sel, j)
    end
end
say(@sprintf("prefilter: %d of %d particles in cells with >= 4 (%.0f s)", length(sel), n, time() - t0))
cnt = nothing
Xs = Matrix{Float32}(undef, 3, length(sel)); for (a, j) in enumerate(sel); Xs[:, a] = pos[:, j]; end
t = @elapsed (halos, npairs) = fof_halos(Xs, L_BOX, NP; b = 0.2, minnp = 32)
say(@sprintf("FoF: %d halos >= 32 particles (%.0f s); largest %d", length(halos), t, length(halos[1])))
halos = [sel[Int.(h)] for h in halos]                 # global lattice ids
nps = length.(halos)
function com_of(h)
    ref = Float64.(pos[:, h[1]]); s = zeros(3)
    for p in h, k in 1:3; s[k] += minimg(Float64(pos[k, p]) - ref[k], L_BOX); end
    return mod.(ref .+ s ./ length(h), L_BOX)
end
lq(e) = (((e - 1) % NP) + 0.5) * H_MESH, ((((e - 1) ÷ NP) % NP) + 0.5) * H_MESH, (((e - 1) ÷ NP^2) + 0.5) * H_MESH
function qcentre(ids)
    Q = Float64[lq(Int(e))[k] for k in 1:3, e in ids]
    c = Q[:, 1]
    for _ in 1:3; c = c .+ vec(mean(minimg_vec(Q, c, L_BOX); dims = 2)); end
    return mod.(c, L_BOX), Q
end
nkeep = min(length(halos), 400)
com = hcat([com_of(h) for h in halos[1:nkeep]]...)
qcs = hcat([qcentre(h)[1] for h in halos[1:nkeep]]...)
iso = fill(Inf, nkeep); isoL = fill(Inf, nkeep)
for i in 1:nkeep, j in 1:nkeep
    nps[j] > nps[i] || continue
    iso[i] = min(iso[i], sqrt(sum(k -> minimg(com[k, i] - com[k, j], L_BOX)^2, 1:3)))
    isoL[i] = min(isoL[i], sqrt(sum(k -> minimg(qcs[k, i] - qcs[k, j], L_BOX)^2, 1:3)))
end
open(joinpath(WL, "halos_z20.csv"), "w") do io
    println(io, "rank,Np,M_Msun,R_L_cells,iso_euler_cells,iso_lagr_cells,qc1,qc2,qc3")
    for i in 1:nkeep
        @printf io "%d,%d,%.4g,%.2f,%.1f,%.1f,%.6f,%.6f,%.6f\n" i nps[i] nps[i] * MP_MSUN (3 * nps[i] / 4π)^(1 / 3) iso[i] / H_MESH isoL[i] / H_MESH qcs[:, i]...
    end
end
h5open(joinpath(WL, "halos_z20.h5"), "w") do f
    f["Np"] = nps[1:nkeep]; f["com"] = com; f["q_c"] = qcs; f["iso_euler"] = iso; f["iso_lagr"] = isoL
    for i in 1:min(nkeep, 40); f[@sprintf("ids/%03d", i)] = Int32.(halos[i]); end
    attrs(f)["description"] = "P10 parent z=20 FoF b=0.2 halos (>=32 particles, cells with >=4 particles only), sorted by size; ids for the first 40 only"
end
@printf "top halos: " ; for i in 1:min(10, nkeep); @printf "%d(Np=%d,R_L=%.1f cells,iso=%.0f) " i nps[i] (3 * nps[i] / 4π)^(1 / 3) iso[i] / H_MESH; end; println()
say("DONE")
