# P6b P4a analysis: the embedded zoom (snapshots.h5 of run_p4a.jl) against the periodic T4 parent (wpL/parent/snap_z{30,25,20}).
#   julia -t 8 --project=lib/ZoomLPT/scripts/gpu_gen lib/ZoomLPT/scripts/p6b/analyze_p4a.jl [workdir]
# Particles are matched by their LAGRANGIAN lattice index (the same mass elements: universe level-16 cell = T4 cell + 512 * OFFSET); positions of both are expressed in the T4 box
# coordinates (h^-1Mpc).  Observables at z = 30, 25, 20 (T4 snapshots) and, for P4a, at every snapshot:
#   FoF (b = 0.2, >= 32 particles) group holding most of T4's B1 members, restricted to the Lagrangian sphere of radius R_set about B1's q_c (both runs see exactly the same particle set),
#   its shrinking-sphere centre, the centre of mass of the T4 zone-N set (the 'local frame'), the displacement of the centre from the frame, spherical density profile, zone-N mass.
using HDF5, Printf, Statistics, LinearAlgebra, TOML, Serialization
import ZoomLPT; const ZL = ZoomLPT
include(joinpath(@__DIR__, "p4a_common.jl"))
include(joinpath(@__DIR__, "..", "t4", "metrics.jl"))      # minimg, shrinking_sphere, fof_points
wd = length(ARGS) >= 1 ? ARGS[1] : joinpath(P4A_ROOT, "p4a")
snapname = length(ARGS) >= 2 ? ARGS[2] : "snapshots.h5"; tag = length(ARGS) >= 3 ? ARGS[3] : ""
cfg = TOML.parsefile(joinpath(wd, "run.toml"))
ic = ZL.read_deep_zoom_ics(cfg["ics"]); N = 512; dxf = 1.0 / N
RN4 = 0.0574; RN_p = cfg["R_N"]; RT_p = cfg["R_T"]
# ---- index mapping --------------------------------------------------------------------------------------------------------
o = ic.origin
cells = Array{Int128}(undef, 3, size(ic.q, 2)); 
dx16 = 128.0 / 2^16
for j in 1:size(ic.q, 2)
    r = ZL.lattice_absolute_position(o, view(ic.q, :, j))
    for a in 1:3; cells[a, j] = r.cell[a]; end
end
off = [512 * OFFSET[a] for a in 1:3]
idxT4 = [Int(cells[a, j] - off[a]) for a in 1:3, j in axes(cells, 2)]            # 0-based T4 cell indices
inbox = all(0 .<= idxT4 .< N; dims = 1) |> vec
@printf("P4a particles %d, of which inside the T4 box %d\n", length(inbox), count(inbox))
q_ref_T4 = [(Float64(o.idx2[a]) / 2 - off[a]) * dxf for a in 1:3]               # q_ref in T4 box coordinates
println("q_ref in T4 coordinates: ", q_ref_T4, "  (B1 q_c ", collect(T4_B1_QC), ")")
lin(i, j, k) = i + N * j + N^2 * k + 1                                          # 1-based linear index e
elin = [lin(idxT4[1, j], idxT4[2, j], idxT4[3, j]) for j in 1:size(idxT4, 2)]
# ---- Lagrangian sets ------------------------------------------------------------------------------------------------------
qc = collect(T4_B1_QC)
latpos(e) = (i = (e - 1) % N; j = ((e - 1) ÷ N) % N; k = (e - 1) ÷ N^2; ((i + 0.5) * dxf, (j + 0.5) * dxf, (k + 0.5) * dxf))
sdist(e) = (p = latpos(e); sqrt(sum(abs2, minimg.(collect(p) .- qc, 1.0))))
sP = [sdist(e) for e in elin]
Rset = min(2 * RN4, RT_p)
setP = findall(sP .< Rset)                                                      # indices into the P4a particle arrays
setZN4 = findall(sP .< RN4)                                                     # T4's zone N (tau = 0.4)
setZNp = findall(sP .< RN_p)                                                    # P4a's own zone N
@printf("Lagrangian sets about q_c: FoF set s < %.4f: %d particles; T4 zone N (s < %.4f): %d; P4a zone N (s < %.4f): %d; P4a hybrid set (R_T = %.4f): %d\n", Rset, length(setP), RN4, length(setZN4), RN_p, length(setZNp), RT_p, length(sP))
eset = elin[setP]
tg = HDF5.h5open(joinpath(T4_ROOT, "targets.h5")) do h; Int.(read(h["B1"]["ids"])); end        # 1-based e of the B1 members (z = 20 FoF)
isB1 = Set(tg)
memP = [e in isB1 for e in eset]
zn4mask = [sP[j] < RN4 for j in setP]
ell = 0.2 * dxf
# ---- T4 snapshots --------------------------------------------------------------------------------------------------------
function t4pos(z)
    f = joinpath(T4_ROOT, "parent", @sprintf("snap_z%d.0.h5", z))
    HDF5.h5open(f, "r") do h
        P = h["pos"]; sz = size(P)          # (3, N^3) in Julia
        sz[1] == 3 || error("unexpected pos layout $sz")
        A = read(P)                          # Float32 3 x N^3 (1.6 GB)
        return Float64.(A[:, eset])
    end
end
function halo_of(X, mem)       # X 3xn positions (T4 coords), mem Bool: FoF; group with most members; returns NamedTuple
    root = fof_points(X, 1000.0, ell)
    cnt = Dict{Int,Int}(); tot = Dict{Int,Int}()
    for j in eachindex(root)
        tot[root[j]] = get(tot, root[j], 0) + 1
        mem[j] && (cnt[root[j]] = get(cnt, root[j], 0) + 1)
    end
    isempty(cnt) && return (; n = 0, nmem = 0, sel = Int[], centre = fill(NaN, 3), com = fill(NaN, 3))
    best = argmax(cnt); sel = findall(==(best), root)
    c = length(sel) >= 10 ? shrinking_sphere(X[:, sel], 1000.0) : vec(mean(X[:, sel]; dims = 2))
    return (; n = length(sel), nmem = cnt[best], sel, centre = c, com = vec(mean(X[:, sel]; dims = 2)))
end
rbins = exp.(range(log(2 * dxf), log(0.03), length = 14))
function profile(X, c)
    d = vec(sqrt.(sum(abs2, X .- c; dims = 1)))
    # comoving density in units of the mean (1 particle per dx^3)
    out = zeros(length(rbins) - 1); cnt = zeros(Int, length(rbins) - 1)
    for i in 1:length(rbins)-1
        n = count(x -> rbins[i] <= x < rbins[i+1], d); cnt[i] = n
        out[i] = n / (4π / 3 * (rbins[i+1]^3 - rbins[i]^3)) * dxf^3
    end
    return out, cnt
end
function analyse(X, label)
    h = halo_of(X, memP)
    fr = vec(mean(X[:, zn4mask]; dims = 2))                                                 # COM of T4's zone-N set = the local frame
    ZNd = vec(sqrt.(sum(abs2, X[:, zn4mask] .- h.centre; dims = 1)))
    prof, cnt = profile(X, h.centre)
    inh = falses(size(X, 2)); inh[h.sel] .= true
    return (; label, n = h.n, nmem = h.nmem, centre = h.centre, com = h.com, frame = fr, disp = norm(h.centre .- fr), frame_move = norm(fr .- qc),
            zn_in_halo = count(inh[zn4mask]) / count(zn4mask), zn_in_RN = count(<(RN4), ZNd) / length(ZNd), prof, cnt, N_RN_all = count(<(RN4), vec(sqrt.(sum(abs2, X .- h.centre; dims = 1)))))
end
res = Dict{String,Any}()
# ---- linear (Zel'dovich) COM track of the T4 zone-N set: COM_lin(z) = q + D(z)/D0 (COM(a_start) - q); the deviation of the N-body COM from it measures the nonlinear COM drift
Om = 0.3099; a_start = ic.a_start; D0 = ZL.growth_D(a_start; Ωm = Om)
qzn = vec(mean(reduce(hcat, [collect(latpos(e)) for e in eset[zn4mask]]); dims = 2))
x200 = HDF5.h5open(joinpath(T4_ROOT, "ics", "parent_ics.h5"), "r") do h; Float64.(read(h["x"])[:, eset]); end
com0_T4 = vec(mean(x200[:, zn4mask]; dims = 2))
com0_P = q_ref_T4 .+ ic.x_c0_rel .+ vec(mean(ic.xrel[:, setP][:, zn4mask]; dims = 2))
lin(com0, z) = qzn .+ ZL.growth_D(1 / (1 + z); Ωm = Om) / D0 .* (com0 .- qzn)
println("\n== T4 periodic parent ==")
t4cache = joinpath(P4A_ROOT, "t4_analysis_Rset$(round(Rset, digits=4)).jls")
if isfile(t4cache)
    merge!(res, deserialize(t4cache)); println("(T4 results from cache $t4cache)")
end
for z in (30, 25, 20)
    if haskey(res, "T4_$z")
        r = res["T4_$z"]; @printf("T4  z=%2d: FoF group %5d particles; centre-frame %.5f; frame moved %.5f; drift %.5f; zone-N in halo %.3f; N(<R_N) all %d\n", z, r.n, r.disp, r.frame_move, r.drift, r.zn_in_halo, r.N_RN_all)
        continue
    end
    X = t4pos(z); r = analyse(X, "T4 z=$z"); res["T4_$z"] = r
    r = merge(r, (; drift = norm(r.frame .- lin(com0_T4, z))))
    res["T4_$z"] = r
    @printf("T4  z=%2d: FoF group %5d particles (B1 members in it %d) M=%.3e Msun; centre-frame %.5f; frame moved %.5f; COM-vs-Zeldovich drift %.5f; zone-N in halo %.3f, within R_N of centre %.3f; N(<R_N) all %d\n", z, r.n, r.nmem, 946.0 * r.n, r.disp, r.frame_move, r.drift, r.zn_in_halo, r.zn_in_RN, r.N_RN_all)
end
isfile(t4cache) || serialize(t4cache, Dict(k => v for (k, v) in res if startswith(k, "T4_")))
println("\n== P4a embedded zoom ($snapname) ==")
snaps = HDF5.h5open(joinpath(wd, snapname), "r") do h
    [(; name = k, a = read(HDF5.attributes(h[k])["a"]), z = read(HDF5.attributes(h[k])["z"]), zreq = read(HDF5.attributes(h[k])["z_requested"]), X = Float64.(read(h[k]["xq"])), xcq = read(h[k]["xcq"])) for k in sort(collect(keys(h))) if startswith(k, "snap_")]
end
p4 = Dict{Float64,Any}()
for s in snaps
    X = (s.X .+ q_ref_T4)[:, setP]
    r = analyse(X, "P4a z=$(round(s.z, digits=2))"); r = merge(r, (; drift = norm(r.frame .- lin(com0_P, s.z)))); p4[s.zreq] = (; r, z = s.z, xcq = s.xcq)
    @printf("P4a z=%6.2f (req %3.0f): FoF %5d (members %d) M=%.3e; centre-frame %.5f; frame moved %.5f; COM-vs-Zeldovich drift %.5f; zone-N in halo %.3f, within R_N %.3f; N(<R_N) %d;  table-frame offset |x_c - q_ref| = %.4f\n", s.z, s.zreq, r.n, r.nmem, 946.0 * r.n, r.disp, r.frame_move, r.drift, r.zn_in_halo, r.zn_in_RN, r.N_RN_all, norm(s.xcq))
end
HDF5.h5open(joinpath(wd, "analysis_p4a$(tag).h5"), "w") do h
    for (k, r) in res
        g = HDF5.create_group(h, k); g["n"] = r.n; g["centre"] = r.centre; g["frame"] = r.frame; g["disp"] = r.disp; g["prof"] = r.prof; g["cnt"] = r.cnt; g["zn_in_halo"] = r.zn_in_halo; g["frame_move"] = r.frame_move; g["drift"] = r.drift
        g["N_RN_all"] = r.N_RN_all
    end
    for (zr, v) in p4
        g = HDF5.create_group(h, "P4a_z$(Int(zr))"); r = v.r; g["z"] = v.z; g["n"] = r.n; g["centre"] = r.centre; g["frame"] = r.frame; g["disp"] = r.disp; g["prof"] = r.prof; g["cnt"] = r.cnt; g["zn_in_halo"] = r.zn_in_halo
        g["frame_move"] = r.frame_move; g["N_RN_all"] = r.N_RN_all; g["drift"] = r.drift
    end
    h["rbins"] = rbins
    h["Rset"] = Rset; h["n_set"] = length(setP); h["n_zn4"] = length(setZN4); h["n_znP"] = length(setZNp)
end
println("done")
