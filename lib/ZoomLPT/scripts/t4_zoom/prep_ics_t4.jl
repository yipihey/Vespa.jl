# WP-M B2: zone-N particle subsets of the T4 parent ICs (z = 200, 2LPT) for every (target, tau): R_N = r_tau, s = |q - q_c| (min image) < R_N, x unwrapped about q_c.
# Output WM/t4/ics_N/<target>_tau<t>.h5 : x[3,nN], p[3,nN], V, ids (1-based lattice index e = i + N(j-1) + N^2(k-1)).   CPU only.
using HDF5, Printf, Dates
include(joinpath(@__DIR__, "common_t4.jl"))
rt = load_rtau(); tg = h5open(joinpath(WL, "targets.h5"), "r")
t0 = time()
x = h5open(f -> read(f["x"]), joinpath(WL, "ics", "parent_ics.h5"), "r"); p = h5open(f -> read(f["p"]), joinpath(WL, "ics", "parent_ics.h5"), "r")
say(@sprintf("ICs loaded (%.1f s), n = %d", time() - t0, size(x, 2)))
chaos = Dict((r[1], r[3]) => r[5] for r in eachrow(readdlm(joinpath(WL, "chaos_floor.csv"), ','; header = true)[1]) if r[1] == 20)
for n in TARGETS, τ in TAUS
    qc = read(tg[n]["q_c"]); RN = rt[(n, τ)]; h = H_MESH
    m = ceil(Int, RN / h) + 2
    c0 = ntuple(c -> floor(Int, qc[c] / h), 3)
    ids = Int[]; sh = Int[]
    for dk in -m:m, dj in -m:m, di in -m:m
        ci = (c0[1] + di, c0[2] + dj, c0[3] + dk)
        q = ntuple(c -> (ci[c] + 0.5) * h, 3)
        r2 = (q[1] - qc[1])^2 + (q[2] - qc[2])^2 + (q[3] - qc[3])^2
        r2 < RN^2 || continue
        w = ntuple(c -> mod(ci[c], NP), 3)
        push!(ids, w[1] + 1 + NP * w[2] + NP^2 * w[3]); append!(sh, (fld(ci[1], NP), fld(ci[2], NP), fld(ci[3], NP)))
    end
    sh = reshape(sh, 3, :)
    xs = x[:, ids] .+ L_BOX .* sh
    h5open(joinpath(NDIR, tname(n, τ)), "w") do hh
        hh["x"] = xs; hh["p"] = p[:, ids]; hh["ids"] = Int32.(ids); hh["V"] = fill(h^3, length(ids))
        attrs(hh)["R_N"] = RN; attrs(hh)["q_c"] = qc; attrs(hh)["layout"] = "x unwrapped about q_c (zone_subset semantics), ids = lattice index e (1-based)"
    end
    nref = get(chaos, (n, τ), -1)
    say(@sprintf("%s tau=%.1f: R_N=%.5f, %d zone-N particles (WL chaos_floor n_zoneN = %s)", n, τ, RN, length(ids), string(nref)))
end
say("DONE")
