# WP-H step 0: zone-N particle subsets of the parent ICs (2LPT, a = 1/50) for every target and B, in the frame unwrapped about q_c
# (= ZoomLPT.zone_subset semantics).  Output WH/ics_N/<target>_B<BB>.h5: x[3,nN], p[3,nN], ids (lattice index e, 1-based), V.
using ZoomLPT, DiscoDJNative, HDF5, Printf, Dates, FFTW
include(joinpath(@__DIR__, "common_h.jl")); include(joinpath(@__DIR__, "..", "t2a", "lib.jl"))

function zoneN_ids(qc, RN)
    h = L_BOX / NP; idx = Int[]; nsh = Int[]
    for k in 1:NP, j in 1:NP, i in 1:NP
        d1 = (i - 0.5) * h - qc[1]; n1 = -round(Int, d1 / L_BOX)
        d2 = (j - 0.5) * h - qc[2]; n2 = -round(Int, d2 / L_BOX)
        d3 = (k - 0.5) * h - qc[3]; n3 = -round(Int, d3 / L_BOX)
        r2 = (d1 + n1 * L_BOX)^2 + (d2 + n2 * L_BOX)^2 + (d3 + n3 * L_BOX)^2
        if r2 < RN^2
            push!(idx, i + NP * (j - 1) + NP^2 * (k - 1)); append!(nsh, (n1, n2, n3))
        end
    end
    return idx, reshape(nsh, 3, :)
end

f = load_field(); x, p, V = make_ics(f)
tg = h5open(joinpath(WG, "targets.h5"), "r")
for n in sort(collect(keys(tg))), B in BS
    g = tg[n]; qc = read(g["q_c"]); RL = read_attribute(g, "R_L"); RN = RL + B
    idx, nS = zoneN_ids(qc, RN)
    xs = x[:, idx] .+ L_BOX .* nS
    h5open(joinpath(NDIR, tname(n, B)), "w") do h
        h["x"] = xs; h["p"] = p[:, idx]; h["ids"] = Int32.(idx); h["V"] = V[idx]
        attrs(h)["R_N"] = RN; attrs(h)["q_c"] = qc; attrs(h)["layout"] = "x unwrapped about q_c (zone_subset), ids = lattice index e (1-based)"
    end
    say(@sprintf("%s B=%g: %d zone-N particles", n, B, length(idx)))
end
