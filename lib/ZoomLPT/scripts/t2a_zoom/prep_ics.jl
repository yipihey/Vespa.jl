# WP-H step 0: zone-N particle subsets of the parent ICs (2LPT, a = 1/50) for every target and B, in the frame unwrapped about q_c
# (= ZoomLPT.zone_subset semantics).  Output WH/ics_N/<target>_B<BB>.h5: x[3,nN], p[3,nN], ids (lattice index e, 1-based), V.
using ZoomLPT, DiscoDJNative, HDF5, Printf, Dates, FFTW
include(joinpath(@__DIR__, "common_h.jl")); include(joinpath(@__DIR__, "..", "t2a", "lib.jl"))
f = load_field(); x, p, V = make_ics(f)
lat = ZL.lattice(NP, L_BOX; offset = 1.0)
tg = h5open(joinpath(WG, "targets.h5"), "r")
for n in sort(collect(keys(tg))), B in BS
    g = tg[n]; qc = read(g["q_c"]); RL = read_attribute(g, "R_L"); RN = RL + B
    idx = Int[]; sh = zeros(Int, 3, 0); nsh = Vector{NTuple{3,Int}}()
    for e in 1:NP^3
        r2 = 0.0; ns = (0, 0, 0)
        d = ntuple(c -> lat[c, e] - qc[c], 3)
        nn = ntuple(c -> -round(Int, d[c] / L_BOX), 3)
        for c in 1:3; r2 += (lat[c, e] + nn[c] * L_BOX - qc[c])^2; end
        if sqrt(r2) < RN; push!(idx, e); push!(nsh, nn); end
    end
    nS = reduce(hcat, [collect(v) for v in nsh])
    xs = x[:, idx] .+ L_BOX .* nS
    h5open(joinpath(NDIR, tname(n, B)), "w") do h
        h["x"] = xs; h["p"] = p[:, idx]; h["ids"] = Int32.(idx); h["V"] = V[idx]
        attrs(h)["R_N"] = RN; attrs(h)["q_c"] = qc; attrs(h)["layout"] = "x unwrapped about q_c (zone_subset), ids = lattice index e (1-based)"
    end
    say(@sprintf("%s B=%g: %d zone-N particles", n, B, length(idx)))
end
