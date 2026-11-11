# WP-L: real-space check of the spectral top-hat profile (grid-sphere mean of delta(D=1) about q_c, cell-centred lattice) against env_t4.h5.
using HDF5, Printf, Statistics
include(joinpath(@__DIR__, "common.jl"))
δ = h5open(f -> read(f["delta"]), joinpath(WL, "delta_L1_N512.h5"), "r")
e = h5open(joinpath(WL, "env_t4.h5"), "r"); radii = read(e["radii"]); S = read(e["S_D1"]); names = read(e["names"]); qc = read(e["q_c"])
for (it, n) in enumerate(names)
    q = qc[:, it]
    for r in (0.02, 0.05, 0.1)
        i0 = round.(Int, q ./ H_MESH); w = ceil(Int, r / H_MESH) + 2
        s = 0.0; c = 0
        for k in i0[3]-w:i0[3]+w, j in i0[2]-w:i0[2]+w, i in i0[1]-w:i0[1]+w
            d2 = 0.0
            for (m, ii) in enumerate((i, j, k)); x = (mod(ii - 1, NP) + 0.5) * H_MESH; d = x - q[m]; d -= round(d / 1.0) ; d2 += d^2; end
            if d2 < r^2; s += δ[mod(i - 1, NP)+1, mod(j - 1, NP)+1, mod(k - 1, NP)+1]; c += 1; end
        end
        ir = searchsortedlast(radii, r); f = (log(r) - log(radii[ir])) / (log(radii[ir+1]) - log(radii[ir]))
        sp = S[it, ir] + f * (S[it, ir+1] - S[it, ir])
        @printf "%s r=%.2f: grid-sphere %.4f (n=%d)  spectral %.4f\n" n r s / c c sp
    end
end
