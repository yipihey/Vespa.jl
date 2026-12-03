# chemfix_v14_dump.jl <snap.jls> <out.h5> [halfwidth_pc=400] -- compact dump for the section-20 profiles: DM particles (Float64 position in pc rel. to the density peak, mass, global index) and gas leaf cells within a cube of the densest cell.
# PRECISION: the run_gas snapshots store DM positions ONLY as Float32 box coordinates (px, py, pz; cx0 is just the first particle's x, NOT a compensated low-order part), so the Float64 here is Float64(px) - cpeak, exact but quantised at the Float32 ulp of the box coordinate:
# ulp(x ~ 0.49-0.50) * PC = 0.0077 pc (x, z) and 0.0155 pc (y at 0.504) at z ~ 21.8 (L = 4 Mpc/h).  Attribute 'ulp_pc' (3 values) records it; positions are therefore uncertain by a uniform +-ulp/2 (rms ulp/sqrt(12) = 0.0022-0.0045 pc).
# Only the checkpoints (extra.upos, Float64) have full precision (chemfix_v12_ckptdm.jl).  Gas: x,y,z pc rel. to the peak, dx pc, rho (n_H/nHm units), T, xH2, xHD, v in km/s (pec + stream), level.  m = V Omega_m rho_c L^3/h (divide by L^3 for the DM particle mass, Msun).  CPU only.
using Serialization, HDF5
sn = deserialize(ARGS[1]); half = length(ARGS) > 2 ? parse(Float64, ARGS[3]) : 400.0
L = sn.L; h = sn.h; z = sn.z; a = 1 / (1 + z); PC = L * 1e6 / (h * (1 + z)); c = collect(Float64.(sn.cpeak)); Mu = sn.Omega_m * 2.775366e11 * L^3 / h
w1(d) = d - round(d); hb = half / PC; kv = 100 * L / a
ok = Vector{Bool}(undef, length(sn.px))
Threads.@threads for i in eachindex(sn.px)
    ok[i] = abs(w1(Float64(sn.px[i]) - c[1])) < hb && abs(w1(Float64(sn.py[i]) - c[2])) < hb && abs(w1(Float64(sn.pz[i]) - c[3])) < hb
end
idx = findall(ok)
h5open(ARGS[2], "w") do f
    f["idx"] = idx
    f["x"] = [w1(Float64(sn.px[i]) - c[1]) * PC for i in idx]; f["y"] = [w1(Float64(sn.py[i]) - c[2]) * PC for i in idx]; f["z"] = [w1(Float64(sn.pz[i]) - c[3]) * PC for i in idx]
    f["m"] = [Float64(sn.V[i]) * Mu for i in idx]
    gx = [Float64.(vcat((cc.X for cc in sn.cells)...)), Float64.(vcat((cc.Y for cc in sn.cells)...)), Float64.(vcat((cc.Z for cc in sn.cells)...))]
    gok = trues(length(gx[1])); for k in 1:3; gok .&= abs.(w1.(gx[k] .- c[k])) .< hb; end
    for (k, nm) in enumerate(("x", "y", "z")); f["g_" * nm] = w1.(gx[k][gok] .- c[k]) .* PC; end
    for (nm, g, s) in (("rho", cc -> cc.rho, 1.0), ("T", cc -> cc.T, 1.0), ("xH2", cc -> cc.xH2, 1.0), ("xHD", cc -> cc.xHD, 1.0), ("vx", cc -> cc.vx, kv), ("vy", cc -> cc.vy, kv), ("vz", cc -> cc.vz, kv))
        f["g_" * nm] = (Float64.(vcat((g(cc) for cc in sn.cells)...)) .* s)[gok]
    end
    f["g_dx"] = (PC .* vcat((fill(cc.dx, length(cc.X)) for cc in sn.cells)...))[gok]; f["g_l"] = (vcat((fill(cc.l, length(cc.X)) for cc in sn.cells)...))[gok]
    at = attributes(f); at["z"] = z; at["a"] = a; at["PC"] = PC; at["Mu"] = Mu; at["cpeak"] = c; at["nHm"] = sn.nHm; at["nHmax"] = sn.nHmax; at["fb"] = sn.fb; at["kv"] = kv; at["h"] = h; at["L"] = L; at["Omega_m"] = sn.Omega_m; at["step"] = sn.step
    at["ulp_pc"] = [Float64(eps(Float32(abs(c[k])))) * PC for k in 1:3]
end
println("ok ", ARGS[2], " n_dm=", length(idx), " of ", length(sn.px), " ncell=", sum(length(cc.X) for cc in sn.cells))
