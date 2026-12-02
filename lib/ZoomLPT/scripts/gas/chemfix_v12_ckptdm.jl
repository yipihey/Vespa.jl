# chemfix_v12_ckptdm.jl <ckpt.jls> <snap.jls for centre/units> <out.h5> [halfwidth_pc=16] -- extract full-precision DM particles (Float64 position, velocity, mass, global index) within a cube
# NOTE: dataset "m" = V * Omega_m rho_c L^3 / h  (Mu includes L^3, right for gas cell volumes in box units); the DM particle mass is m / L^3 (V is a physical volume in (Mpc/h)^3), which the python readers apply.
# of the densest gas cell from a run_gas checkpoint.  The snapshots keep only Float32 positions (quantised to 0.008-0.016 pc at x ~ 0.5) and no velocities, so the ckpt is the only source of DM velocities.
# Velocity: v_kms = 100 L p / a (BA.gas_kms).  Positions in pc relative to the centre (proper).  CPU only.
using Serialization, HDF5
ck = deserialize(ARGS[1]); sn = deserialize(ARGS[2]); half = length(ARGS) > 3 ? parse(Float64, ARGS[4]) : 16.0
ex = ck.extra; a = ex.a; z = 1 / a - 1; L = sn.L; h = sn.h; PC = L * 1e6 / (h * (1 + z)); c = collect(Float64.(sn.cpeak))
ux, uy, uz = ex.upos; vx, vy, vz = ex.vel; V = ex.V
println("ckpt step ", ex.step, " z=", z, " n=", length(ux), " snap z=", sn.z, " PC=", PC)
w1(d) = d - round(d)
idx = Int[]
for i in eachindex(ux)
    abs(w1(ux[i] - c[1])) * PC < half && abs(w1(uy[i] - c[2])) * PC < half && abs(w1(uz[i] - c[3])) * PC < half && push!(idx, i)
end
kv = 100 * L / a
Mu = sn.Omega_m * 2.775366e11 * L^3 / h
h5open(ARGS[3], "w") do f
    f["idx"] = idx
    f["x"] = [w1(ux[i] - c[1]) * PC for i in idx]; f["y"] = [w1(uy[i] - c[2]) * PC for i in idx]; f["z"] = [w1(uz[i] - c[3]) * PC for i in idx]
    f["vx"] = [vx[i] * kv for i in idx]; f["vy"] = [vy[i] * kv for i in idx]; f["vz"] = [vz[i] * kv for i in idx]
    f["m"] = [Float64(V[i]) * Mu for i in idx]
    # snapshot Float32 positions of the same indices (order test), pc rel. to the snapshot centre
    f["sx"] = [w1(Float64(sn.px[i]) - c[1]) * PC for i in idx]; f["sy"] = [w1(Float64(sn.py[i]) - c[2]) * PC for i in idx]; f["sz"] = [w1(Float64(sn.pz[i]) - c[3]) * PC for i in idx]
    at = attributes(f); at["z"] = z; at["a"] = a; at["step"] = ex.step; at["PC"] = PC; at["Mu"] = Mu; at["snap_z"] = sn.z; at["cpeak"] = c; at["kv"] = kv
end
println("ok n_sel=", length(idx))
