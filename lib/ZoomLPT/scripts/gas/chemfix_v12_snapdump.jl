# chemfix_v12_snapdump.jl <snap.jls> <out.h5> [halfwidth_pc=24] -- compact dump of a run_gas snapshot: DM particles (global index, Float32-quantised position in pc rel. to cpeak, mass) and gas leaf cells
# NOTE: dataset "m" = V * Omega_m rho_c L^3 / h  (Mu includes L^3, right for gas cell volumes in box units); the DM particle mass is m / L^3 (V is a physical volume in (Mpc/h)^3), which the python readers apply.
# (pos, dx, n_H-rho, T, v in km/s incl. stream) within a cube of the densest cell.  Index = position in the snapshot arrays = the particle's global (lattice) index, identical across snapshots of a lineage.  CPU only.
using Serialization, HDF5
sn = deserialize(ARGS[1]); half = length(ARGS) > 2 ? parse(Float64, ARGS[3]) : 24.0
L = sn.L; h = sn.h; z = sn.z; a = 1 / (1 + z); PC = L * 1e6 / (h * (1 + z)); c = collect(Float64.(sn.cpeak)); Mu = sn.Omega_m * 2.775366e11 * L^3 / h
w1(d) = d - round(d); hb = half / PC
ok = Vector{Bool}(undef, length(sn.px))
Threads.@threads for i in eachindex(sn.px)
    ok[i] = abs(w1(Float64(sn.px[i]) - c[1])) < hb && abs(w1(Float64(sn.py[i]) - c[2])) < hb && abs(w1(Float64(sn.pz[i]) - c[3])) < hb
end
idx = findall(ok)
kv = 100 * L / a
h5open(ARGS[2], "w") do f
    f["idx"] = idx
    f["x"] = [w1(Float64(sn.px[i]) - c[1]) * PC for i in idx]; f["y"] = [w1(Float64(sn.py[i]) - c[2]) * PC for i in idx]; f["z"] = [w1(Float64(sn.pz[i]) - c[3]) * PC for i in idx]
    f["m"] = [Float64(sn.V[i]) * Mu for i in idx]
    for (nm, g) in (("x", c_ -> c_.X), ("y", c_ -> c_.Y), ("z", c_ -> c_.Z), ("rho", c_ -> c_.rho), ("T", c_ -> c_.T), ("vx", c_ -> c_.vx), ("vy", c_ -> c_.vy), ("vz", c_ -> c_.vz), ("xH2", c_ -> c_.xH2), ("xHD", c_ -> c_.xHD))
        v_ = Float64.(vcat((g(c_) for c_ in sn.cells)...))
        nm in ("x", "y", "z") && (v_ = w1.(v_ .- c[findfirst(==(nm), ["x", "y", "z"])]) .* PC)    # pc rel. to the peak
        nm in ("vx", "vy", "vz") && (v_ .*= kv)
        f["g_" * nm] = v_
    end
    f["g_dx"] = PC .* vcat((fill(c_.dx, length(c_.X)) for c_ in sn.cells)...); f["g_l"] = vcat((fill(c_.l, length(c_.X)) for c_ in sn.cells)...)
    at = attributes(f); at["z"] = z; at["a"] = a; at["PC"] = PC; at["Mu"] = Mu; at["cpeak"] = c; at["nHm"] = sn.nHm; at["nHmax"] = sn.nHmax; at["fb"] = sn.fb; at["kv"] = kv; at["h"] = h; at["L"] = L; at["Omega_m"] = sn.Omega_m
end
println("ok ", ARGS[2], " n_dm=", length(idx), " of ", length(sn.px), " ncell=", sum(length(c_.X) for c_ in sn.cells))
