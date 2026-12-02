# chemfix_dump.jl <snap.jls> <out.h5> -- flatten a run_gas snapshot (all DM particles + gas leaf cells + metadata) to HDF5 for python halo/peak analysis.  CPU only.
using Serialization, HDF5
snap = deserialize(ARGS[1]); cells = snap.cells
h5open(ARGS[2], "w") do f
    f["px"] = Float64.(snap.px); f["py"] = Float64.(snap.py); f["pz"] = Float64.(snap.pz); f["V"] = Float64.(snap.V)
    for (nm, g) in (("x", c -> c.X), ("y", c -> c.Y), ("z", c -> c.Z), ("rho", c -> c.rho), ("T", c -> c.T), ("xH2", c -> c.xH2), ("xHD", c -> c.xHD), ("vx", c -> c.vx), ("vy", c -> c.vy), ("vz", c -> c.vz))
        f["g_" * nm] = Float64.(vcat((g(c) for c in cells)...))
    end
    f["g_dx"] = vcat((fill(c.dx, length(c.X)) for c in cells)...); f["g_l"] = vcat((fill(c.l, length(c.X)) for c in cells)...)
    a = attributes(f)
    for k in (:z, :nHm, :nHmax, :fb, :fc, :L, :Omega_m, :h, :step, :SNAPR); a[string(k)] = Float64(getproperty(snap, k)); end
    a["cpeak"] = collect(Float64.(snap.cpeak)); a["core_c"] = collect(Float64.(snap.core.c)); a["region_c"] = collect(Float64.(snap.region.center)); a["region_R"] = Float64(snap.region.radius)
    a["contam_c"] = collect(Float64.(snap.contam.c)); a["contam_nH"] = Float64(snap.contam.nH)
end
println("ok ", ARGS[2], " np=", length(snap.px), " ncell=", sum(length(c.X) for c in cells))
