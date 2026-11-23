# t3_dmproj_dump.jl <snap.jls> <out.h5> : dump DM particles (box units), tier masses (Msun, physical) and snapshot scalars for t3_dmproj.py.  CPU only.
using Serialization, HDF5
s = deserialize(ARGS[1])
Vall = Float64.(s.V) ./ s.fc                                     # as c9d_slices.jl: w = V/fc, "DM carries all matter"
mass_msun = Vall .* s.Omega_m .* 2.775366e11 ./ s.h              # same normalisation as M200m there (Msun/h -> Msun)
h5open(ARGS[2], "w") do f
    f["px"] = Float64.(s.px); f["py"] = Float64.(s.py); f["pz"] = Float64.(s.pz); f["mass"] = mass_msun
    a = attributes(f); a["L"] = s.L; a["cpeak"] = collect(s.cpeak); a["z"] = s.z; a["h"] = s.h; a["vbc"] = collect(s.vbc_kms); a["core_c"] = collect(s.core.c)
end
println(length(s.px), " particles, total mass ", sum(mass_msun), " Msun")
