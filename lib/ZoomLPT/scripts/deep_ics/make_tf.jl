# usage: julia make_tf.jl CLASS_tk.dat kJ out.txt [cutoff=0|1] [m_GeV=100] [Tkd_MeV=30] [kmax=1e11]
include(joinpath(@__DIR__, "deep_tf.jl"))
f, kJ, out = (ARGS[1] == "EH" ? nothing : ARGS[1]), parse(Float64, ARGS[2]), ARGS[3]
cut = length(ARGS) >= 4 ? ARGS[4] == "1" : false
m = length(ARGS) >= 5 ? parse(Float64, ARGS[5]) : 100.0
T = length(ARGS) >= 6 ? parse(Float64, ARGS[6]) : 30.0
kmax = length(ARGS) >= 7 ? parse(Float64, ARGS[7]) : 1e11
k, Tk, info = build_wimp_transfer(f; kJ, m_GeV=m, Tkd_MeV=T, cutoff=cut, kmax)
write_camb_file(out, k, Tk)
s = wimp_scales(; m_GeV=m, Tkd_MeV=T)
@printf("wrote %s: %d rows, k=%.1e..%.1e h/Mpc, cutoff=%s, extension %s\n", out, length(k), k[1], k[end], cut, info)
@printf("m=%.0f GeV Tkd=%.1f MeV: kfs=%.4g h/Mpc (%.4g /Mpc) kd=%.4g h/Mpc  Mcut=%.3g Msun\n", m, T, s.kfs, s.kfs_Mpc, s.kd, wimp_Mcut(; m_GeV=m, Tkd_MeV=T))
