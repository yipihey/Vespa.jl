# writes prep_target.toml (the prepare13c input) from target13c.toml + infall13c.toml; prints R_f
using TOML
OUT = "/zpool/nvme/data/tabel_scratch/deepzoom/p13c"; tg = TOML.parsefile(joinpath(OUT, "target13c.toml")); inf = TOML.parsefile(joinpath(OUT, "infall13c.toml"))
RL = tg["R_L_of_M_hMpc"]; Rf = 1.2 * max(3RL, inf["p99"])
open(joinpath(OUT, "prep_target.toml"), "w") do io
    TOML.print(io, Dict("R_L_hMpc" => RL, "q_hMpc" => tg["q_hMpc"], "nu_sigma" => tg["nu_sigma"], "M_Msun" => tg["M_Msun"], "z_c_finder" => tg["z_c"], "R_f_hMpc" => Rf))
end
println("R_L = ", RL * 1e3, " kpc/h ; R_f = ", Rf * 1e3, " kpc/h")
