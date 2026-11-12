# P6b: MUSIC2 `camb_file` transfer table with the SAME CLASS run as T4 (WP-L): the CLASS power spectra MUSIC wrote for the T4 box
# (/zpool/.../wpL/music_t4/input_powerspec.txt: columns k, P_cdm, P_theta_cdm, P_bar, P_vbar, P_total, P_vtotal at z_pk = 200, Planck 2018 EE+BAO+SN, sigma8 = 0.8102, n_s = 0.96822).
# T(k) = sqrt(P/k^n_s) (shape only: MUSIC re-normalises to sigma_8).  Column layout as scripts/filtertable.jl: 2 = T_cdm, 3 = T_b, 7 = T_total, 11/12 = velocity.
# `which` selects the density column used for all of cols 2,3,7,11,12 ("total" | "cdm"); unused columns are 1.
using Printf
src = "/zpool/nvme/data/tabel_scratch/zoomlpt/wpL/music_t4/input_powerspec.txt"
out = ARGS[1]; which = length(ARGS) >= 2 ? ARGS[2] : "total"; ns = 0.96822
col = Dict("cdm" => 2, "total" => 6, "bar" => 4)[which]
rows = [parse.(Float64, split(ln)) for ln in eachline(src) if !startswith(ln, "#") && !isempty(strip(ln))]
rows = filter(r -> r[col] > 0, rows)
open(out, "w") do io
    println(io, "# k T_cdm T_b photon nu mass_nu T_tot no_nu total_de Weyl Tv_cdm Tv_b vb-vc   (T = sqrt(P_$which / k^ns) of the T4 CLASS run; P6b make_tf_t4.jl)")
    for r in rows
        T = sqrt(r[col] / r[1]^ns)
        @printf(io, "%.12e %.12e %.12e 1 1 1 %.12e 1 1 1 %.12e %.12e 1\n", r[1], T, T, T, T, T)
    end
end
println("wrote $out: $(length(rows)) rows, k = $(rows[1][1]) .. $(rows[end][1]) h/Mpc, column $which")
