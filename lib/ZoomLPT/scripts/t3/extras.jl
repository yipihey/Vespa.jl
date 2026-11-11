# T3 extras: (a) systematic part of the conv-MUSIC level-8 initial mismatch (LS slopes, residual after slope removal); (b) cost numbers (LPT B=15 vs conventional runs).
using HDF5, Printf, Statistics
include(joinpath(@__DIR__, "common.jl"))
minimg1(d) = d - L_BOX * round(d / L_BOX)
x_par, p_par = h5open(f -> (read(f["x"]), read(f["p"])), joinpath(WJ, "ics", "parent_ics.h5"), "r")
io = IOBuffer()
println(io, "## (a) conv-MUSIC level-8 initial mismatch, zone-N particles, decomposition")
println(io, "| halo | n | rms disp mismatch [h] | % of rms disp | LS slope MUSIC/parent (disp) | residual rms after slope [h] | % | max after slope [h] | LS slope (momentum) | momentum residual rms after slope, % of rms p |")
println(io, "|---|---|---|---|---|---|---|---|---|---|")
for n in HALOS
    h = h5open(joinpath(WJ, "ics", "conv_music_$n.h5"), "r"); x = read(h["x"]); p = read(h["p"]); id = read(h["id"]); lev = read(h["level"]); close(h)
    zone = Int.(h5open(f -> read(f["ids"]), joinpath(NDIR, "$(n)_B15.h5"), "r")); zs = Set(zone)
    sel = [j for j in eachindex(id) if id[j] > 0 && id[j] in zs]
    dm = zeros(3, length(sel)); dp = similar(dm); pm = similar(dm); pp = similar(dm)
    for (k, j) in enumerate(sel)
        e = id[j]; q = lattice_q(e)
        for c in 1:3
            dm[c, k] = minimg1(x[c, j] - q[c]); dp[c, k] = minimg1(x_par[c, e] - q[c]); pm[c, k] = p[c, j]; pp[c, k] = p_par[c, e]
        end
    end
    s = sum(dm .* dp) / sum(dp .^ 2); r = dm .- s .* dp
    rms0 = sqrt(mean(sum(abs2, dm .- dp; dims = 1))); rmsd = sqrt(mean(sum(abs2, dp; dims = 1)))
    rr = sqrt(mean(sum(abs2, r; dims = 1))); rmax = maximum(sqrt.(sum(abs2, r; dims = 1)))
    sp = sum(pm .* pp) / sum(pp .^ 2); rp = pm .- sp .* pp
    @printf io "| %s | %d | %.4f | %.2f | %.5f | %.4f | %.2f | %.4f | %.5f | %.2f |\n" n length(sel) rms0 / H_MESH 100rms0 / rmsd s rr / H_MESH 100rr / rmsd rmax / H_MESH sp 100sqrt(mean(sum(abs2, rp; dims = 1))) / sqrt(mean(sum(abs2, pp; dims = 1)))
end
println(io, "\n## (b) cost")
println(io, "| run | particles | mesh | setup s | GPU run s (200 steps) | median ms/step | GPU mem GiB | extra |\n|---|---|---|---|---|---|---|---|")
fl = h5open(joinpath(WJ, "floor", "steps.h5"), "r"); st = read(fl["step_seconds"]); fa = attrs(fl)
@printf io "| floor (unigrid GPU) | %d | 256^3 | ICs %.1f (CPU 2LPT) | %.1f | %.2f | %.2f | |\n" fa["n"] fa["ics_s"] fa["wall_s"] 1e3 * median(st[2:end]) fa["gpu_mem_gib"]
close(fl)
for n in HALOS
    for var in ("merge", "music")
        h = h5open(joinpath(WJ, "runs", "conv_$(var)_$n.h5"), "r"); a = attrs(h)
        @printf io "| conv-%s %s | %d | 256^3 | upload %.2f | %.2f | %.2f | %.2f | L8 %d / L7 %d / L6 %d |\n" var n a["n"] a["setup_s"] a["wall_run_s"] 1e3 * a["median_step_s"] a["gpu_mem_gib"] count(==(8), read(h["level"])) count(==(7), read(h["level"])) count(==(6), read(h["level"]))
        close(h)
    end
    h = h5open(joinpath(WI, "runs", "frozen", "lpt", "$(n)_B15.h5"), "r"); a = attrs(h); stl = read(h["step_seconds"])
    t = h5open(joinpath(WH, "tables", "$(n)_B15.h5"), "r"); nS = length(read(t["shell/V"])); close(t)
    @printf io "| LPT B=15 %s | %d zone N + %d S elements | %d^3 isolated | setup %.1f | %.2f | %.2f | %.2f | R_S %.1f, table %.1f MB |\n" n a["n_zoneN"] nS a["mesh_N"] a["wall_setup_s"] a["wall_run_s"] 1e3*median(stl[2:end]) a["gpu_mem_gib"] a["R_S"] filesize(joinpath(WH, "tables", "$(n)_B15.h5")) / 1e6
    close(h)
end
println(io, "\nMUSIC wall (s): ", join(["$n=$(strip(read(joinpath(WJ, "music", n, "music_wall_s.txt"), String)))" for n in HALOS], ", "))
write(joinpath(WJ, "analysis", "extras.md"), String(take!(io)))
println(read(joinpath(WJ, "analysis", "extras.md"), String))
