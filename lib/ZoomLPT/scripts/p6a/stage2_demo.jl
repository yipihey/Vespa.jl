# P6a task 3, stage 2: select a sub-target in the OUTPUT of a stage-1 zoom (run_output.h5 of run_hybrid_zoom.jl): FoF of the fine-tier particles, Lagrangian centre of the best sub-halo.
#   julia --project=lib/ZoomLPT/test lib/ZoomLPT/scripts/p6a/stage2_demo.jl <workdir>
using HDF5, Printf
include(joinpath(@__DIR__, "target_select.jl"))
wd = ARGS[1]
h = h5open(joinpath(wd, "run_output.h5"), "r"); xrel = read(h["xrel"]); qrel = read(h["qrel"]); lev = read(h["level"]); V = read(h["V"]); q_ref = read(h["q_ref"]); close(h)
fine = lev .== maximum(lev); Vf = V[fine][1]; dxf = cbrt(Vf); mp = RHO_CRIT_H2 * 0.3099 * Vf
@printf("stage-1 output: %d fine-tier particles, spacing %.4f h^-1Mpc, particle mass %.3g Msun/h\n", count(fine), dxf, mp)
for (pick, bin) in ((:most_massive, (8e7, 1e12)), (:most_isolated, (8e7, 1e12)))
    r = try
        select_subtarget(xrel[:, fine], qrel[:, fine], mp; mass_bin = bin, pick, spacing = dxf, minnp = 8)
    catch e
        println(pick, ": ", sprint(showerror, e)); continue
    end
    @printf("%-14s %d FoF sub-halos; chosen: M = %.3g Msun/h (%d particles), Lagrangian centre q_ref + %s = %s, d_iso/R200 = %.2f\n", pick, r.n_halos, r.mass, r.npart, string(round.(r.qc_rel, digits = 4)),
            string(round.(q_ref .+ r.qc_rel, digits = 4)), r.d_iso_R)
end
