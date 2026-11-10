# T1b gate (ADR-0007): LPT-outside zoom (generate_table 3LPT, unfiltered, N_t=16, l_max=24) vs the 2LPT-started periodic parent,
# with the oracle zoom alongside.  Linear Gaussian field, N_p = 64, 160 steps.  Writes reports/zoomlpt/T1b_*.csv
# Run: julia -t 32 --project=lib/ZoomLPT/test lib/ZoomLPT/scripts/t1/t1b.jl
include(joinpath(@__DIR__, "t1bc_lib.jl"))
const OUT = joinpath(@__DIR__, "..", "..", "..", "..", "reports", "zoomlpt"); mkpath(OUT)
Np = 64; L = 64.0
io = open(joinpath(OUT, "T1b_results.csv"), "w")
println(io, "kfrac,w_over_L,run,dx_max_start,dg_start,dx_max_end,dx_rms_end,dg_end,dx_max_run,dg_max_run")
function record(kfrac, wf, nm, r)
    e0 = r.e0; e1 = r.e1
    println(io, join([kfrac, wf, nm, e0.dx, e0.g, e1.dx, e1.dx_rms, e1.g, maximum(o[2].dx for o in r.out), maximum(o[2].g for o in r.out)], ",")); flush(io)
end
function profile(kfrac, wf, nm, c, r)
    open(joinpath(OUT, "T1b_profile_k$(kfrac)_w$(wf)_$(nm).csv"), "w") do io2
        println(io2, "s_lo,s_hi,dg_start_max,dg_start_rms,dx_start_max,dg_end_max,dg_end_rms,dx_end_max,n")
        a = profile_rows(c, r.e0); b = profile_rows(c, r.e1)
        for (x, y) in zip(a, b)
            println(io2, join([x[1], x[2], x[3], x[4], x[5], y[3], y[4], y[5], x[6]], ","))
        end
    end
end
for kfrac in (0.5, 0.25, 0.125), wf in (0.16, 0.12)
    (kfrac != 0.5 && wf != 0.16) && continue
    println("== kfrac = $kfrac (P cutoff at kfrac k_Nyq), w = $wf L ==")
    δ = gaussian_delta(Np, 1.0, 0.04, 11; kfrac)
    c = t1_case(δ; Np, L, q_c = fill(L / 2, 3), R_N = 0.25L, w = wf * L, nsteps = 160)
    runs = [("oracle_mesh", () -> run_zoom(c; mode = :oracle, far_method = :mesh)),
            ("lpt", () -> run_zoom(c; mode = :lpt))]
    kfrac == 0.5 && push!(runs, ("lpt_noNSimg", () -> run_zoom(c; mode = :lpt, zkw = (ns_images = false,))))
    for (nm, f) in runs
        r = f(); record(kfrac, wf, nm, r); profile(kfrac, wf, nm, c, r)
    end
end
close(io)
