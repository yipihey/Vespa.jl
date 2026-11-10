# T1c gate (ADR-0007): plane-wave pancake whose caustic plane passes through the zone-N boundary; evolved to 0.9 D_cross
# (D_cross = 1/A, end at D(a=1) = 1 => A = 0.9).  Two wavelengths per box (sheets at x=0, L/2); the zone centre sits midway, so both
# sheets are tangent to the N sphere (R_N = L/4).  [With ONE wavelength the collapsing far material enters the N region and
# the multipole far field is invalid (R_zero 11 < R_N): the pancake test needs R_N + w to contain the flow into the sheet.]  Oracle and LPT zooms vs the 2LPT-started periodic parent (N_p = 64, 160 steps).
include(joinpath(@__DIR__, "t1bc_lib.jl"))
const OUT = joinpath(@__DIR__, "..", "..", "..", "..", "reports", "zoomlpt"); mkpath(OUT)
Np = 64; L = 64.0; h = 1.0; A = 0.9; R_N = 0.25L
kw_ = 2                                   # two wavelengths per box: sheets at x = 0 and L/2, centre between them
ψmax = A * L / (2π * kw_)                       # pancake maximum displacement at D = 1
δ = Array{Float64}(undef, Np, Np, Np)
for k in 1:Np, j in 1:Np, i in 1:Np
    δ[i, j, k] = A * cos(2π * kw_ * (i - 0.5) * h / L)
end
io = open(joinpath(OUT, "T1c_results.csv"), "w")
println(io, "w_over_L,plane_dist_over_RN,run,dx_max_over_psimax_end,dx_max_run,dg_max_end_over_rms,edge_max_over_interior_median_dx,edge_n_gt3x_median,edge_n,interior_median_dx")
for wf in (0.16,), pd in (1.0,)
    q_c = [L / 2 / kw_ * (pd * R_N * 2 * kw_ / L == 1.0 ? 1.0 : 1.0), L / 2, L / 2]
    println("== w = $wf L, caustic plane at $(pd) R_N from the zone centre ==")
    c = t1_case(δ; Np, L, q_c, R_N, w = wf * L, nsteps = 160)
    s = c.zs.s[c.idx]
    for (nm, kw) in (("oracle_mesh", (mode = :oracle, far_method = :mesh)), ("lpt", (mode = :lpt,)))
        r = run_zoom(c; maxdisp = 8.0, zkw = (kernel_Mfac = 4, pad = 16), kw...)
        e1 = r.e1
        edge = (R_N - 2h) .<= s .< R_N; inter = s .< (R_N - 2h)
        med = median(e1.ndx[inter])
        ge = count(e1.ndx[edge] .> 3med)
        dxmax_run = maximum(maximum(o[2].ndx) for o in r.out) / ψmax
        @printf("  %-12s max|dx|/psi_max = %.2e (over run %.2e), max|dg|/rms g = %.2e, edge max/interior-median = %.2f, %d of %d edge particles > 3x median (median %.2e)\n",
                nm, maximum(e1.ndx) / ψmax, dxmax_run, e1.g, maximum(e1.ndx[edge]) / med, ge, count(edge), med)
        println(io, join([wf, pd, nm, maximum(e1.ndx) / ψmax, dxmax_run, e1.g, maximum(e1.ndx[edge]) / med, ge, count(edge), med], ",")); flush(io)
        open(joinpath(OUT, "T1c_profile_$(nm).csv"), "w") do io2
            println(io2, "s_lo,s_hi,dg_start_max,dg_start_rms,dx_start_max,dg_end_max,dg_end_rms,dx_end_max,n")
            a = profile_rows(c, r.e0); b = profile_rows(c, r.e1)
            for (x, y) in zip(a, b)
                println(io2, join([x[1], x[2], x[3], x[4], x[5], y[3], y[4], y[5], x[6]], ","))
            end
        end
    end
end
close(io)
