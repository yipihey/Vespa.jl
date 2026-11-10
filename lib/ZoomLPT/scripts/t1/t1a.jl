# T1a gate (ADR-0007): oracle zoom vs periodic parent, linear Gaussian field, Np = 64.
# Run:  julia -t 16 --project=lib/ZoomLPT/test lib/ZoomLPT/scripts/t1/t1a.jl
# Writes reports/zoomlpt/T1a_*.csv (plotted by plot_t1a.py -> T1a_profile.png, T1a_steps.png)
include(joinpath(@__DIR__, "t1a_lib.jl"))
const OUT = joinpath(@__DIR__, "..", "..", "..", "..", "reports", "zoomlpt")
mkpath(OUT)

function endpoints(r)
    e0 = zoom_errors_at(r, 1); e1 = zoom_errors_at(r, length(r.rec.a))
    return e0, e1
end
# NB: t1a() returns the ZoomRun at the END state; start-state errors were recorded in r.out[1].
function summarize(name, r)
    e0 = r.out[1][2]; e1 = r.out[end][2]
    @printf("%-34s start: dx %.2e dg %.2e | end: dx %.2e (rms %.2e) dg %.2e\n", name, e0.dx, e0.g, e1.dx, e1.dx_rms, e1.g)
    return (name = name, dx0 = e0.dx, dg0 = e0.g, dx1 = e1.dx, dxr1 = e1.dx_rms, dg1 = e1.g)
end

rows = []
open(joinpath(OUT, "T1a_steps.csv"), "w") do io
    println(io, "nsteps,dx_start,dg_start,dx_end,dxrms_end,dg_end,dg_max_over_run,dx_max_over_run")
    for ns in (40, 80, 160, 320)
        r = t1a(Np = 64, nsteps = ns, verbose = false)
        e0 = r.out[1][2]; e1 = r.out[end][2]
        @printf("steps=%d: start dx=%.2e dg=%.2e | end dx=%.2e (rms %.2e) dg=%.2e\n", ns, e0.dx, e0.g, e1.dx, e1.dx_rms, e1.g)
        println(io, join([ns, e0.dx, e0.g, e1.dx, e1.dx_rms, e1.g, maximum(o[2].g for o in r.out), maximum(o[2].dx for o in r.out)], ","))
        flush(io)
        if ns == 160
            # profile |Δg|(s) at start and end
            rec = r.rec; idxN = r.idxN; L = rec.L
            s = [sqrt(sum(c -> ZL._zl_minimg(rec.q[c, j] - 32.0, L)^2, 1:3)) for j in idxN]
            open(joinpath(OUT, "T1a_profile.csv"), "w") do io2
                println(io2, "s_lo,s_hi,start_max,start_rms,end_max,end_rms,n")
                ea = e0; eb = e1
                edges = range(0, 16; length = 17)
                for b in 1:16
                    m = edges[b] .<= s .< edges[b+1]
                    any(m) || continue
                    f(e, v) = v == :max ? maximum(e.ndg[m]) / e.rmsg : sqrt(mean(e.ndg[m] .^ 2)) / e.rmsg
                    println(io2, join([edges[b], edges[b+1], f(ea, :max), f(ea, :rms), f(eb, :max), f(eb, :rms), count(m)], ","))
                end
            end
            for (nm, e) in (("start", e0), ("end", e1))
                @printf("   rms Psi_N (%s) = %.4e   rms g_N = %.4e\n", nm, e.rmsPsi, e.rmsg)
            end
        end
    end
end

println("\n== component breakdown (160 steps unless noted) ==")
cases = [
    ("baseline (spec)", (;)),
    ("kernel = :sampled", (kernel = :sampled,)),
    ("kernel M = 4N", (kernel_Mfac = 4,)),
    ("lmax = 16", (lmax = 16,)),
    ("lmax = 12", (lmax = 12,)),
    ("lmax = 32", (lmax = 32,)),
    ("taper t = 2h", (taper_mult = 2.0,)),
    ("taper t = 6h", (taper_mult = 6.0,)),
    ("w = 0.16 L", (w_frac = 0.16,)),
    ("w = 0.20 L", (w_frac = 0.20,)),
    ("far dipole dropped (lmin_far=2)", (lmin_far = 2,)),
    ("far = direct+periodic remainder (R_out=.5L)", (far_method = :direct,)),
    ("far = direct+periodic remainder (R_out=.4L)", (far_method = :direct, R_out = 0.4 * 64)),
    ("mesh phase fixed in frame (misaligned)", (mesh_phase = :frame,)),
]
open(joinpath(OUT, "T1a_components.csv"), "w") do io
    println(io, "case,dx_start,dg_start,dx_end,dxrms_end,dg_end")
    for (nm, kw) in cases
        try
            r = t1a(Np = 64, nsteps = 160, verbose = false; kw...)
            row = summarize(nm, r)
            println(io, join([replace(nm, "," => ";"), row.dx0, row.dg0, row.dx1, row.dxr1, row.dg1], ",")); flush(io)
        catch err
            println("  ", nm, " FAILED: ", sprint(showerror, err)[1:min(end, 200)])
        end
    end
end
