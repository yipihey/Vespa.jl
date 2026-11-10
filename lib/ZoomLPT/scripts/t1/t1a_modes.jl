# T1a addendum (WP-E): (1) parent-coordinate vs fictitious-frame integration, (2) oracle far field: :mesh vs generator.jl.
# Writes reports/zoomlpt/T1a_modes.csv, T1a_farmethod.csv, T1a_profile_modes.csv.  Run: julia -t 32 --project=lib/ZoomLPT/test <this>
include(joinpath(@__DIR__, "t1a_lib.jl"))
const OUT = joinpath(@__DIR__, "..", "..", "..", "..", "reports", "zoomlpt"); mkpath(OUT)
io = open(joinpath(OUT, "T1a_modes.csv"), "w")
println(io, "nsteps,w_over_L,frame_mode,dx_start,dg_start,dx_end,dxrms_end,dg_end")
for ns in (40, 80, 160, 320), wf in (0.12, 0.16), fm in (:parent, :frame)
    r = t1a(Np = 64, nsteps = ns, w_frac = wf, verbose = false, zkw = (frame_mode = fm,))
    e0 = r.out[1][2]; e1 = r.out[end][2]
    @printf("steps=%d w=%.2f %-6s: start dg=%.2e | end dx=%.2e (rms %.2e) dg=%.2e\n", ns, wf, fm, e0.g, e1.dx, e1.dx_rms, e1.g)
    println(io, join([ns, wf, fm, e0.dx, e0.g, e1.dx, e1.dx_rms, e1.g], ",")); flush(io)
    if ns == 160 && fm === :parent
        open(joinpath(OUT, "T1a_profile_parentmode_w$(wf).csv"), "w") do io2
            println(io2, "s_lo,s_hi,start_max,start_rms,end_max,end_rms,n")
            rec = r.rec; idxN = r.idxN; L = rec.L
            s = [sqrt(sum(c -> ZL._zl_minimg(rec.q[c, j] - 32.0, L)^2, 1:3)) for j in idxN]
            edges = range(0, 16; length = 17)
            for b in 1:16
                m = edges[b] .<= s .< edges[b+1]; any(m) || continue
                f(e, v) = v == :max ? maximum(e.ndg[m]) / e.rmsg : sqrt(mean(e.ndg[m] .^ 2)) / e.rmsg
                println(io2, join([edges[b], edges[b+1], f(e0, :max), f(e0, :rms), f(e1, :max), f(e1, :rms), count(m)], ","))
            end
        end
    end
end
close(io)
io = open(joinpath(OUT, "T1a_farmethod.csv"), "w")
println(io, "w_over_L,far,dg_start,dx_end,dg_end")
for wf in (0.12, 0.16)
    for (nm, kw) in (("mesh", (;)),
                     ("generator_noNSimages", (far_method = :generator, zkw = (ns_images = false,))),
                     ("generator+NSimages", (far_method = :generator, zkw = (ns_images = true,))),
                     ("generator+NSimages_mf3_im64", (far_method = :generator, zkw = (ns_images = true, mesh_factor = 3, image_mesh = 64))))
        r = t1a(Np = 64, nsteps = 160, w_frac = wf, verbose = false; kw...)
        e0 = r.out[1][2]; e1 = r.out[end][2]
        @printf("farmethod w=%.2f %-30s: start dg=%.2e | end dx=%.2e dg=%.2e\n", wf, nm, e0.g, e1.dx, e1.g)
        println(io, join([wf, nm, e0.g, e1.dx, e1.g], ",")); flush(io)
    end
end
close(io)
