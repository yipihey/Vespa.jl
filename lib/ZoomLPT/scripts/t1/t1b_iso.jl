# Isolation experiments for the T1b/T1c LPT failure: swap tests, far_on_mesh (H2), deconvolution (H1).
include(joinpath(@__DIR__, "t1bc_lib.jl"))
const OUT = joinpath(@__DIR__, "..", "..", "..", "..", "reports", "zoomlpt"); mkpath(OUT)
Np = 64; L = 64.0
io = open(joinpath(OUT, "T1b_iso.csv"), "w")
println(io, "config,run,dx_max_start,dg_start,dx_max_end,dx_rms_end,dg_end")
function rec(cfg, nm, r)
    e0 = r.e0; e1 = r.e1
    println(io, join([cfg, nm, e0.dx, e0.g, e1.dx, e1.dx_rms, e1.g], ",")); flush(io)
end
δ = gaussian_delta(Np, 1.0, 0.04, 11)
for dec in (false, true)
    cfg = dec ? "deconv" : "plain"
    println("== T1b $cfg ==")
    c = t1_case(δ; Np, L, q_c = fill(L / 2, 3), R_N = 0.25L, w = 0.16L, nsteps = 160, deconvolve = dec)
    runs = [("oracle", () -> run_zoom(c; mode = :oracle, far_method = :mesh, label = "oracle")),
            ("lpt", () -> run_zoom(c; mode = :lpt, label = "LPT")),
            ("lptS+oracle_far", () -> run_zoom(c; mode = :lpt, far_method = :mesh, zkw = (far_source = :oracle,), label = "LPT S + oracle far")),
            ("oracleS+table_far", () -> run_zoom(c; mode = :oracle, zkw = (far_source = :table,), label = "oracle S + table far"))]
    dec && push!(runs, ("lpt_farmesh", () -> run_zoom(c; mode = :lpt, zkw = (far_on_mesh = true,), label = "LPT far_on_mesh")))
    for (nm, f) in runs
        r = f(); rec(cfg, nm, r)
        if nm in ("lpt", "oracle")
            open(joinpath(OUT, "T1b_profile_iso_$(cfg)_$(nm).csv"), "w") do io2
                println(io2, "s_lo,s_hi,dg_start_max,dg_start_rms,dx_start_max,dg_end_max,dg_end_rms,dx_end_max,n")
                a = profile_rows(c, r.e0); b = profile_rows(c, r.e1)
                for (x, y) in zip(a, b); println(io2, join([x[1], x[2], x[3], x[4], x[5], y[3], y[4], y[5], x[6]], ",")); end
            end
        end
    end
end
close(io)

# T1c with deconvolution
io = open(joinpath(OUT, "T1c_iso.csv"), "w")
println(io, "config,run,dx_max_over_psimax_end,dg_end,edge_ratio,edge_n_gt3,edge_n")
A = 0.9; kw_ = 2; ψmax = A * L / (2π * kw_); R_N = 0.25L; h = 1.0
δc = Array{Float64}(undef, Np, Np, Np)
for k in 1:Np, j in 1:Np, i in 1:Np; δc[i, j, k] = A * cos(2π * kw_ * (i - 0.5) * h / L); end
c = t1_case(δc; Np, L, q_c = [L / 4, L / 2, L / 2], R_N, w = 0.16L, nsteps = 160, deconvolve = true)
s = c.zs.s[c.idx]
for (nm, kw) in (("oracle", (mode = :oracle, far_method = :mesh)), ("lpt", (mode = :lpt,)))
    r = run_zoom(c; maxdisp = 8.0, zkw = (kernel_Mfac = 4, pad = 16), label = "T1c deconv " * nm, kw...)
    e1 = r.e1; edge = (R_N - 2h) .<= s .< R_N; inter = s .< (R_N - 2h); med = median(e1.ndx[inter])
    println(io, join(["deconv", nm, maximum(e1.ndx) / ψmax, e1.g, maximum(e1.ndx[edge]) / med, count(e1.ndx[edge] .> 3med), count(edge)], ",")); flush(io)
end
close(io)
