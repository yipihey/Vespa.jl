# CPU Float64 vs GPU Float32 parity gate (ADR-0007 "T2a reduced and moved to the GPU"): T1b LPT setup at N_p = 32, same step list.
# Run:  JULIA_CUDA_HARD_MEMORY_LIMIT=20GiB julia -t 8 --project=lib/ZoomLPT/scripts/gpu lib/ZoomLPT/scripts/gpu/parity.jl
#   PARITY_SIGMA (default 0.04, the T1 amplitude), PARITY_NSTEPS (160), PARITY_MODE = lpt | oracle (adapter fed with data recorded from the CPU run)
using CUDA, ZoomLPT, Printf, Statistics, LinearAlgebra
include(joinpath(@__DIR__, "..", "t1", "t1bc_lib.jl"))
const SIG = parse(Float64, get(ENV, "PARITY_SIGMA", "0.04")); const NST = parse(Int, get(ENV, "PARITY_NSTEPS", "160"))
const MODES = split(get(ENV, "PARITY_MODE", "lpt,oracle"), ',')
Np = 32; L = 32.0
δ = gaussian_delta(Np, 1.0, SIG, 11; kfrac = 0.5)
c = t1_case(δ; Np, L, q_c = fill(L / 2, 3), R_N = 0.25L, w = 0.16L, nsteps = NST)
h = c.h; R_S = c.R_N + c.w
Nz = 2 * ceil(Int, (R_S + c.t / 2) / h) + 12
build() = ZL.ZoomRun(c.tab, (x = c.xs, p = c.ps, V = c.Vs, a = c.a0); mesh = (N = Nz, h = h), Ωm = c.Ωm, mode = :lpt, lmax_far = 24, taper_t = c.t, box = c.L,
                     oracle_source = c.rec, far_method = :mesh, R_out = 0.44c.L, t_out = 0.05c.L)
rms3(d) = sqrt(mean(sum(abs2, d; dims = 1)))
function compare(tag, zr_cpu, gz, rec)
    xc_ = ZL.positions(zr_cpu; wrap = false); xg = ZL.gpu_positions(gz; wrap = false)
    d = xg .- xc_; nd = vec(sqrt.(sum(abs2, d; dims = 1)))
    pc = ZL.momenta(zr_cpu); pg = ZL.gpu_momenta(gz)
    gc = ZL.accel_physical(zr_cpu); gg = ZL.gpu_accel(gz)
    rmsg = rms3(gc)
    ndg = vec(sqrt.(sum(abs2, gg .- gc; dims = 1)))
    @printf("  [%s] a=%.4f  max|dx|=%.3e h  rms|dx|=%.3e h   max|dp|/rms p=%.2e   max|dg|/rms g=%.2e (rms %.2e)  maxcomp|dx|=%.3e\n", tag, gz.a, maximum(nd) / h, sqrt(mean(abs2, nd)) / h,
            maximum(vec(sqrt.(sum(abs2, pg .- pc; dims = 1)))) / rms3(pc), maximum(ndg) / rmsg, sqrt(mean(abs2, ndg)) / rmsg, maximum(abs, d) / h)
    return maximum(nd) / h, sqrt(mean(abs2, nd)) / h
end
al = c.a_list
for mode in MODES
    println("=== parity mode = $mode, σ=$SIG, Np=$Np, N_mesh=$Nz, $(NST) steps ===")
    zc = build(); zg = build()
    od = nothing
    if mode == "oracle"
        # record per-step (xc, xS, W_S, alm_table) from a CPU LPT run; the adapter feeds CPU and GPU with the same numbers
        zrec = build(); nsl = length(al); nS = length(zrec.shell_V)
        S = zeros(3, nS, nsl); xcs = zeros(3, nsl); alms = zeros((24 + 1)^2, nsl); Sw = zrec.shell_V .* zrec.shell_W ./ h^3
        k = Ref(0); ZL.compute_accel!(zrec.sim, al[1]); 
        rec_k(a) = begin
            kk = argmin(abs.(al .- a)); S[:, :, kk] = zrec.xS; xcs[:, kk] = zrec.xc; alms[:, kk] = zrec.alm .- get(zrec.diag, :a_ns, 0.0)
        end
        rec_k(al[1])
        ZL.run!(zrec, al[2:end]; callback = (z, i) -> rec_k(al[i+1]))
        od = (S = S, Sw = Sw, alm = alms, xc = xcs, a = al)
        pre_orig = nothing
        zc.sim.pre! = (s_, a) -> begin
            kk = argmin(abs.(od.a .- a)); sim = zc.sim
            xc = od.xc[:, kk]; zc.a_cur = a; zc.xc = xc; zc.pf = zeros(3); zc.gff = zeros(3)
            sim.origin = ntuple(q -> round(Int, xc[q] / h - (Nz - 1) / 2) * h, 3)
            zc.xS = od.S[:, :, kk]; zc.VS = od.Sw .* h^3
            zc.alm = od.alm[:, kk]
            xN = sim.x .- xc; rN = maximum(sqrt.(sum(abs2, xN; dims = 1)))
            rel = hcat(xN, zc.xS .- xc); wts = vcat(ones(size(xN, 2)), zc.VS ./ h^3)
            zc.alm = zc.alm .+ ZL._ns_images(zc, rel, wts, xc, rN + h)
            nothing
        end
    end
    t_cpu = @elapsed begin
        ZL.compute_accel!(zc.sim, al[1])
        ZL.run!(zc, al[2:end])
    end
    @printf("CPU run (Float64, %d threads): %.1f s\n", Threads.nthreads(), t_cpu)
    gz = ZL.gpu_zoom(zg; oracle = od)
    CUDA.@sync ZL.gpu_compute_accel!(gz, al[1])
    # warm-up / initial-state comparison on a fresh CPU copy
    zc0 = build(); mode == "oracle" && (zc0.sim.pre! = zc.sim.pre!)
    ZL.compute_accel!(zc0.sim, al[1])
    compare("start", zc0, gz, c.rec)
    steptimes = Float64[]
    t_gpu = @elapsed ZL.gpu_run!(gz, al[2:end]; callback = (g, i) -> push!(steptimes, time()))
    compare("end  ", zc, gz, c.rec)
    @printf("GPU run (Float32): %.2f s total, %.3f s/step (median step interval %.3f s); timers %s\n", t_gpu, t_gpu / (length(al) - 1),
            median(diff(steptimes)), join(["$k=$(round(v; digits = 2))" for (k, v) in gz.timers], " "))
    @printf("GPU mem used: %.2f GiB\n", ZL.gpu_memory_bytes(gz) / 2^30)
end
