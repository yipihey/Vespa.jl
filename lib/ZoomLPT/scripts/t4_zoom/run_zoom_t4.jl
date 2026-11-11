# WP-M B2: T4 LPT-outside zooms on the GPU (Float32).  Same operator / matched kernel / parent-coordinate mode / ns_images as the T2a runner
# (t2a_gpu/run_zoom_gpu.jl, KMFAC = 4), the parent's step list from WL (200 steps, z 200 -> 20, outputs z = 30, 25, 20).
#   JULIA_CUDA_HARD_MEMORY_LIMIT=20GiB julia -t 8 --project=lib/ZoomLPT/scripts/gpu_gen run_zoom_t4.jl main
#   ... run_zoom_t4.jl diag A1:0.5,...     (tables tagged _kc02)
using CUDA, ZoomLPT, HDF5, Printf, Dates, FFTW, Statistics
include(joinpath(@__DIR__, "common_t4.jl"))
const ZL = ZoomLPT
const KMFAC = 4
const al = step_list(); const nst = length(al)
const outk = Dict{Int,Tuple{Int,Float64}}()
for (j, z) in enumerate(OUT_Z)
    i = argmin(abs.(al .- 1 / (1 + z))); abs(al[i] - 1 / (1 + z)) < 1e-12 || error("z=$z not a node"); outk[i] = (j, z)
end
mesh_size(rmaxS) = 2 * ceil(Int, rmaxS / H_MESH) + 14

function run_one(name, τ, tag)
    odir = joinpath(RDIR, tag == "" ? "main" : "diag"); mkpath(odir)
    out = joinpath(odir, tname(name, τ, tag)); isfile(out) && (say("exists, skipped: $out"); return)
    t_all = time()
    t_tab = @elapsed tab = ZL.read_table(joinpath(TDIR, tname(name, τ, tag)))
    ic = h5open(joinpath(NDIR, tname(name, τ)), "r") do h
        (; x = read(h["x"]), p = read(h["p"]), V = read(h["V"]), ids = Int.(read(h["ids"])))
    end
    ftab = ZL.ChebTable(vcat(tab.x_c, tab.dx_c_dD, tab.frame_accel), tab.D[1], tab.D[end]; var = :D)
    rmaxS = 0.0
    sh = tab.shell; y = zeros(9); psis = vcat([sh.psi1, sh.psi2], sh.psi_higher)
    for D in range(tab.D[1], tab.D[end]; length = 25)
        ZL.eval!(y, ftab, D)
        v = copy(sh.q); Dn = 1.0
        for ps in psis; Dn *= D; v .+= Dn .* ps; end
        rmaxS = max(rmaxS, sqrt(maximum(sum(abs2, v .- y[1:3]; dims = 1))))
    end
    N = mesh_size(rmaxS)
    t_setup = time()
    zr = ZL.ZoomRun(tab, (x = ic.x, p = ic.p, V = ic.V, a = al[1]); mesh = (N = N, h = H_MESH), Ωm = OMEGA_M, mode = :lpt, kernel = :spectral_matched, box = L_BOX,
                    frame_mode = :parent, ns_images = true, fft_flags = FFTW.ESTIMATE, kernel_Mfac = KMFAC)
    gz = ZL.gpu_zoom(zr)
    t_setup = time() - t_setup
    nN = size(ic.x, 2)
    com = zeros(3, nst); rmaxN = zeros(nst); rvS = zeros(nst); rvT = fill(NaN, nst); wall = zeros(nst)
    rvtab = ZL.ChebTable(reshape(tab.R_valid, 1, :), tab.domain[1], tab.domain[2]); yv = zeros(1)
    pos_out = zeros(3, nN, length(OUT_Z)); mom_out = zeros(3, nN, length(OUT_Z))
    function record!(i)
        xc = gz.xc
        xp = ZL.gpu_positions(gz; wrap = false)
        com[:, i] = vec(sum(xp; dims = 2)) ./ nN
        rmaxN[i] = sqrt(maximum(sum(abs2, xp .- xc; dims = 1)))
        xs = ZL.gpu_shell_positions(gz); w = ZL.gpu_weights_S(gz)
        m = Inf
        for j in 1:size(xs, 2)
            w[j] < 0.999 || continue
            m = min(m, sqrt((xs[1, j] - xc[1])^2 + (xs[2, j] - xc[2])^2 + (xs[3, j] - xc[3])^2))
        end
        rvS[i] = m
        ZL.eval!(yv, rvtab, ZL.growth_at(zr.growth, gz.a)[1]); rvT[i] = yv[1]
        if haskey(outk, i)
            jo, _ = outk[i]
            pos_out[:, :, jo] = ZL.gpu_positions(gz; wrap = true); mom_out[:, :, jo] = ZL.gpu_momenta(gz)
        end
    end
    CUDA.@sync ZL.gpu_compute_accel!(gz, al[1])
    record!(1)
    tlast = Ref(time()); fail_step = 0; fail_msg = ""; last_i = Ref(1)
    try
        ZL.gpu_run!(gz, al[2:end]; callback = (g, i) -> begin
            wall[i+1] = time() - tlast[]; record!(i + 1); tlast[] = time(); last_i[] = i + 1
        end)
    catch err
        fail_step = last_i[] + 1; fail_msg = sprint(showerror, err)
        say(@sprintf("DIVERGED %s tau=%.1f%s at step %d: %s", name, τ, tag, fail_step - 1, fail_msg))
    end
    t_run = sum(wall); mem = ZL.gpu_memory_bytes(gz)
    h5open(out * ".tmp", "w") do h
        h["a"] = al; h["z"] = 1 ./ al .- 1; h["com"] = com; h["rmaxN"] = rmaxN; h["Rvalid_shell"] = rvS; h["Rvalid_ref"] = rvT; h["step_seconds"] = wall
        h["pos_out"] = pos_out; h["mom_out"] = mom_out; h["ids"] = Int32.(ic.ids); h["out_z"] = OUT_Z
        h["xc"] = hcat([let y = zeros(9); ZL.eval!(y, ftab, ZL.growth_at(zr.growth, a)[1]); y[1:3] end for a in al]...)
        a_ = attrs(h)
        a_["target"] = name; a_["tau"] = τ; a_["tag"] = tag; a_["mesh_N"] = N; a_["kernel_Mfac"] = KMFAC
        a_["R_N"] = tab.R_N; a_["R_S"] = tab.R_S; a_["wall_total_s"] = time() - t_all; a_["wall_setup_s"] = t_setup; a_["wall_run_s"] = t_run; a_["table_read_s"] = t_tab
        a_["rmaxS_Lagr_to_Eul"] = rmaxS; a_["table"] = joinpath(TDIR, tname(name, τ, tag)); a_["threads"] = Threads.nthreads()
        a_["nsteps"] = nst - 1; a_["fail_step"] = fail_step; a_["fail_msg"] = fail_msg; a_["last_step_done"] = last_i[] - 1
        a_["gpu"] = "RTX A6000 Float32"; a_["gpu_mem_gib"] = mem / 2^30; a_["n_zoneN"] = nN
        for (k, v) in gz.timers; a_["timer_" * String(k)] = v; end
    end
    mv(out * ".tmp", out; force = true)
    say(@sprintf("%s: N=%d mesh, R_N=%.5f R_S=%.5f, nN=%d, nS=%d, setup %.1f s, run %.1f s (%.1f ms/step), mem %.2f GiB, min Rv/rmaxN=%.3f end=%.3f%s", basename(out), N, tab.R_N, tab.R_S, nN, length(tab.shell.V),
                 t_setup, t_run, 1e3 * t_run / max(1, last_i[] - 1), mem / 2^30, minimum(rvT[1:last_i[]] ./ rmaxN[1:last_i[]]), rvT[last_i[]] / rmaxN[last_i[]], fail_step > 0 ? "  [DIVERGED]" : ""))
    gz = nothing; zr = nothing; GC.gc(); CUDA.reclaim()
end
mode = ARGS[1]
jobs = mode == "main" ? [(n, τ, "") for n in TARGETS for τ in TAUS] : [(split(s, ':')[1], parse(Float64, split(s, ':')[2]), "_kc02") for s in split(ARGS[2], ',')]
say("T4 GPU zooms: $(length(jobs)) runs ($mode)")
for (n, τ, tag) in jobs
    try; run_one(n, τ, tag); catch err; say("FAILED $n $τ $tag: " * sprint(showerror, err, catch_backtrace())); end
end
say("DONE")
