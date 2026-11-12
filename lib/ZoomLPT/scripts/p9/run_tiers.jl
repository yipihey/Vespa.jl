# P9 step 2 (GPU): the merged-lattice tier hybrids (H2/H3/H4) of B1 with the T4 B1 tau=0.4 table, T4 zoom settings (matched kernel M = 4N, parent-coordinate mode,
# ns_images, Float32, the 200-step WL list).  Saves ALL particle positions/momenta at z = 30, 25, 20.
#   JULIA_CUDA_HARD_MEMORY_LIMIT=20GiB julia -t 8 --project=lib/ZoomLPT/scripts/gpu_gen lib/ZoomLPT/scripts/p9/run_tiers.jl H2 H3 H4
using CUDA, ZoomLPT, HDF5, Printf, Dates, FFTW, Statistics
include(joinpath(@__DIR__, "common9.jl"))
const ZL = ZoomLPT
const KMFAC = 4
const al = step_list(); const nst = length(al)
const outk = Dict{Int,Tuple{Int,Float64}}()
for (j, z) in enumerate(OUT_Z)
    i = argmin(abs.(al .- 1 / (1 + z))); abs(al[i] - 1 / (1 + z)) < 1e-12 || error("z=$z not a node"); outk[i] = (j, z)
end
mesh_size(rmaxS) = 2 * ceil(Int, rmaxS / H_MESH) + 14

function run_one(name)
    out = joinpath(RDIR, "run_$(name)$(TAG).h5"); isfile(out) && (say("exists, skipped: $out"); return)
    t_all = time()
    t_tab = @elapsed tab = ZL.read_table(TABLE)
    ic = h5open(joinpath(ICDIR, "tier_$(name)$(TAG).h5"), "r") do h
        (; x = read(h["x"]), p = read(h["p"]), V = read(h["V"]), size = read(h["size"]), lid = Int.(read(h["lid"])), RT = read_attribute(h, "R_T"))
    end
    abs(tab.R_N - ic.RT) < 1e-12 || error("table R_N != R_T")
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
    pos_out = zeros(Float32, 3, nN, length(OUT_Z)); mom_out = zeros(Float32, 3, nN, length(OUT_Z))
    function record!(i)
        xc = gz.xc
        xp = ZL.gpu_positions(gz; wrap = false)
        com[:, i] = vec(sum(xp .* reshape(ic.V, 1, :); dims = 2)) ./ sum(ic.V)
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
            pos_out[:, :, jo] = Float32.(ZL.gpu_positions(gz; wrap = true)); mom_out[:, :, jo] = Float32.(ZL.gpu_momenta(gz))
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
        say(@sprintf("DIVERGED %s at step %d: %s", name, fail_step - 1, fail_msg))
    end
    t_run = sum(wall); mem = ZL.gpu_memory_bytes(gz)
    h5open(out * ".tmp", "w") do h
        h["a"] = al; h["z"] = 1 ./ al .- 1; h["com"] = com; h["rmaxN"] = rmaxN; h["Rvalid_shell"] = rvS; h["Rvalid_ref"] = rvT; h["step_seconds"] = wall
        h["pos_out"] = pos_out; h["mom_out"] = mom_out; h["V"] = ic.V; h["size"] = ic.size; h["lid"] = Int32.(ic.lid); h["out_z"] = OUT_Z
        h["xc"] = hcat([let y = zeros(9); ZL.eval!(y, ftab, ZL.growth_at(zr.growth, a)[1]); y[1:3] end for a in al]...)
        a_ = attrs(h)
        a_["variant"] = name; a_["target"] = TARGET; a_["mesh_N"] = N; a_["kernel_Mfac"] = KMFAC
        a_["R_N"] = tab.R_N; a_["R_S"] = tab.R_S; a_["wall_total_s"] = time() - t_all; a_["wall_setup_s"] = t_setup; a_["wall_run_s"] = t_run; a_["table_read_s"] = t_tab
        a_["rmaxS_Lagr_to_Eul"] = rmaxS; a_["table"] = TABLE; a_["threads"] = Threads.nthreads()
        a_["nsteps"] = nst - 1; a_["fail_step"] = fail_step; a_["fail_msg"] = fail_msg; a_["last_step_done"] = last_i[] - 1
        a_["gpu"] = "RTX A6000 Float32"; a_["gpu_mem_gib"] = mem / 2^30; a_["n_particles"] = nN; a_["nS_elements"] = length(tab.shell.V)
        for (k, v) in gz.timers; a_["timer_" * String(k)] = v; end
    end
    mv(out * ".tmp", out; force = true)
    say(@sprintf("%s: N=%d mesh, R_N=%.5f R_S=%.5f, nN=%d, nS=%d, setup %.1f s, run %.1f s (%.1f ms/step), mem %.2f GiB, min Rv/rmaxN=%.3f end=%.3f%s", basename(out), N, tab.R_N, tab.R_S, nN, length(tab.shell.V),
                 t_setup, t_run, 1e3 * t_run / max(1, last_i[] - 1), mem / 2^30, minimum(rvT[1:last_i[]] ./ rmaxN[1:last_i[]]), rvT[last_i[]] / rmaxN[last_i[]], fail_step > 0 ? "  [DIVERGED]" : ""))
    gz = nothing; zr = nothing; GC.gc(); CUDA.reclaim()
end
say("P9 GPU tier runs: " * join(ARGS, ","))
for n in ARGS
    try; run_one(n); catch err; say("FAILED $n: " * sprint(showerror, err, catch_backtrace())); end
end
say("DONE")
