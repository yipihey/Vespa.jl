# T6 step 3 (GPU): the 9 hybrid zooms (multi-mass particles inside R_T + zone-S taper + far-field table beyond), Float32, T2a settings
# (reference PM CIC + 4th-order FD, matched kernel (M = 4N), parent-coordinate mode, N-union-S images, the parent's 200-step list).
#   T6_ONLY=halo01,...  T6_FACS=1.5,2,3
#   JULIA_CUDA_HARD_MEMORY_LIMIT=20GiB julia -t 8 --project=lib/ZoomLPT/scripts/gpu lib/ZoomLPT/scripts/t6/run_hybrid.jl
using CUDA, ZoomLPT, HDF5, Printf, Dates, FFTW, Statistics
include(joinpath(@__DIR__, "common_n.jl"))
const ZL = ZoomLPT
const ONLY = filter(!isempty, split(get(ENV, "T6_ONLY", join(HALOS, ',')), ','))
const FACS = parse.(Float64, split(get(ENV, "T6_FACS", join(RT_FACS, ',')), ','))
const KMFAC = 4
const al = step_list(); const nst = length(al)
const outk = Dict{Int,Tuple{Int,Float64}}()
for (j, z) in enumerate(OUT_Z)
    i = argmin(abs.(al .- 1 / (1 + z))); abs(al[i] - 1 / (1 + z)) < 1e-12 && (outk[i] = (j, z))
end
mesh_size(rmax) = 2 * ceil(Int, rmax / H_MESH) + 14

function run_one(name, fac)
    tag = rtname(fac)
    out = joinpath(RDIR, @sprintf("hyb_%s_%s.h5", name, tag)); isfile(out) && (say("exists, skipped: $out"); return)
    t_all = time()
    tab = ZL.read_table(joinpath(TDIR, @sprintf("%s_%s.h5", name, tag)))
    ic = h5open(joinpath(ICDIR, @sprintf("hyb_%s_%s.h5", name, tag)), "r") do h
        (; x = read(h["x"]), p = read(h["p"]), V = read(h["V"]), level = read(h["level"]), lid = Int.(read(h["lid"])), RN = read_attribute(h, "R_N"), RT = read_attribute(h, "R_T"))
    end
    abs(tab.R_N - ic.RT) < 1e-9 || error("table R_N $(tab.R_N) != R_T $(ic.RT)")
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
    nP = size(ic.x, 2)
    com = zeros(3, nst); rmaxN = zeros(nst); rvT = fill(NaN, nst); wall = zeros(nst)
    rvtab = ZL.ChebTable(reshape(tab.R_valid, 1, :), tab.domain[1], tab.domain[2]); yv = zeros(1)
    pos_out = zeros(3, nP, length(OUT_Z)); mom_out = zeros(3, nP, length(OUT_Z))
    function record!(i)
        xc = gz.xc
        xp = ZL.gpu_positions(gz; wrap = false)
        com[:, i] = vec(sum(xp .* reshape(ic.V, 1, :); dims = 2)) ./ sum(ic.V)
        rmaxN[i] = sqrt(maximum(sum(abs2, xp .- xc; dims = 1)))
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
            (i % 50 == 0) && say(@sprintf("  %s_%s step %d/%d  %.3f s/step", name, tag, i, nst - 1, wall[i+1]))
        end)
    catch err
        fail_step = last_i[] + 1; fail_msg = sprint(showerror, err)
        say(@sprintf("DIVERGED %s_%s at step %d: %s", name, tag, fail_step - 1, fail_msg))
    end
    t_run = sum(wall); mem = ZL.gpu_memory_bytes(gz)
    h5open(out * ".tmp", "w") do h
        h["a"] = al; h["z"] = 1 ./ al .- 1; h["com"] = com; h["rmaxN"] = rmaxN; h["Rvalid_ref"] = rvT; h["step_seconds"] = wall
        h["pos_out"] = pos_out; h["mom_out"] = mom_out; h["V"] = ic.V; h["level"] = ic.level; h["lid"] = Int32.(ic.lid); h["out_z"] = OUT_Z
        h["xc"] = hcat([let y = zeros(9); ZL.eval!(y, ftab, ZL.growth_at(zr.growth, a)[1]); y[1:3] end for a in al]...)
        a_ = attrs(h)
        a_["target"] = name; a_["fac"] = fac; a_["R_N"] = ic.RN; a_["R_T"] = ic.RT; a_["R_S"] = tab.R_S; a_["mesh_N"] = N; a_["kernel_Mfac"] = KMFAC
        a_["wall_total_s"] = time() - t_all; a_["wall_setup_s"] = t_setup; a_["wall_run_s"] = t_run; a_["rmaxS_Lagr_to_Eul"] = rmaxS; a_["n_particles"] = nP
        a_["nS_elements"] = length(tab.shell.V); a_["fail_step"] = fail_step; a_["fail_msg"] = fail_msg; a_["last_step_done"] = last_i[] - 1
        a_["gpu"] = "RTX A6000 Float32"; a_["gpu_mem_gib"] = mem / 2^30; a_["threads"] = Threads.nthreads()
        for (k, v) in gz.timers; a_["timer_" * String(k)] = v; end
    end
    mv(out * ".tmp", out; force = true)
    say(@sprintf("%s: mesh N=%d, R_T=%.1f, R_S=%.1f, nP=%d, nS=%d, setup %.1f s, run %.1f s (%.3f s/step), mem %.2f GiB, final rmax/Rvalid_ref=%.3f, max rmax=%.1f (mesh half-width %.1f)%s",
                 basename(out), N, ic.RT, tab.R_S, nP, length(tab.shell.V), t_setup, t_run, t_run / max(1, last_i[] - 1), mem / 2^30, rmaxN[last_i[]] / rvT[last_i[]],
                 maximum(rmaxN), N * H_MESH / 2, fail_step > 0 ? "  [DIVERGED]" : ""))
    gz = nothing; zr = nothing; GC.gc(); CUDA.reclaim()
end
say("T6 hybrid GPU: targets=$(join(ONLY, ",")) facs=$(join(FACS, ","))")
for n in ONLY, fac in FACS
    try
        run_one(n, fac)
    catch err
        say("FAILED $n $fac: " * sprint(showerror, err, catch_backtrace()))
    end
end
say("DONE")
