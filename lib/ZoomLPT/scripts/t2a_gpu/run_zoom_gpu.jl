# WP-I: T2a-lite zoom runs on the GPU (Float32).  Same operator/kernel/frame mode/ns_images/step list as WP-H's run_zoom.jl.
#   T2A_ONLY=halo01,...   T2A_SETS=frozen:lpt,frozen:oracle,auto:lpt (default: all three for each target)   T2A_NSTEPS (default 200)
#   T2A_KMFAC (matched-kernel M = KMFAC x N, default 4)
# Run:  JULIA_CUDA_HARD_MEMORY_LIMIT=20GiB julia -t 8 --project=lib/ZoomLPT/scripts/gpu lib/ZoomLPT/scripts/t2a_gpu/run_zoom_gpu.jl
using CUDA, ZoomLPT, HDF5, Printf, Dates, FFTW, Statistics
include(joinpath(@__DIR__, "common_i.jl"))
const ZL = ZoomLPT
const ONLY = filter(!isempty, split(get(ENV, "T2A_ONLY", ""), ','))
const JOBSEL = split(get(ENV, "T2A_SETS", "frozen:lpt,frozen:oracle,auto:lpt"), ',')
const BSEL = parse.(Float64, split(get(ENV, "T2A_BS", "10"), ','))
const KMFAC = parse(Int, get(ENV, "T2A_KMFAC", "4"))
const LIMIT = parse(Int, get(ENV, "T2A_NSTEPS", string(NSTEPS)))
const al = step_list()[1:LIMIT+1]; const nst = length(al)
const outk = Dict{Int,Tuple{Int,Float64}}()
for (j, z) in enumerate(OUT_Z)
    i = argmin(abs.(al .- 1 / (1 + z))); abs(al[i] - 1 / (1 + z)) < 1e-12 && (outk[i] = (j, z))
end
minimg1(d) = d - L_BOX * round(d / L_BOX)

function load_oracle(set, name, B)
    path = joinpath(set == "auto" ? ODIR_A : joinpath(WG, "oracle"), tname(name, B))
    isfile(path) || error("oracle file missing: $path")
    h5open(path, "r") do h
        (; S = read(h["S_pos"]), Sw = read(h["S_w"]), alm = read(h["alm"]), xc = read(h["xc"]), Rv = read(h["R_valid"]), a = read(h["a"]),
           R_S = read_attribute(h, "R_S"), R_N = read_attribute(h, "R_N"), t = read_attribute(h, "t"))
    end
end
mesh_size(rmaxS) = 2 * ceil(Int, rmaxS / H_MESH) + 14

function run_one(set, model, name, B)
    TDIR = set == "auto" ? TDIR_A : TDIR_F
    odir = joinpath(RDIR, set, model); mkpath(odir)
    out = joinpath(odir, tname(name, B))
    isfile(out) && (say("exists, skipped: $out"); return)
    t_all = time()
    tab = ZL.read_table(joinpath(TDIR, tname(name, B)))
    ic = h5open(joinpath(NDIR, tname(name, B)), "r") do h
        (; x = read(h["x"]), p = read(h["p"]), V = read(h["V"]), ids = Int.(read(h["ids"])))
    end
    od = model == "oracle" ? load_oracle(set, name, B) : nothing
    od !== nothing && (abs(od.R_S - tab.R_S) < 1e-9 || error("oracle R_S $(od.R_S) != table R_S $(tab.R_S)"))
    ftab = ZL.ChebTable(vcat(tab.x_c, tab.dx_c_dD, tab.frame_accel), tab.D[1], tab.D[end]; var = :D)
    rmaxS = 0.0
    if od === nothing
        sh = tab.shell; y = zeros(9); psis = vcat([sh.psi1, sh.psi2], sh.psi_higher)
        for D in range(tab.D[1], tab.D[end]; length = 25)
            ZL.eval!(y, ftab, D)
            v = copy(sh.q); Dn = 1.0
            for ps in psis; Dn *= D; v .+= Dn .* ps; end
            rmaxS = max(rmaxS, sqrt(maximum(sum(abs2, v .- y[1:3]; dims = 1))))
        end
    else
        for k in 1:size(od.S, 3), j in 1:size(od.S, 2)
            rmaxS = max(rmaxS, sqrt(sum(c -> minimg1(od.S[c, j, k] - od.xc[c, k])^2, 1:3)))
        end
    end
    N = mesh_size(rmaxS)
    t_setup = time()
    zr = ZL.ZoomRun(tab, (x = ic.x, p = ic.p, V = ic.V, a = al[1]); mesh = (N = N, h = H_MESH), Ωm = OMEGA_M, mode = :lpt, kernel = :spectral_matched, box = L_BOX,
                    frame_mode = :parent, ns_images = true, fft_flags = FFTW.ESTIMATE, kernel_Mfac = KMFAC)
    gz = ZL.gpu_zoom(zr; oracle = od)
    t_setup = time() - t_setup
    nN = size(ic.x, 2); h3 = H_MESH^3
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
        if od !== nothing
            rvT[i] = od.Rv[i]
        else
            ZL.eval!(yv, rvtab, ZL.growth_at(zr.growth, gz.a)[1]); rvT[i] = yv[1]
        end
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
            (i % 50 == 0) && say(@sprintf("  %s_B%g %s:%s step %d/%d  %.3f s/step", name, B, set, model, i, LIMIT, wall[i+1]))
        end)
    catch err
        fail_step = last_i[] + 1; fail_msg = sprint(showerror, err)
        say(@sprintf("DIVERGED %s_B%g %s:%s at step %d: %s", name, B, set, model, fail_step - 1, fail_msg))
    end
    t_run = sum(wall)
    mem = ZL.gpu_memory_bytes(gz)
    h5open(out * ".tmp", "w") do h
        h["a"] = al; h["z"] = 1 ./ al .- 1; h["com"] = com; h["rmaxN"] = rmaxN; h["Rvalid_shell"] = rvS; h["Rvalid_ref"] = rvT; h["step_seconds"] = wall
        h["pos_out"] = pos_out; h["mom_out"] = mom_out; h["ids"] = Int32.(ic.ids); h["out_z"] = OUT_Z
        h["xc"] = hcat([let y = zeros(9); ZL.eval!(y, ftab, ZL.growth_at(zr.growth, a)[1]); y[1:3] end for a in al]...)
        a_ = attrs(h)
        a_["target"] = name; a_["B"] = B; a_["tag"] = ""; a_["model"] = model; a_["set"] = set; a_["mesh_N"] = N; a_["kernel_Mfac"] = KMFAC
        a_["R_N"] = tab.R_N; a_["R_S"] = tab.R_S; a_["wall_total_s"] = time() - t_all; a_["wall_setup_s"] = t_setup; a_["wall_run_s"] = t_run
        a_["rmaxS_Lagr_to_Eul"] = rmaxS; a_["table"] = joinpath(TDIR, tname(name, B)); a_["threads"] = Threads.nthreads()
        a_["nsteps"] = LIMIT; a_["fail_step"] = fail_step; a_["fail_msg"] = fail_msg; a_["last_step_done"] = last_i[] - 1
        a_["gpu"] = "RTX A6000 Float32"; a_["gpu_mem_gib"] = mem / 2^30; a_["n_zoneN"] = nN
        for (k, v) in gz.timers; a_["timer_" * String(k)] = v; end
    end
    mv(out * ".tmp", out; force = true)
    say(@sprintf("%s %s:%s: N=%d mesh, R_S=%.1f, nN=%d, setup %.1f s, run %.1f s (%.3f s/step), mem %.2f GiB, final rmaxN/Rvalid_ref=%.3f%s", basename(out), set, model, N, tab.R_S, nN,
                 t_setup, t_run, t_run / max(1, last_i[] - 1), mem / 2^30, rmaxN[last_i[]] / rvT[last_i[]], fail_step > 0 ? "  [DIVERGED]" : ""))
    gz = nothing; zr = nothing; GC.gc(); CUDA.reclaim()
end

say("T2a-lite GPU: targets=$(join(ONLY, ",")) jobs=$(join(JOBSEL, ",")) KMFAC=$KMFAC steps=$LIMIT")
for n in (isempty(ONLY) ? TARGETS : ONLY), B in BSEL
    for js in JOBSEL
        set, model = split(js, ':')
        try
            run_one(set, model, n, B)
        catch err
            say("FAILED $n $js: " * sprint(showerror, err, catch_backtrace()))
        end
    end
end
say("DONE")
