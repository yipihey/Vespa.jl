# T2a / WP-G steps 2-3: parent PM run (mode "parent") or chaos-floor run (mode "chaos": initial positions
# perturbed by uniform random +-1e-6 h_mesh per coordinate, fixed seed).  200 steps z=49 -> 0, snapshots at z = 1, 0.5, 0.
# usage: julia -t 32 --project=<env> parent_run.jl parent|chaos
using ZoomLPT, DiscoDJNative, HDF5, Printf, Random, Dates, SHA, FFTW
include(joinpath(@__DIR__, "common.jl")); include(joinpath(@__DIR__, "lib.jl"))
mode = ARGS[1]; mode in ("parent", "chaos") || error("mode")
outdir = joinpath(WG, get(ENV, "T2A_OUTNAME", mode)); mkpath(outdir)
const F64FINAL = get(ENV, "T2A_F64FINAL", "0") == "1"      # also dump the final Float64 positions (chaos-amplification diagnostic)
f = load_field()
t_ic0 = time(); x, p, V = make_ics(f; perturb = mode == "chaos"); t_ic = time() - t_ic0
sim = new_sim(x, p, V); x = p = nothing
al = step_list()
snap_i = Dict(step_of_z(al, z) => z for z in OUT_Z)
@printf "[%s] %s: ICs %.1f s; %d steps; Threads=%d; snapshots at steps %s\n" now() mode t_ic length(al) - 1 Threads.nthreads() string(sort(collect(snap_i)))
tstep = zeros(length(al) - 1)
t0 = time(); tlast = Ref(time())
ZL.compute_accel!(sim, sim.a)
tfirst = time() - t0
tsnap = Ref(0.0)
ZL.run!(sim, al[2:end]; callback = (s, i) -> begin
    tstep[i] = time() - tlast[]
    if haskey(snap_i, i + 1)
        z = snap_i[i+1]
        ts = @elapsed write_snapshot(joinpath(outdir, @sprintf("snap_z%.1f.h5", z)), s, z, i)
        tsnap[] += ts
        @printf "[%s] step %d a=%.6f z=%.4f snapshot written (%.1f s)\n" now() i s.a 1 / s.a - 1 ts; flush(stdout)
    end
    i % 20 == 0 && (@printf "[%s] step %d/%d a=%.5f  %.2f s/step\n" now() i length(al) - 1 s.a tstep[i]; flush(stdout))
    tlast[] = time()
end)
wall = time() - t0
h5open(joinpath(outdir, "steps.h5"), "w") do h
    h["a"] = al; h["z"] = 1 ./ al .- 1; h["step_seconds"] = tstep
    a = attrs(h)
    a["mode"] = mode; a["nsteps"] = length(al) - 1; a["threads"] = Threads.nthreads(); a["wall_s"] = wall
    a["snapshot_io_s"] = tsnap[]; a["ics_s"] = t_ic; a["first_accel_s"] = tfirst
    a["Omega_m"] = OMEGA_M; a["L"] = L_BOX; a["N"] = NP
    a["step_rule"] = "200 steps, uniform in ln a within the segments z49->1, 1->0.5, 0.5->0 (counts proportional to ln-a span)"
    a["perturbation"] = mode == "chaos" ? "x += uniform(-1,1)*1e-6*h_mesh per coordinate, MersenneTwister(20261110), applied to the 2LPT ICs" : "none"
    a["ZoomLPT_snapshot_sha_generator"] = bytes2hex(open(sha256, joinpath(WG, "ZoomLPT_snap/src/generator.jl")))
    a["ZoomLPT_snapshot_sha_pm_sim"] = bytes2hex(open(sha256, joinpath(WG, "ZoomLPT_snap/src/pm_sim.jl")))
end
F64FINAL && h5open(f -> (f["x"] = sim.x), joinpath(outdir, "final_x64.h5"), "w")
# final-state checksum (bit-identity check of reruns): SHA-256 of the Float64 positions
open(joinpath(outdir, "final_x.sha256"), "w") do io; println(io, bytes2hex(sha256(reinterpret(UInt8, vec(sim.x))))); end
@printf "[%s] DONE %s: wall %.1f s (%.2f s/step mean, snapshot I/O %.1f s)\n" now() mode wall sum(tstep) / length(tstep) tsnap[]
