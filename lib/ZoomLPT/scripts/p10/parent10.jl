# P10 step 2b: 1024^3 parent PM on the GPU (ZoomLPT.parent_pm, CIC + FD4 + continuous -1/k^2, in-core when the state fits, else chunked), 200 steps z = 200 -> 20,
# snapshots at z = 30, 25, 20 (raw Float32 [3, N^3] positions in [0,L) and synchronised momenta).  Legacy flat-LCDM E(a) (lin = nothing): the MUSIC ICs have ZeroRadiation = yes.
# usage: JULIA_CUDA_HARD_MEMORY_LIMIT=44GiB julia -t 16 --project=lib/ZoomLPT/scripts/p10 parent10.jl [incore|chunk] [nsteps]
using CUDA, ZoomLPT, Printf, Statistics, Dates, HDF5
include(joinpath(@__DIR__, "common10.jl"))
const ZL = ZoomLPT
mode = length(ARGS) >= 1 ? ARGS[1] : "incore"; nsteps = length(ARGS) >= 2 ? parse(Int, ARGS[2]) : 200
N = NP; n = N^3
outdir = joinpath(WL, get(ENV, "P10_PARENT", "parent")); mkpath(outdir)
used() = parse(Int, strip(read(`nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits`, String))) / 1024
t_load = @elapsed begin
    S = Array{Float32}(undef, 3, n); P = Array{Float32}(undef, 3, n)
    read!(joinpath(WL, "ics", "S.f32"), S); read!(joinpath(WL, "ics", "P.f32"), P)
end
if get(ENV, "P10_CHAOS", "0") == "1"       # chaos floor: initial displacement + U(-1,1) * 1e-6 cell (hash-based, reproducible)
    @inline hash32(x::UInt32) = (x ⊻= x >> 16; x *= 0x7feb352d; x ⊻= x >> 15; x *= 0x846ca68b; x ⊻= x >> 16; x)
    Threads.@threads for j in 1:n
        for c in 1:3
            r = hash32(UInt32((j * 3 + c) % UInt32) ⊻ 0x9e3779b9); S[c, j] += (Float32(r) / 4.2949673f9 * 2f0 - 1f0) * 1f-6
        end
    end
end
al = step_list(nsteps); snap_i = Dict(step_of_z(al, z) => z for z in OUT_Z)
say(@sprintf("ICs loaded (%.0f s); rms s = %.3f cells", t_load, sqrt(mean(abs2, view(S, :, 1:1000:n)))))
pm = ZL.parent_pm(S, P; N, L = L_BOX, Ωm = OMEGA_M, a = al[1], chunk = mode == "chunk" ? 1 << 26 : 0)
say(@sprintf("parent_pm: chunked=%s all3=%s; GPU %.1f GiB", pm.chunked, pm.all3, used()))
tsnap = Ref(0.0); peak = Ref(used()); posbuf = Array{Float32}(undef, 3, n)
snapshots = Dict{Int,Function}()
for (i, z) in snap_i
    snapshots[i] = (pm_, nidx, Ps) -> begin
        ts = @elapsed begin
            ZL.parent_pm_positions(pm_, posbuf)
            base = joinpath(outdir, @sprintf("snap_z%.1f", z))
            write(base * ".pos.f32.tmp", posbuf); mv(base * ".pos.f32.tmp", base * ".pos.f32"; force = true)
            write(base * ".mom.f32.tmp", Ps); mv(base * ".mom.f32.tmp", base * ".mom.f32"; force = true)
            open(base * ".toml", "w") do io; println(io, "z = $z\na = $(al[nidx])\nnode = $nidx\nN = $N\nL = $L_BOX\nlayout = \"raw Float32 [3,N^3]; lattice e = i + N j + N^2 k; pos wrapped [0,L) h^-1Mpc; mom = a^2 dx/dt (H0=1)\""); end
        end
        tsnap[] += ts; say(@sprintf("snapshot z=%.1f (node %d, a=%.6f) written in %.0f s", z, nidx, al[nidx], ts))
    end
end
tl = Ref(time()); t0 = time()
ts = Float64[]
# step-time log through a wrapper: run in segments so that we can print progress
tn = ZL.parent_pm_run!(pm, al; snapshots, verbose = 10)
peak[] = max(peak[], used())
wall = time() - t0
h5open(joinpath(outdir, "steps.h5"), "w") do h
    h["a"] = al; h["node_seconds"] = tn
    a = attrs(h)
    a["mode"] = mode; a["nsteps"] = nsteps; a["wall_s"] = wall; a["snapshot_io_s"] = tsnap[]; a["gpu_peak_gib_nvml"] = peak[]; a["n"] = n; a["mesh"] = N
    a["chunked"] = pm.chunked ? 1 : 0; a["all3"] = pm.all3 ? 1 : 0; a["L"] = L_BOX; a["Omega_m"] = OMEGA_M
    a["operator"] = "CIC deposit, continuous periodic -1/k^2 (CUFFT), FD4 gradient, CIC interpolation, KDK (Gauss-Legendre kick/drift factors), legacy flat LCDM E(a)"
    for (k, v) in pm.timers; a["timer_" * String(k)] = v; end
end
say(@sprintf("DONE: wall %.0f s (snapshot I/O %.0f s), median node %.2f s, peak GPU %.1f GiB; timers %s", wall, tsnap[], median(tn[2:end-1]), peak[], string(pm.timers)))
