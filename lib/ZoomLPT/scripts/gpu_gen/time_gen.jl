# Timing / peak-memory of the GPU table generator.
#   JULIA_CUDA_HARD_MEMORY_LIMIT=20GiB julia -t 8 --project=lib/ZoomLPT/scripts/gpu_gen time_gen.jl <geom> <Np> <host|lean> [mesh=auto|cpu|M] [field=cpu|gpu] [nlpt=fast|lean] [ext=N]
# `host`: ZoomSetup (CPU zone split + CPU Float64 LPT) then generate_table(S; device=:gpu); `lean`: everything on the device.
# field=gpu: synthetic δ made on the GPU (Float32 randn + rfft; same construction as linear_field_from_seed, different RNG stream).
using CUDA, DiscoDJNative, FFTW, SHA
include(joinpath(@__DIR__, "common.jl"))
geom = Symbol(ARGS[1]); Np = parse(Int, ARGS[2]); path = ARGS[3]
opt = Dict(split(a, "=")[1] => split(a, "=")[2] for a in ARGS[4:end])
mesh = get(opt, "mesh", "auto"); mesh = mesh in ("auto", "cpu") ? Symbol(mesh) : parse(Int, mesh)
function gpu_field(Np, L, pk; sigma, seed = 1)
    GC.gc(); CUDA.reclaim()
    CUDA.seed!(seed)
    w = CUDA.randn(Float32, Np, Np, Np)
    kf = Float32(2π / L) .* Float32[i <= Np ÷ 2 ? i : i - Np for i in 0:Np-1]
    kh = Float32(2π / L) .* Float32.(0:Np÷2)
    k = sqrt.(reshape(CuArray(kh), :, 1, 1) .^ 2 .+ reshape(CuArray(kf), 1, :, 1) .^ 2 .+ reshape(CuArray(kf), 1, 1, :) .^ 2)
    amp = ifelse.(k .== 0f0, 0f0, sqrt.(pk.(k) .* Float32((Np / L)^3)))
    δ = irfft(rfft(w) .* amp, Np)
    δ .*= Float32(sigma / std(δ))
    return Array{Float64}(δ)       # to host (I/O): the LinearField container is a host Float64 array
end
field = get(opt, "field", "cpu")
Drange = (0.02, 1.0)
if geom === :t4
    # T4-like: L = 1 h^-1 Mpc, 512^3 (or Np^3), R_N = 0.08 L, w = 0.64 R_N, t = 4h, R_out = 0.4 L, filter k_c = 0.3 k_Ny (n = 6), D in [0.005, 0.045]
    L = 1.0; h = L / Np; kNy = π * Np / L
    kc32 = Float32(0.3 * kNy)
    pkk = let kc32 = kc32; k -> (k / 20f0)^(-2.2f0) * exp(-(k / kc32)^2f0); end
    d = gpu_field(Np, L, pkk; sigma = parse(Float64, get(opt, "sigma", "6.0")))
    f = ZL.linear_field(d; L)
    kw = (; q_c = [0.37, 0.52, 0.44], R_N = 0.08, w = 0.64 * 0.08, t = 4h, order = 3, l_max = 24, k_c = 0.3 * kNy, n = 6.0)
    Drange = (0.005, 0.045)
elseif field == "gpu"
    L = geom === :t1 ? 64.0 : 500.0
    pkk = geom === :t1 ? (k -> 40f0 * (k / 0.3f0)^(-1.5f0) * exp(-(k / 3f0)^2)) : (k -> (kk = k * 64f0 / 500f0; 40f0 * (kk / 0.3f0)^(-1.5f0) * exp(-(kk / 3f0)^2)))
    h = L / Np
    d = gpu_field(Np, L, pkk; sigma = 0.6)
    f = ZL.linear_field(d; L)
    _, kw = geometry(geom, 8)
    kw = (; kw..., t = 4h)
else
    f, kw = geometry(geom, Np)
end
GC.gc(); CUDA.reclaim()
function once(label)
    t0 = time()
    local tab
    if path == "lean"
        nl = get(opt, "nlpt", "auto")
        extra = haskey(opt, "ext") ? (; ext = parse(Int, opt["ext"])) : (;)
        tab = ZL.generate_table(f; N_t = 16, Drange, device = :gpu, lean = true, mesh, nlpt_mode = Symbol(nl), kw..., extra...)
        info = ZL.GPU_LAST[]
        @printf("[%s] lean total %.2f s  (shapes %.2f s, rest %.2f s)  M=%d nN=%d nS=%d  timers: %s\n", label, time() - t0, info.timers[:shapes], time() - t0 - info.timers[:shapes], info.M, info.nN, info.nS,
                join(("$k=$(round(v, digits=2))" for (k, v) in sort(collect(info.timers); by = first) if k ∉ (:total, :shapes)), " "))
    else
        t1 = time(); S = ZL.ZoomSetup(f; kw..., mesh_factor = 3); tsetup = time() - t1
        t2 = time(); tab = ZL.generate_table(S; N_t = 16, device = :gpu, mesh); CUDA.synchronize(); tt = time() - t2
        @printf("[%s] host path: ZoomSetup (CPU) %.1f s ; generate_table(device=:gpu) %.2f s\n", label, tsetup, tt)
    end
    return tab
end
tab = once("run 1 (incl. compile)")
get(opt, "runs", "2") == "2" && (tab = once("run 2"))
using Serialization
serialize("/zpool/nvme/data/tabel_scratch/zoomlpt/wpK/tab_$(geom)_$(Np)_$(path)_$(field).jls", tab)
println("alm sha256: ", bytes2hex(SHA.sha256(reinterpret(UInt8, vec(tab.alm)))))
