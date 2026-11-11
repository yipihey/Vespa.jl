# GPU Float32 periodic multi-mass PM vs CPU Float64 PMSim (CIC + FD4): 64^3 Fourier-coarsened WG field, random weights V_j (multi-mass test).
# Run: JULIA_CUDA_HARD_MEMORY_LIMIT=20GiB julia -t 8 --project=lib/ZoomLPT/scripts/gpu lib/ZoomLPT/scripts/t3/parity_periodic.jl
using CUDA, ZoomLPT, DiscoDJNative, HDF5, FFTW, Printf, Random, Statistics
include(joinpath(@__DIR__, "common.jl")); include(joinpath(@__DIR__, "..", "t2a", "lib.jl"))
Nc = 64; NST = parse(Int, get(ENV, "PARITY_NSTEPS", "60"))
δ = h5open(f -> read(f["delta"]), joinpath(WG, "delta_L500_N256.h5"), "r")
F = fft(δ); idx = [0:Nc÷2-1; -Nc÷2+1:-1]            # drop the coarse Nyquist
Fc = zeros(ComplexF64, Nc, Nc, Nc)
for (ic, kz) in enumerate(idx), (jc, ky) in enumerate(idx), (i, kx) in enumerate(idx)
    Fc[i, jc, ic] = F[mod(kx, 256)+1, mod(ky, 256)+1, mod(kz, 256)+1]
end
δc = real(ifft(Fc)) .* (Nc / 256)^3
f = ZL.linear_field(δc; L = L_BOX)
x, p, V = ZL.parent_ics(f; a_start = 1 / (1 + ZSTART_PM), Omega_m = OMEGA_M, order = 2)
rng = MersenneTwister(5); V .*= (0.5 .+ rand(rng, length(V))); V .*= L_BOX^3 / sum(V)      # multi-mass test: V_j in [0.5,1.5] mean
h = L_BOX / Nc
al = step_list()[1:NST+1]
sim = ZL.PMSim(; mode = :periodic, N = Nc, h, Ωm = OMEGA_M, x = copy(x), p = copy(p), V = copy(V), a = al[1], fft_flags = FFTW.ESTIMATE)
g = ZL.gpu_periodic(x, p, V; N = Nc, L = L_BOX, Ωm = OMEGA_M, a = al[1])
ZL.compute_accel!(sim, al[1]); ZL.gpu_compute_accel!(g, al[1])
function cmp(tag)
    xc = sim.x; xg = ZL.gpu_periodic_positions(g)
    d = xg .- mod.(xc, L_BOX); d .-= L_BOX .* round.(d ./ L_BOX)
    nd = vec(sqrt.(sum(abs2, d; dims = 1)))
    pc = sim.p; pg = ZL.gpu_periodic_momenta(g)
    dp = vec(sqrt.(sum(abs2, pg .- pc; dims = 1))); rp = sqrt(mean(sum(abs2, pc; dims = 1)))
    ac = sim.acc; ag = ZL.gpu_periodic_accel(g)
    da = vec(sqrt.(sum(abs2, ag .- ac; dims = 1))); ra = sqrt(mean(sum(abs2, ac; dims = 1)))
    @printf "  [%s] a=%.4f  max|dx|=%.3e h  rms|dx|=%.3e h  max|dp|/rms p=%.2e  max|dg|/rms g=%.2e rms=%.2e\n" tag g.a maximum(nd) / h sqrt(mean(abs2, nd)) / h maximum(dp) / rp maximum(da) / ra sqrt(mean(abs2, da)) / ra
    return maximum(nd) / h
end
cmp("start")
for (i, an) in enumerate(al[2:end])
    ZL.step!(sim, an); ZL.gpu_periodic_step!(g, an); CUDA.synchronize()
    (i % 20 == 0 || i == NST) && cmp("step $i")
end
@printf "total momentum CPU %s GPU %s (sum V p)\n" string(ZL.total_momentum(sim)) string(vec(sum(Float64.(Array(g.p)) .* reshape(V, 1, :); dims = 2)))
