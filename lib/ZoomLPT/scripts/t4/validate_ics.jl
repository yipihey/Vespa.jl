# WP-L: check the GPU-IC route against the CPU Float64 ZoomLPT.parent_ics on a Fourier-coarsened (N=64) copy of the real 512^3 delta.
# usage: JULIA_CUDA_HARD_MEMORY_LIMIT=20GiB julia -t 8 --project=lib/ZoomLPT/scripts/t4 validate_ics.jl
using CUDA, ZoomLPT, DiscoDJNative, HDF5, FFTW, Printf, Statistics
include(joinpath(@__DIR__, "common.jl")); include(joinpath(@__DIR__, "lib.jl"))
FFTW.set_num_threads(1)
Nc = 64
δ = load_delta(); F = fft(δ); idx = [0:Nc÷2-1; -Nc÷2+1:-1]
Fc = zeros(ComplexF64, Nc, Nc, Nc)
for (ic, kz) in enumerate(idx), (jc, ky) in enumerate(idx), (i, kx) in enumerate(idx)
    Fc[i, jc, ic] = F[mod(kx, NP)+1, mod(ky, NP)+1, mod(kz, NP)+1]
end
δc = real(ifft(Fc)) .* (Nc / NP)^3
f = ZL.linear_field(δc; L = L_BOX)
a0 = 1 / (1 + ZSTART_PM)
xr, pr, Vr = ZL.parent_ics(f; a_start = a0, Omega_m = OMEGA_M, order = 2)
for ext in (3Nc ÷ 2, 5Nc ÷ 4)
    P = gpu_psi(δc; L = L_BOX, ext)
    x, p, V = assemble_ics(P; N = Nc, L = L_BOX, a_start = a0, Omega_m = OMEGA_M)
    d = x .- xr; d .-= L_BOX .* round.(d ./ L_BOX)
    h = L_BOX / Nc
    @printf "ext=%d: max|dx| = %.3e h  rms|dx| = %.3e h;  max|dp|/rms(p) = %.3e, rms|dp|/rms(p) = %.3e\n" ext maximum(abs, d) / h sqrt(mean(abs2, d)) / h maximum(abs, p .- pr) / sqrt(mean(abs2, pr)) sqrt(mean(abs2, p .- pr)) / sqrt(mean(abs2, pr))
    @printf "   rms of 2LPT part relative: rms|psi2 term| = %.3e h\n" sqrt(mean(abs2, (ZL.growth_D(a0; Ωm = OMEGA_M)^2) .* P[2])) / h
end
