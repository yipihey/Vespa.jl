# WP-L: effect of the nLPT de-aliasing extension ext = 5N/4 (used at 512^3, memory) vs ext = 3N/2 (default) on x(z=200), p(z=200):
# done at N = 256 (Fourier-coarsened real delta) where both fit.   usage: julia -t 8 --project=... alias_check.jl
using CUDA, ZoomLPT, DiscoDJNative, HDF5, FFTW, Printf, Statistics
include(joinpath(@__DIR__, "common.jl")); include(joinpath(@__DIR__, "lib.jl"))
FFTW.set_num_threads(1)
Nc = 256
δ = load_delta(); F = fft(δ); idx = [0:Nc÷2-1; -Nc÷2+1:-1]
Fc = zeros(ComplexF64, Nc, Nc, Nc)
for (ic, kz) in enumerate(idx), (jc, ky) in enumerate(idx), (i, kx) in enumerate(idx)
    Fc[i, jc, ic] = F[mod(kx, NP)+1, mod(ky, NP)+1, mod(kz, NP)+1]
end
δc = real(ifft(Fc)) .* (Nc / NP)^3; F = Fc = nothing
a0 = 1 / (1 + ZSTART_PM); h = L_BOX / Nc
P1 = gpu_psi(δc; L = L_BOX, ext = 3Nc ÷ 2); x1, p1, _ = assemble_ics(P1; N = Nc, L = L_BOX, a_start = a0, Omega_m = OMEGA_M)
P2 = gpu_psi(δc; L = L_BOX, ext = 5Nc ÷ 4); x2, p2, _ = assemble_ics(P2; N = Nc, L = L_BOX, a_start = a0, Omega_m = OMEGA_M)
D = ZL.growth_D(a0; Ωm = OMEGA_M)
d = x1 .- x2
@printf "N=256 coarsened: ext 384 vs 320: max|dx| = %.3e h_mesh(256), rms|dx| = %.3e h; rms of the 2LPT term D^2 psi2 = %.3e h; max|dp|/rms p = %.3e, rms|dp|/rms p = %.3e\n" maximum(abs, d) / h sqrt(mean(abs2, d)) / h sqrt(mean(abs2, D^2 .* P1[2])) / h maximum(abs, p1 .- p2) / sqrt(mean(abs2, p1)) sqrt(mean(abs2, p1 .- p2)) / sqrt(mean(abs2, p1))
@printf "   rel. difference of psi_2 itself (rms): %.3e\n" sqrt(mean(abs2, P1[2] .- P2[2])) / sqrt(mean(abs2, P1[2]))
