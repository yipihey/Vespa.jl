# P8 item 2: CLASS z_start CDM transfer (P7a tables, synchronous gauge, delta_c with the Meszaros extension to 1e8 h/Mpc) times the WIMP cutoff (deep_tf.jl), as a MUSIC camb_file, and the
# MUSIC `sigma_8` that reproduces the CLASS A_s amplitude ANALYTICALLY (no empirical calibration):
#   MUSIC: delta(k) = [sigma_8conf / sigma8_int(table col 7)] * D+_start(MUSIC) * sqrt(k^ns) T_tab(k)   =>   to get the CLASS amplitude  sqrt(P_R(k)) T(k)  set  sigma_8conf = sigma_A / D+_start,
#   sigma_A^2 = int dlnk  A_s (k h/kp)^(ns-1) T(k)^2 W(8k)^2   (T = the column-7 field transfer, R=1 normalised, k in h/Mpc).
# Usage: julia --project=lib/ZoomLPT/scripts/gpu_gen microhalo_tf.jl [zstart=1000] [m_GeV=100] [Tkd_MeV=30]
using ZoomLPT, Printf
include(joinpath(@__DIR__, "load.jl"))
include(joinpath(@__DIR__, "..", "deep_ics", "deep_tf.jl"))
const OUT = "/zpool/nvme/data/tabel_scratch/deepzoom/p8/tf"
include(joinpath(@__DIR__, "common8.jl"))
const COSMO8 = (; Omega_m=C8.Omega_m, Omega_b=C8.Omega_b, h=C8.h, n_s=C8.n_s, A_s=C8.A_s, kp=C8.kp)
zstart = length(ARGS) >= 1 ? parse(Float64, ARGS[1]) : 1000.0
m_GeV = length(ARGS) >= 2 ? parse(Float64, ARGS[2]) : 100.0; Tkd = length(ARGS) >= 3 ? parse(Float64, ARGS[3]) : 30.0
bg, lt = load_lin(; zstart, kmax_ext=1e8)
a0 = exp(lt.lna[1])
ks = 10 .^ range(-5, 8, length=13*40+1); ks = ks[ks .>= exp(lt.lnk[:c][1])*1.0001]
Tcl = [lin_T(lt, :c, k, a0) for k in ks]                       # CLASS delta_c(k, z_start) (R = 1), >0
cut = [max(abs(wimp_damping(k; m_GeV, Tkd_MeV=Tkd, h=COSMO8.h)), 1e-30) for k in ks]       # floor: MUSIC log-interpolates columns 2,7 (exp(-1600) underflows to 0 -> NaN)
T = Tcl .* cut
sc = wimp_scales(; m_GeV, Tkd_MeV=Tkd, h=COSMO8.h)
Mcut = wimp_Mcut(; m_GeV, Tkd_MeV=Tkd, Om=COSMO8.Omega_m, h=COSMO8.h)
# analytic sigma_A (trapezoid in ln k on the fine table)
Δ(k) = COSMO8.A_s * (k * COSMO8.h / COSMO8.kp)^(COSMO8.n_s - 1)
W8(k) = (x = 8k; 3 * (sin(x) - x * cos(x)) / x^3)
sig2 = sum(0.5 * (Δ(ks[i]) * T[i]^2 * W8(ks[i])^2 + Δ(ks[i+1]) * T[i+1]^2 * W8(ks[i+1])^2) * log(ks[i+1] / ks[i]) for i in 1:length(ks)-1)
sigA = sqrt(sig2)
tfp = joinpath(OUT, @sprintf("tf_cdm_z%d_m%g_T%g.txt", zstart, m_GeV, Tkd))
open(tfp, "w") do io
    println(io, "# P8 camb_file: k[h/Mpc]; c2=c3=c7 = delta_c(k, z=$zstart; CLASS sync gauge, R=1 normalisation, Meszaros extension >1e4) x |WIMP damping| (m=$m_GeV GeV, Tkd=$Tkd MeV) divided by k^2; others 1")
    for i in eachindex(ks)
        @printf(io, "%.12e %.12e %.12e 1 1 1 %.12e 1 1 1 1 1 1\n", ks[i], T[i] / ks[i]^2, T[i] / ks[i]^2, T[i] / ks[i]^2)
    end
end
write(joinpath(OUT, "sigmaA_z$(Int(zstart)).txt"), @sprintf("%.15e\n", sigA))
@printf("z_start %g: k_fs = %.4g h/Mpc, k_d = %.4g, M_cut = %.3g Msun; sigma_A = %.8e ; table %s (%d nodes, k %.3g .. %.3g)\n", zstart, sc.kfs, sc.kd, Mcut, sigA, tfp, length(ks), ks[1], ks[end])
@printf("T_c(k=1, z_start) = %.6e (lin_T) ; extension continuity: T(1e4)=%.5e T(1.1e4)=%.5e\n", lin_T(lt, :c, 1.0, a0), lin_T(lt, :c, 1e4, a0), lin_T(lt, :c, 1.1e4, a0))
