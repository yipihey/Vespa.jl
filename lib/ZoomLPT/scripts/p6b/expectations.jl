# P6b P4a: expectations BEFORE the run, from delta only.
#   julia -t 8 --project=lib/ZoomLPT/scripts/gpu_gen lib/ZoomLPT/scripts/p6b/expectations.jl [music_dir]
# Long-mode overdensity at the target: D(z) * [ top-hat mean delta_lin(<r) of the embedded universe  -  of the periodic T4 box ] about B1, from the nested level-7..16 delta of the pre-pass and the T4 delta.
# Spherical-collapse estimate: the collapsed Lagrangian radius R_c(z) solves D(z) dbar(<R_c) = delta_c = 1.686; M_c ~ R_c^3.  Only ratios P4a / T4 are used.
include(joinpath(@__DIR__, "..", "p5_driver", "prepare_deep_zoom.jl"))
include(joinpath(@__DIR__, "p4a_common.jl"))
d = length(ARGS) >= 1 ? ARGS[1] : joinpath(P4A_ROOT, "p4a", "music_rtau")
logf = joinpath(d, "music.conf_log.txt"); L = 128.0
m = ZL.read_music_generic(joinpath(d, "ic.hdf5"); boxlength=L, shift=ZL.music_domain_shift(logf), fields=(:delta,))
Dm = ZL.music_dplus_start(logf)
q0 = collect(ZL.music_level_center(m, m.levelmax; near=collect(CENTRE_U)))
dummy = ld -> (zeros(ld.n..., 3), nothing, zeros(3), zeros(3))
src = ZL.nested_sources(m, nothing; q_ref=q0, D=Dm, provider=dummy, origin=ZL.lattice_origin(m, m.levelmax))
# the target: B1's Lagrangian centre (T4 q_c + offset); the profile is centred on the actual B1 centre, not the patch centre
qc = collect(CENTRE_U); shift = qc .- q0
qrel = src.qrel .- shift
t4 = HDF5.h5open(joinpath(T4_ROOT, "delta_L1_N512.h5")) do h; read(h["delta"]); end
N = 512; dx = 1.0 / N
radii = exp.(range(log(0.004), log(0.45), length = 60))
yU = ZL.tophat_profile(qrel, src.delta, src.V, radii)
# T4: cells within 0.46 of q_c (periodic min image)
qT = collect(T4_B1_QC)
lo = floor.(Int, (qT .- 0.46) ./ dx); hi = ceil.(Int, (qT .+ 0.46) ./ dx)
pos = Vector{NTuple{3,Float64}}(); dd = Float64[]
for k in lo[3]:hi[3], j in lo[2]:hi[2], i in lo[1]:hi[1]
    x = ((i + 0.5) * dx - qT[1], (j + 0.5) * dx - qT[2], (k + 0.5) * dx - qT[3])
    sum(abs2, x) < 0.46^2 || continue
    push!(pos, x); push!(dd, t4[mod(i, N)+1, mod(j, N)+1, mod(k, N)+1])
end
qT_rel = reduce(hcat, [collect(x) for x in pos])
yT = ZL.tophat_profile(qT_rel, dd, fill(dx^3, length(dd)), radii)
D20 = ZL.growth_D(1 / 21; Ωm=COSMO_T4.Omega_m); D25 = ZL.growth_D(1 / 26; Ωm=COSMO_T4.Omega_m); D30 = ZL.growth_D(1 / 31; Ωm=COSMO_T4.Omega_m)
rtU = ZL.crossing_radius(radii, D20 .* yU, 0.4); rtT = ZL.crossing_radius(radii, D20 .* yT, 0.4)
@printf("r_tau(0.4, z=20): T4 box (cell method) %.4f h^-1Mpc; embedded universe %.4f (x%.3f); T4 spectral value 0.0574\n", rtT, rtU, rtU / rtT)
@printf("%8s %10s %10s %10s %10s\n", "r[kpc/h]", "D20 dbar_T4", "D20 dbar_U", "D20*Delta", "Delta/dbar_T4")
for i in 1:3:length(radii)
    @printf("%8.1f %10.4f %10.4f %10.4f %10.3f\n", 1000radii[i], D20 * yT[i], D20 * yU[i], D20 * (yU[i] - yT[i]), (yU[i] - yT[i]) / yT[i])
end
# spherical collapse estimate
function Rc(y, D, dc = 1.686)
    f = D .* y .- dc
    i = findfirst(<(0), f); i === nothing && return NaN
    i == 1 && return radii[1]
    t = f[i-1] / (f[i-1] - f[i]); return exp(log(radii[i-1]) + t * (log(radii[i]) - log(radii[i-1])))
end
println("\nspherical-collapse estimate, collapsed Lagrangian radius R_c (D dbar(<R_c) = 1.686) and mass ratio P4a/T4 = (R_c,U/R_c,T4)^3:")
for (z, D) in ((30, D30), (25, D25), (20, D20))
    ru = Rc(yU, D); rt = Rc(yT, D)
    @printf("z=%d  R_c T4 %.5f  P4a %.5f  mass ratio %.3f   (D dbar at R_L=%.5f: T4 %.3f, P4a %.3f)\n", z, rt, ru, (ru / rt)^3, T4_B1_RL, D * yT[argmin(abs.(radii .- T4_B1_RL))], D * yU[argmin(abs.(radii .- T4_B1_RL))])
end
# linear collapse time shift at R_L: D_c = 1.686/dbar_1(R_L)
iL = argmin(abs.(radii .- T4_B1_RL))
Dc_T = 1.686 / yT[iL]; Dc_U = 1.686 / yU[iL]
zof(Dt) = (a = exp(ZL._lna_of_D(Dt, COSMO_T4.Omega_m)); 1 / a - 1)
@printf("spherical collapse of the R_L = %.2f kpc/h shell: z_c T4 = %.2f (D_c = %.4f), P4a = %.2f (D_c = %.4f)\n", 1000T4_B1_RL, zof(Dc_T), Dc_T, zof(Dc_U), Dc_U)
h5open(joinpath(P4A_ROOT, "expectations_profiles.h5"), "w") do h; h["r"] = radii; h["dbar_T4"] = yT; h["dbar_U"] = yU; HDF5.attributes(h)["D20"] = D20; end
