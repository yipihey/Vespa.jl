# P7c IC generator: TwoFluidICs at an arbitrary target of the P4a universe with a configurable finest level, CDM-sphere radius and gas cube
# (derived from p7b/make_twofluid_ics.jl, unchanged method).
#   julia -t 8 --project=lib/ZoomLPT/scripts lib/ZoomLPT/scripts/p7c/make_ics.jl tag qx qy qz lmax ext n_gas R_ics R_region [zstart=1000]
include(joinpath(@__DIR__, "..", "p7b", "common.jl"))
using HDF5, LinearAlgebra, ZoomLPT
const TF = ZoomLPT.TwoFluid
tag = ARGS[1]; q0 = parse.(Float64, ARGS[2:4]); lmax = parse(Int, ARGS[5]); ext = parse(Float64, ARGS[6]); n_gas = parse(Int, ARGS[7])
R_ics = parse(Float64, ARGS[8]); R_region = parse(Float64, ARGS[9]); z = length(ARGS) >= 10 ? parse(Int, ARGS[10]) : 1000
L = 128.0; lmin = 7
cl = read_class(z); s8 = calibrate_sigma8(z); iz0 = findfirst(==(z), CLASS_Z)
tfA = joinpath(P7B_ROOT, "tf", "tfA_z$z.txt"); tfB = joinpath(P7B_ROOT, "tf", "tfB_z$z.txt"); mkpath(dirname(tfA))
write_tf(tfA, cl.k; c2=-cl.dc, c3=-cl.db, c7=ftot(cl), c11=cl.tc, c12=cl.tb)     # velocity columns: route (a) test (MUSIC's own v with vfact scaling to be calibrated)
write_tf(tfB, cl.k; c2=cl.tc, c3=cl.tb, c7=ftot(cl))
wA = joinpath("/zpool/nvme/data/tabel_scratch/deepzoom/p7c", "ics", "$(tag)_z$(z)_L$(lmax)_A"); wB = joinpath("/zpool/nvme/data/tabel_scratch/deepzoom/p7c", "ics", "$(tag)_z$(z)_L$(lmax)_B")
kw = (; zstart=z, levelmin=lmin, levelmax=lmax, sigma8=s8, ref_center=round.(q0 ./ L; digits=9), ref_extent=(ext, ext, ext))
oA = run_music(music_conf(wA; tf=tfA, kw...)); oB = run_music(music_conf(wB; tf=tfB, kw...))
shift = ZoomLPT.music_domain_shift(joinpath(wB, "music.conf_log.txt"))
ld = Dict(nm => TF.load_species_levels(o, ds, lmin) for (nm, o, ds) in (("dc", oA, "DM_rho"), ("db", oA, "BA_rho"), ("Gc", oB, "DM_rho"), ("Gb", oB, "BA_rho")))
fin = ld["Gc"][end]; xstar = ntuple(d -> Int64(fin.start[d]) + fin.n[d] ÷ 2, 3); c = ntuple(d -> fin.n[d] ÷ 2 + 1, 3)
nl = Int64(2)^fin.l; f = Int64(2)^(fin.l - lmin)
qtrue = ntuple(d -> (mod(xstar[d] - shift[d] * f, nl) + 0.5) * L / nl, 3)
@printf("target q_ref (true frame, finest-patch centre cell) = (%.5f %.5f %.5f) Mpc/h ; patch n = %s ; shift = %s\n", qtrue..., fin.n, shift)
res = Dict(nm => TF.species_psi(ld[nm], L, xstar) for nm in keys(ld))
tab = TF.read_class_tables(CLASSDIR, CLASS_Z)
Groot = circshift(ld["Gc"][1].δ, (-shift[1], -shift[2], -shift[3]))
vh = TF.linear_velocity_history(Groot, L, collect(qtrue), tab, iz0)
thermo = TF.read_class_thermo(joinpath(CLASSDIR, "thermo", "th_thermodynamics.dat"))
cosmo = (; Omega_m=COSMO.Omega_m, Omega_b=COSMO.Omega_b, Omega_c=COSMO.Omega_m - COSMO.Omega_b - 0.00140378, Omega_L=COSMO.Omega_L, h=COSMO.h, sigma_8=COSMO.sigma_8, n_s=COSMO.n_s, Tcmb=COSMO.Tcmb, A_s=AS_CLASS)
prov = Dict{String,Any}("generator" => "lib/ZoomLPT/scripts/p7c/make_ics.jl", "music_exe" => MUSIC_EXE, "music_confs" => (read(joinpath(wA, "music.conf"), String), read(joinpath(wB, "music.conf"), String)),
    "class_ini" => read(joinpath(CLASSDIR, "newt.ini"), String), "class_binary" => "p7b/classsrc/class (CLASS v2.9.4, perturbations.c patched: delta_m shift commented out for z_pk > z_rec)",
    "gauge" => "Newtonian (velocities v = (c/h) psi[theta]; v_bc gauge invariant)", "sigma8_cal" => s8, "descriptor" => DESC_U128, "zstart" => z, "date" => string(Base.time()))
ics = TF.build_twofluid_ics(; resdc=res["dc"], resdb=res["db"], resGc=res["Gc"], resGb=res["Gb"], lev_dc=ld["dc"], lev_db=ld["db"], L, c, q_ref=qtrue, R_region, R_ics, n_gas,
    tab, iz0, vhist=vh, thermo, descriptor=DESC_U128, cosmo, provenance=prov)
out = joinpath("/zpool/nvme/data/tabel_scratch/deepzoom/p7c", "ics", "twofluid_$(tag)_z$(z)_L$(lmax).h5"); mkpath(dirname(out)); TF.write_twofluid_h5(out, ics)
cf = TF.CLIGHT_KMS / COSMO.h
println("--- frame (absolute, Newtonian gauge, region R=0.08 Mpc/h) [km/s]")
@printf("V_c = %s\nV_b = %s\nV_gamma = %s\nv_bc = V_b - V_c = %s  |v_bc| = %.3f\nv_gamma - V_c = %s  |.| = %.3f\n", round.(ics.frame.V_c; digits=3), round.(ics.frame.V_b; digits=3), round.(ics.frame.V_gamma; digits=3), round.(ics.frame.v_bc; digits=3), norm(ics.frame.v_bc), round.(ics.frame.v_gamma_c; digits=3), norm(ics.frame.v_gamma_c))
println("--- consistency: root-only linear history at z0 vs deep-nested region means (km/s)")
@printf("root-only V_c(z0) = %s ; nested = %s\nroot-only V_b(z0) = %s ; nested = %s\n", round.(vh.v_c[:, iz0]; digits=3), round.(ics.frame.V_c; digits=3), round.(vh.v_b[:, iz0]; digits=3), round.(ics.frame.V_b; digits=3))
println("--- per-level rms of the density fields (D+ = MUSIC stored fields at z_start) and delta_b/delta_c")
for l in 1:length(ld["dc"])
    a = ld["dc"][l].δ; b = ld["db"][l].δ
    @printf("  level %2d  n=%s  rms(dc)=%.4e rms(db)=%.4e  ratio=%.4f\n", ld["dc"][l].l, ld["dc"][l].n, std(a), std(b), std(b) / std(a))
end
@printf("--- CLASS delta_b/delta_c at z=%d:  k=0.01:%.3f 0.03:%.3f 0.1:%.3f 0.3:%.3f 1:%.4f 10:%.4f 100:%.4f\n", z, [interp_log(cl.k, cl.db, k) / interp_log(cl.k, cl.dc, k) for k in (0.01, 0.03, 0.1, 0.3, 1, 10, 100)]...)
println("wrote ", out)
