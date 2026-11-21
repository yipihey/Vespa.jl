# v_bc over the Lagrangian patch of the P16 target (16384 Mpc/h PANPHASIA universe): MUSIC2-deep run B (theta_c, theta_b) + DeepDisp, route (b) of P7b.
#   taskset -c 0-47,56-127 julia -t 8 --project=lib/ZoomLPT/scripts lib/ZoomLPT/scripts/vbc/vbc_target.jl <z=200|1000> [levelmax=20]
include(joinpath(@__DIR__, "..", "p7b", "vbc_field.jl"))
using HDF5, ZoomLPT
const TF = ZoomLPT.TwoFluid; FFTW.set_num_threads(1)
z = parse(Int, ARGS[1]); lmax = length(ARGS) >= 2 ? parse(Int, ARGS[2]) : 20
const VBC = "/zpool/nvme/data/tabel_scratch/deepzoom/vbc"
L = 16384.0; lmin = 9
desc = "[Panph1,L12,(3668,1732,3177),S1,CH-999,VESPA_P13_L16384]"
qc = [14432.3388671875, 2691.4873046875, 364.5009765625]          # P16 target_centre (= ref_center * L)
ext = 0.9 / L                                                      # 0.9 h^-1 Mpc cube (R_T = 0.348)
cl = read_class(z); s8 = calibrate_sigma8(z); println("sigma8_cal(z=$z) = $s8")
tfB = joinpath(VBC, "tfB_z$z.txt"); write_tf(tfB, cl.k; c2=cl.tc, c3=cl.tb, c7=ftot(cl))
wd = joinpath(VBC, "z$(z)_L$lmax")
conf = music_conf(wd; zstart=z, levelmin=lmin, levelmax=lmax, tf=tfB, sigma8=s8, descriptor=desc, boxlength=L, ref_center=round.(qc ./ L; digits=12), ref_extent=(ext, ext, ext), padding=32, threads=16)
t0 = time(); out = run_music(conf); @printf("MUSIC %.0f s\n", time() - t0)
shift = ZoomLPT.music_domain_shift(joinpath(wd, "music.conf_log.txt"))
levc = TF.load_species_levels(out, "DM_rho", lmin); levb = TF.load_species_levels(out, "BA_rho", lmin)
fin = levc[end]; xstar = ntuple(d -> Int64(fin.start[d]) + fin.n[d] ÷ 2, 3)
t0 = time(); rc = TF.species_psi(levc, L, xstar); rb = TF.species_psi(levb, L, xstar); @printf("DeepDisp %.0f s\n", time() - t0)
cf = TF.CLIGHT_KMS / COSMO.h
nl = Int64(2)^fin.l; f = Int64(2)^(fin.l - lmin); dx = L / nl
org = ntuple(d -> (mod(Int64(fin.start[d]) - shift[d] * f, nl) + 0.5) * dx, 3)   # true-frame centre of finest cell (1,1,1)
c, b = rc[end], rb[end]
vc = [cf .* (c.ψ[:, :, :, d] .+ c.V[d]) for d in 1:3]; vb = [cf .* (b.ψ[:, :, :, d] .+ b.V[d]) for d in 1:3]
tdiff = cl.tb .- cl.tc
h5open(joinpath(VBC, "vbc_patch_z$(z)_L$lmax.h5"), "w") do h
    h["vc"] = cat(vc...; dims=4); h["vb"] = cat(vb...; dims=4); h["origin"] = collect(org); h["dx"] = dx; h["z"] = z; h["level"] = fin.l
    h["sigma_bc_class"] = sqrt(sigma2_cont(cl, tdiff)); h["sigma_c_class"] = sqrt(sigma2_cont(cl, cl.tc)); h["sigma8cal"] = s8
    h["sigma_bc_class_k_lt_0.098"] = sqrt(sigma2_cont(cl, tdiff; k_hi=0.098))
end
@printf("patch n=%s dx=%.4f origin=%s ; sigma_bc CLASS = %.3f km/s\n", fin.n, dx, round.(org; digits=3), sqrt(sigma2_cont(cl, tdiff)))
