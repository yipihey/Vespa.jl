# P6b P4a VARIANT (diagnostic): same as prepare_p4a.jl but with the pipeline-default outside filter k_c = 0.5 k_Nyq(levelmin) = 1.57 h/Mpc (clean LPT outside) and w = 3.4 R_T, to test whether the COM drift of the main run comes from the high-k outside filter.
#   JULIA_CUDA_HARD_MEMORY_LIMIT=20GiB julia -t 8 --project=lib/ZoomLPT/scripts/gpu_gen lib/ZoomLPT/scripts/p6b/prepare_p4a.jl [workdir]
# Choices (all recorded in provenance.toml):
#  * levels 7 -> 16 (T4 resolution: 512 cells per h^-1Mpc), the DeepDisp provider (psi_provider = :deepdisp, deepdisp_above = 15 so the P1d rules apply: root 128^3, pad 16, used <= 0.7),
#  * r_tau recomputed on the embedded field's own nested delta (rtau_source = :nested), tau = 0.4, D(z = 20),
#  * R_T = 2 R_N; layout n_amr = 3 (topgrid h_top = dx(13) = 8 fine cells, zone-S level l_top = 13) but the RUN uses 2 AMR levels (finest AMR cell = 2 fine cells = 3.9 h^-1kpc, the effective force
#    resolution of T4's 512^3 PM, ~2 mesh cells).  Why not n_amr = 2: the table must be valid to z = 20, which needs R_S ~ 0.5 h^-1Mpc (frame offset + tidal stretching of the zone-N elements in the
#    outside field); the P1d 0.7 rule at l_top then needs G(l_top) >= R_cov/0.7 ~ 0.75 and MUSIC refuses a level-8 patch larger than half the box (pad <= 31): only a coarser l_top fits,
#  * outside filter k_c = 0.4 k_Nyq of the shell lattice level l_top = 13 (T4's choice: k_c = 0.4 k_Nyq of the lattice that carries zone S), n = 6.
include(joinpath(@__DIR__, "..", "p5_driver", "prepare_deep_zoom.jl"))
include(joinpath(@__DIR__, "p4a_common.jl"))
wd = length(ARGS) >= 1 ? ARGS[1] : joinpath(P4A_ROOT, "p4a_kc157")
lay_top = 13
spec = DeepZoomSpec(; name="p4a_B1", descriptor=DESC_U128, boxlength=128.0, zstart=200.0, cosmology=COSMO_T4, transfer=joinpath(P4A_ROOT, "tf_t4_total.txt"), levelmin=7, levelmax=16,
                    target=(; centre=CENTRE_U, R_L=T4_B1_RL), z_end=20.0, tau=0.4, shell_factor=2.0, n_amr=3, rtau_source=:nested, R_N_guess=0.07,
                    psi_provider=:deepdisp, deepdisp_above=15, filter_kc_fac=0.5, filter_n=6.0, l_max=24,
                    w_factor=3.4)          # w = 2.9 R_T: a generous start so that the table is valid to z = 20 without a second MUSIC/DeepDisp pass (the driver grows w if not)
r = prepare_deep_zoom(spec; workdir=wd, n_steps=200)
println(r.status)
