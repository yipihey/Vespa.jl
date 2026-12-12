#!/bin/bash
# Recreate the small inputs of prepare17 / the gas driver that were deleted with deepzoom/{p1,p7b,p13b,gas/deep/n1} (12 Dec 2026), as done by hand that day:
#   (1) deepzoom/gas/deep/n1/target.toml, (2) deepzoom/p13b/class = CLASS run_p13.ini (lin13.jl CD13; ~35 min at 8 threads), (3) deepzoom/p7b/class/thermo = CLASS thermodynamics (driver.jl th_thermodynamics.dat; < 1 min).
# CLASS = MUSIC's CLASS v2.9.4 build (the original p1/class/src build is gone): the p13 background/growth law agrees with the original table to 1e-10..1e-13, sigma_8 2e-9.
# Thermodynamics check: x_e(z=1000,500,200,100,50,30,22) = 4.860e-2, 6.808e-4, 3.357e-4, 2.712e-4, 2.374e-4, 2.208e-4, 2.129e-4 and T_b(200) = 466.2 K equal the values logged on 4 Dec 2026.
R=/zpool/nvme/data/tabel_scratch/deepzoom; CLASS=${CLASS:-/home/tabel/codes/music_yipihey/build/_deps/class-build/class}
mkdir -p $R/gas/deep/n1 $R/p13b/class $R/p7b/class/thermo
[ -e $R/gas/deep/n1/target.toml ] || cat > $R/gas/deep/n1/target.toml <<'EOF'
R_f_hMpc = 0.15
R_L_hMpc = 0.0575
nu_sigma = 3.0
z_c_finder = 12.0
q_hMpc = [14432.27392578125, 2691.46484375, 364.42578125]
M_Msun = 1.0e8
EOF
cd $R/p13b/class
[ -e run_p13.ini ] || python3 - <<'EOF'
import numpy as np
z=np.exp(np.linspace(np.log(201),0,80))-1
z=sorted(set([round(x,4) for x in z]+[200.0,100.0,50.0,30.0,20.0,15.0,0.0]),reverse=True)
zs=",".join(str(x) for x in z)
base="""extra metric transfer functions = yes
gauge = synchronous
h = 0.67742
Omega_b = 0.0488911
Omega_cdm = 0.259605
Omega_k = 0
Omega_fld = 0
Omega_scf = 0
N_ur = 2.046
N_ncdm = 1
m_ncdm = 0.06
P_k_ini type = analytic_Pk
A_s = 2.1064e-09
n_s = 0.96822
alpha_s = 0
T_cmb = 2.7255
YHe = 0.245421
reio_parametrization = reio_none
compute damping scale = yes
tol_perturb_integration = 1e-08
tol_background_integration = 1e-09
hyper_flat_approximation_nu = 7000
transfer_neglect_delta_k_S_t0 = 0.17
transfer_neglect_delta_k_S_t1 = 0.05
transfer_neglect_delta_k_S_t2 = 0.17
transfer_neglect_delta_k_S_e = 0.13
delta_l_max = 1000
background_verbose = 0
thermodynamics_verbose = 0
transfer_verbose = 0
primordial_verbose = 0
spectra_verbose = 0
nonlinear_verbose = 0
lensing_verbose = 0
output_verbose = 0
"""
open("run_p13.ini","w").write(base+"output = mTk,vTk\nz_pk = "+zs+"\nP_k_max_h/Mpc = 2.5e4\nk_per_decade_for_pk = 40\nk_per_decade_for_bao = 40\nz_max_pk = 201\nroot = p13_\nwrite background = yes\nperturbations_verbose = 1\n")
EOF
[ -e p13_background.dat ] || OMP_NUM_THREADS=8 nice -n 10 numactl --cpunodebind=2 --preferred=2 $CLASS run_p13.ini > log_class.txt 2>&1
cd $R/p7b/class/thermo
[ -e th_thermodynamics.dat ] || { cat > th.ini <<'EOF'
h = 0.67742
Omega_b = 0.048891054
Omega_cdm = 0.259605
Omega_k = 0.
N_ur = 2.0328
N_ncdm = 1
m_ncdm = 0.06
sigma8 = 0.8102
n_s = 0.96822
T_cmb = 2.7255
YHe = 0.245
output = mTk,vTk
gauge = newtonian
z_pk = 100
P_k_max_h/Mpc = 1
k_per_decade_for_pk = 10
root = th_
write background = yes
background_verbose = 0
thermodynamics_verbose = 0
perturbations_verbose = 1
write thermodynamics = yes
EOF
OMP_NUM_THREADS=8 nice -n 10 numactl --cpunodebind=2 --preferred=2 $CLASS th.ini > th.log 2>&1; }
