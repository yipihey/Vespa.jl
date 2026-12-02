# chemfix_v12_run.sh -- record of the section 18 commands (artificial DM dissipation tests), as run from /zpool/nvme/data/tabel_scratch/deepzoom/gas/deep/n3/chemfix (outputs in v12/).  CPU only: julia 2-4 threads, python OMP 8, NUMA nodes 2/3.
S=/home/tabel/Projects/Vespa.jl-stream/lib/ZoomLPT/scripts/gas; PY=/home/tabel/.local/share/anaconda3/bin/python3; J="julia --project=/zpool/nvme/data/tabel_scratch/chem_unified/env_gas_l29"
cd /zpool/nvme/data/tabel_scratch/deepzoom/gas/deep/n3/chemfix; mkdir -p v12; export OMP_NUM_THREADS=8
# 1. checkpoint DM (Float64 pos + velocity, global index) within a 16 pc cube; the nearest snapshot supplies centre/units
$J $S/chemfix_v12_ckptdm.jl L28e/L28e/ckpt.jls L28e/L28e/snap_nH3e+06_z21.8117.jls v12/ck_L28e.h5
$J $S/chemfix_v12_ckptdm.jl L28g/L28g/ckpt_0745.jls L28g/L28g/snap_nH3e+06_z21.9035.jls v12/ck_L28g.h5
$J $S/chemfix_v12_ckptdm.jl L28h/L28h/ckpt.jls L28h/L28h/snap_nH5e+06_z21.8695.jls v12/ck_L28h.h5
# 2. compact snapshot dumps (24 pc cube, DM index/pos/mass + gas cells), every snapshot of L28e, L28g, L28h
for r in L28e L28g; do for f in $r/$r/snap_nH*.jls; do n=$(basename $f .jls); $J $S/chemfix_v12_snapdump.jl $f v12/${r}_${n#snap_}.h5; done; done
$J $S/chemfix_v12_snapdump.jl L28h/L28h/snap_nH5e+06_z21.8695.jls v12/L28h_nH5e+06_z21.8695.h5
cd v12
# 3. timescales, measured dispersion, actions, positions-only Blumenthal test, cusp
$PY $S/chemfix_v12_timescales.py ts_L28e.csv L28e_nH1e+03_z22.0931.h5 L28e_nH1e+04_z22.0626.h5 L28e_nH1e+05_z22.0299.h5 L28e_nH3e+05_z21.9841.h5 L28e_nH1e+06_z21.9076.h5 L28e_nH3e+06_z21.8117.h5
$PY $S/chemfix_v12_timescales.py ts_L28gh.csv L28g_nH1e+04_z22.0626.h5 L28g_nH1e+05_z22.0293.h5 L28g_nH1e+06_z21.9630.h5 L28g_nH3e+06_z21.9035.h5 L28h_nH5e+06_z21.8695.h5
$PY $S/chemfix_v12_summary.py ts_L28e.csv ts_L28gh.csv
$PY $S/chemfix_v12_sigma.py sigma_L28e.csv ck_L28e.h5 L28e_nH3e+06_z21.8117.h5
$PY $S/chemfix_v12_sigma.py sigma_L28g.csv ck_L28g.h5 L28g_nH3e+06_z21.9035.h5
$PY $S/chemfix_v12_sigma.py sigma_L28h.csv ck_L28h.h5 L28h_nH5e+06_z21.8695.h5
$PY $S/chemfix_v12_actions.py act.csv ck_L28g.h5 L28g_nH3e+06_z21.9035.h5 L28h_nH5e+06_z21.8695.h5 ck_L28h.h5 L28g_nH3e+06_z21.9035.h5 L28h_nH5e+06_z21.8695.h5
$PY $S/chemfix_v12_blumenthal.py bl5_L28e.csv L28e_nH1e+05_z22.0299.h5 L28e_nH1e+06_z21.9076.h5 L28e_nH3e+06_z21.8117.h5
$PY $S/chemfix_v12_blumenthal.py bl5_L28gh.csv L28g_nH1e+05_z22.0293.h5 L28g_nH1e+06_z21.9630.h5 L28g_nH3e+06_z21.9035.h5 L28h_nH5e+06_z21.8695.h5
$PY $S/chemfix_v12_cusp.py cusp_all.csv L28e_1e3=L28e_nH1e+03_z22.0931.h5 L28e_1e4=L28e_nH1e+04_z22.0626.h5 L28e_1e5=L28e_nH1e+05_z22.0299.h5 L28e_1e6=L28e_nH1e+06_z21.9076.h5 L28e_3e6=L28e_nH3e+06_z21.8117.h5 L28g_3e6=L28g_nH3e+06_z21.9035.h5 L28h_5e6=L28h_nH5e+06_z21.8695.h5 C5b_1e6=../v7/C5b_1e+06.h5 C5b_1e7=../v7/C5b_1e+07.h5
echo ===== EXIT $? =====
