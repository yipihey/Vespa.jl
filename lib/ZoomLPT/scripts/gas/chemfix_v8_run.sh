# chemfix_v8_run.sh -- record of the L28e (n_H,max=1e6) analysis commands, as run from /zpool/nvme/data/tabel_scratch/deepzoom/gas/deep/n3/chemfix/v8 (dump: chemfix_dump.jl with env_gas_l29; host: chemfix_v8_host.py; then the three scripts below).
## ---- dump.sh
cd /zpool/nvme/data/tabel_scratch/deepzoom/gas/deep/n3/chemfix
export JULIA_NUM_THREADS=4
S=/home/tabel/Projects/Vespa.jl-stream/lib/ZoomLPT/scripts/gas
numactl --cpunodebind=2 --preferred=2 julia --project=/zpool/nvme/data/tabel_scratch/chem_unified/env_gas_l29 $S/chemfix_dump.jl L28e/L28e/snap_nH1e+06_z21.9076.jls v8/L28e_1e+06.h5
echo ===== EXIT $? =====
## ---- prof.sh
cd /zpool/nvme/data/tabel_scratch/deepzoom/gas/deep/n3/chemfix/v8; export OMP_NUM_THREADS=4
Z22_R200=162.7 numactl --cpunodebind=2 --preferred=2 /home/tabel/.local/share/anaconda3/bin/python3 /home/tabel/Projects/Vespa.jl-stream/lib/ZoomLPT/scripts/gas/chemfix_z22_profiles.py L28e_1e+06.h5 prof_L28e 0.4896378666162491 0.5044872015714645 0.4969444125890732 peak > prof_L28e/prof.log 2>&1
/home/tabel/.local/share/anaconda3/bin/python3 /home/tabel/Projects/Vespa.jl-stream/lib/ZoomLPT/scripts/gas/chemfix_v8_profcmp.py profiles_1e06.jpg "L28e" prof_L28e "C5b" ../v7/prof_C5b_1e06 "C6s" ../v7/prof_C6s_1e06 > profcmp.log 2>&1
/home/tabel/.local/share/anaconda3/bin/python3 /home/tabel/Projects/Vespa.jl-stream/lib/ZoomLPT/scripts/gas/chemfix_v7_measures.py prof_L28e ../v7/prof_C5b_1e06 ../v7/prof_C6s_1e06 > measures_prof.log 2>&1
echo ===== EXIT $? =====
## ---- a1.sh
cd /zpool/nvme/data/tabel_scratch/deepzoom/gas/deep/n3/chemfix/v8; export OMP_NUM_THREADS=8
N="numactl --cpunodebind=3 --preferred=3"
NOFIG=1 NMC=20000 $N /home/tabel/.local/share/anaconda3/bin/python3 /home/tabel/Projects/Vespa.jl-stream/lib/ZoomLPT/scripts/gas/chemfix_v6_dmcore.py . L28e_1e+06 L28e_1e+06.h5 > v6core.log 2>&1
$N /home/tabel/.local/share/anaconda3/bin/python3 /home/tabel/Projects/Vespa.jl-stream/lib/ZoomLPT/scripts/gas/chemfix_v4_nclump.py L28e_1e+06.h5 ../v7/C5b_1e+06.h5 ../v7/C6s_1e+06.h5 > nclump.log 2>&1
FIG_WW=1310,131,13.1 $N /home/tabel/.local/share/anaconda3/bin/python3 /home/tabel/Projects/Vespa.jl-stream/lib/ZoomLPT/scripts/gas/chemfix_v5_clean.py L28e_1e06 L28e_1e+06.h5 . wide > clean_wide.log 2>&1
FIG_ZW=2,0.5 $N /home/tabel/.local/share/anaconda3/bin/python3 /home/tabel/Projects/Vespa.jl-stream/lib/ZoomLPT/scripts/gas/chemfix_v5_clean.py L28e_1e06 L28e_1e+06.h5 . zoom > clean_zoom.log 2>&1
echo ===== EXIT $? =====
## ---- a2.sh
cd /zpool/nvme/data/tabel_scratch/deepzoom/gas/deep/n3/chemfix/v8; export JULIA_NUM_THREADS=1 OMP_NUM_THREADS=4; N="numactl --cpunodebind=3 --preferred=3"
$N /home/tabel/.local/share/anaconda3/bin/python3 /home/tabel/Projects/Vespa.jl-stream/lib/ZoomLPT/scripts/gas/chemfix_v8_phase.py phase_Tn_1e06.jpg L28e_1e+06.h5 L28e /zpool/nvme/data/tabel_scratch/deepzoom/gas/deep/n3/chemfix/L28e/L28e/steps.csv ../v7/C5b_1e+06.h5 C5b /zpool/nvme/data/tabel_scratch/deepzoom/gas/deep/n3/chemfix/C5b/C5b/steps.csv ../v7/C6s_1e+06.h5 C6s /zpool/nvme/data/tabel_scratch/deepzoom/gas/deep/n3/chemfix/C6s/C6s/steps.csv > phase.log 2>&1
for r in L28e:L28e_1e+06.h5 C5b:../v7/C5b_1e+06.h5 C6s:../v7/C6s_1e+06.h5; do n=${r%%:*}; h=${r##*:}
 $N julia --project=/zpool/nvme/data/tabel_scratch/chem_unified/env_gas_l29 /home/tabel/Projects/Vespa.jl-stream/lib/ZoomLPT/scripts/gas/chemfix_v8_cooling.jl $h cooling_$n.csv > cooling_$n.log 2>&1
done
echo ===== EXIT $? =====
