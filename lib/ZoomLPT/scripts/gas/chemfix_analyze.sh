#!/bin/bash
# chemfix_analyze.sh NAME RUNDIR  -- CPU analysis of one chemfix_run.sh run (RUNDIR = .../chemfix/C/C): conv metrics, spherical core profiles (peak, COM 0.1 pc, COM 1 pc) into chemfix/core_profiles, metrics csv chemfix/mtab/NAME_metrics.csv.
# Then (by hand) core_measures.py with CM_RUNS="run:label,..." and conv_table.py chemfix/mtab run1 run2 ...  (collapse_convergence.md section 10).
NAME=$1; S=$2; W=/zpool/nvme/data/tabel_scratch/deepzoom/gas/deep/n3; D=$W/chemfix; cd $(dirname $0); PY=/home/tabel/.local/share/anaconda3/bin/python3
mkdir -p $D/mtab $D/core_profiles $D/tmpsnap/$NAME
nice -n 10 julia --project=../p10 conv_analyze.jl $S/snap_nH1e+0[3-7]*.jls $S/snap_nH3e+0[56]*.jls > $D/mtab/${NAME}_metrics.csv 2> $D/mtab/${NAME}_metrics.err
for s in $S/snap_nH1e+0[4-7]*.jls; do ln -sf $s $D/tmpsnap/$NAME/$(basename $s); done
nice -n 10 julia --project=../p10 core_profiles.jl $D/core_profiles $D/tmpsnap/$NAME/snap_*.jls > $D/core_profiles_$NAME.log 2>&1
for f in $D/core_profiles/${NAME}__*__com1.0.csv; do mv $f ${f/__com1.0/__com1}; done
CP_RC=0.1 CP_SKIPPEAK=1 nice -n 10 julia --project=../p10 core_profiles.jl $D/core_profiles $D/tmpsnap/$NAME/snap_*.jls > $D/core_profiles_${NAME}_2.log 2>&1
echo "===== EXIT $? ====="
