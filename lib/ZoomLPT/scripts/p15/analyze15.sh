#!/bin/bash
# P15 part 2 analysis of a finished run: halo finding / M_200m / contamination (analyze14.py), relaxation (virial14.py), profile + Power radius + shape (halo14.py) at z = zsel.
#   analyze15.sh <prep dir (run.toml, ics.h5)> <run dir (snap_z*.h5)> <out dir> [zsel=10]
P=$1; R=$2; O=$3; Z=${4:-10}; S=../p14; PY=$HOME/.local/share/anaconda3/bin/python3; D=/zpool/nvme/data/tabel_scratch/deepzoom/p15; cd $(dirname $0)
[ -e $P/ics.h5 ] || ln -sf $(grep '^ics' $P/run.toml | cut -d'"' -f2) $P/ics.h5
$PY $S/analyze14.py $P $R $O > $O.analyze.out 2>&1
$PY $S/virial14.py $R $O > $O.virial.out 2>&1
$PY $S/halo14.py $P $R $O $D $Z > $O.halo$Z.out 2>&1
echo ANALYSIS_DONE > $O.done
