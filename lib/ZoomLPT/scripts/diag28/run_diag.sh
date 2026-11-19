#!/bin/bash
# diag28: one-change variants of the k_c-study reference (level 26, P16 run A, k_c 0.049).  run_diag.sh <tag> [VAR=val ...]
#   prep env: P13_LEVELMIN, P17_NTIERS (IC), run env: P17_PSTREAM, P18_LSTAT_MAX, ...  Same flock/stages as kc/run_kc.sh. REUSE_ICS=<dir> runs on an existing prep (symlinked).
TAG=$1; shift; D=/zpool/nvme/data/tabel_scratch/deepzoom/diag28; W=$D/$TAG; S=$(cd $(dirname $0)/..; pwd); mkdir -p $W; LK=/zpool/nvme/data/tabel_scratch/gpu.lock
export P13_KC=0.049 P17_LEVEL=26 P17_NOISE_GEN=music P17_WD=$W P17_PREP_GIB=36 BAM_TOPDEP64=1
for kv in "$@"; do export "$kv"; done
if [ -n "$REUSE_ICS" ] && [ ! -f $W/prep.done ]; then
  for f in ics.h5 ics_tiers.h5 table.h5; do ln -sf $REUSE_ICS/$f $W/$f; done; cp $REUSE_ICS/run.toml $W/run.toml; echo REUSED > $W/prep.done
fi
if [ ! -f $W/prep.done ]; then flock $LK $S/p17/prep17_fast.sh > $W/prep_launch.log 2>&1; fi
[ -f $W/prep.done ] || { echo PREP_FAILED > $W/diag.done; exit 1; }
export JULIA_CUDA_HARD_MEMORY_LIMIT=44GiB
flock $LK $S/p17/run17.sh $W 1 64 run - > $W/run_launch.log 2>&1
echo DONE > $W/diag.done
