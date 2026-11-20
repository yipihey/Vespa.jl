#!/bin/bash
# diag28 §7 control: L28 (p18/prep2) and L27 (p17 prep_fast) from z=200, MAXS steps (default 50), identical settings, streamed particles, TOPDEP64 on all deposit paths.  run_ctl50.sh <28|27> <tag> [MAXS]
D=/zpool/nvme/data/tabel_scratch/deepzoom/diag28; S=$(cd $(dirname $0)/..; pwd); W=$D/l28ctl; [ "$1" = 27 ] && W=$D/ctl27
export P18_LSTAT_MAX=6 P17_PSTREAM=4194304,3 P17_MEMPOLICY=--interleave=all OPENBLAS_NUM_THREADS=4 BAM_TOPDEP64=1 P15_ZOUT=30 P17_GPU_GIB=44
flock /zpool/nvme/data/tabel_scratch/gpu.lock $S/p17/run17.sh $W 0 512 $2 - ${3:-50}
