#!/bin/bash
# diag28 step 4: level-28 control on the P18 8-tier ICs (p18/prep2), 12 steps, LSTAT_MAX as arg (production 6; the 9-tier smoke used 7).  run_l28ctl.sh <tag> <LSTAT_MAX> [extra VAR=val]
D=/zpool/nvme/data/tabel_scratch/deepzoom/diag28/l28ctl; S=$(cd $(dirname $0)/..; pwd); TAG=$1; export P18_LSTAT_MAX=$2 P17_PSTREAM=4194304,3 P17_MEMPOLICY=--interleave=all OPENBLAS_NUM_THREADS=4 BAM_TOPDEP64=1 P15_ZOUT=30 P17_GPU_GIB=44
shift 2; for kv in "$@"; do export "$kv"; done
flock /zpool/nvme/data/tabel_scratch/gpu.lock $S/p17/run17.sh $D 0 512 $TAG - 12
