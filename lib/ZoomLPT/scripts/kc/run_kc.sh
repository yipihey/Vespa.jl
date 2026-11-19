#!/bin/bash
# k_c convergence at level 26 (docs/zoomlpt/reports/kc_convergence.md).  run_kc.sh <tag> <P13_KC value | none>   (prep, then P16-run-A-like BlockAMR run; each GPU stage under the shared flock)
TAG=$1; KC=$2; D=/zpool/nvme/data/tabel_scratch/deepzoom/kc; W=$D/$TAG; S=$(cd $(dirname $0)/..; pwd); mkdir -p $W; LK=/zpool/nvme/data/tabel_scratch/gpu.lock
export P13_KC=$KC P17_LEVEL=26 P17_NOISE_GEN=music P17_WD=$W P17_PREP_GIB=36 BAM_TOPDEP64=1
if [ ! -f $W/prep.done ]; then flock $LK $S/p17/prep17_fast.sh > $W/prep_launch.log 2>&1; fi
[ -f $W/prep.done ] || { echo PREP_FAILED > $W/kc.done; exit 1; }
flock $LK $S/p17/run17.sh $W 1 64 run - > $W/run_launch.log 2>&1
echo DONE > $W/kc.done
