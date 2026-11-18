#!/bin/bash
# run_prep.sh <wd> <level> <noise_gen> [extra env assignments...]: waits for a free GPU, then the prep17_fast.sh launcher
WD=$1; LEV=$2; NG=$3; shift 3
while [ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ] || pgrep -u tabel -x 'MUSIC|music_capi|class' > /dev/null; do sleep 5; done
echo "[run_prep] start $(date +%T) $WD L$LEV $NG"
env P17_LEVEL=$LEV P17_WD=$WD P17_NOISE_GEN=$NG "$@" bash $HOME/Projects/Vespa.jl-stream/lib/ZoomLPT/scripts/p17/prep17_fast.sh
echo "[run_prep] exit $? $(date +%T)"
