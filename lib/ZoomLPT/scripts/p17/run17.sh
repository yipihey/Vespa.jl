#!/bin/bash
# P17 runs (ADR-0009 code, S1 overlap defaults, block-sparse MG): z = 200 -> 15.5, dynamic frame, outputs P15_ZOUT (+ the online 1e6 Msun crossing snapshot), thin on-device tracker.
#   run17.sh <prep dir> <NDYN> <NREF (tier-0 particle masses per cell)> <TAG> [movie dir or "-"] [MAXSTEPS=0]      env: P17_PROBE=k (memory probe), P17_PSTREAM=tile,K (streamed particles), P17_TRACK_EVERY (8), P16_MAXWALL, P17_MEMPOLICY (--preferred=6; level 28: --interleave=all), P18_LSTAT_MAX
export JULIA_CUDA_HARD_MEMORY_LIMIT=${P17_GPU_GIB:-44}GiB P14_FRAME=dyn P14_CKPT_EVERY=${P14_CKPT_EVERY:-100} FFTW_NUM_THREADS=1 OPENBLAS_NUM_THREADS=${OPENBLAS_NUM_THREADS:-4} P15_MOVIE_DLNA=0 P15_ZOUT=${P15_ZOUT:-30,20,18,17,16,15.5} P16_STOP_AT_LAST_OUTPUT=1
P=$1; ND=$2; NR=$3; TAG=$4; MV=${5:--}; MAXS=${6:-0}; cd $(dirname $0)
nvidia-smi --query-compute-apps=pid --format=csv,noheader | grep -q . && { echo "GPU busy"; exit 1; }
[ "$MV" = "-" ] && MV=""
P13C_NDYN=$ND P13C_NREF=$NR P15_MOVIE=$MV numactl --cpunodebind=6 ${P17_MEMPOLICY:---preferred=6} $HOME/.juliaup/bin/julia -t 16 --project=../p10 run17.jl $P $MAXS $TAG > $P/$TAG.out 2>&1
echo "EXIT $?" > $P/$TAG.done
