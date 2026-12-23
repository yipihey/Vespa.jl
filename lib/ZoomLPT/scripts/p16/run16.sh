#!/bin/bash
# P16 runs (ADR-0009 code, S1 overlap defaults, block-sparse MG): z = 200 -> 15.5 (stop at the last output), dynamic frame, outputs z = 30,25,20,18,17,16.5,16,15.5 (+ the online 1e6 Msun crossing snapshot).
#   run16.sh <prep dir> <NDYN> <NREF (tier-0 particle masses per cell)> <TAG> [movie dir or "-"] [MAXSTEPS=0]
# A (level 26):  run16.sh $D/prep 1 64 runA $D/movie_stream     B (level 25): run16.sh $D/prep25 2 8 runB -      C (level 26, finer): run16.sh $D/prep 2 64 runC -
export JULIA_CUDA_HARD_MEMORY_LIMIT=${JULIA_CUDA_HARD_MEMORY_LIMIT:-44GiB} P14_FRAME=dyn P14_CKPT_EVERY=100 FFTW_NUM_THREADS=1 P15_MOVIE_DLNA=0 P15_ZOUT=${P15_ZOUT:-30,25,20,18,17,16.5,16,15.5} P16_STOP_AT_LAST_OUTPUT=1
P=$1; ND=$2; NR=$3; TAG=$4; MV=${5:--}; MAXS=${6:-0}; cd $(dirname $0)
nvidia-smi --query-compute-apps=pid --format=csv,noheader | grep -q . && { echo "GPU busy"; exit 1; }
[ "$MV" = "-" ] && MV=""
P13C_NDYN=$ND P13C_NREF=$NR P15_MOVIE=$MV ${NUMA-numactl --cpunodebind=6 --preferred=6} ${JULIA:-$HOME/.juliaup/bin/julia} -t 16 --project=../p10 run16.jl $P $MAXS $TAG > $P/$TAG.out 2>&1
rc=$?; echo "EXIT $rc" > $P/$TAG.done; exit $rc
