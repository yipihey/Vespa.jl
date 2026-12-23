#!/bin/bash
# usage: run_l25.sh <new directory> [music|prep|run|all]      Dark-matter-only zoom at level 25: MUSIC (CPU), preparation (GPU), run to z = 15.5 (GPU).
# Run setup.sh first. The stages can be called one by one with the same directory.
#   JULIA=<path>   julia command             NUMA="numactl ..."   optional prefix for the GPU stages
#   GPU_LOCK=<f>   take this flock for the GPU stages             JULIA_CUDA_HARD_MEMORY_LIMIT   for the run (default 40GiB)
set -e
HERE=$(cd "$(dirname "$0")" && pwd); VESPA=$(cd "$HERE/../../../.." && pwd); TOP=$(dirname "$VESPA")
[ -n "$1" ] || { sed -n 2,5p "$0"; exit 1; }
mkdir -p "$1"; D=$(cd "$1" && pwd); ST=${2:-all}; export JULIA=${JULIA:-julia} NUMA=${NUMA-}
export VESPA_CLASS_DIR=${VESPA_CLASS_DIR:-$TOP/class_tables} VESPA_MUSIC_EXE=${VESPA_MUSIC_EXE:-$TOP/music/build/MUSIC} MUSIC_LIB=${MUSIC_LIB:-$TOP/music/build/libmusic_capi.so}
export P16_LEVEL=25 P13_ZEND=15 P13_RF_KPC=32.8247 P13_NTIERS=5 P13_RT_RL=33 P14_ZRUN=14 P14_ZLAW=8 FFTW_NUM_THREADS=1 OMP_NUM_THREADS=16
RUNLIM=${JULIA_CUDA_HARD_MEMORY_LIMIT:-40GiB}; LOCK=(); [ -n "$GPU_LOCK" ] && LOCK=(flock "$GPU_LOCK")
cd "$HERE/../p16"
if [ "$ST" = music ] || [ "$ST" = all ]; then
  P13_STAGE=music JULIA_CUDA_HARD_MEMORY_LIMIT=2GiB "$JULIA" -t 16 --project=../p10 prepare16.jl "$D" "$HERE/target.toml" > "$D/stage_music.out" 2>&1
  grep -q "stage music done" "$D/driver.log"; echo "MUSIC DONE"
fi
if [ "$ST" = prep ] || [ "$ST" = all ]; then
  P13_STAGE=all JULIA_CUDA_HARD_MEMORY_LIMIT=20GiB "${LOCK[@]}" $NUMA "$JULIA" -t 16 --project=../p10 prepare16.jl "$D" "$HERE/target.toml" > "$D/stage_gpu.out" 2>&1
  grep "PREP DONE" "$D/driver.log"
fi
if [ "$ST" = run ] || [ "$ST" = all ]; then
  JULIA_CUDA_HARD_MEMORY_LIMIT=$RUNLIM "${LOCK[@]}" bash ./run16.sh "$D" 2 8 runB -
  echo "RUN DONE: $D/runB.out"
fi
