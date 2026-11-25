#!/bin/bash
# bench_run.sh TAG BACKEND(cuda|cpu) CKPT NSTEPS_ABS [ENV=val ...]  -- n2 restart benchmark: run to absolute step NSTEPS_ABS from CKPT with the n2 configuration (identical for both backends).
# GPU: call under flock gpu.lock; BENCH_NUMA="--cpunodebind=6 --preferred=6", BENCH_JT=8.  CPU: BENCH_NUMA="--cpunodebind=a,b,.. --interleave=a,b,..", BENCH_JT=64.
# Phase timers (GAS_TIMERS=1) synchronize every phase; run once with and once without for the clean wall.
TAG=$1; BK=$2; CK=$3; MS=$4; shift 4
W=/zpool/nvme/data/tabel_scratch/deepzoom/gas; D=$W/deep/n2/bench; mkdir -p $D; cd $(dirname $0)
env GAS_BACKEND=$BK GAS_RESTART=$CK GAS_SPEC=$W/species/L24n1/species.jls GAS_LEVELSTEP=1 GAS_TCMBFLOOR=0 GAS_XH2_0=5e-7 GAS_NDYN=13 GAS_JEANS=32 GAS_REGRID=1 GAS_TFF=0.2 GAS_TFFMODE=jeans GAS_TFFSTABLE=0.4 GAS_JCONF=0.3 GAS_JRAD=45 GAS_B=8 GAS_TGTR=1.0 GAS_DIAGN=20 GAS_DIAGX=4 GAS_LIMNH=30 GAS_LIMEV=5 GAS_PROBEN=5 GAS_ZSTOP=10 GAS_BARYONFRAME=1 GAS_NREF=32 GAS_NHSTOP=1e9 GAS_SNAPNH= GAS_CKPT_MIN=0 GAS_CKPT_Z= GAS_FINALSNAP=0 GAS_MAXWALL=${BENCH_MAXWALL:-3600} \
  JULIA_CUDA_HARD_MEMORY_LIMIT=44GiB OPENBLAS_NUM_THREADS=2 RUN_TAG=$TAG "$@" numactl $BENCH_NUMA $HOME/.juliaup/bin/julia -t ${BENCH_JT:-8} --project=../p10 run_gas.jl $W/n1prep24 $D $MS $TAG > $D/$TAG.out 2>&1
echo "===== EXIT $? =====" >> $D/$TAG.out
