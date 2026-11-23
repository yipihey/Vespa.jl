#!/bin/bash
# usage: t1_run.sh TAG MAXSTEPS [ENV=val ...]  -- target-halo run: c9e physics (Jeans 32 inside the fine region, Jeans-unstable free-fall limiter + TFFSTABLE 0.4) with the NEW confinement
# (GAS_JCONF=1.0: gas Jeans refinement / limiters / diagnostics only inside the tier-0 envelope; contamination reported separately), checkpoints every 20 min (resume with GAS_RESTART=<out>/ckpt.jls).
TAG=$1; MS=$2; shift; shift
D=/zpool/nvme/data/tabel_scratch/deepzoom/gas/deep; cd $(dirname $0)
env GAS_NDYN=${GAS_NDYN:-11} GAS_JEANS=32 GAS_REGRID=1 GAS_TFF=0.2 GAS_TFFMODE=jeans GAS_TFFSTABLE=0.4 GAS_JCONF=${GAS_JCONF:-1.0} GAS_ZSTOP=15 GAS_MEMREP=1 GAS_SNAPNH=1e2,1e3,1e4,1e5,3e5,1e6 GAS_CKPT_MIN=20 GAS_FINALSNAP=1 GAS_MAXWALL=${GAS_MAXWALL:-7200} JULIA_CUDA_HARD_MEMORY_LIMIT=${GAS_MEMLIM:-43GiB} RUN_TAG=$TAG "$@" numactl --cpunodebind=6 --preferred=6 $HOME/.juliaup/bin/julia -t 8 --project=../p10 run_gas.jl /zpool/nvme/data/tabel_scratch/deepzoom/p16/prep25 $D $MS $TAG >> $D/$TAG.out 2>&1
echo "===== EXIT $? =====" >> $D/$TAG.out
