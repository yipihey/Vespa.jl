#!/bin/bash
# usage: c9d_run.sh TAG MAXSTEPS [ENV=val ...]  -- c9c configuration (L25 species ICs, NDYN 9, Jeans 32, regrid 1, TFF 0.2) + snapshots/checkpoints
TAG=$1; MS=$2; shift; shift
D=/zpool/nvme/data/tabel_scratch/deepzoom/gas/deep; cd $(dirname $0)
env GAS_NDYN=9 GAS_JEANS=32 GAS_REGRID=1 GAS_TFF=0.2 GAS_ZSTOP=20 GAS_MEMREP=1 GAS_SNAPNH=1e2,1e3,1e4,1e5 GAS_CKPT_MIN=30 GAS_FINALSNAP=1 JULIA_CUDA_HARD_MEMORY_LIMIT=${GAS_MEMLIM:-43GiB} RUN_TAG=$TAG "$@" numactl --cpunodebind=6 --preferred=6 $HOME/.juliaup/bin/julia -t 8 --project=../p10 run_gas.jl /zpool/nvme/data/tabel_scratch/deepzoom/p16/prep25 $D $MS $TAG > $D/$TAG.out 2>&1
echo "===== EXIT $? =====" >> $D/$TAG.out
