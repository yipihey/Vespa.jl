#!/bin/bash
# usage: c9e_run.sh TAG MAXSTEPS [ENV=val ...] -- c9d configuration + Jeans-unstable free-fall limiter (GAS_TFFMODE=jeans), level cap NDYN 11, snapshots/checkpoints.  Replays from the z=200 IC (no restart loader exists for the
# two-fluid HybridZoom state; the trajectory is identical to c9d until rho_max > 1e3 because the limiter only acts there).
TAG=$1; MS=$2; shift; shift
D=/zpool/nvme/data/tabel_scratch/deepzoom/gas/deep; cd $(dirname $0)
env GAS_NDYN=${GAS_NDYN:-11} GAS_JEANS=32 GAS_REGRID=1 GAS_TFF=0.2 GAS_TFFMODE=jeans GAS_ZSTOP=15 GAS_MEMREP=1 GAS_SNAPNH=1e2,1e3,1e4,1e5,3e5,1e6 GAS_CKPT_MIN=30 GAS_FINALSNAP=1 JULIA_CUDA_HARD_MEMORY_LIMIT=${GAS_MEMLIM:-43GiB} RUN_TAG=$TAG "$@" numactl --cpunodebind=6 --preferred=6 $HOME/.juliaup/bin/julia -t 8 --project=../p10 run_gas.jl /zpool/nvme/data/tabel_scratch/deepzoom/p16/prep25 $D $MS $TAG > $D/$TAG.out 2>&1
echo "===== EXIT $? =====" >> $D/$TAG.out
