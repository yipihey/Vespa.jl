#!/bin/bash
# usage: deep_run.sh TAG [ENV=val ...]  -- like species_run.sh but output to deepzoom/gas/deep (ADR-0009 gas deep zoom); GPU under the shared lock.
TAG=$1; shift
D=/zpool/nvme/data/tabel_scratch/deepzoom/gas/deep; mkdir -p $D; cd $(dirname $0)
env GAS_NDYN=${GAS_NDYN:-3} GAS_ZSTOP=${GAS_ZSTOP:-20} GAS_MEMREP=1 JULIA_CUDA_HARD_MEMORY_LIMIT=${GAS_MEMLIM:-43GiB} RUN_TAG=$TAG "$@" flock /zpool/nvme/data/tabel_scratch/gpu.lock numactl --cpunodebind=6 --preferred=6 $HOME/.juliaup/bin/julia -t 8 --project=../p10 run_gas.jl /zpool/nvme/data/tabel_scratch/deepzoom/p16/prep25 $D 0 $TAG > $D/$TAG.out 2>&1
echo "===== EXIT $? =====" >> $D/$TAG.out
