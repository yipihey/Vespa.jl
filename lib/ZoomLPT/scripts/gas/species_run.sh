#!/bin/bash
# usage: species_run.sh TAG [ENV=val ...]   species-resolved gas run, z = 200 -> GAS_ZSTOP (default 20), level 25 (NDYN 3); GPU under the shared lock.
TAG=$1; shift
D=/zpool/nvme/data/tabel_scratch/deepzoom/gas/species/runs; mkdir -p $D; cd $(dirname $0)
env GAS_NDYN=${GAS_NDYN:-3} GAS_ZSTOP=${GAS_ZSTOP:-20} JULIA_CUDA_HARD_MEMORY_LIMIT=${GAS_MEMLIM:-43GiB} "$@" flock /zpool/nvme/data/tabel_scratch/gpu.lock numactl --cpunodebind=0-3 $HOME/.juliaup/bin/julia -t 8 --project=../p10 run_gas.jl /zpool/nvme/data/tabel_scratch/deepzoom/p16/prep25 $D 0 $TAG > $D/$TAG.out 2>&1
