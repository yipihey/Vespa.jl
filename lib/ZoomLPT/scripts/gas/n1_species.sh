#!/bin/bash
W=/zpool/nvme/data/tabel_scratch/deepzoom/gas; cd $(dirname $0)/../species
SPEC_NOVAL=1 JULIA_CUDA_HARD_MEMORY_LIMIT=36GiB RUN_TAG=n1species numactl --cpunodebind=6 --preferred=6 $HOME/.juliaup/bin/julia -t 8 --project=../p10 species_ics.jl $W/n1prep24 $W/n1prep24/music_noise $W/species/L24n1
echo "===== EXIT $? ====="
