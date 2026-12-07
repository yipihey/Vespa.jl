#!/bin/bash
# usage: run_sp.sh <tag> <noise dir> <full|mask> <H> <lsp>   -> sparse/<tag>/xv, logs/<tag>.log
M=/zpool/nvme/data/tabel_scratch/music_gpu_port; S=$M/sparse; TAG=$1
L=$S/logs/$TAG.log; [ -e $L ] && { echo "log exists"; exit 1; }
cd /home/tabel/Projects/Vespa.jl-m2g
export JULIA_CUDA_HARD_MEMORY_LIMIT=38654705664 OPENBLAS_NUM_THREADS=4 JULIA_NUM_THREADS=8 DEEPDISP_CONV_GIB=${DEEPDISP_CONV_GIB:-34} M2G_MIXED=${M2G_MIXED:-1}
flock $M/../gpu.lock numactl --cpunodebind=6 --preferred=6 /home/tabel/.juliaup/bin/julia -t 8 --project=lib/ZoomLPT/scripts/p10 lib/ZoomLPT/scripts/m2g/sp_ic.jl $2 $S/$TAG $3 $4 $5 > $L 2>&1
echo "===== EXIT $? =====" >> $L
