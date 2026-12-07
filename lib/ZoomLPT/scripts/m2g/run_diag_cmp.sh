#!/bin/bash
# usage: run_diag_cmp.sh <tag> <args of diag_pad_cmp.jl>   (CPU nodes 1-4, 32 threads); log diag_pad/logs/cmp_<tag>.log
M=/zpool/nvme/data/tabel_scratch/music_gpu_port; TAG=$1; shift; LOG=$M/diag_pad/logs/cmp_$TAG.log; [ -e $LOG ] && { echo "log exists"; exit 1; }
cd /home/tabel/Projects/Vespa.jl-m2g/lib/ZoomLPT/scripts/m2g; export OPENBLAS_NUM_THREADS=4
numactl --cpunodebind=1-4 --membind=1-4 /home/tabel/.juliaup/bin/julia -t 32 --project=../p10 diag_pad_cmp.jl "$@" > $LOG 2>&1
echo "===== EXIT $? =====" >> $LOG
