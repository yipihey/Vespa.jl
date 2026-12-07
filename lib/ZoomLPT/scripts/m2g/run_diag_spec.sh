#!/bin/bash
# usage: run_diag_spec.sh <tag> <args of diag_pad_spec.jl>; log diag_pad/logs/spec_<tag>.log
M=/zpool/nvme/data/tabel_scratch/music_gpu_port; TAG=$1; shift; LOG=$M/diag_pad/logs/spec_$TAG.log; [ -e $LOG ] && { echo "log exists"; exit 1; }
cd /home/tabel/Projects/Vespa.jl-m2g/lib/ZoomLPT/scripts/m2g
numactl --cpunodebind=1-4 --membind=1-4 /home/tabel/.juliaup/bin/julia -t 16 --project=../p10 diag_pad_spec.jl "$@" > $LOG 2>&1
echo "===== EXIT $? =====" >> $LOG
