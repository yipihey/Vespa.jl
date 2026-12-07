#!/bin/bash
# usage: run_diag_pad_stages.sh <padding>   (noise dir l27/rad/np<P>); out diag_pad/p<P>; log diag_pad/logs/stages_p<P>.log (EXIT sentinel)
M=/zpool/nvme/data/tabel_scratch/music_gpu_port; P=$1; O=$M/diag_pad/p$P; N=$M/l27/rad/np$P; LOG=$M/diag_pad/logs/stages_p$P.log
[ -e $LOG ] && { echo "log exists"; exit 1; }
mkdir -p $O; cd /home/tabel/Projects/Vespa.jl-m2g
export OPENBLAS_NUM_THREADS=4 JULIA_NUM_THREADS=8 DEEPDISP_CONV_GIB=34 M2G_MIXED=1 M2G_RAD=1 M2G_COVERED=fine M2G_ONLYG=1
flock $M/../gpu.lock numactl --cpunodebind=6 --preferred=6 /home/tabel/.juliaup/bin/julia -t 8 --project=lib/ZoomLPT/scripts/p10 lib/ZoomLPT/scripts/m2g/diag_pad_stages.jl $N 36 $O > $LOG 2>&1
echo "===== EXIT $? =====" >> $LOG
