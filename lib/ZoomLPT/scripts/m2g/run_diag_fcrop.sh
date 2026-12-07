#!/bin/bash
# usage: run_diag_fdiff.sh  -> MG response (geometry of padding 70) to f_70 - crop(f_124); out diag_pad/fcrop_p70_m124; log diag_pad/logs/fcrop2.log
M=/zpool/nvme/data/tabel_scratch/music_gpu_port; O=$M/diag_pad/fcrop_p70_m124; LOG=$M/diag_pad/logs/fcrop2.log
[ -e $LOG ] && { echo "log exists"; exit 1; }
mkdir -p $O; cd /home/tabel/Projects/Vespa.jl-m2g
export DIAG_SRC=$M/diag_pad/src DIAG_CROP=1 OPENBLAS_NUM_THREADS=4 JULIA_NUM_THREADS=8 DEEPDISP_CONV_GIB=34 M2G_MIXED=1 M2G_RAD=1 M2G_COVERED=fine M2G_ONLYG=1
flock $M/../gpu.lock numactl --cpunodebind=6 --preferred=6 /home/tabel/.juliaup/bin/julia -t 8 --project=lib/ZoomLPT/scripts/p10 lib/ZoomLPT/scripts/m2g/diag_pad_fdiff.jl $M/l27/rad/np70 36 $O $M/diag_pad/p124/stages $M/l27/rad/np124 $M/diag_pad/p70/stages > $LOG 2>&1
echo "===== EXIT $? =====" >> $LOG
