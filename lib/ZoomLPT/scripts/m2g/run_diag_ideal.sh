#!/bin/bash
# usage: run_diag_ideal.sh <ref padding> <level>  -> diag_pad/ideal_p<P>_L<level>, log diag_pad/logs/ideal_p<P>_L<l>.log
M=/zpool/nvme/data/tabel_scratch/music_gpu_port; P=$1; LV=$2; O=$M/diag_pad/ideal_p${P}_L$LV; LOG=$M/diag_pad/logs/ideal_p${P}_L$LV.log
[ -e $LOG ] && { echo "log exists"; exit 1; }
mkdir -p $O; cd /home/tabel/Projects/Vespa.jl-m2g
export OPENBLAS_NUM_THREADS=4 JULIA_NUM_THREADS=8
flock $M/../gpu.lock numactl --cpunodebind=6 --preferred=6 /home/tabel/.juliaup/bin/julia -t 8 --project=lib/ZoomLPT/scripts/p10 lib/ZoomLPT/scripts/m2g/diag_ideal_L10.jl $M/l27/rad/np$P 30 $O $LV > $LOG 2>&1
echo "===== EXIT $? =====" >> $LOG
