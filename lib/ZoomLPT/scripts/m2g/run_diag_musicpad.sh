#!/bin/bash
# pending MUSIC pad70-vs-pad101 comparison (diag_cmp_music_pad_fast.jl), detached; log diag_pad/logs/music_pad70_101_c.log
M=/zpool/nvme/data/tabel_scratch/music_gpu_port; LOG=$M/diag_pad/logs/music_pad70_101_c.log; [ -e $LOG ] && { echo "log exists"; exit 1; }
cd /home/tabel/Projects/Vespa.jl-m2g
numactl --cpunodebind=2-3 --membind=2-3 /home/tabel/.juliaup/bin/julia -t 16 --project=lib/ZoomLPT/scripts/p10 lib/ZoomLPT/scripts/m2g/diag_cmp_music_pad_fast.jl $M/l26/ref26pad101/dump $M/l26/ref26pad70/dump /zpool/nvme/data/tabel_scratch/deepzoom/gas/maskic/l27/ics.h5 $M/l26/noise/dump 19 26 > $LOG 2>&1
echo "===== EXIT $? =====" >> $LOG
