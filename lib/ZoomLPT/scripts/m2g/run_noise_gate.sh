#!/bin/bash
# usage: run_noise_gate.sh <tag> <lmin> <lmax> <Float32|Float64>
L=/zpool/nvme/data/tabel_scratch/music_gpu_port/logs
[ -e $L/p6_noise_$1.log ] && { echo exists; exit 2; }
cd ~/Projects/Vespa.jl-m2g/lib/ZoomLPT/scripts/m2g
export OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4
flock /zpool/nvme/data/tabel_scratch/gpu.lock numactl --cpunodebind=6 --preferred=6 ~/.juliaup/bin/julia -t 8 --project=../p10 gate_noise.jl /zpool/nvme/data/tabel_scratch/music_gpu_port/l27/noise26/dump $2 $3 $4 > $L/p6_noise_$1.log 2>&1
echo "===== EXIT $? =====" >> $L/p6_noise_$1.log
