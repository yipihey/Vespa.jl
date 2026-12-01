#!/bin/bash
# ic-l29: ics_cpu.jl on the GPU (stream vs mem generator, CUDA Float32 chains), one lock slot.  usage: ics_gpu.sh LEV MUSIC_WD OUTDIR [mask]
LEV=$1; W=$2; O=$3; export P17_MASK=${4:-/zpool/nvme/data/tabel_scratch/deepzoom/gas/mask/c5b_lag3_cells.h5}; mkdir -p $O; cd $(dirname $0)
export ICS_BACKEND=cuda ICS_FFTW_THREADS=1 FFTW_NUM_THREADS=1 OPENBLAS_NUM_THREADS=2 JULIA_CUDA_HARD_MEMORY_LIMIT=${GATE_GIB:-40}GiB
flock /zpool/nvme/data/tabel_scratch/gpu.lock bash -c "numactl --cpunodebind=6 --preferred=6 \$HOME/.juliaup/bin/julia -t 8 --project=../p10 ics_cpu.jl both $W $LEV $O > $O/both.out 2>&1; echo \"===== EXIT \$? =====\" >> $O/both.out"
