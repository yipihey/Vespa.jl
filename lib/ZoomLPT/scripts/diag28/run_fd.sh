#!/bin/bash
# run_fd.sh <tag> <prep dir>
export JULIA_CUDA_HARD_MEMORY_LIMIT=44GiB FFTW_NUM_THREADS=1 OPENBLAS_NUM_THREADS=4 P18_LSTAT_MAX=6 FD_STRIDE=${FD_STRIDE:-1}
cd $(dirname $0)
flock /zpool/nvme/data/tabel_scratch/deepzoom/../gpu.lock numactl --cpunodebind=6 --interleave=all $HOME/.juliaup/bin/julia -t 16 --project=../p10 force_decomp.jl $2 /zpool/nvme/data/tabel_scratch/deepzoom/diag28/f/fd_$1.csv > /zpool/nvme/data/tabel_scratch/deepzoom/diag28/f/fd_$1.out 2>&1
echo "EXIT $?" > /zpool/nvme/data/tabel_scratch/deepzoom/diag28/f/fd_$1.done
