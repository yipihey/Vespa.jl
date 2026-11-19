#!/bin/bash
# run_fd2.sh <tag> <prep dir>   (FD_SEQ env = comma list of self|total|shell[:nolat][:lm0][:tN])
export JULIA_CUDA_HARD_MEMORY_LIMIT=44GiB FFTW_NUM_THREADS=1 OPENBLAS_NUM_THREADS=4 P18_LSTAT_MAX=6 FD_STRIDE=${FD_STRIDE:-1}
O=/zpool/nvme/data/tabel_scratch/deepzoom/diag28/f
cd $(dirname $0)
flock /zpool/nvme/data/tabel_scratch/gpu.lock numactl --cpunodebind=6 --interleave=all $HOME/.juliaup/bin/julia -t 16 --project=../p10 force_decomp2.jl $2 $O/fd2_$1.csv > $O/fd2_$1.out 2>&1
echo "EXIT $?" > $O/fd2_$1.done
