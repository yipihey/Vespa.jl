#!/bin/bash
# P15 part 2: the larger-R_f (4.68 R_L) run, z = 200 -> 10, dynamic frame, NDYN = 1 (finest cell 0.244 kpc/h), zoom movie z = 200 -> 10, snapshots z = 30, 20, 15, 12, 11, 10.
#   runP2.sh [NDYN=1] [TAG=runN1]
export JULIA_CUDA_HARD_MEMORY_LIMIT=44GiB P14_FRAME=dyn P14_CKPT_EVERY=100 FFTW_NUM_THREADS=1 P15_MOVIE_DLNA=0 P15_ZOUT=30,20,15,12,11,10
D=/zpool/nvme/data/tabel_scratch/deepzoom/p15; cd $(dirname $0)
ND=${1:-1}; TAG=${2:-runN1}
nvidia-smi --query-compute-apps=pid --format=csv,noheader | grep -q . && { echo "GPU busy"; exit 1; }
P13C_NDYN=$ND P15_MOVIE=${P15_MOVIE_DIR-$D/movie2_ndyn$ND} $HOME/.juliaup/bin/julia -t 8 --project=../p10 run15.jl $D/prep 0 $TAG > $D/prep/$TAG.out 2>&1
echo DONE > $D/prep/$TAG.done
