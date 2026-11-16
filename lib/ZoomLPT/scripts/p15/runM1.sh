#!/bin/bash
# P15 part 1: the movie run: z = 200 -> 12 from the P14 prep (P13c layout, new table, dynamic frame), NDYN = 2 (finest cell 0.122 kpc/h as P14 B1), zoom-movie tap every step.
export JULIA_CUDA_HARD_MEMORY_LIMIT=44GiB P14_FRAME=dyn P14_CKPT_EVERY=100 FFTW_NUM_THREADS=1 P13C_NDYN=2 P15_MOVIE_DLNA=0 P15_ZOUT=30,25,20,18,17,16,15,14,13,12
D=/zpool/nvme/data/tabel_scratch/deepzoom/p15/m1; cd $(dirname $0)
nvidia-smi --query-compute-apps=pid --format=csv,noheader | grep -q . && { echo "GPU busy"; exit 1; }
P15_MOVIE=$D/movie $HOME/.juliaup/bin/julia -t 8 --project=../p10 run15.jl $D 0 run > $D/run.out 2>&1
echo M1_DONE > $D/M1.done
