#!/bin/bash
# IC-fast 2 validation at level 26: the round-2 fast GPU stage on P16's MUSIC delta (as prep17_l26val.sh, round 1) -> compare with icfast/l26fast (round 1) and p16/prep.
D=/zpool/nvme/data/tabel_scratch/icfast/l26fast2; P=/zpool/nvme/data/tabel_scratch/deepzoom/p16; mkdir -p $D; cd $(dirname $0)
export P16_LEVEL=26 P13_ZEND=15 P13_RF_KPC=32.8247 P13_NTIERS=6 P13_RT_RL=33 P14_ZRUN=14 P14_ZLAW=8 FFTW_NUM_THREADS=1 OMP_NUM_THREADS=16 JULIA_CUDA_HARD_MEMORY_LIMIT=44GiB P13_STAGE=all
export IC_FAST=1 P17_CACHE=${P17_CACHE:-0} P17_INSIDE_MUSIC=$P/prep/music_inside P17_OUTSIDE_MUSIC=$P/prep/music_outside
nvidia-smi --query-compute-apps=pid --format=csv,noheader | grep -q . && { echo "GPU busy"; exit 1; }
numactl --cpunodebind=6 --preferred=6 /usr/bin/time -v $HOME/.juliaup/bin/julia -t 16 --project=../p10 prepare17.jl $D $P/prep_target.toml > $D/stage_gpu.out 2>&1; echo "===== EXIT $? =====" >> $D/stage_gpu.out
