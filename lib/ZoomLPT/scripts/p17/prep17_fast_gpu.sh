#!/bin/bash
# P17 fast prep, GPU stage (reuses the MUSIC runs of prep17_fast_music.sh): device DeepDisp, r_tau, rules, table, particles.
D=/zpool/nvme/data/tabel_scratch/deepzoom/p17; W=$D/prep_fast; cd $(dirname $0)
export P16_LEVEL=27 P13_ZEND=15 P13_RF_KPC=32.8247 P13_NTIERS=7 P13_RT_RL=33 P14_ZRUN=14 P14_ZLAW=8 FFTW_NUM_THREADS=1 OMP_NUM_THREADS=16 JULIA_CUDA_HARD_MEMORY_LIMIT=${P17_PREP_GIB:-44}GiB P13_STAGE=all IC_FAST=1
nvidia-smi --query-compute-apps=pid --format=csv,noheader | grep -q . && { echo "GPU busy"; exit 1; }
numactl --cpunodebind=6 --preferred=6 /usr/bin/time -v $HOME/.juliaup/bin/julia -t 16 --project=../p10 prepare17.jl $W $D/prep_target.toml > $W/stage_gpu.out 2>&1 && grep -q "PREP DONE" $W/driver.log && echo PREP_DONE > $W/prep.done
