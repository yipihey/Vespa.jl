#!/bin/bash
# P17 fast prep, CPU stage: the two MUSIC2-deep-fast density_only runs of the level-27 layout (one MUSIC at a time, 16 threads).
D=/zpool/nvme/data/tabel_scratch/deepzoom/p17; W=$D/prep_fast; mkdir -p $W; cd $(dirname $0)
export P16_LEVEL=27 P13_ZEND=15 P13_RF_KPC=32.8247 P13_NTIERS=7 P13_RT_RL=33 P14_ZRUN=14 P14_ZLAW=8 FFTW_NUM_THREADS=1 OMP_NUM_THREADS=16 JULIA_CUDA_HARD_MEMORY_LIMIT=2GiB IC_FAST=1
pgrep -u tabel -x 'MUSIC|music_capi|class' > /dev/null && { echo "a MUSIC/class job is running"; exit 1; }
P13_STAGE=music /usr/bin/time -v $HOME/.juliaup/bin/julia -t 16 --project=../p10 prepare17.jl $W $D/prep_target.toml > $W/stage_music.out 2>&1 && grep -q "stage music done" $W/driver.log && echo MUSIC_DONE > $W/music.done
