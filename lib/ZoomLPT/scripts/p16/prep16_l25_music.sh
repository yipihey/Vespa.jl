#!/bin/bash
# P16 level-25 companion, CPU stage: the two MUSIC runs (inside / outside) of the level-25, R_f = 2.6 R_L (32.8247 kpc/h), J = 5 layout (same NB = 192, h_top = 7.8125 kpc/h as level 26). One MUSIC at a time, 16 threads.
D=/zpool/nvme/data/tabel_scratch/deepzoom/p16; cd $(dirname $0); mkdir -p $D/prep25
export P16_LEVEL=25 P13_ZEND=15 P13_RF_KPC=32.8247 P13_NTIERS=5 P13_RT_RL=33 P14_ZRUN=14 P14_ZLAW=8 FFTW_NUM_THREADS=1 OMP_NUM_THREADS=16 JULIA_CUDA_HARD_MEMORY_LIMIT=2GiB
pgrep -u tabel -x 'MUSIC|music_capi|class' > /dev/null && { echo "a MUSIC/class job is running"; exit 1; }
P13_STAGE=music $HOME/.juliaup/bin/julia -t 16 --project=../p10 prepare16.jl $D/prep25 $D/prep_target.toml > $D/prep25/stage_music.out 2>&1 && grep -q "stage music done" $D/prep25/driver.log && echo MUSIC_DONE > $D/prep25/music.done
