#!/bin/bash
# P17, CPU stage: the two MUSIC runs (inside / outside) of the level-27, R_f = 2.6 R_L (32.8247 kpc/h), J = 7 layout (NB 192, h_top 7.8125 kpc/h as P16), cached for prep17_gpu.sh.
# One MUSIC at a time, 16 threads; the done-marker only on success.  Uses ../p16/prepare16.jl (P16_LEVEL selects the particle level).
D=/zpool/nvme/data/tabel_scratch/deepzoom/p17; cd $(dirname $0)/../p16; mkdir -p $D/prep
export P16_LEVEL=27 P13_ZEND=15 P13_RF_KPC=32.8247 P13_NTIERS=7 P13_RT_RL=33 P14_ZRUN=14 P14_ZLAW=8 FFTW_NUM_THREADS=1 OMP_NUM_THREADS=16 JULIA_CUDA_HARD_MEMORY_LIMIT=2GiB
pgrep -u tabel -x 'MUSIC|music_capi|class' > /dev/null && { echo "a MUSIC/class job is running"; exit 1; }
P13_STAGE=music /usr/bin/time -v $HOME/.juliaup/bin/julia -t 16 --project=../p10 prepare16.jl $D/prep $D/prep_target.toml > $D/prep/stage_music.out 2>&1 && grep -q "stage music done" $D/prep/driver.log && echo MUSIC_DONE > $D/prep/music.done
