#!/bin/bash
# P15 part 2, CPU stage: the two MUSIC runs of the larger-R_f layout (inside / outside), cached for the GPU stage (prep15_gpu.sh).
D=/zpool/nvme/data/tabel_scratch/deepzoom/p15; cd $(dirname $0)
export P13_ZEND=15 P13_RF_KPC=59.08 P13_NTIERS=5 P13_RT_RL=33 P14_ZRUN=10 P14_ZLAW=8 FFTW_NUM_THREADS=1 OMP_NUM_THREADS=16 JULIA_CUDA_HARD_MEMORY_LIMIT=2GiB
pgrep -u tabel -x 'MUSIC|music_capi|class' > /dev/null && { echo "a MUSIC/class job is running"; exit 1; }
P13_STAGE=music $HOME/.juliaup/bin/julia -t 16 --project=../p10 prepare15.jl $D/prep $D/prep_target.toml > $D/prep/stage_music.out 2>&1
echo MUSIC_DONE > $D/prep/music.done
