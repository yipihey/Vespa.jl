#!/bin/bash
# ic-l29: the MUSIC stage only (CPU, PANPHASIA noise dump, not external) of the mask hybrid at level LEV, for scripts/mask/ics_cpu.jl.  usage: music_stage.sh LEV WORKDIR [mask cells.h5]
LEV=${1:?level}; W=${2:?workdir}; export P17_MASK=${3:-/zpool/nvme/data/tabel_scratch/deepzoom/gas/mask/c5b_lag3_cells.h5}; export P17_MASK_DIL=${P17_MASK_DIL:-2} P17_MASK_BUF=${P17_MASK_BUF:-auto}
TGT=/zpool/nvme/data/tabel_scratch/deepzoom/gas/deep/n1/target.toml; mkdir -p $W; cd $(dirname $0)/../p17
MN=${P17_MUSIC_NODES:-$(./pick_nodes.py 4 6)}
export P17_NOISE_GEN=music P13_LEVELMIN=9 P16_LEVEL=$LEV P13_ZEND=10 P13_RF_KPC=150 P13_NTIERS=6 P13_RT_RL=16.5 P14_ZRUN=10 P14_ZLAW=8 FFTW_NUM_THREADS=1 OMP_NUM_THREADS=16 IC_FAST=1 P17_MUSIC_COMBINED=1 P13_STAGE=music P17_MUSIC_THREADS=${P17_MUSIC_THREADS:-32}
JULIA_CUDA_HARD_MEMORY_LIMIT=2GiB numactl --cpunodebind=$MN --membind=$MN $HOME/.juliaup/bin/julia -t 16 --project=../p10 prepare17.jl $W $TGT > $W/stage_music.out 2>&1
echo "===== EXIT $? =====" >> $W/stage_music.out
