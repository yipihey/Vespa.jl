#!/bin/bash
# P15 part 2, GPU stage: DeepDisp (inside/outside), r_tau, hard-rule checks, nested table (valid to z = 10), particles; reuses the cached MUSIC runs.
D=/zpool/nvme/data/tabel_scratch/deepzoom/p15; cd $(dirname $0)
export P13_ZEND=15 P13_RF_KPC=59.08 P13_NTIERS=5 P13_RT_RL=33 P14_ZRUN=10 P14_ZLAW=8 FFTW_NUM_THREADS=1 OMP_NUM_THREADS=16 JULIA_CUDA_HARD_MEMORY_LIMIT=20GiB P13_STAGE=all
nvidia-smi --query-compute-apps=pid --format=csv,noheader | grep -q . && { echo "GPU busy"; exit 1; }
$HOME/.juliaup/bin/julia -t 16 --project=../p10 prepare15.jl $D/prep $D/prep_target.toml > $D/prep/stage_gpu.out 2>&1
echo PREP_DONE > $D/prep/prep.done
