#!/bin/bash
# P16, GPU stage: DeepDisp (inside/outside), r_tau, hard-rule checks, nested table (valid to z = 14), particles; reuses the cached MUSIC runs.
D=/zpool/nvme/data/tabel_scratch/deepzoom/p16; cd $(dirname $0)
export P16_LEVEL=26 P13_ZEND=15 P13_RF_KPC=32.8247 P13_NTIERS=6 P13_RT_RL=33 P14_ZRUN=14 P14_ZLAW=8 FFTW_NUM_THREADS=1 OMP_NUM_THREADS=16 JULIA_CUDA_HARD_MEMORY_LIMIT=20GiB P13_STAGE=all
nvidia-smi --query-compute-apps=pid --format=csv,noheader | grep -q . && { echo "GPU busy"; exit 1; }
numactl --cpunodebind=6 --preferred=6 $HOME/.juliaup/bin/julia -t 16 --project=../p10 prepare16.jl $D/prep $D/prep_target.toml > $D/prep/stage_gpu.out 2>&1 && grep -q "PREP DONE" $D/prep/driver.log && \
  echo PREP_DONE > $D/prep/prep.done
