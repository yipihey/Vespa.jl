#!/bin/bash
# P14 part A validation, fixed time steps (dlna = 0.02, so the four runs are compared at the same a): 70 steps to a = 0.0368 (z = 26.2)
export JULIA_CUDA_HARD_MEMORY_LIMIT=44GiB P14_DUMP=1 P13C_DLNA_MIN=0.02 P13C_DLNA_MAX=0.02
D=/zpool/nvme/data/tabel_scratch/deepzoom; S=$(dirname $0); cd $S
J="julia -t 8 --project=../p10 run14.jl"
nvidia-smi --query-compute-apps=pid --format=csv,noheader | grep -q . && { echo "GPU busy"; exit 1; }
P14_FRAME=table $J $D/p13c/prep 70 ../../../../../../../zpool/nvme/data/tabel_scratch/deepzoom/p14/fx_a > $D/p14/fx_a.out 2>&1
P14_FRAME=table $J $D/p14/prep 70 fx_b > $D/p14/fx_b.out 2>&1
P14_FRAME=dyn $J $D/p14/prep 70 fx_c > $D/p14/fx_c.out 2>&1
P14_FRAME=dynl1 $J $D/p14/prep 70 fx_d > $D/p14/fx_d.out 2>&1
echo DONE > $D/p14/chain2.done
