#!/bin/bash
# P14 part A validation chain (one GPU job at a time): (a) P13c table + table frame, (b) new table + table frame (+ mesh decomposition), (c) new table + dynamic frame :gathered, (d) new table + :l1,
# then the late-stage cost test (20 steps restarted from the P13c z = 15 checkpoint).
export JULIA_CUDA_HARD_MEMORY_LIMIT=44GiB P14_DUMP=1
D=/zpool/nvme/data/tabel_scratch/deepzoom; S=$(dirname $0); cd $S
J="julia -t 8 --project=../p10 run14.jl"
nvidia-smi --query-compute-apps=pid --format=csv,noheader | grep -q . && { echo "GPU busy"; exit 1; }
P14_FRAME=table $J $D/p13c/prep 100 ../../../../../../../zpool/nvme/data/tabel_scratch/deepzoom/p14/val_a > $D/p14/val_a.out 2>&1
P13C_DECOMP=1 P14_FRAME=table $J $D/p14/prep 100 val_b > $D/p14/val_b.out 2>&1
P14_FRAME=dyn $J $D/p14/prep 100 val_c > $D/p14/val_c.out 2>&1
P14_FRAME=dynl1 $J $D/p14/prep 100 val_d > $D/p14/val_d.out 2>&1
P14_DUMP=0 P14_FRAME=table P13C_RESTART=$D/p13c/prep/run1/ckpt_latest.h5 $J $D/p14/prep 20 cost_late > $D/p14/cost_late.out 2>&1
echo CHAIN_DONE > $D/p14/chain.done
