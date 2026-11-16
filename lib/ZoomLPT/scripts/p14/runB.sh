#!/bin/bash
# P14 part B: continue the P13c run from its z = 15 checkpoints to z = 10 with the new table (valid to z = 9.98) and the dynamic frame (:gathered).
#   B1: NDYN = 2 (finest cell 0.122 kpc/h) from p13c/prep/run1/ckpt_latest.h5 ;  B2: NDYN = 1 (0.244 kpc/h) from p13c/prep/run_ndyn1/ckpt_latest.h5
export JULIA_CUDA_HARD_MEMORY_LIMIT=44GiB P14_FRAME=dyn P14_CKPT_EVERY=100
D=/zpool/nvme/data/tabel_scratch/deepzoom; cd $(dirname $0)
J="julia -t 8 --project=../p10 run14.jl"
nvidia-smi --query-compute-apps=pid --format=csv,noheader | grep -q . && { echo "GPU busy"; exit 1; }
P13C_NDYN=2 P13C_RESTART=$D/p13c/prep/run1/ckpt_latest.h5 $J $D/p14/prep 0 runB1 > $D/p14/runB1.out 2>&1
echo B1_DONE > $D/p14/B1.done
if [ "$P14_SKIP_B2" != "1" ]; then
P13C_NDYN=1 P13C_RESTART=$D/p13c/prep/run_ndyn1/ckpt_latest.h5 $J $D/p14/prep 0 runB2 > $D/p14/runB2.out 2>&1
echo B2_DONE > $D/p14/B2.done
fi
