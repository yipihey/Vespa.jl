#!/bin/bash
# P14 part B (AMENDMENT 2): primary run B1' = restart from the P13c z = 15 checkpoint, NDYN = 2, dynamic frame, step rule rhoh; then B2' (NDYN = 1).
export JULIA_CUDA_HARD_MEMORY_LIMIT=44GiB P14_FRAME=dyn P14_CKPT_EVERY=100 P14_STEPRULE=rhoh
D=/zpool/nvme/data/tabel_scratch/deepzoom; cd $(dirname $0)
J="julia -t 8 --project=../p10 run14.jl"
nvidia-smi --query-compute-apps=pid --format=csv,noheader | grep -q . && { echo "GPU busy"; exit 1; }
P13C_NDYN=2 P13C_RESTART=$D/p13c/prep/run1/ckpt_latest.h5 $J $D/p14/prep 0 runB1r > $D/p14/runB1r.out 2>&1
echo B1r_DONE > $D/p14/B1r.done
if [ "$P14_SKIP_B2" != "1" ]; then
P13C_NDYN=1 P13C_RESTART=$D/p13c/prep/run_ndyn1/ckpt_latest.h5 $J $D/p14/prep 0 runB2r > $D/p14/runB2r.out 2>&1
echo B2r_DONE > $D/p14/B2r.done
fi
