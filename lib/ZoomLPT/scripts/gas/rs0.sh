#!/bin/bash
D=/zpool/nvme/data/tabel_scratch/deepzoom/gas/deep; cd $(dirname $0)
env GAS_NDYN=3 GAS_JEANS=16 GAS_REGRID=2 GAS_FINALSNAP=1 GAS_SNAPNH= JULIA_CUDA_HARD_MEMORY_LIMIT=43GiB GAS_RESTART=$D/rsA/ckpt_s20.jls RUN_TAG=rs0 numactl --cpunodebind=6 --preferred=6 $HOME/.juliaup/bin/julia -t 8 --project=../p10 run_gas.jl /zpool/nvme/data/tabel_scratch/deepzoom/p16/prep25 $D 20 rs0 > $D/rs0.out 2>&1
$HOME/.juliaup/bin/julia --project=../p10 compare_ckpt.jl $D/rsA/ckpt_s20.jls $D/rs0/ckpt.jls > $D/rs0_compare.out 2>&1
echo "===== EXIT $? ====="
