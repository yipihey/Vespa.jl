#!/bin/bash
# usage: restart_test.sh  -- resume == continuous test on the real two-fluid driver (NDYN 3, 40 steps from z = 200; ckpt at step 20).  Run under flock.
D=/zpool/nvme/data/tabel_scratch/deepzoom/gas/deep; cd $(dirname $0)
COM="env GAS_NDYN=3 GAS_JEANS=16 GAS_REGRID=2 GAS_FINALSNAP=1 GAS_SNAPNH= JULIA_CUDA_HARD_MEMORY_LIMIT=43GiB"
$COM GAS_CKPT_STEP=20 RUN_TAG=rsA numactl --cpunodebind=6 --preferred=6 $HOME/.juliaup/bin/julia -t 8 --project=../p10 run_gas.jl /zpool/nvme/data/tabel_scratch/deepzoom/p16/prep25 $D 40 rsA > $D/rsA.out 2>&1
$COM GAS_RESTART=$D/rsA/ckpt_s20.jls RUN_TAG=rsB numactl --cpunodebind=6 --preferred=6 $HOME/.juliaup/bin/julia -t 8 --project=../p10 run_gas.jl /zpool/nvme/data/tabel_scratch/deepzoom/p16/prep25 $D 40 rsB > $D/rsB.out 2>&1
$HOME/.juliaup/bin/julia --project=../p10 compare_ckpt.jl $D/rsA/ckpt.jls $D/rsB/ckpt.jls > $D/rs_compare.out 2>&1
echo "===== EXIT $? ====="
