#!/bin/bash
F=/zpool/nvme/data/tabel_scratch/deepzoom/gas/deep/n3/chemfix/v16_L29
while kill -0 935124 2>/dev/null; do sleep 20; done
cd ~/Projects/Vespa.jl-l29gs/lib/ZoomLPT/scripts/p10
DM_RX=100 nice -n 10 numactl --cpunodebind=2 --preferred=2 julia -t 8 --project=. $F/conv_dm/dmcheck_extract_fix.jl $F/conv_dm/data \
 $F/L29p1/L29p1/snap_nH1e+03_z21.3515.jls
echo "===== EXIT $? ====="
