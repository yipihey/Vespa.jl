#!/bin/bash
F=/zpool/nvme/data/tabel_scratch/deepzoom/gas/deep/n3/chemfix/v16_L29
cd ~/Projects/Vespa.jl-l29gs/lib/ZoomLPT/scripts/p10
DM_RX=100 nice -n 10 numactl --cpunodebind=2 --preferred=2 julia -t 8 --project=. $F/conv_dm/dmcheck_extract_fix.jl $F/conv_dm/data \
 $F/L29p1/L29p1/snap_nH1e+04_z20.8880.jls $F/L29q20/L29q20/snap_nH1e+04_z20.8880.jls $F/L29q15/L29q15/snap_nH1e+04_z20.8878.jls \
 $F/L29p1/L29p1/snap_nH1e+05_z20.8343.jls $F/L29q20/L29q20/snap_nH1e+05_z20.8349.jls $F/L29q15/L29q15/snap_nH1e+05_z20.8211.jls
echo "===== EXIT $? ====="
