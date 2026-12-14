#!/bin/bash
cd /zpool/nvme/data/tabel_scratch/deepzoom/gas/deep/n3/chemfix/v16_L29/figs_dm/scripts
for r in L29p1 L29q20 L29q15; do for t in 1e+06 1e+08 1e+09 1e+10; do
 OMP_NUM_THREADS=2 nice -n 10 numactl --cpunodebind=2 --preferred=2 /home/tabel/.local/share/anaconda3/bin/python3 reduce.py $r $t
done; done 2>&1 | grep -v "EXIT 0"
echo "===== EXIT $? ====="
