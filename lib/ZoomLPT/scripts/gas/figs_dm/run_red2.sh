#!/bin/bash
cd /zpool/nvme/data/tabel_scratch/deepzoom/gas/deep/n3/chemfix/v16_L29/figs_dm/scripts
while ! grep -q "EXIT" red1.log; do sleep 20; done
PY=/home/tabel/.local/share/anaconda3/bin/python3
for r in L29p1 L29q20 L29q15; do for t in 1e+04 1e+05; do
 OMP_NUM_THREADS=2 nice -n 10 numactl --cpunodebind=2 --preferred=2 $PY reduce.py $r $t
done; done
while ! grep -q "EXIT" ext4.log; do sleep 20; done
OMP_NUM_THREADS=2 nice -n 10 numactl --cpunodebind=2 --preferred=2 $PY reduce.py L29p1 1e+03
echo "===== EXIT $? ====="
