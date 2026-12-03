#!/bin/bash
# chemfix_v14_dump.sh -- dump the 12 snapshots of the section-20 history (L28e 1e3-1e5, L28g 3e5-3e6, L28h 5e6-3e7, L28i 1e8-1e9) with chemfix_v14_dump.jl, one at a time, NUMA 2-3, 8 threads.
D=/zpool/nvme/data/tabel_scratch/deepzoom/gas/deep/n3/chemfix; V=$D/v14/dump; cd $(dirname $0)
for s in L28e/L28e/snap_nH1e+03_z22.0931 L28e/L28e/snap_nH1e+04_z22.0626 L28e/L28e/snap_nH1e+05_z22.0299 L28g/L28g/snap_nH3e+05_z21.9925 L28g/L28g/snap_nH1e+06_z21.9630 L28g/L28g/snap_nH3e+06_z21.9035 \
         L28h/L28h/snap_nH5e+06_z21.8695 L28h/L28h/snap_nH1e+07_z21.8392 L28h/L28h/snap_nH3e+07_z21.8173 L28i/L28i/snap_nH1e+08_z21.7905 L28i/L28i/snap_nH3e+08_z21.7876 L28i/L28i/snap_nH1e+09_z21.7745; do
  n=$(basename $s | sed 's/snap_nH\([^_]*\)_.*/\1/'); [ -s $V/nH$n.h5 ] && continue
  numactl --physcpubind=16-31 --membind=2,3 julia -t 8 --project=/zpool/nvme/data/tabel_scratch/chem_unified/env_gas_l29 chemfix_v14_dump.jl $D/$s.jls $V/nH$n.h5 || echo FAIL $s
done
echo "===== EXIT $? ====="
