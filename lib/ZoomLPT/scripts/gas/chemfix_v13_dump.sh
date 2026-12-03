#!/bin/bash
# chemfix_v13_dump.sh -- flatten the six L28h/L28i snapshots (nH 5e6..1e9) to HDF5 with chemfix_dump.jl (Float64 positions), one at a time, NUMA 2-3.
D=/zpool/nvme/data/tabel_scratch/deepzoom/gas/deep/n3/chemfix; V=$D/v13/dump; cd $(dirname $0)
for s in L28h/L28h/snap_nH5e+06_z21.8695 L28h/L28h/snap_nH1e+07_z21.8392 L28h/L28h/snap_nH3e+07_z21.8173 L28i/L28i/snap_nH1e+08_z21.7905 L28i/L28i/snap_nH3e+08_z21.7876 L28i/L28i/snap_nH1e+09_z21.7745; do
  n=$(basename $s | sed 's/snap_nH\([^_]*\)_.*/\1/'); [ -s $V/nH$n.h5 ] && continue
  numactl --physcpubind=16-31 --membind=2,3 julia -t 4 --project=/zpool/nvme/data/tabel_scratch/chem_unified/env_gas_l29 chemfix_dump.jl $D/$s.jls $V/nH$n.h5 || echo FAIL $s
done
echo "===== EXIT $? ====="
