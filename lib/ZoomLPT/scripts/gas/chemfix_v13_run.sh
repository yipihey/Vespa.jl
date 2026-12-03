#!/bin/bash
# chemfix_v13_run.sh -- L28h/L28i analysis pipeline (section 19): extract -> cells (cooling channels) -> core/budget/clumps -> projections.  CPU, NUMA 2-3, <=16 threads, one snapshot at a time.
V=/zpool/nvme/data/tabel_scratch/deepzoom/gas/deep/n3/chemfix/v13; cd $(dirname $0); PY=/home/tabel/.local/share/anaconda3/bin/python3; B="numactl --physcpubind=16-31 --membind=2,3"; export OMP_NUM_THREADS=1
ENV=/zpool/nvme/data/tabel_scratch/chem_unified/env_gas_l29
for n in ${@:-5e+06 1e+07 3e+07 1e+08 3e+08 1e+09}; do
  [ -s $V/dump/nH$n.h5 ] || continue
  [ -s $V/nH$n.npz ] || $B $PY chemfix_v13_extract.py $V/dump/nH$n.h5 $V/nH$n.npz 20 || echo FAIL extract $n
  [ -s $V/cells_$n.h5 ] || OMP_NUM_THREADS=1 JULIA_NUM_THREADS=16 $B julia -t 16 --project=$ENV chemfix_v13_cells.jl $V/dump/nH$n.h5 $V/cells_$n.h5 3 || echo FAIL cells $n
  $B $PY chemfix_v13_core.py $V/nH$n.npz $V $n $V/cells_$n.h5 || echo FAIL core $n
  $B $PY chemfix_v13_proj.py $V/nH$n.npz $V/img $n || echo FAIL proj $n
done
echo "===== EXIT $? ====="
