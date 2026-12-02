#!/bin/bash
# chemfix_rho_progression.sh RUNDIR V8DIR -- dump (jls->h5), profile about cpeak, delete big h5, for every snap_nH* of a run. CPU, NUMA 2, <=16 threads.
RUN=${1:-/zpool/nvme/data/tabel_scratch/deepzoom/gas/deep/n3/chemfix/L28e/L28e}; V8=${2:-/zpool/nvme/data/tabel_scratch/deepzoom/gas/deep/n3/chemfix/v8}
S=/home/tabel/Projects/Vespa.jl-stream/lib/ZoomLPT/scripts/gas; PY=/home/tabel/.local/share/anaconda3/bin/python3
export JULIA_NUM_THREADS=4 OMP_NUM_THREADS=4 Z22_R200=162.7
for j in $RUN/snap_nH*.jls; do
  b=$(basename $j .jls); tag=$(echo $b | sed 's/snap_nH\([^_]*\)_.*/\1/'); out=$V8/prof_L28e_$tag
  [ -s $out/profile_peak.csv ] && continue
  [ "$tag" = "1e+06" ] && { mkdir -p $out; cp $V8/prof_L28e/* $out/; continue; }
  h5=$V8/L28e_$tag.h5; mkdir -p $out
  [ -s $h5 ] || numactl --cpunodebind=2 --preferred=2 julia --project=/zpool/nvme/data/tabel_scratch/chem_unified/env_gas_l29 $S/chemfix_dump.jl $j $h5 || continue
  c=$($PY -I -c "import h5py,sys;print(*h5py.File(sys.argv[1]).attrs['cpeak'])" $h5)
  numactl --cpunodebind=2 --preferred=2 $PY $S/chemfix_z22_profiles.py $h5 $out $c peak > $out/prof.log 2>&1 && rm -f $h5
done
echo ===== EXIT $? =====
