#!/bin/bash
# t5_slices_all.sh: leaf-cell snapshots of t5a -> slice h5 (c9d_slices.jl) for every snapshot not done yet
D=/zpool/nvme/data/tabel_scratch/deepzoom/gas/deep; cd $(dirname $0)
for s in $D/t5a/snap_*.jls; do b=$(basename $s .jls); b=${b#snap_}; [ -f $D/t5/slices_$b.h5 ] || nice -n 10 julia --project=../p10 c9d_slices.jl $s $D/t5/slices_$b.h5 > $D/t5/slices_$b.log 2>&1; done
echo done
