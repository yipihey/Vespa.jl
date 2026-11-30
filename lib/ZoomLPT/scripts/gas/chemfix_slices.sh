#!/bin/bash
# chemfix_slices.sh SNAP.jls OUTDIR PREFIX -- slices through the densest cell, widths 1310 / 131 / 13.1 / 1.31 pc PROPER at the snapshot's z; JPEG <= 1280 px (c9d_slices.jl + c9d_plot_pc.py).  CPU only.
S=$1; O=$2; P=$3; mkdir -p $O; cd $(dirname $0)
Z=$(echo $S | sed -E 's/.*_z([0-9.]+)\.jls/\1/')
WID=$(python3 -c "pc=1000/(0.6766*(1+$Z)); print(','.join(f'{w/pc:.5g}' for w in (1310,131,13.1,1.31)))")
WIDTHS=$WID julia --project=../p10 c9d_slices.jl $S $O/$P.h5 > $O/$P.slices.log 2>&1
/home/tabel/.local/share/anaconda3/bin/python3 c9d_plot_pc.py $O/$P.h5 $O/$P $P >> $O/$P.slices.log 2>&1
echo "===== EXIT $? ====="
