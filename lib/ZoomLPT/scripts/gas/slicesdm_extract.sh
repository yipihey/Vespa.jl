#!/bin/bash
# slicesdm_extract.sh <snap.jls> <out.h5> -- numactl node 2, nice 10, one process; checks free RAM first.
set -u
FREE=$(free -g | awk '/Mem:/{print $7}'); echo "free avail GB: $FREE"; [ "$FREE" -lt 300 ] && { echo "not enough RAM"; echo "===== EXIT 9 ====="; exit 9; }
nice -n 10 numactl --cpunodebind=2 --preferred=2 julia -t 8 --project=/home/tabel/Projects/Vespa.jl/lib/ZoomLPT/scripts/p10 "$(dirname "$0")/slicesdm_extract.jl" "$1" "$2"
echo "===== EXIT $? ====="
