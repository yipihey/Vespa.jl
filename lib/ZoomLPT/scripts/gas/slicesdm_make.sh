#!/bin/bash
# slicesdm_make.sh <extract.h5> <out.h5> -- numactl node 2, nice 10, 8 workers
FREE=$(free -g | awk '/Mem:/{print $7}'); echo "free avail GB: $FREE"; [ "$FREE" -lt 300 ] && { echo "not enough RAM"; echo "===== EXIT 9 ====="; exit 9; }
OMP_NUM_THREADS=4 SD_WORKERS=8 nice -n 10 numactl --cpunodebind=2 --preferred=2 /home/tabel/.local/share/anaconda3/bin/python3 -u "$(dirname "$0")/slicesdm_make.py" "$1" "$2"
echo "===== EXIT $? ====="
