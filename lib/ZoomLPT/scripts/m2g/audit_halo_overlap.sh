#!/bin/bash
export M2G_ONLYG=1 M2G_RAD=1 M2G_MIXED=1 M2G_SPLICE=meyer PANPHASIA_NYQUIST=patch
for c in p48o4 p48o16 p48o32 p48o64; do /zpool/nvme/data/tabel_scratch/music_gpu_port/run_icall.sh audit_$c /zpool/nvme/data/tabel_scratch/music_gpu_port/ref10/sweep/$c/dump 36 /zpool/nvme/data/tabel_scratch/music_gpu_port/audit_halo/$c 19; done
echo "===== CHAIN EXIT ====="
