#!/bin/bash
S=/zpool/nvme/data/tabel_scratch/music_gpu_port/sparse; cd $S
export M2G_FCACHE=$S/fcache26 M2G_PSIL=0
for H in 48 32 64; do M2G_MIXED=0 ./run_sp.sh B26f64s25_H$H $S/noise26 mask $H 25; done
M2G_MIXED=1 ./run_sp.sh B26mixs25_H48 $S/noise26 mask 48 25
echo "===== CHAIN3 EXIT =====" > logs/chain3.done
