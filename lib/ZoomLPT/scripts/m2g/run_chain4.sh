#!/bin/bash
S=/zpool/nvme/data/tabel_scratch/music_gpu_port/sparse; cd $S
export M2G_FCACHE=$S/fcache26 M2G_PSIL=0
M2G_GS=tile M2G_MIXED=0 ./run_sp.sh B26f64s25tile_H48 $S/noise26 mask 48 25
echo "===== CHAIN4 EXIT =====" > logs/chain4.done
