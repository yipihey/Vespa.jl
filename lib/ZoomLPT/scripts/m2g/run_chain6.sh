#!/bin/bash
S=/zpool/nvme/data/tabel_scratch/music_gpu_port/sparse; cd $S
export M2G_FCACHE=$S/fcache26 M2G_PSIL=0
M2G_GS=tile M2G_MIXED=0 ./run_sp.sh B26f64tile10_H32 $S/noise26 mask 32 10
echo "===== CHAIN6 EXIT =====" > logs/chain6.done
