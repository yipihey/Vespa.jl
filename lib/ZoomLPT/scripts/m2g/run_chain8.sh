#!/bin/bash
S=/zpool/nvme/data/tabel_scratch/music_gpu_port/sparse; cd $S
N27=/zpool/nvme/data/tabel_scratch/music_gpu_port/l27/rad/np70
export M2G_FCACHE=$S/fcache27 M2G_PSIL=0
M2G_GS=tile M2G_MIXED=0 ./run_sp.sh C27f64tile10_H32 $N27 mask 32 10
echo "===== CHAIN8 EXIT =====" > logs/chain8.done
