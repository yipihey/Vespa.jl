#!/bin/bash
S=/zpool/nvme/data/tabel_scratch/music_gpu_port/sparse; cd $S
N27=/zpool/nvme/data/tabel_scratch/music_gpu_port/l27/rad/np70
export M2G_FCACHE=$S/fcache27 M2G_PSIL=0
M2G_GS=tile M2G_MIXED=1 ./run_sp.sh C27mixtile19_H32 $N27 mask 32 19
echo "===== CHAIN9 EXIT =====" > logs/chain9.done
