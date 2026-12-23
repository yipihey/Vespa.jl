#!/bin/bash
S=/zpool/nvme/data/tabel_scratch/music_gpu_port/sparse; cd $S
export M2G_FCACHE=$S/fcache26 M2G_MIXED=0 M2G_PSIL=0
for H in 48 64; do ./run_sp.sh B26f64_H$H $S/noise26 mask $H 10; done
unset M2G_FCACHE M2G_MIXED
./run_dense.sh 27 /zpool/nvme/data/tabel_scratch/music_gpu_port/l27/rad/np70
echo "===== CHAIN2 EXIT =====" > logs/chain2.done
