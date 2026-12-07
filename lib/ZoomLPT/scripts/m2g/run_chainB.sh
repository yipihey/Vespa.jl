#!/bin/bash
# plain Float64 MG (M2G_MIXED=0), L26 mask runs for H = 48, 32, 64; lsp = 10
S=/zpool/nvme/data/tabel_scratch/music_gpu_port/sparse; cd $S
export M2G_FCACHE=$S/fcache26 M2G_MIXED=0 M2G_PSIL=0
for H in 48 32 64; do ./run_sp.sh B26f64_H$H $S/noise26 mask $H 10; done
echo "===== CHAIN EXIT =====" > logs/chainB.done
