#!/bin/bash
# usage: pk_one.sh <tag> <H> <lsp>   -> logs/pk_<tag>.txt   (noise dir / reference override: NOISE=, REF=)
S=/zpool/nvme/data/tabel_scratch/music_gpu_port/sparse; R=${REF:-$S/dense26/icall/xv}; N=${NOISE:-$S/noise26}
numactl --cpunodebind=1-2 --membind=1-2 ~/.juliaup/bin/julia -t 16 --project=/home/tabel/Projects/Vespa.jl-m2g/lib/ZoomLPT/scripts/p10 /home/tabel/Projects/Vespa.jl-m2g/lib/ZoomLPT/scripts/m2g/cmp_pk_sp.jl $N $R $S/$1/xv $2 $3 > $S/logs/pk_$1.txt 2>&1
echo "===== EXIT $? =====" >> $S/logs/pk_$1.txt
