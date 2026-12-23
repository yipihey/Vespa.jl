#!/bin/bash
# usage: run_dense.sh <tag> <noise dir>   dense reference (ic_all, DM only, MUSIC TFs, mixed MG)
M=/zpool/nvme/data/tabel_scratch/music_gpu_port; O=$M/sparse/dense_$1
mkdir -p $O; cd /home/tabel/Projects/Vespa.jl-m2g
export M2G_MIXED=1 M2G_RAD=1 M2G_COVERED=mg M2G_ONLYG=1
$M/run_icall.sh sp_dense_$1 $2 36 $O/icall 19
