#!/bin/bash
M=/zpool/nvme/data/tabel_scratch/music_gpu_port; S=/zpool/nvme/data/tabel_scratch/music_gpu_port/ref10/sweep; A=/zpool/nvme/data/tabel_scratch/music_gpu_port/audit_halo
export M2G_ONLYG=1 M2G_RAD=1 M2G_MIXED=1 M2G_SPLICE=meyer PANPHASIA_NYQUIST=patch
$M/run_icall.sh audit_p70o4_base $S/p70o4/dump 36 $A/p70o4_base 19
M2G_YCROP=$S/p128o64/dump $M/run_icall.sh audit_p70o4_ycrop $S/p70o4/dump 36 $A/p70o4_ycrop 19
echo "===== CHAIN EXIT =====" 
