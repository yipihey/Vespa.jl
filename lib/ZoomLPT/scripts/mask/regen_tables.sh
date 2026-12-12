#!/bin/bash
# Regenerate the ZoomTable files of the L28 / L29 R7 geometry dirs (maskic/l28/table.h5, maskic/l29bl_prod/table.h5) without the particles / ics / species.
# Written 12 Dec 2026 after the dirs were deleted by mistake.  Needs (all recreated the same day, see below): deepzoom/gas/deep/n1/target.toml,
# deepzoom/p13b/class (CLASS run_p13.ini output, = lin13.jl CD13), a MUSIC2 icfast build (noise_external), gas/mask/c5b_lag2_cells.h5.
#   usage: regen_tables.sh 28|29       (GPU part takes gpu.lock inside prep_mask.sh; CPU/GPU binding: P17_GPU_NODES, P17_GPU_THREADS)
# L28: dense path (P17_ICS_FORMAT=2, as the original l28 run), ~30 min.  L29: block-local path (P17_BLOCKLOCAL=1, P17_BL_BASE=22, BL_B=192 BL_BR=64, as run_stage_only.sh 29 prod 192 64), the
#   inside DeepDisp is skipped (P17_TABLE_ONLY=1: the table is built from the outside sources alone), ~13 min.  Result = table.h5 only (+ the MUSIC/noise/log files of the prep).
# Not bit-reproducible: far/alm comes from GPU float atomics (h5cmp_ic.py tolerance), and CLASS rebuilt from a different build differs at 1e-9..1e-7 (see the L28 comparison in the commit message).
LEV=${1:?28|29}; W=/zpool/nvme/data/tabel_scratch/deepzoom/gas; S=$W/maskic; HERE=$(cd $(dirname $0) && pwd)
export P17_MUSIC_EXE=${P17_MUSIC_EXE:-/zpool/nvme/data/tabel_scratch/music_gpu_port/icfast_build/MUSIC} P17_TABLE_ONLY=1 P17_GPU_NODES=${P17_GPU_NODES:-6} P17_GPU_THREADS=${P17_GPU_THREADS:-8}
case $LEV in
  28) D=$S/l28; export P17_ICS_FORMAT=2 ;;
  29) D=$S/l29bl_prod; export DEEPDISP_OOC_GROUP=1 P17_PREP_GIB=44 P17_CACHE=1 BL_B=192 BL_BR=64 P17_BLOCKLOCAL=1 P17_BL_BASE=22 P17_WD=$D ;;
  *) echo "level 28 or 29"; exit 1 ;;
esac
[ -e $D/table.h5 ] && { echo "$D/table.h5 exists"; exit 1; }
cd $HERE && nice -n 10 ./prep_mask.sh $LEV $D $W/mask/c5b_lag2_cells.h5
