#!/bin/bash
# L30 DM run on maskic/l30bl_prod (step 4h): chunked L29+L30 (parent-slab paging), lazy device buffers, F32 f at the finest level
cd /zpool/nvme/data/tabel_scratch/music_gpu_port/sparse_l30c
M=/zpool/nvme/data/tabel_scratch/deepzoom/gas/maskic/l30bl_prod
export M2G_LB=26 M2G_CONV_S=${CONVS:-256} M2G_CONV_H=32 M2G_ICYML=$M/ics_tiers.h5 M2G_GEOCACHE=$M/geocache
export M2G_TB_TILES=${TBT:-80000} M2G_CHUNK=1 M2G_NCHUNK=${NCH:-3} M2G_CHUNK_TILES=${CHT:-20000} M2G_CACHE_GIB=${CGIB:-14} M2G_SPILL=1 M2G_TB_OVERLAP=0
./scripts/run.sh $1 $M/music_noise mask 32 10 19
