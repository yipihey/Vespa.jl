#!/bin/bash
# Complete (DM + dc/db/Gc/Gb species) ICs on the sparse streamed MUSIC2-GPU path: GPU stage (sp_ic_st.jl) then CPU post (ics_write.jl, species_post.jl).
#   usage: complete_ic.sh <level 27|28> <tag> [outbase]      env: MK (maskic dir), F (run base), M2G_DBSHIFT="dx,dy,dz" (baryon shift, Mpc/h), TREE (source tree), FAST=1 (sparse L10-18: 25 % faster GPU, bulk offset 2.8e-3)
# Defaults = the validated exact mode: coarse levels L10-18 as FULL TILE levels (== dense L10-18 of lsp 19, v_bc/d_b identical, x,v 7e-7), FMG V-cycles 3 levels deep, finest level chunked (NCHUNK 1, TB 30000 tiles).
# GPU under the gpu lock on NUMA 6 (julia -t 8, BLAS 4, pool <= 36 GiB hard limit, cache 18 GiB); post on NUMA 0-3 with 32 threads.
M=/zpool/nvme/data/tabel_scratch/music_gpu_port; F=${F:-$M/full_l28}; MK=${MK:-/zpool/nvme/data/tabel_scratch/deepzoom/gas/maskic}; LV=$1; TAG=$2; O=${3:-$F/$TAG}
[ -n "$M2G_DBSHIFT" ] || { echo "set M2G_DBSHIFT"; exit 1; }
L=$F/logs/$TAG.log; [ -e $L ] && { echo "log exists"; exit 1; }; mkdir -p $F/logs
cd ${TREE:-/home/tabel/Projects/Vespa.jl-m2g}
case $LV in 29) LB=26;; 28) LB=26;; 27) LB=25;; esac; LD=${LDIR:-$MK/l$LV}          # LDIR: level geometry dir (e.g. maskic/l29bl_prod)
export M2G_SPECIES=1 M2G_LB=$LB M2G_CONV_S=${CONVS:-256} M2G_CONV_H=32 M2G_ICYML=$LD/ics.h5 M2G_GEOCACHE=${GEOC:-$F/geocache_l$LV}
export M2G_TB_TILES=${TBT:-30000} M2G_NOISE_AHEAD=0 M2G_CHUNK=1 M2G_CHUNK_TILES=${CHT:-20000} M2G_CACHE_GIB=${CGIB:-18} M2G_NCHUNK=${NCH:-1} M2G_SPILL=1 M2G_TB_OVERLAP=${OVL:-1} M2G_CKPT=$F/ck_$TAG
if [ "$FAST" = 1 ]; then LSP=10; CGIB=${CGIB:-14}; export M2G_CACHE_GIB=$CGIB; else export M2G_FULLFROM=10 M2G_FMG_DEPTH=3; LSP=19; fi
export JULIA_CUDA_HARD_MEMORY_LIMIT=38654705664 OPENBLAS_NUM_THREADS=4 JULIA_NUM_THREADS=8 DEEPDISP_CONV_GIB=34 M2G_GS=tile M2G_MIXED=0 M2G_DEFECT=1
mkdir -p $O
flock /zpool/nvme/data/tabel_scratch/gpu.lock bash -c 'export M2G_T_LAUNCH=$(date +%s.%N); exec numactl --cpunodebind=6 --preferred=6 /home/tabel/.juliaup/bin/julia -t 8 --project=lib/ZoomLPT/scripts/p10 lib/ZoomLPT/scripts/m2g/sp_ic_st.jl '"$LD/music_noise $O mask 32 $LSP 19" > $L 2>&1
echo "===== EXIT $? (GPU) =====" >> $L
export OPENBLAS_NUM_THREADS=4; J="numactl --cpunodebind=0-3 --membind=0-3 /home/tabel/.juliaup/bin/julia -t 32 --project=lib/ZoomLPT/scripts/p10 lib/ZoomLPT/scripts/m2g"
T0=$(date +%s); LP=$F/logs/post_$TAG.log
memrun() { # samples peak RssAnon / RssFile of the post step (exact PID of the started process)
  local nm=$1; shift; local t0=$(date +%s); "$@" >> $LP 2>&1 & local p=$!; local ma=0 mf=0 a f
  while kill -0 $p 2>/dev/null; do
    a=$(awk '/RssAnon/{print $2}' /proc/$p/status 2>/dev/null); f=$(awk '/RssFile/{print $2}' /proc/$p/status 2>/dev/null)
    [ -n "$a" ] && [ "$a" -gt "$ma" ] && ma=$a; [ -n "$f" ] && [ "$f" -gt "$mf" ] && mf=$f; sleep 2; done
  wait $p; local rc=$?; echo "[mem] $nm rc $rc wall $(( $(date +%s) - t0 )) s peak RssAnon $(( ma / 1048576 )) GiB peak RssFile $(( mf / 1048576 )) GiB" >> $LP; return $rc
}
memrun ics_write $J/ics_write.jl $LD $LD/music_noise $O/xv $O/ics && \
memrun species_post $J/species_post.jl $O/psi $LD/music_noise $O/ics $F/geom/r7_l${LV}_geom.jls $O/species $LD/ics.h5
echo "===== EXIT $? (post $(( $(date +%s) - T0 )) s) =====" >> $LP
