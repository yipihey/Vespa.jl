#!/bin/bash
# usage: make_ics.sh <28|29> <new directory> [noise|layout|table|gpu|post|check|all]
# Complete initial conditions (dark matter + baryon species) of the first-star zoom at level 28 or 29 of the 16384 h^-1 Mpc PANPHASIA box, z = 200.
# Run setup.sh first. The stages can be called one by one, in this order, with the same directory:
#   noise   MUSIC2: grid metadata and transfer-function tables; the white noise itself is generated on the GPU (minutes, CPU)
#   layout  particle layout from the stored mask of the halo (minutes, CPU)
#   table   far-field force table, table.h5 (GPU; L28 30 min and 0.8 TB of host memory, L29 13 to 21 min)
#   gpu     MUSIC2 port: displacements and velocities of dark matter and baryons (GPU, 40 GB; L28 17 min, L29 60 to 70 min)
#   post    final files (CPU; L28 3 min, L29 23 min)
#   check   comparison with stored samples of our own initial conditions, and a test read
# Results: ics/{run.toml, ics.h5, ics_tiers.h5}, species/species.jls, table.h5.
#   JULIA=<path>  julia command      NUMA="numactl ..."  prefix of the GPU stages      NUMA_CPU="numactl ..."  prefix of the CPU stages
#   GPU_LOCK=<f>  take this flock for the GPU stages     THREADS=<n>  CPU threads (default 32, at most the number of cores)
set -e -o pipefail
HERE=$(cd "$(dirname "$0")" && pwd); S=$(dirname "$HERE"); VESPA=$(cd "$HERE/../../../.." && pwd); TOP=$(dirname "$VESPA")
LEV=$1; [ -n "$2" ] || { sed -n 2,14p "$0"; exit 1; }
case $LEV in 28|29) ;; *) echo "level 28 or 29"; exit 1;; esac
mkdir -p "$2/logs"; D=$(cd "$2" && pwd); ST=${3:-all}; JULIA=${JULIA:-julia}; NC=$(nproc); T=${THREADS:-32}; [ "$T" -le "$NC" ] || T=$NC
export VESPA_CLASS_DIR=${VESPA_CLASS_DIR:-$TOP/class_tables} P17_MUSIC_EXE=${P17_MUSIC_EXE:-$TOP/music-fast/build/MUSIC} MUSIC_LIB=${MUSIC_LIB:-$TOP/music/build/libmusic_capi.so}
LOCK=(); [ -n "$GPU_LOCK" ] && LOCK=(flock "$GPU_LOCK")
P=--project=$S/p10; MASK=$HERE/data/mask_c5b_lag2_cells.h5; NOISE=$D/music_noise
want() { [ "$ST" = all ] || [ "$ST" = "$1" ]; }
need() { [ -e "$1" ] || { echo "missing $1: run stage $2 first"; exit 1; }; }
start() { [ -e "$D/logs/$1.log" ] && { echo "$D/logs/$1.log exists: use a new directory or move the log away"; exit 1; }; echo "$(date +%T) stage $1 ..."; }
prep17() ( # stages noise and table: prepare17.jl with the settings of the run
  export P13_STAGE=$1 P16_LEVEL=$LEV P17_MASK=$MASK P17_MASK_DIL=2 P17_MASK_BUF=auto P17_NOISE_GEN=gpu P13_LEVELMIN=9 P13_ZEND=10 P13_RF_KPC=150 P13_NTIERS=6 P13_RT_RL=16.5 \
         P14_ZRUN=10 P14_ZLAW=8 IC_FAST=1 P17_MUSIC_COMBINED=1 P17_MUSIC_THREADS=$T FFTW_NUM_THREADS=1 OMP_NUM_THREADS=16 DEEPDISP_OOC_GROUP=1
  # L28: dense outside sources; L29: block-local above level 22 (less memory)
  if [ "$LEV" = 28 ]; then export P17_ICS_FORMAT=2 P17_PREP_GIB=40; else export P17_PREP_GIB=44 P17_CACHE=1 BL_B=192 BL_BR=64 P17_BLOCKLOCAL=1 P17_BL_BASE=22; fi
  export P17_TABLE_ONLY=1; shift; cd "$S/p17"; "$@" )

if want noise; then start noise
  export JULIA_CUDA_HARD_MEMORY_LIMIT=2GiB
  prep17 music $NUMA_CPU "$JULIA" -t 16 $P prepare17.jl "$D" "$HERE/target_l28.toml" > "$D/logs/noise.log" 2>&1
  need "$NOISE/meta.done" noise; need "$NOISE/noise.done" noise
fi
if want layout; then need "$NOISE/noise.done" noise; start layout
  $NUMA_CPU "$JULIA" -t 16 $P "$HERE/layout.jl" "$D" "$LEV" "$MASK" > "$D/logs/layout.log" 2>&1; tail -1 "$D/logs/layout.log"
fi
if want table; then need "$NOISE/noise.done" noise; start table
  [ -e "$D/table.h5" ] && { echo "$D/table.h5 exists"; exit 1; }
  export JULIA_CUDA_HARD_MEMORY_LIMIT=$([ "$LEV" = 28 ] && echo 40GiB || echo 44GiB)
  prep17 all "${LOCK[@]}" ${NUMA_TABLE-$NUMA} "$JULIA" -t 8 $P prepare17.jl "$D" "$HERE/target_l28.toml" > "$D/logs/table.log" 2>&1
  need "$D/table.h5" table
fi
if want gpu; then need "$D/ics.h5" layout; start gpu
  # M2G_DBSHIFT: mean baryon - dark matter displacement [h^-1 Mpc], shifts the region covered for the baryons (attribute db_shift of data/crops_l<level>.h5)
  if [ "$LEV" = 28 ]; then export M2G_DBSHIFT=0.021396603986659428,-0.001933756847734558,-0.04987019778765778 M2G_CACHE_GIB=18
  else export M2G_DBSHIFT=0.021415502892169258,-0.0019120808405274359,-0.04983419835074876 M2G_CACHE_GIB=14; fi
  export M2G_SPECIES=1 M2G_LB=26 M2G_CONV_S=256 M2G_CONV_H=32 M2G_ICYML=$D/ics.h5 M2G_GEOCACHE=$D/geocache M2G_TB_TILES=30000 M2G_NOISE_AHEAD=0 M2G_CHUNK=1 M2G_CHUNK_TILES=20000 \
         M2G_NCHUNK=1 M2G_SPILL=1 M2G_TB_OVERLAP=1 M2G_CKPT=$D/checkpoint M2G_FULLFROM=10 M2G_FMG_DEPTH=3 M2G_GS=tile M2G_MIXED=0 M2G_DEFECT=1 DEEPDISP_CONV_GIB=34
  export JULIA_CUDA_HARD_MEMORY_LIMIT=38654705664 OPENBLAS_NUM_THREADS=4
  "${LOCK[@]}" $NUMA "$JULIA" -t 8 $P "$S/m2g/sp_ic_st.jl" "$NOISE" "$D" mask 32 19 > "$D/logs/gpu.log" 2>&1
fi
if want post; then need "$D/psi/meta.txt" gpu; start post; export OPENBLAS_NUM_THREADS=4
  $NUMA_CPU "$JULIA" -t "$T" $P "$S/m2g/ics_write.jl" "$D" "$NOISE" "$D/xv" "$D/ics" > "$D/logs/post.log" 2>&1
  $NUMA_CPU "$JULIA" -t "$T" $P "$S/m2g/species_post.jl" "$D/psi" "$NOISE" "$D/ics" "$HERE/data/crops_l$LEV.h5" "$D/species" "$D/ics.h5" >> "$D/logs/post.log" 2>&1
  need "$D/species/species.jls" post
fi
if want check; then need "$D/species/species.jls" post; need "$D/table.h5" table; start check
  $NUMA_CPU "$JULIA" -t "$T" $P "$HERE/check_ics.jl" "$D" "$HERE/data/reference_l$LEV.h5" 2>&1 | tee "$D/logs/check.log"
  $NUMA_CPU "$JULIA" -t "$T" $P "$S/m2g/reader_check.jl" "$D/ics/run.toml" "$D/species/species.jls" 2>&1 | tee -a "$D/logs/check.log" | tail -1
  grep -q "READER CHECK PASSED" "$D/logs/check.log"
fi
echo "$(date +%T) MAKE_ICS DONE (level $LEV, stage $ST): $D"
