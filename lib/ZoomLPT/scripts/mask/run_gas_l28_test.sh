#!/bin/bash
# ic-l29: the L28 mask-tier gas run, C5b physics as C7c (chemfix_run.sh C: n3 J64 configuration, ChemistryKernels-hd), FRESH from z = 200.  *** NOT LAUNCHED. ***
#   usage: run_gas_l28.sh TAG [MAXSTEPS=0] [ENV=val ...]      prerequisites: maskic/l28/{run.toml,ics.h5,ics_tiers.h5,table.h5} and maskic/l28/species/species.jls
# Differences from C7c (all because the level count changed, physics identical):
#   * GAS_LSTATCAP=5, GAS_NDYN=13 (lmax = 5 + 13 = 18): the static grid is that of C5b (level 5 = the L24 cell, 0.98 kpc/h) and the L28 particles (16x finer) deposit onto it: at lstat 9 / 8 / 7 the smoke runs ran out of GPU memory (1.95e8 particles: 15 GB store + ~3 GB per static level + level-5 blocks 19.7k at lstat 7); deposit and dynamic levels below unchanged
#   * GAS_NREF=32 = 8192 m_f x sqrt(2) / 8: the C7c cell-mass threshold as a function of physical resolution, in cell masses at lstat = 8 (the mass exponent is anchored at lstat)
#     as a function of physical resolution (943 Msun-class at level 5), GAS_MASSEXP=-0.5 as C7c
#   * no GAS_CONFMASK/GAS_CONFL: tier 0 IS the mask (run_gas.jl errors if both are given)
#   * BAM_PLEAN=0 (the lean particle store's device trim is spherical), fresh start: no GAS_RESTART, GAS_CKPT_Z=22 (checkpoint kept, as C mode)
#   * GAS_SPEC = the L28 species file (block-sparse crops)
W=/zpool/nvme/data/tabel_scratch/deepzoom/gas; P=$W/maskic/l28; TAG=$1; MS=${2:-0}; shift 2 2>/dev/null; D=$W/deep/n3/chemfix/$TAG; mkdir -p $D; cd $(dirname $0)/../gas
PROJ=${PROJ:-/zpool/nvme/data/tabel_scratch/chem_unified/env_gas_l29}; SRC=${SRC:-run_gas.jl}; SCR=run_gas_test_$TAG.jl; cp $SRC $SCR
COMMON="GAS_SPEC=$P/species/species.jls GAS_LEVELSTEP=1 GAS_TCMBFLOOR=0 GAS_XH2_0=5e-7 GAS_NDYN=13 GAS_LSTATCAP=5 GAS_INITREGRID=7 GAS_REGRID=1 GAS_TFF=0.2 GAS_TFFMODE=jeans GAS_TFFSTABLE=0.4 GAS_B=8 GAS_TGTR=1.0 GAS_DIAGN=20 GAS_DIAGX=4 GAS_LIMNH=30 GAS_LIMEV=5 GAS_PROBEN=5 GAS_BARYONFRAME=1"
XTRA="GAS_RGMODE=adaptive GAS_JEANS=64 GAS_JFLOOR=450 GAS_JCONF=0.3 GAS_JRAD=20 GAS_HF=1 GAS_HFMON=1 GAS_NREF=32 GAS_MASSEXP=-0.5 GAS_CONTAM=1 GAS_ZSTOP=10 GAS_NHSTOP=${GAS_NHSTOP:-1e7} GAS_SNAPNH=${GAS_SNAPNH:-1e3,1e4,1e5,3e5,1e6,3e6,1e7} GAS_CKPT_MIN=0 GAS_CKPT_Z=22 GAS_FINALSNAP=0 GAS_MAXWALL=${GAS_MAXWALL:-9000} BAM_SLIM=1 BAM_SELMASK=1 BAM_PLEAN=0"
env $COMMON $XTRA JULIA_CUDA_HARD_MEMORY_LIMIT=44GiB OPENBLAS_NUM_THREADS=2 RUN_TAG=chemfix_$TAG "$@" flock /zpool/nvme/data/tabel_scratch/gpu.lock numactl --cpunodebind=6 --preferred=6 $HOME/.juliaup/bin/julia -t 8 --project=$PROJ $SCR $P $D $MS $TAG > $D/$TAG.out 2>&1
echo "===== EXIT $? =====" >> $D/$TAG.out
