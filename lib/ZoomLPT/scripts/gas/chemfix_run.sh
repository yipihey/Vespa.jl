#!/bin/bash
# chemfix_run.sh C|A|B TAG [MAXSTEPS] [ENV=val ...] -- first-star collapse rerun with the CORRECTED chemistry (ChemistryKernels high-density, default solver :subcycle = ROS2,
# HD factor-2 + k56 = 0.5 k8) in the n3 J64 configuration; output deepzoom/gas/deep/n3/chemfix/TAG.  Call under the gpu.lock (setsid nohup numactl ... flock ...).
#   C (used): the n3 J64 configuration (GAS_HF=1, JEANS 64, JFLOOR 450, JRAD 20, cap 18, BAM_SLIM=1) FRESH from z = 200 to NHSTOP (default 1e7) in one run, ckpt_z22.jls kept.
#      CF_OLD=1 uses the p10 project (ChemistryKernels.jl = the OLD chemistry, same BlockAMR/run_gas.jl) as the control.
#   A (abandoned: with the current BlockAMR the n2 config J32/floor 30/JRAD 45 has 2x the blocks of the Nov-24 n2 chain and OOMs at z = 22.4): n2 config (J32, JRAD 45, baryon frame) fresh from z = 200 to z = 22, checkpoint ckpt_z22.jls (the old pipeline's n2 chain; chemistry history from z = 200).
#   B: restart of A's ckpt_z22 in the n3 J64 configuration (GAS_HF=1 following frame, JEANS 64, JFLOOR 450, JRAD 20, cap 18 = NDYN 13, BAM_SLIM=1) to NHSTOP (default 1e7).
MODE=$1; TAG=$2; MS=${3:-0}; shift 3 2>/dev/null
W=/zpool/nvme/data/tabel_scratch/deepzoom/gas; D=$W/deep/n3/chemfix/$TAG; mkdir -p $D; cd $(dirname $0)
PROJ=${CF_PROJ:-/zpool/nvme/data/tabel_scratch/chem_unified/env_gas}      # p10 clone with ChemistryKernels -> ~/Projects/ChemistryKernels-hd (high-density: the corrected chemistry)
SCR=run_gas_newchem.jl; cp run_gas.jl $SCR
if [ "${CF_OLD:-0}" = 1 ]; then PROJ=$(pwd)/../p10; SCR=run_gas.jl; fi
COMMON="GAS_SPEC=$W/species/L24n1/species.jls GAS_LEVELSTEP=1 GAS_TCMBFLOOR=0 GAS_XH2_0=5e-7 GAS_NDYN=13 GAS_REGRID=1 GAS_TFF=0.2 GAS_TFFMODE=jeans GAS_TFFSTABLE=0.4 GAS_B=8 GAS_TGTR=1.0 GAS_DIAGN=20 GAS_DIAGX=4 GAS_LIMNH=30 GAS_LIMEV=5 GAS_PROBEN=5 GAS_BARYONFRAME=1"
if [ "$MODE" = A ]; then
  XTRA="GAS_JEANS=32 GAS_JCONF=0.3 GAS_JRAD=45 GAS_ZSTOP=22 GAS_CKPT_Z=22 GAS_CKPT_MIN=20 GAS_SNAPNH= GAS_FINALSNAP=0 GAS_MEMREP=1 GAS_MAXWALL=6000 GAS_NHSTOP=1e6 BAM_SLIM=1"
elif [ "$MODE" = C ]; then
  XTRA="GAS_RGMODE=adaptive GAS_JEANS=64 GAS_JFLOOR=450 GAS_JCONF=0.3 GAS_JRAD=20 GAS_HF=1 GAS_HFMON=1 GAS_NREF=32 GAS_ZSTOP=10 GAS_NHSTOP=${GAS_NHSTOP:-1e7} GAS_SNAPNH=${GAS_SNAPNH:-1e3,1e4,1e5,3e5,1e6,3e6,1e7} GAS_CKPT_MIN=0 GAS_CKPT_Z=22 GAS_FINALSNAP=0 GAS_MAXWALL=${GAS_MAXWALL:-9000} BAM_SLIM=1"
else
  XTRA="GAS_RESTART=$W/deep/n3/chemfix/${GAS_A_TAG:-A2}/${GAS_A_TAG:-A2}/ckpt_z22.jls GAS_RGMODE=adaptive GAS_JEANS=64 GAS_JFLOOR=450 GAS_JCONF=0.3 GAS_JRAD=20 GAS_HF=1 GAS_HFMON=1 GAS_NREF=32 GAS_ZSTOP=10 GAS_NHSTOP=${GAS_NHSTOP:-1e7} GAS_SNAPNH=${GAS_SNAPNH:-1e3,1e4,1e5,3e5,1e6,3e6,1e7} GAS_CKPT_MIN=0 GAS_CKPT_Z= GAS_FINALSNAP=0 GAS_MAXWALL=${GAS_MAXWALL:-9000} BAM_SLIM=1"
fi
env $COMMON $XTRA JULIA_CUDA_HARD_MEMORY_LIMIT=44GiB OPENBLAS_NUM_THREADS=2 RUN_TAG=chemfix_$TAG "$@" numactl --cpunodebind=6 --preferred=6 $HOME/.juliaup/bin/julia -t 8 $CF_JFLAGS --project=$PROJ $SCR $W/n1prep24 $D $MS $TAG > $D/$TAG.out 2>&1
echo "===== EXIT $? =====" >> $D/$TAG.out
