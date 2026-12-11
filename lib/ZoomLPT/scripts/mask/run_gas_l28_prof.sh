#!/bin/bash
# L28 fresh-IC / restart profiling launcher (B: precompilation + restart study).  usage: run_gas_l28_prof.sh TAG MAXSTEPS [ENV=val ...]
# Same physics as run_gas_l28_test.sh / gate_compact.sh; extra: JFLAGS (julia flags, e.g. --trace-compile=FILE), SRC (driver script, default run_gas.jl), PROJ.
# NEW TAG ONLY (refuses to overwrite).  GAS_RESTART=<ckpt> makes it a restart run; GAS_CKPT_STEP=n writes ckpt.jls at step n.
W=/zpool/nvme/data/tabel_scratch/deepzoom/gas; P=$W/maskic/l28; TAG=$1; MS=${2:-0}; shift 2 2>/dev/null; D=$W/deep/n3/chemfix/$TAG
[ -e $D/$TAG.out ] && { echo "refusing to overwrite $D/$TAG.out"; exit 1; }; mkdir -p $D; cd $(dirname $0)/../gas
PROJ=${PROJ:-/zpool/nvme/data/tabel_scratch/chem_unified/env_gas_l29gs}; SRC=${SRC:-run_gas.jl}; SCR=run_gas_prof_$TAG.jl; cp $SRC $SCR
COMMON="GAS_SPEC=$P/species/species.jls GAS_LEVELSTEP=1 GAS_TCMBFLOOR=0 GAS_XH2_0=5e-7 GAS_NDYN=13 GAS_LSTATCAP=5 GAS_INITREGRID=7 GAS_REGRID=1 GAS_TFF=0.2 GAS_TFFMODE=jeans GAS_TFFSTABLE=0.4 GAS_B=8 GAS_TGTR=1.0 GAS_DIAGN=20 GAS_DIAGX=4 GAS_LIMNH=30 GAS_LIMEV=5 GAS_PROBEN=5 GAS_BARYONFRAME=1"
XTRA="GAS_RGMODE=adaptive GAS_JEANS=64 GAS_JFLOOR=450 GAS_JCONF=0.3 GAS_JRAD=20 GAS_HF=1 GAS_HFMON=1 GAS_NREF=32 GAS_MASSEXP=-0.5 GAS_CONTAM=0 GAS_ZSTOP=10 GAS_NHSTOP=1e7 GAS_SNAPNH= GAS_CKPT_MIN=0 GAS_CKPT_Z= GAS_FINALSNAP=0 GAS_WALLCKPT=0 GAS_MAXWALL=3000 GAS_TIMERS=1 GAS_HFEVERY=1 GAS_HF_NH=-1 GAS_HOSTPROF=1 BAM_SLIM=1 BAM_SELMASK=0 BAM_PLEAN=0 BAM_COMPACT=0 GAS_PSTREAM=4194304,3"
env $COMMON $XTRA JULIA_CUDA_HARD_MEMORY_LIMIT=44GiB OPENBLAS_NUM_THREADS=2 RUN_TAG=chemfix_$TAG "$@" flock /zpool/nvme/data/tabel_scratch/gpu.lock numactl --cpunodebind=6 --preferred=6 $HOME/.juliaup/bin/julia -t 8 $JFLAGS --project=$PROJ $SCR $P $D $MS $TAG > $D/$TAG.out 2>&1
echo "===== EXIT $? =====" >> $D/$TAG.out
