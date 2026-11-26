#!/bin/bash
# conv_run.sh TAG CKPT MAXSTEPS [ENV=val ...] -- collapse-convergence restart from an n2 checkpoint (n2 config, baryon frame, adaptive regrid); output deepzoom/gas/deep/n3/TAG.
# Variants via env: GAS_HF=1 (minihalo-following frame), GAS_JEANS=64, GAS_NDYN=14, GAS_JRAD=90 GAS_TGTR=2.0.  Call under the gpu.lock (setsid nohup numactl ... flock ...).
TAG=$1; CK=$2; MS=$3; shift 3
W=/zpool/nvme/data/tabel_scratch/deepzoom/gas; D=$W/deep/n3/$TAG; mkdir -p $D; cd $(dirname $0)
env GAS_RESTART=$CK GAS_SPEC=$W/species/L24n1/species.jls GAS_LEVELSTEP=1 GAS_TCMBFLOOR=0 GAS_XH2_0=5e-7 GAS_NDYN=${GAS_NDYN:-13} GAS_JEANS=${GAS_JEANS:-32} GAS_REGRID=1 GAS_RGMODE=adaptive GAS_TFF=0.2 GAS_TFFMODE=jeans GAS_TFFSTABLE=0.4 GAS_JCONF=0.3 GAS_JRAD=${GAS_JRAD:-45} GAS_B=8 GAS_TGTR=${GAS_TGTR:-1.0} GAS_DIAGN=20 GAS_DIAGX=4 GAS_LIMNH=30 GAS_LIMEV=5 GAS_PROBEN=5 GAS_ZSTOP=10 GAS_BARYONFRAME=1 GAS_NREF=32 GAS_NHSTOP=${GAS_NHSTOP:-1e6} GAS_HFMON=1 GAS_SNAPNH=${GAS_SNAPNH:-1e3,1e4,1e5,3e5,1e6} GAS_CKPT_MIN=0 GAS_CKPT_Z= GAS_FINALSNAP=0 GAS_MAXWALL=${GAS_MAXWALL:-5400} \
  JULIA_CUDA_HARD_MEMORY_LIMIT=${GAS_MEMLIM:-44GiB} OPENBLAS_NUM_THREADS=2 RUN_TAG=n3_$TAG "$@" numactl --cpunodebind=6 --preferred=6 $HOME/.juliaup/bin/julia -t 8 --project=../p10 run_gas.jl $W/n1prep24 $D $MS $TAG > $D/$TAG.out 2>&1
echo "===== EXIT $? =====" >> $D/$TAG.out
