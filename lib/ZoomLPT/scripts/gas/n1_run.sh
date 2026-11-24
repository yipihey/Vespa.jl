#!/bin/bash
# n1 (neighbour halo, level 24): usage: n1_run.sh TAG MAXSTEPS [ENV=val ...]  -- first-star deep zoom, level-25 prep25z10 (z_end 10, R_f 4.7 R_L), species ICs, parent-first per-level gas steps (GAS_LEVELSTEP=1),
# :full_f32 chemistry, no T_CMB floor, x_H2(z=200) 5e-7, Jeans 32 confined to the fine region.  Output deepzoom/gas/deep/<TAG>; run under gpu.lock by the caller.
TAG=$1; MS=$2; shift; shift
W=/zpool/nvme/data/tabel_scratch/deepzoom/gas; D=$W/deep/n1; mkdir -p $D; cd $(dirname $0)
env GAS_SPEC=$W/species/L24n1/species.jls GAS_LEVELSTEP=1 GAS_TCMBFLOOR=0 GAS_XH2_0=5e-7 GAS_NDYN=${GAS_NDYN:-12} GAS_JEANS=32 GAS_REGRID=1 GAS_TFF=0.2 GAS_TFFMODE=jeans GAS_TFFSTABLE=0.4 GAS_JCONF=${GAS_JCONF:-0.3} GAS_JRAD=${GAS_JRAD:-40} GAS_B=${GAS_B:-8} GAS_TGTR=${GAS_TGTR:-0.4} GAS_DIAGN=${GAS_DIAGN:-20} GAS_DIAGX=${GAS_DIAGX:-4} GAS_LIMNH=${GAS_LIMNH:-30} GAS_LIMEV=${GAS_LIMEV:-5} GAS_PROBEN=${GAS_PROBEN:-5} GAS_ZSTOP=${GAS_ZSTOP:-10} GAS_MEMREP=1 GAS_SNAPNH=1e2,1e3,1e4,1e5,3e5,1e6 GAS_CKPT_MIN=20 GAS_CKPT_Z=${GAS_CKPT_Z:-22,20} GAS_FINALSNAP=1 GAS_MAXWALL=${GAS_MAXWALL:-14400} JULIA_CUDA_HARD_MEMORY_LIMIT=${GAS_MEMLIM:-44GiB} RUN_TAG=$TAG "$@" numactl --cpunodebind=6 --preferred=6 $HOME/.juliaup/bin/julia -t 8 --project=../p10 run_gas.jl $W/n1prep24 $D $MS $TAG >> $D/$TAG.out 2>&1
echo "===== EXIT $? =====" >> $D/$TAG.out
