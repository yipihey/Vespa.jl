#!/bin/bash
# ic-l29: mask-tier prep (usage: prep_mask.sh LEVEL WORKDIR [mask cells.h5]); n1_prep.sh with P17_MASK.  Original header:
# IC-fast 2 (docs/zoomlpt/reports/IC_fast2.md): the whole level-27 (P17_LEVEL, default 27) fast prep in ONE launcher, CPU and GPU stages overlapped:
#   stage music (CPU, NUMA nodes P17_MUSIC_NODES, default: the 4 least-loaded nodes at launch other than 6 (pick_nodes.py), P17_MUSIC_THREADS = 32 threads
#     (IC-fast 3: MUSIC's [execution] NumThreads; L27 noise-only 420 s at 16 threads, 207 s at 32 on 4 nodes, 277 s at 64 on 8): the PANPHASIA noise dump
#   stage all   (GPU, node 6): starts at once (Julia load, CLASS law), waits for music_inside/ic.hdf5.done, reads it while MUSIC convolves the outside run.
# Round-1 paths stay selectable: P17_MUSIC_COMBINED=0 (two MUSIC runs, then use prep17_fast_music.sh + prep17_fast_gpu.sh), P17_GEO=0, IC_FAST=0 (prepare16).
#   P17_WD (default deepzoom/p17/prep_fast2)  P17_REUSE_MUSIC=1 keeps finished MUSIC output of the same layout.
LEV=${1:?level}; W=${2:?workdir}; export P17_MASK=${3:-/zpool/nvme/data/tabel_scratch/deepzoom/gas/mask/c5b_lag3_cells.h5}; export P17_MASK_DIL=${P17_MASK_DIL:-2} P17_MASK_BUF=${P17_MASK_BUF:-auto}; D=/zpool/nvme/data/tabel_scratch/deepzoom/p17; MN=${P17_MUSIC_NODES:-$($(dirname $0)/../p17/pick_nodes.py 4 ${P17_MUSIC_EXCLUDE:-6})}; mkdir -p $W; cd $(dirname $0)/../p17
NT=${P17_NTIERS:-6}; LMIN=9      # ic-l29: NT = number of SPHERICAL tiers (the level-24 run has 6); the K = LEV-24 finest tiers are the mask tiers
NT=${P17_NTIERS:-$NT}; LMIN=${P13_LEVELMIN:-$LMIN}
# Panphasia GPU (docs/zoomlpt/reports/Panphasia_GPU.md): the white noise on the device (lib/Panphasia) by default for fresh runs; P17_NOISE_GEN=music = MUSIC's dump
export P17_NOISE_GEN=${P17_NOISE_GEN:-gpu}
export DEEPDISP_OOC_GROUP=${DEEPDISP_OOC_GROUP:-1}      # ic-l29: pinned Path-B pools halved at the host-resident levels (IC_fast5 option, measured on the L28 species chain)
export P13_LEVELMIN=${LMIN:-9} P16_LEVEL=$LEV P13_ZEND=${P13_ZEND:-10} P13_RF_KPC=${P13_RF_KPC:-150} P13_NTIERS=$NT P13_RT_RL=${P13_RT_RL:-16.5} P14_ZRUN=${P14_ZRUN:-10} P14_ZLAW=8 FFTW_NUM_THREADS=1 OMP_NUM_THREADS=16 IC_FAST=1 P17_MUSIC_COMBINED=1
TGT=/zpool/nvme/data/tabel_scratch/deepzoom/gas/deep/n1/target.toml
pgrep -u tabel -x 'MUSIC|music_capi|class' > /dev/null && { echo "a MUSIC/class job is running"; exit 1; }
[ "${P17_REUSE_MUSIC:-0}" = 1 ] || { rm -f $W/music_inside/ic.hdf5.done $W/music_outside/ic.hdf5.done; [ -d $W/music_noise ] && find $W/music_noise -name "*.done" -delete; }
# IC-fast 4: memory policy of the GPU stage.  --preferred=6 at level 28 (~0.8 TB) fills node 6 and its neighbours and the kernel's per-node reclaim then
# SWAPPED 474 GB of the process out while 1.2 TB was free (swap-in at 0.19 GB/s): interleave over all nodes from level 28 on (CPU binding unchanged).
GPUMEM=${P17_GPU_MEMPOLICY:---preferred=6}; [ $LEV -ge 28 ] && GPUMEM=${P17_GPU_MEMPOLICY:---interleave=all}
T0=$(date +%s.%N)
echo "MUSIC stage: nodes $MN, ${P17_MUSIC_THREADS:-32} threads" > $W/music_nodes.txt
( JULIA_CUDA_HARD_MEMORY_LIMIT=2GiB P13_STAGE=music P17_MUSIC_THREADS=${P17_MUSIC_THREADS:-32} numactl --cpunodebind=$MN --membind=$MN /usr/bin/time -v $HOME/.juliaup/bin/julia -t 16 --project=../p10 prepare17.jl $W $TGT > $W/stage_music.out 2>&1; echo "===== EXIT $? =====" >> $W/stage_music.out ) &
MPID=$!
JULIA_CUDA_HARD_MEMORY_LIMIT=${P17_PREP_GIB:-40}GiB P13_STAGE=all flock /zpool/nvme/data/tabel_scratch/gpu.lock numactl --cpunodebind=${P17_GPU_NODES:-6} $GPUMEM /usr/bin/time -v $HOME/.juliaup/bin/julia ${P17_JULIA_FLAGS:-} -t ${P17_GPU_THREADS:-16} --project=../p10 prepare17.jl $W $TGT > $W/stage_gpu.out 2>&1
echo "===== EXIT $? =====" >> $W/stage_gpu.out
wait $MPID
T1=$(date +%s.%N); echo "wall $(echo "$T1 - $T0" | bc) s" > $W/wall.txt
grep -q "PREP DONE" $W/driver.log && echo PREP_DONE > $W/prep.done
