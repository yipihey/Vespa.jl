#!/bin/bash
# IC-fast 2 (docs/zoomlpt/reports/IC_fast2.md): the whole level-27 (P17_LEVEL, default 27) fast prep in ONE launcher, CPU and GPU stages overlapped:
#   stage music (CPU, NUMA nodes P17_MUSIC_NODES, default 2,3, 16 threads): ONE MUSIC run writes music_inside/ic.hdf5 and then music_outside/ic.hdf5
#   stage all   (GPU, node 6): starts at once (Julia load, CLASS law), waits for music_inside/ic.hdf5.done, reads it while MUSIC convolves the outside run.
# Round-1 paths stay selectable: P17_MUSIC_COMBINED=0 (two MUSIC runs, then use prep17_fast_music.sh + prep17_fast_gpu.sh), P17_GEO=0, IC_FAST=0 (prepare16).
#   P17_WD (default deepzoom/p17/prep_fast2)  P17_REUSE_MUSIC=1 keeps finished MUSIC output of the same layout.
LEV=${P17_LEVEL:-27}; D=/zpool/nvme/data/tabel_scratch/deepzoom/p17; W=${P17_WD:-$D/prep_fast2}; MN=${P17_MUSIC_NODES:-2,3}; mkdir -p $W; cd $(dirname $0)
NT=7; [ $LEV = 26 ] && NT=6
export P16_LEVEL=$LEV P13_ZEND=15 P13_RF_KPC=32.8247 P13_NTIERS=$NT P13_RT_RL=33 P14_ZRUN=14 P14_ZLAW=8 FFTW_NUM_THREADS=1 OMP_NUM_THREADS=16 IC_FAST=1 P17_MUSIC_COMBINED=1
TGT=${P17_TARGET:-$D/prep_target.toml}
pgrep -u tabel -x 'MUSIC|music_capi|class' > /dev/null && { echo "a MUSIC/class job is running"; exit 1; }
nvidia-smi --query-compute-apps=pid --format=csv,noheader | grep -q . && { echo "GPU busy"; exit 1; }
[ "${P17_REUSE_MUSIC:-0}" = 1 ] || { rm -f $W/music_inside/ic.hdf5.done $W/music_outside/ic.hdf5.done; [ -d $W/music_noise ] && find $W/music_noise -name "*.done" -delete; }
T0=$(date +%s.%N)
( JULIA_CUDA_HARD_MEMORY_LIMIT=2GiB P13_STAGE=music numactl --cpunodebind=$MN --preferred=${MN%%,*} /usr/bin/time -v $HOME/.juliaup/bin/julia -t 16 --project=../p10 prepare17.jl $W $TGT > $W/stage_music.out 2>&1; echo "===== EXIT $? =====" >> $W/stage_music.out ) &
MPID=$!
JULIA_CUDA_HARD_MEMORY_LIMIT=${P17_PREP_GIB:-44}GiB P13_STAGE=all numactl --cpunodebind=6 --preferred=6 /usr/bin/time -v $HOME/.juliaup/bin/julia -t 16 --project=../p10 prepare17.jl $W $TGT > $W/stage_gpu.out 2>&1
echo "===== EXIT $? =====" >> $W/stage_gpu.out
wait $MPID
T1=$(date +%s.%N); echo "wall $(echo "$T1 - $T0" | bc) s" > $W/wall.txt
grep -q "PREP DONE" $W/driver.log && echo PREP_DONE > $W/prep.done
