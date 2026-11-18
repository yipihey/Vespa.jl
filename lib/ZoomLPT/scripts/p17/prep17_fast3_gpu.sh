#!/bin/bash
# IC-fast 3 (docs/zoomlpt/reports/IC_fast3.md): the GPU stage alone (stage all) on an EXISTING MUSIC noise dump (no MUSIC run): P17_NOISE = the dump directory
# (noise_LXX.bin + .done, meta.txt, tf1/tf2.bin), linked as <wd>/music_noise; the small MUSIC files (conf log: domain shift, D+) from P17_MUSIC_SMALL (prep_fast2/music_inside).
#   P17_LEVEL (27)  P17_WD (deepzoom/p17/prep_fast3)  any prepare17 env (P17_CACHE, P17_STOP, P17_SINGLE, ...) passes through.
LEV=${P17_LEVEL:-27}; D=/zpool/nvme/data/tabel_scratch/deepzoom/p17; W=${P17_WD:-$D/prep_fast3}; mkdir -p $W/music_inside; cd $(dirname $0)
NT=7; LMIN=9; [ $LEV = 26 ] && NT=6
# IC-fast 4: level 28 has no valid layout with levelmin 9 (the MUSIC half-box rule needs >= 10 tiers, 10 tiers break the Phi_ext / coarse-tile rule at
# the final R_T = r_tau ~ 27.7 R_L): levelmin 10 (1024^3 top grid), 9 tiers (padding 144 at the design R_T, 133 at the final one)
[ $LEV = 28 ] && { NT=9; LMIN=10; }
NT=${P17_NTIERS:-$NT}; LMIN=${P13_LEVELMIN:-$LMIN}
export P13_LEVELMIN=${LMIN:-9} P16_LEVEL=$LEV P13_ZEND=15 P13_RF_KPC=32.8247 P13_NTIERS=$NT P13_RT_RL=33 P14_ZRUN=14 P14_ZLAW=8 FFTW_NUM_THREADS=1 OMP_NUM_THREADS=16 IC_FAST=1 P17_MUSIC_COMBINED=1
TGT=${P17_TARGET:-$D/prep_target.toml}
N=${P17_NOISE:?set P17_NOISE}; S=${P17_MUSIC_SMALL:-$D/prep_fast2/music_inside}
[ -e $W/music_noise ] || ln -s $N $W/music_noise
for f in music.conf music.conf_log.txt input_powerspec.txt; do cp $S/$f $W/music_inside/; done
nvidia-smi --query-compute-apps=pid --format=csv,noheader | grep -q . && { echo "GPU busy"; exit 1; }
# IC-fast 4: memory policy of the GPU stage.  --preferred=6 at level 28 (~0.8 TB) fills node 6 and its neighbours and the kernel's per-node reclaim then
# SWAPPED 474 GB of the process out while 1.2 TB was free (swap-in at 0.19 GB/s): interleave over all nodes from level 28 on (CPU binding unchanged).
GPUMEM=${P17_GPU_MEMPOLICY:---preferred=6}; [ $LEV -ge 28 ] && GPUMEM=${P17_GPU_MEMPOLICY:---interleave=all}
T0=$(date +%s.%N)
JULIA_CUDA_HARD_MEMORY_LIMIT=${P17_PREP_GIB:-44}GiB P13_STAGE=all numactl --cpunodebind=6 $GPUMEM /usr/bin/time -v $HOME/.juliaup/bin/julia -t 16 --project=../p10 prepare17.jl $W $TGT > $W/stage_gpu.out 2>&1
echo "===== EXIT $? =====" >> $W/stage_gpu.out
T1=$(date +%s.%N); echo "wall $(echo "$T1 - $T0" | bc) s" > $W/wall.txt
grep -q "PREP DONE" $W/driver.log && echo PREP_DONE > $W/prep.done
