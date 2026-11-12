#!/bin/bash
G=/zpool/nvme/data/tabel_scratch/deepzoom/gpufft; S=/zpool/nvme/data/tabel_scratch/deepzoom
export JULIA_CUDA_HARD_MEMORY_LIMIT=20GiB
cd "$(dirname "$0")"
NB="numactl --cpunodebind=6,7 --preferred=6"
$NB julia --project=. -t 16 bench_fft.jl 64,128,256,512,768,1024 32 AB 18 > $G/final_acc_f32.txt 2>&1
$NB julia --project=. -t 16 bench_fft.jl 64,128,256,512,1024 64 AB 18 > $G/final_acc_f64.txt 2>&1
$NB julia --project=. -t 16 bench_ooc.jl 512 32 > $G/final_ooc_512_f32.txt 2>&1
$NB julia --project=. -t 16 bench_ooc.jl 512 64 > $G/final_ooc_512_f64.txt 2>&1
P=$S/p1/val/L20/a
SPATH=B $NB julia --project=. -t 16 compare.jl $P $P/log.txt 7 14 cpu 32 64 > $G/final_L20_forcedB.txt 2>&1
D=$S/p8/mh_rn3/music_outside
BOXL=1024.0 $NB julia --project=. -t 16 compare.jl $D $D/music.conf_log.txt 7 28 cpu 32 > $G/final_p8_out.txt 2>&1
$NB julia --project=. -t 16 test_gpu_deepdisp.jl > $G/final_gpu_deepdisp_test.txt 2>&1
