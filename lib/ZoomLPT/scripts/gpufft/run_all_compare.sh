#!/bin/bash
# sequential (one Julia process at a time) DeepDisp GPU-vs-CPU comparisons; logs in the scratch dir
G=/zpool/nvme/data/tabel_scratch/deepzoom/gpufft; S=/zpool/nvme/data/tabel_scratch/deepzoom
export JULIA_CUDA_HARD_MEMORY_LIMIT=20GiB
cd "$(dirname "$0")"
D=$S/p8/mh_rn3/music_outside
BOXL=1024.0 julia --project=. -t 16 compare.jl $D $D/music.conf_log.txt 7 28 cpu 32 > $G/cmp_p8_out_f32_v4.txt 2>&1
for L in L33 L48; do
  P=$S/p1/val/$L/a
  BOXL=100.0 julia --project=. -t 16 compare.jl $P $P/log.txt 7 99 cpu 32 > $G/cmp_${L}_f32.txt 2>&1
done
P=$S/p1/p1b/wimp_L31_cut
BOXL=100.0 julia --project=. -t 16 compare.jl $P $P/log.txt 7 99 cpu 32 > $G/cmp_wimp_f32.txt 2>&1
