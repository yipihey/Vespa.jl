#!/bin/bash
B=/zpool/nvme/data/tabel_scratch/deepzoom/p18; R=$B/run3
export P15_RSEL=0.008 P17_BRACKET_MIN=3e5 P18_LSTAT_MAX=6 P17_PSTREAM=4194304,3 P17_MEMPOLICY=--interleave=all OPENBLAS_NUM_THREADS=4 BAM_TOPDEP64=1
P16_MAXWALL=${MAXWALL:-7000} $B/bin/gpuwait.sh /home/tabel/Projects/Vespa.jl-stream/lib/ZoomLPT/scripts/p17/run17.sh $R 0 512 runL28b $R/movie_stream 0
echo "[prod] $(date +%T) runL28b $(cat $R/runL28b.done)"
