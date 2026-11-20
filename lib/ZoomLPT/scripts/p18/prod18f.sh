#!/bin/bash
# P18f: P18b + one finer force level (0.061 kpc/h = static level 7), grid levels 6,7 streamed with the streamed particles (ADR-0009 S8)
B=/zpool/nvme/data/tabel_scratch/deepzoom/p18f; R=$B/run
export P15_RSEL=0.008 P17_BRACKET_MIN=3e5 P18_LSTAT_MAX=7 P18_STREAM=6,7 P18_CHUNK=16384 P17_PSTREAM=4194304,3 P17_MEMPOLICY=--interleave=all OPENBLAS_NUM_THREADS=4 BAM_TOPDEP64=1 P14_CKPT_EVERY=100
P16_MAXWALL=${MAXWALL:-19000} /zpool/nvme/data/tabel_scratch/deepzoom/p18/bin/gpuwait.sh /home/tabel/Projects/Vespa.jl-stream/lib/ZoomLPT/scripts/p17/run17.sh $R 0 4096 runL28f - 0
echo "[prod] $(date +%T) runL28f $(cat $R/runL28f.done)"
