#!/bin/bash
# P18f restart from the step-264 fail-save checkpoint of runL28f (tracker OOM at 8.6e7 selected particles; run17.jl tracker now sorts the prefix first).
# MAXS = 150 steps (crossing expected near step 393): the segment stops shortly after the 1e6 Msun crossing (cost gate: whole run would exceed 4.5 GPU-h).
B=/zpool/nvme/data/tabel_scratch/deepzoom/p18f; R=$B/run
export P15_RSEL=0.008 P17_BRACKET_MIN=3e5 P18_LSTAT_MAX=7 P18_STREAM=6,7 P18_CHUNK=16384 P17_PSTREAM=4194304,3 P17_MEMPOLICY=--interleave=all OPENBLAS_NUM_THREADS=4 BAM_TOPDEP64=1 P14_CKPT_EVERY=100
export P13C_RESTART=$R/runL28f/ckpt_latest.h5
P16_MAXWALL=${MAXWALL:-9000} /zpool/nvme/data/tabel_scratch/deepzoom/p18/bin/gpuwait.sh /home/tabel/Projects/Vespa.jl-stream/lib/ZoomLPT/scripts/p17/run17.sh $R 0 4096 runL28f2 - 150
echo "[prod] $(date +%T) runL28f2 $(cat $R/runL28f2.done)"
