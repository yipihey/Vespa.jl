#!/bin/bash
# Reproduce every number of reports/zoomlpt/T0_music_fields.md (needs MUSIC2 built, ~10 min, CPU only).
# Run from lib/ZoomLPT.  Outputs -> /zpool/nvme/data/tabel_scratch/zoomlpt/wpC/ (MUSIC runs are cached there).
set -e
S=/zpool/nvme/data/tabel_scratch/zoomlpt/wpC; J=~/.juliaup/bin/julia
$J -t 16 --project=scripts scripts/q2_conventions.jl > $S/q2_raw.txt 2>&1
$J -t 16 --project=scripts scripts/q3_filter.jl      > $S/q3_raw.txt 2>&1   # run before q4 (writes the filtered tables)
$J -t 16 --project=scripts scripts/q4_phases.jl      > $S/q4_raw.txt 2>&1
~/.local/share/anaconda3/bin/python3 -I scripts/plot_t0.py $S/q3_raw.txt $S/q4_raw.txt ../../reports/zoomlpt
