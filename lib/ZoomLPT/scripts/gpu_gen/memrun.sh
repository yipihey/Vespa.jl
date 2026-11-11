#!/bin/sh
# usage: memrun.sh <logfile> cmd...   -- runs cmd, samples nvidia-smi every 0.2 s, appends "PEAK_MIB n" to logfile
log=$1; shift
base=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)
( while true; do nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits; sleep 0.2; done > $log.mem ) &
P=$!
"$@" > $log 2>&1
kill $P 2>/dev/null; wait $P 2>/dev/null
echo "baseline_MiB $base PEAK_MIB $(sort -n $log.mem | tail -1)" >> $log
