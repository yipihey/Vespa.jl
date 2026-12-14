#!/bin/bash
# slicesdm_chain.sh <slices_dm dir> <tag=snap.jls>...  -- sequential extract + make per snapshot (one heavy process at a time)
S=$1; shift; HERE="$(dirname "$0")"
for a in "$@"; do
  tag=${a%%=*}; snap=${a#*=}
  [ -f $S/data/${tag}_slices.h5 ] && { echo "skip $tag"; continue; }
  $HERE/slicesdm_extract.sh $snap $S/data/$tag.h5 > $S/logs/ex_$tag.log 2>&1
  tail -1 $S/logs/ex_$tag.log | grep -q "EXIT 0" || { echo "extract $tag failed"; continue; }
  $HERE/slicesdm_make.sh $S/data/$tag.h5 $S/data/${tag}_slices.h5 > $S/logs/mk_$tag.log 2>&1
done
echo "===== EXIT $? ====="
