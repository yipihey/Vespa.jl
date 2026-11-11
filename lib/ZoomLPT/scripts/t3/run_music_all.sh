#!/bin/bash
# sequential MUSIC runs (one Julia/MUSIC process at a time, <= 16 threads) with a watchdog; retries on hang
cd ~/Projects/Vespa.jl
for h in "$@"; do
  for attempt in 1 2 3; do
    timeout 1800 ~/.juliaup/bin/julia -t 4 --project=/zpool/nvme/data/tabel_scratch/zoomlpt/wpJ/env_music lib/ZoomLPT/scripts/t3/music_conv.jl $h > /zpool/nvme/data/tabel_scratch/zoomlpt/wpJ/logs/music_$h.log 2>&1 && break
    echo "attempt $attempt failed for $h" >> /zpool/nvme/data/tabel_scratch/zoomlpt/wpJ/logs/music_retries.log
  done
done
