#!/bin/bash
# P18f analysis: the 7 full snapshots of the two segments (runL28f: z=30,20,18; runL28f2 (restart at step 264): z=17,16,Mcross,15.5), one NUMA pair each
B=/zpool/nvme/data/tabel_scratch/deepzoom/p18f; cd /home/tabel/Projects/Vespa.jl-stream/lib/ZoomLPT/scripts/p16
i=0
for sd in runL28f/snap_z030.0 runL28f/snap_z020.0 runL28f/snap_z018.0 runL28f2/snap_z017.0 runL28f2/snap_z016.0 runL28f2/snap_z015.5 runL28f2/snap_Mcross; do
  s=$(basename $sd); R=$B/run/$(dirname $sd); d=$B/ana/$s; mkdir -p $d; ln -sf $R/$s.h5 $d/; cat $B/run/runL28f/halo_track.csv > $d/halo_track.csv; tail -n +2 $B/run/runL28f2/halo_track.csv >> $d/halo_track.csv
  nodes=$(( (i % 8) * 2 )),$(( (i % 8) * 2 + 1 ))
  numactl --cpunodebind=$nodes --interleave=$nodes env FOF_SUB=8 SKIP_SUBS=1 ~/.local/share/anaconda3/bin/python3 /home/tabel/Projects/Vespa.jl-stream/lib/ZoomLPT/scripts/p18/analyze18.py /zpool/nvme/data/tabel_scratch/deepzoom/p18/prep2 $d $d/ana.json 0.061 > $d/ana.out 2>&1 &
  i=$((i+1))
done; wait; echo ALLDONE > $B/ana/ana.done
