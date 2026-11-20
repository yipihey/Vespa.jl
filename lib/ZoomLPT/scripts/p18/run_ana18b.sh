#!/bin/bash
B=/zpool/nvme/data/tabel_scratch/deepzoom/p18; R=/zpool/nvme/data/tabel_scratch/deepzoom/p18/run3/runL28b; cd /home/tabel/Projects/Vespa.jl-stream/lib/ZoomLPT/scripts/p16
i=0
for s in snap_Mcross snap_z030.0 snap_z015.5 snap_z016.0 snap_z017.0 snap_z018.0 snap_z020.0; do
  d=/zpool/nvme/data/tabel_scratch/deepzoom/p18/ana_b/$s; mkdir -p $d; ln -sf $R/$s.h5 $d/; cp $R/halo_track.csv $d/
  nodes=$(( (i % 8) * 2 )),$(( (i % 8) * 2 + 1 ))
  numactl --cpunodebind=$nodes --interleave=$nodes env FOF_SUB=8 SKIP_SUBS=1 ~/.local/share/anaconda3/bin/python3 /home/tabel/Projects/Vespa.jl-stream/lib/ZoomLPT/scripts/p18/analyze18.py /zpool/nvme/data/tabel_scratch/deepzoom/p18/prep2 $d $d/ana.json 0.122 > $d/ana.out 2>&1 &
  i=$((i+1))
done; wait; echo ALLDONE > /zpool/nvme/data/tabel_scratch/deepzoom/p18/ana_b/ana.done
