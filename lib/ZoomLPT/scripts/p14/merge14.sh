#!/bin/bash
# merged snapshot directories: P13c history (z >= 15; old frame/rule) + part-B outputs (z < 15; dynamic frame); B1 = NDYN 2, B2 = NDYN 1
D=/zpool/nvme/data/tabel_scratch/deepzoom; P=$D/p14
for t in B1 B2; do
  src13=$([ $t = B1 ] && echo $D/p13c/prep/run1 || echo $D/p13c/prep/run_ndyn1)
  m=$P/snaps$t; mkdir -p $m; rm -f $m/*.h5 $m/summary.toml
  for f in $src13/snap_z*.h5 $src13/fine_z*.h5; do ln -sf $f $m/; done
  for f in $P/prep/run$t/snap_z*.h5 $P/prep/run$t/fine_z*.h5; do [ -f $f ] && ln -sf $f $m/; done
  ln -sf $P/prep/run$t/summary.toml $m/summary.toml 2>/dev/null
done
ln -sf $D/p13c/target13c.toml $P/target13c.toml; ln -sf $D/p13c/infall13c.h5 $P/infall13c.h5; ln -sf $D/p13c/infall13c.toml $P/infall13c.toml
