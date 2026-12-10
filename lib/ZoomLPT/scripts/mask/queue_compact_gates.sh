#!/bin/bash
# BAM_COMPACT gates, sequential (each run takes gpu.lock itself): baseline (legacy layout) then compact, then the particle comparison
M=$(cd $(dirname $0) && pwd); R=/zpool/nvme/data/tabel_scratch/deepzoom/gas/deep/n3/chemfix; Q=/zpool/nvme/data/tabel_scratch/vespa_l29gs_compact
bash $M/gate_compact.sh ${1:-cg_base} 0 > $Q/${1:-cg_base}.launch.log 2>&1
bash $M/gate_compact.sh ${2:-cg_comp} 1 > $Q/${2:-cg_comp}.launch.log 2>&1
$HOME/.juliaup/bin/julia $M/cmp_pdump.jl $R/${1:-cg_base}/${1:-cg_base}/pdump.bin $R/${2:-cg_comp}/${2:-cg_comp}/pdump.bin 28 > $Q/cmp_pdump.out 2>&1
echo "===== EXIT queue =====" >> $Q/cmp_pdump.out
