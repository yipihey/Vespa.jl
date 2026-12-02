#!/bin/bash
# ic-l29: the GPU gates of the mask ICs at a small level count, ONE lock slot.  usage: gates_gpu.sh PREPDIR OUTDIR
# (1) test_mask_gpu.jl cuda  (CUDA F32 vs CPU F64 chains on the mask geometry)   (2) species_ics.jl on the mask prep (CDM + baryon species per refined level)
P=$1; O=$2; mkdir -p $O; cd $(dirname $0)
export JULIA_CUDA_HARD_MEMORY_LIMIT=${GATE_GIB:-40}GiB OPENBLAS_NUM_THREADS=2 SPEC_NOVAL=1
flock /zpool/nvme/data/tabel_scratch/gpu.lock bash -c "
numactl --cpunodebind=6 --preferred=6 \$HOME/.juliaup/bin/julia -t 8 --project=../p10 test_mask_gpu.jl cuda > $O/test_mask_gpu.out 2>&1; echo \"===== EXIT \$? =====\" >> $O/test_mask_gpu.out
cd ../species && numactl --cpunodebind=6 --preferred=6 \$HOME/.juliaup/bin/julia -t 8 --project=../p10 species_ics.jl $P $P/music_noise $O/species > $O/species.out 2>&1; echo \"===== EXIT \$? =====\" >> $O/species.out"
