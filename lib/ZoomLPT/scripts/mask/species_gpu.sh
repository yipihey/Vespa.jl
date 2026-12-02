#!/bin/bash
# ic-l29: species ICs of a mask prep under the gpu.lock.  usage: species_gpu.sh PREPDIR OUTDIR
P=$1; O=$2; mkdir -p $O; cd $(dirname $0)/../species
export JULIA_CUDA_HARD_MEMORY_LIMIT=${GATE_GIB:-40}GiB OPENBLAS_NUM_THREADS=2 SPEC_NOVAL=1 DEEPDISP_OOC_GROUP=${DEEPDISP_OOC_GROUP:-1}      # group = 1: one Path-B output spectrum pinned at a time (L28 species: pinned 308 -> 113 GB, hwm 561 -> ~340 GB, faster)
until [ -e $P/prep.done ]; do sleep 30; done      # wait for the prep (prep_mask.sh writes prep.done)
flock /zpool/nvme/data/tabel_scratch/gpu.lock bash -c "numactl --cpunodebind=6 --interleave=all \$HOME/.juliaup/bin/julia -t 8 --project=../p10 ${SPEC_SCRIPT:-species_ics.jl} $P $P/music_noise $O > $O/species.out 2>&1; echo \"===== EXIT \$? =====\" >> $O/species.out"
