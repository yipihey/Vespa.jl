#!/bin/bash
# block-local species ICs of a block-local prep under the gpu.lock.  usage: species_bl.sh PREPDIR OUTDIR     (env: BL_B BL_BR SPEC_ONLY GPU nodes P17_GPU_NODES)
P=$1; O=$2; mkdir -p $O; cd $(dirname $0)/../species
export BL_CHILD_MIN_CELLS=${BL_CHILD_MIN_CELLS:-1e9} JULIA_CUDA_HARD_MEMORY_LIMIT=${GATE_GIB:-44}GiB OPENBLAS_NUM_THREADS=2 SPEC_NOVAL=1 DEEPDISP_OOC_GROUP=1 BL_B=${BL_B:-192} BL_BR=${BL_BR:-128} FFTW_NUM_THREADS=1
until [ -e $P/prep.done ]; do sleep 30; done
flock /zpool/nvme/data/tabel_scratch/gpu.lock bash -c "numactl --cpunodebind=${P17_GPU_NODES:-2,3,4,5,6,7} --interleave=all \$HOME/.juliaup/bin/julia ${SPEC_JULIA_FLAGS:-} -t 48 --project=../p10 species_bl.jl $P $P/music_noise $O > $O/species.out 2>&1; echo \"===== EXIT \$? =====\" >> $O/species.out"
