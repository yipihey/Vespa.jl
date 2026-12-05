#!/bin/bash
# Sysimage of the block-local IC stage (PackageCompiler, trace-compile statements of a real run): usage mk_sysimage.sh <trace.jl> <out.so>
# The ZoomLPT / Panphasia / StreamFFT sources are baked into the image: rebuild after ANY change under lib/ (the output name should carry the git hash).
T=$(readlink -f $1); OUT=$(readlink -f $2); E=/zpool/nvme/data/tabel_scratch/icspeed/sysimg/env; P10=$(cd $(dirname $0)/../p10 && pwd)
cd $E && julia --project=. -t 16 -e '
using PackageCompiler
create_sysimage([:ZoomLPT, :Panphasia, :StreamFFT, :CUDA, :KernelAbstractions, :FFTW, :HDF5]; sysimage_path=ARGS[2], project=ARGS[3], precompile_statements_file=ARGS[1])
' $T $OUT $P10
