#!/bin/bash
# B4: sysimage of the STABLE dependency stack only (CUDA, KernelAbstractions, FFTW, HDF5, ...); BlockAMR / ZoomLPT / ChemistryKernels / GasZoomRun stay
# pkgimages (they change daily).  usage: mk_sysimage_gas.sh <trace-compile file from a short run> <out.so> [project dir = the run env]
# The trace is filtered to statements that do not mention our packages.  Run on CPUs off NUMA node 6; ~10-20 min.  Use: julia -J <out.so> --project=<run env> ...
# Rebuild when Pkg changes the stable stack (CUDA/KA/HDF5/FFTW versions); NOT when BlockAMR/ZoomLPT change.
T=$(readlink -f $1); OUT=$(readlink -f $2); PRJ=$(readlink -f ${3:-/zpool/nvme/data/tabel_scratch/chem_unified/env_gas_l29gs}); E=/zpool/nvme/data/tabel_scratch/icspeed/sysimg/env
F=${OUT%.so}.statements.jl; grep -v -E "BlockAMR|ZoomLPT|ChemistryKernels|GasZoomRun|StreamFFT|Panphasia|CodeBridge|MusicLib|DiscoDJNative|EmissionKernels|Main\.|var\"#" $T > $F
echo "statements: $(wc -l < $T) -> $(wc -l < $F) (stable stack only)"
cd $E && numactl --cpunodebind=9,10,11,12 --membind=9,10,11,12 $HOME/.juliaup/bin/julia --project=. -t 16 -e '
using PackageCompiler
create_sysimage([:CUDA, :KernelAbstractions, :FFTW, :HDF5, :Statistics, :LinearAlgebra, :Dates, :Serialization, :Printf, :TOML]; sysimage_path=ARGS[2], project=ARGS[3], precompile_statements_file=ARGS[1])
' $F $OUT $PRJ
echo "===== EXIT $? ====="
