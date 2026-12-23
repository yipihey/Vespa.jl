#!/bin/bash
# usage: setup.sh      Clones the other repositories next to this Vespa.jl clone, builds MUSIC, unpacks the CLASS tables, installs the Julia packages.
# The clone must be named Vespa.jl. Needs git, cmake, C/C++/Fortran compilers, HDF5, GSL, xz and Julia 1.12. JULIA=<path> selects the julia command.
set -e
HERE=$(cd "$(dirname "$0")" && pwd); VESPA=$(cd "$HERE/../../../.." && pwd); TOP=$(dirname "$VESPA"); JULIA=${JULIA:-julia}
[ "$(basename "$VESPA")" = Vespa.jl ] || { echo "the clone must be named Vespa.jl, not $(basename "$VESPA")"; exit 1; }
get() { # repository, branch: an existing clone is used as it is
  if [ -e "$TOP/$1" ]; then echo "using $TOP/$1 ($(git -C "$TOP/$1" rev-parse --abbrev-ref HEAD), expected $2)"
  else git clone --branch "$2" "https://github.com/yipihey/$1.git" "$TOP/$1"; fi; }
get music music2-deep-gpuref; get Music.jl baryon-ic; get ChemistryKernels.jl high-density; get EmissionKernels.jl main; get DiscoDJ.jl main
cd "$TOP/music"
if [ ! -x build/MUSIC ]; then
  [ -f "${FFTW_PIC:-$HOME/.local/fftw-pic}/lib/libfftw3.a" ] || bash deps/build_fftw_pic.sh
  bash deps/build_music_linux.sh
fi
[ -f "$TOP/class_tables/p13_background.dat" ] || examples/vespa_p13/class/unpack.sh "$TOP/class_tables"
export MUSIC_LIB="$TOP/music/build/libmusic_capi.so"
"$JULIA" --project="$VESPA/lib/ZoomLPT/scripts/p10" -e 'using Pkg; Pkg.instantiate(); using ZoomLPT, BlockAMR, MusicLib, CUDA; println("CUDA functional: ", CUDA.functional())'
echo "SETUP DONE in $TOP"
