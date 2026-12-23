#!/bin/bash
# usage: setup.sh      Clones the other repositories next to this Vespa.jl clone, builds MUSIC, unpacks the CLASS tables, installs the Julia packages.
# The clone must be named Vespa.jl. Needs git, cmake, C/C++/Fortran compilers, HDF5, GSL, xz and Julia 1.12. JULIA=<path> selects the julia command.
set -e
HERE=$(cd "$(dirname "$0")" && pwd); VESPA=$(cd "$HERE/../../../.." && pwd); TOP=$(dirname "$VESPA"); JULIA=${JULIA:-julia}
[ "$(basename "$VESPA")" = Vespa.jl ] || { echo "the clone must be named Vespa.jl, not $(basename "$VESPA")"; exit 1; }
get() { # repository, branch, directory (default: the repository name): an existing clone is used as it is
  local d=$TOP/${3:-$1}
  if [ -e "$d" ]; then echo "using $d ($(git -C "$d" rev-parse --abbrev-ref HEAD), expected $2)"
  else git clone --branch "$2" "https://github.com/yipihey/$1.git" "$d"; fi; }
get music music2-deep-gpuref; get music music2-deep-fast music-fast; get Music.jl baryon-ic; get ChemistryKernels.jl high-density; get EmissionKernels.jl main; get DiscoDJ.jl main
cd "$TOP/music"
if [ ! -x build/MUSIC ]; then
  [ -f "${FFTW_PIC:-$HOME/.local/fftw-pic}/lib/libfftw3.a" ] || bash deps/build_fftw_pic.sh "${FFTW_PIC:-$HOME/.local/fftw-pic}"
  bash deps/build_music_linux.sh
fi
if [ ! -x "$TOP/music-fast/build/MUSIC" ]; then    # second MUSIC, for make_ics.sh: writes the grid metadata and transfer-function tables for the GPU code
  ( [ -f /opt/rh/gcc-toolset-11/enable ] && source /opt/rh/gcc-toolset-11/enable
    cmake -S "$TOP/music-fast" -B "$TOP/music-fast/build" -DCMAKE_BUILD_TYPE=Release -DENABLE_CLASS=ON -DENABLE_HYREC=ON -DENABLE_PANPHASIA=ON -DENABLE_TESTS=OFF \
          -DFETCHCONTENT_SOURCE_DIR_CLASS="$TOP/music/build/_deps/class-src"
    cmake --build "$TOP/music-fast/build" --target MUSIC -j "$(nproc)" )
fi
[ -f "$TOP/class_tables/p13_background.dat" ] || examples/vespa_p13/class/unpack.sh "$TOP/class_tables"
export MUSIC_LIB="$TOP/music/build/libmusic_capi.so"
"$JULIA" --project="$VESPA/lib/ZoomLPT/scripts/p10" -e 'using Pkg; Pkg.instantiate(); using ZoomLPT, BlockAMR, MusicLib, CUDA; println("CUDA functional: ", CUDA.functional())'
"$JULIA" --project="$HERE/gas" -e 'using Pkg; Pkg.instantiate(); using GasZoomRun; println("gas driver loaded")'
echo "SETUP DONE in $TOP"
