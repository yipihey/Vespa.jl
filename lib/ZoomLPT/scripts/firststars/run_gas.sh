#!/bin/bash
# usage: run_gas.sh <ics directory> <run directory> <start|collapse> [NAME=value ...]
# Gas run (dark matter + baryons, H2/HD chemistry, adaptive refinement) from the initial conditions of make_ics.sh. Run setup.sh first.
#   start     z = 200 to a peak density of nH = 1e3 cm^-3, with checkpoints at z = 25, 22, 21.5
#   collapse  from the last checkpoint of "start" (or GAS_RESTART=<file>) to nH = 1e7: more dark-matter resolution in the halo, AMR levels streamed from host memory
# The baryons start with their own density and velocity fields, so the dark matter - baryon streaming velocity is included (9.1 km/s at z = 200 in this region).
#   GAS_VBC=0     control run: without the mean streaming velocity and the mean displacement it has caused. Give it to "start"; "collapse" takes it over.
#   MAXSTEPS=<n>  stop at step n, counted from z = 200 (0: no limit)     GAS_NHSTOP=<nH>, GAS_ZSTOP=<z>  other end points     GAS_JEANS=<n>  cells per Jeans length (64)
# Any GAS_*, BAM_* or JULIA_* setting (except BAM_LIMITER, see README) can be given as NAME=value; it replaces the setting below. JULIA, NUMA and GPU_LOCK as in make_ics.sh.
# Results in <run directory>/<phase>/: steps.csv (one line per output step), levels.csv, snap_*.jls, ckpt*.jls; log in <run directory>/<phase>.out
set -e -o pipefail
HERE=$(cd "$(dirname "$0")" && pwd); S=$(dirname "$HERE"); PH=$3
[ -n "$PH" ] || { sed -n 2,11p "$0"; exit 1; }
case $PH in start|collapse) ;; *) echo "phase start or collapse"; exit 1;; esac
[ -e "$1/species/species.jls" ] && [ -e "$1/ics/run.toml" ] && [ -e "$1/table.h5" ] || { echo "$1 is not a complete directory of make_ics.sh"; exit 1; }
I=$(cd "$1" && pwd); mkdir -p "$2"; O=$(cd "$2" && pwd); shift 3; JULIA=${JULIA:-julia}
for a in "$@"; do [[ $a =~ ^[A-Z][A-Z0-9_]*= ]] || { echo "not NAME=value: $a"; exit 1; }; done
{ [ -e "$O/$PH.out" ] || [ -e "$O/$PH" ]; } && { echo "$O/$PH exists: use a new directory"; exit 1; }
LOCK=(); [ -n "$GPU_LOCK" ] && LOCK=(flock "$GPU_LOCK")
SET=(GAS_SPEC="$I/species/species.jls" GAS_IC=species GAS_VBC=1 GAS_BARYONFRAME=1 GAS_LEVELSTEP=1 GAS_TCMBFLOOR=0 GAS_XH2_0=5e-7
     GAS_B=8 GAS_NDYN=22 GAS_LSTATCAP=5 GAS_INITREGRID=7 GAS_REGRID=1 GAS_RGMODE=adaptive GAS_NREF=32 GAS_NREFCAP=2 GAS_MASSEXP=-0.5
     GAS_JEANS=64 GAS_JFLOOR=450 GAS_JCONF=0.3 GAS_JRAD=20 GAS_TFF=0.2 GAS_TFFMODE=jeans GAS_TFFSTABLE=0.4 GAS_TGTR=1.0 GAS_LIMNH=30 GAS_LIMEV=5 GAS_PROBEN=5
     GAS_HF=1 GAS_HFMON=1 GAS_CONTAM=0 GAS_PSTREAM=4194304,3 GAS_DIAGN=20 GAS_DIAGX=4 GAS_MEMREPORT=1 GAS_TIMERS=1 GAS_ZSTOP=10
     BAM_SLIM=1 BAM_SELMASK=0 BAM_PLEAN=0 BAM_COMPACT=0 BAM_DEPINT=1 BAM_CKPT_CHUNKED=1 BAM_PHI_OFFSET=1 BAM_FRESH_PGHOST=1 OPENBLAS_NUM_THREADS=2)
if [ "$PH" = start ]; then
  SET+=(GAS_NHSTOP=1e3 GAS_SNAPNH=1e2,1e3 GAS_CKPT_Z=25,22,21.5 GAS_CKPT_MIN=0 GAS_WALLCKPT=0 GAS_FINALSNAP=0 JULIA_CUDA_HARD_MEMORY_LIMIT=44GiB JULIA_CUDA_GC_EARLY=true)
  for a in "$@"; do case $a in GAS_VBC=*) V=$a;; esac; done; echo "${V:-GAS_VBC=1}" > "$O/streaming.txt"
else
  R=$(ls "$O"/start/ckpt_z*.jls 2>/dev/null | sort -V | head -1 || true); G=; for a in "$@"; do case $a in GAS_RESTART=*) G=1;; esac; done
  [ -n "$R$G" ] || { echo "no checkpoint in $O/start: run start first, or give GAS_RESTART=<file>"; exit 1; }
  SET+=(GAS_RESTART="$R" GAS_NHSTOP=1e7 GAS_SNAPNH=1e3,1e4,1e5,1e6,1e7 GAS_CKPT_MIN=240 GAS_CKPT_Z= GAS_WALLCKPT=1 GAS_FINALSNAP=1
        GAS_NREFP=8 GAS_NREFP_R200=1 GAS_NREFP_BUF=0.5 GAS_JEANS_TFIX=200 BAM_FRESH_NEWS=1 GAS_STREAM=auto:5 BAM_STREAM_SHARE=1 BAM_STREAM_HOSTMETA=1 BAM_STREAM_HOSTFB=1
        BAM_PSG_OVF=33554432 BAM_PSG_INCR=1 BAM_STREAM_PACKPARENT=1 BAM_STREAM_SEG=1 BAM_STREAM_INCR=1 JULIA_CUDA_HARD_MEMORY_LIMIT=40GiB JULIA_CUDA_GC_EARLY=false)
  if [ -e "$O/streaming.txt" ]; then SET+=("$(cat "$O/streaming.txt")"); fi
fi
MAXSTEPS=0; for a in "$@"; do case $a in MAXSTEPS=*) MAXSTEPS=${a#*=};; esac; done
echo "$(date +%T) gas run, phase $PH: log $O/$PH.out"
set +e
env "${SET[@]}" "$@" "${LOCK[@]}" $NUMA "$JULIA" -t 8 --project="$HERE/gas" "$S/gas/run_gas_pkg.jl" "$I/ics" "$O" "$MAXSTEPS" "$PH" > "$O/$PH.out" 2>&1; E=$?
echo "===== EXIT $E =====" >> "$O/$PH.out"
grep -m1 "v_bc(species)" "$O/$PH.out"; grep -m1 "outside: T0" "$O/$PH.out"
echo "$(date +%T) RUN_GAS $([ $E = 0 ] && echo DONE || echo "FAILED (exit $E)"): $O/$PH"; exit $E
