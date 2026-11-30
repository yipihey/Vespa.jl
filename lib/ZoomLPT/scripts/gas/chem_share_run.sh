#!/bin/bash
# chem_share_run.sh TAG CKPT MAXSTEP_ABS SOLVER(subcycle|unified|new|legacy) -- measurement: chem_level! share of the gas step (GAS_TIMERS=1) for the n3 J32 config (bench_run.sh config, NDYN=14 = lmax 19),
# restarted from CKPT to absolute step MAXSTEP_ABS.  SOLVER=unified runs chem_level!(...; solver=:unified) via a generated copy of run_gas.jl (chemkw override).  Call under flock gpu.lock.
TAG=$1; CKP=$2; MS=$3; SOLV=${4:-subcycle}
W=/zpool/nvme/data/tabel_scratch/deepzoom/gas; D=/zpool/nvme/data/tabel_scratch/chem_unified/step_share; mkdir -p $D; cd $(dirname $0)
SCRIPT=run_gas.jl; PROJ=../p10
if [ "$SOLV" = unified ]; then
  SCRIPT=run_gas_unifiedchem.jl; PROJ=/zpool/nvme/data/tabel_scratch/chem_unified/env_gas   # p10 clone with ChemistryKernels -> the high-density worktree (has :unified)
  sed 's/^chemkw = get(ENV, "GAS_NOCHEM", "0") == "1" ? nothing : (;)/chemkw = get(ENV, "GAS_NOCHEM", "0") == "1" ? nothing : (; solver = :unified, unified_rtol = parse(Float64, get(ENV, "GAS_URTOL", "1e-3")))/' run_gas.jl > $SCRIPT
  grep -q 'solver = :unified' $SCRIPT || { echo "sed failed"; exit 1; }
fi
if [ "$SOLV" = new ] || [ "$SOLV" = legacy ]; then   # env_gas = ChemistryKernels high-density worktree: new = the default (subcycle_full.jl), legacy = the old explicit sub-cycler
  SCRIPT=run_gas_${SOLV}chem.jl; PROJ=/zpool/nvme/data/tabel_scratch/chem_unified/env_gas
  if [ "$SOLV" = legacy ]; then sed 's/^chemkw = get(ENV, "GAS_NOCHEM", "0") == "1" ? nothing : (;)/chemkw = get(ENV, "GAS_NOCHEM", "0") == "1" ? nothing : (; solver = :legacy)/' run_gas.jl > $SCRIPT; grep -q 'solver = :legacy' $SCRIPT || { echo "sed failed"; exit 1; }
  else cp run_gas.jl $SCRIPT; fi
fi
env GAS_RESTART=$CKP GAS_SPEC=$W/species/L24n1/species.jls GAS_LEVELSTEP=1 GAS_TCMBFLOOR=0 GAS_XH2_0=5e-7 GAS_NDYN=14 GAS_JEANS=32 GAS_REGRID=1 GAS_TFF=0.2 GAS_TFFMODE=jeans GAS_TFFSTABLE=0.4 GAS_JCONF=0.3 GAS_JRAD=45 GAS_B=8 GAS_TGTR=1.0 GAS_DIAGN=20 GAS_DIAGX=4 GAS_LIMNH=30 GAS_LIMEV=5 GAS_PROBEN=5 GAS_ZSTOP=10 GAS_BARYONFRAME=1 GAS_NREF=32 GAS_NHSTOP=1e9 GAS_SNAPNH= GAS_CKPT_MIN=0 GAS_TIMERS=1 \
  JULIA_CUDA_HARD_MEMORY_LIMIT=44GiB OPENBLAS_NUM_THREADS=2 RUN_TAG=$TAG flock /zpool/nvme/data/tabel_scratch/gpu.lock numactl --cpunodebind=6 --preferred=6 $HOME/.juliaup/bin/julia -t 8 --project=$PROJ $SCRIPT $W/n1prep24 $D $MS $TAG > $D/$TAG.out 2>&1
echo "===== EXIT $? =====" >> $D/$TAG.out
