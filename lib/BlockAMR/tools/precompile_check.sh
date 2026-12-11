#!/bin/bash
# B5: precompilation budget check (CPU only, no GPU).  usage: precompile_check.sh [project dir = the gas run env] [load budget s = 15] [fixture budget s = 10]
#   1. `using GasZoomRun` (the whole driver stack as pkgimages) must load within the budget;
#   2. the BlockAMR workload fixture (tiers + streamed particles + 3 hybrid steps) must run within the budget in a fresh process WITH CUDA loaded (measured: 1.9 s with BlockAMR alone, 46 s once CUDA is loaded before the BlockAMRCUDAExt workload existed; now ~25 s plain and ~1.4 s with SYSIMG=<stable-stack sysimage>).
# Exit 1 when a budget is exceeded.  Run it off NUMA node 6 (e.g. numactl --cpunodebind=9).
PRJ=${1:-/zpool/nvme/data/tabel_scratch/chem_unified/env_gas_pkg}; B1=${2:-15}; B2=${3:-$([ -n "$SYSIMG" ] && echo 10 || echo 40)}      # measured (11 Dec 2026): load 4.5 s, fixture+3 steps 25 s plain (CUDA loaded; BlockAMRCUDAExt workload); with the stable-stack sysimage 1.4 s and 1.4 s
J="$HOME/.juliaup/bin/julia ${SYSIMG:+-J $SYSIMG}"      # SYSIMG=<stable-stack sysimage>: measure with it (use an env dir with its own pkgimage cache, e.g. a copy)
$J --startup-file=no --project=$PRJ -e 'using Pkg; Pkg.precompile()' > /dev/null 2>&1
OUT=$($J --startup-file=no --project=$PRJ -e '
t0 = time(); using GasZoomRun, BlockAMR; tl = time() - t0
BA = BlockAMR; function fx(); hz = BA._pcw_hz(:cpu); a = 0.02; for _ in 1:3; a *= 1.02; BA.hybrid_step!(hz, a); end; end; t1 = time(); fx(); tf = time() - t1
println("LOAD ", round(tl, digits = 2), " FIXTURE ", round(tf, digits = 2))')
echo "$OUT"
L=$(echo "$OUT" | awk '/^LOAD/{print $2}'); F=$(echo "$OUT" | awk '/^LOAD/{print $4}')
awk -v l="$L" -v f="$F" -v b1=$B1 -v b2=$B2 'BEGIN{ if (l=="" || f=="" || l>b1 || f>b2) { print "precompile_check: FAIL (budgets " b1 " s load, " b2 " s fixture)"; exit 1 } print "precompile_check: OK" }'
echo "===== EXIT $? ====="
