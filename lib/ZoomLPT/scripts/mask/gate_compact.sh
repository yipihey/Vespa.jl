#!/bin/bash
# BAM_COMPACT gate at L28 fresh ICs: 8 steps, streamed, HF forced on (as v16_L29/gates/gate_b.sh).  usage: gate_compact.sh TAG COMPACT(0|1)
M=$(cd $(dirname $0) && pwd); export PROJ=${PROJ:-/zpool/nvme/data/tabel_scratch/chem_unified/env_gas_l29gs}
TAG=$1; CP=$2; shift 2
C="GAS_MAXWALL=1500 GAS_TIMERS=1 GAS_FINALSNAP=0 GAS_CKPT_Z= GAS_WALLCKPT=0 GAS_CONTAM=0 GAS_HFEVERY=1 GAS_HF_NH=-1 GAS_HOSTPROF=1 GAS_PSCHECK=1 GAS_HFCHECK=1 BAM_PDVERBOSE=1 GAS_PDUMP=997"
PS="BAM_SELMASK=0 BAM_PLEAN=$CP BAM_COMPACT=$CP GAS_PSTREAM=4194304,3"
bash $M/run_gas_l28_test.sh $TAG 8 $C $PS "$@"
echo "===== EXIT gate $TAG ====="
