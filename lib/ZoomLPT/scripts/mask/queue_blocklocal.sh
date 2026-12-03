#!/bin/bash
# R7 (ic-l29): the L26 (and L27) gates of the block-local ICs against the dense GPU ICs.  NOT launched by anyone but the coordinator/Tom; takes gpu.lock inside prep_mask.sh (waits behind L28i; each slot <= 20 min at L26).
#   usage: setsid nohup ./queue_blocklocal.sh > $Q/queue.out 2>&1 &       QUEUE_DRY=1 ./queue_blocklocal.sh  (prints the plan only)
# Base level = LEV-2 (L26: 24, L27: 25): the gate exercises the integration (export hook, wrapper, restricted LEV-1, frames); the depth of the recursion is gated on the CPU chains (4-7 levels).  Stages: (1) the DEFAULT path re-run at L26 with the current code: every dataset of ics.h5 / ics_tiers.h5 / table.h5 identical to maskic/l26 (far/alm within the tolerance of h5cmp_ic.py) (default must stay bit-identical) and the wall time (timing A/B of the export_full hook);
#         (2) P17_BLOCKLOCAL=1 at L26 (base L22): gate = bl_gate.jl + ic_validate.jl (P(k), r(k), sigma(R), mass per cell) vs maskic/l26, wall/host HWM into stages.csv;  (3) the same at L27 (maskic/l27 is the dense reference).
W=/zpool/nvme/data/tabel_scratch/deepzoom/gas/maskic; M3=/zpool/nvme/data/tabel_scratch/deepzoom/gas/mask/c5b_lag3_cells.h5; Q=$W/queue_bl; HERE=$(cd $(dirname $0) && pwd); mkdir -p $Q; DRY=${QUEUE_DRY:-0}
log() { echo "[$(date +%H:%M:%S)] $*" | tee -a $Q/queue.log; }
need_mem() { local av; av=$(free -g | awk '/^Mem:/{print $7}'); [ "$av" -ge "$1" ] || { log "REFUSE $2: MemAvailable $av GB < $1 GB"; return 1; }; }
stage() { local name=$1 mm=$2 gate=$3; shift 3; log "STAGE $name (MemAvailable >= $mm GB): $*"; [ "$DRY" = 1 ] && return 0; need_mem $mm $name || exit 10
    local t0=$(date +%s); /usr/bin/time -v -o $Q/$name.time "$@" > $Q/$name.out 2>&1; local rc=$?; local hwm=$(awk '/Maximum resident/{printf "%.0f", $6/1048576}' $Q/$name.time); local wall=$(( $(date +%s) - t0 ))
    echo "$name,$rc,$wall,$hwm" >> $Q/stages.csv; log "STAGE $name done rc=$rc wall=${wall}s HWM=${hwm} GB"; [ $rc -eq 0 ] || { log "STOP $name rc=$rc"; exit 20; }; $gate || { log "STOP: gate $name FAILED"; exit 21; }; log "GATE $name passed"; }
g_default() { /home/tabel/.local/share/anaconda3/bin/python3 -I $HERE/h5cmp_ic.py $W/l26 $W/l26_dflt; }      # datasets bit-identical (HDF5 file bytes carry timestamps); table far/alm within the GPU-atomics tolerance of h5cmp_ic.py
g_bl26() { cd $HERE && julia --project=../p10 bl_gate.jl $W/l26/run.toml $W/l26bl/run.toml $W/l26bl/bl_gate.txt && julia --project=../p10 ic_validate.jl $W/l26/run.toml $W/l26bl/run.toml $M3 $W/l26bl/validate.txt; }
g_bl27() { cd $HERE && julia --project=../p10 bl_gate.jl $W/l27/run.toml $W/l27bl/run.toml $W/l27bl/bl_gate.txt && julia --project=../p10 ic_validate.jl $W/l27/run.toml $W/l27bl/run.toml $M3 $W/l27bl/validate.txt; }
export DEEPDISP_OOC_GROUP=1; export P17_PREP_GIB=${P17_PREP_GIB:-40}; export P17_CACHE=${P17_CACHE:-1}
[ -f $W/l26_dflt/ics.h5 ] && [ "${FORCE_DEFAULT:-0}" != 1 ] && { log "l26_default exists: re-gating only"; g_default || { log "STOP: gate l26_default FAILED"; exit 21; }; } || stage l26_default 100 g_default env P17_WD=$W/l26_dflt $HERE/prep_mask.sh 26 $W/l26_dflt $M3
stage l26_bl 100 g_bl26 env P17_BLOCKLOCAL=1 P17_BL_BASE=${BL_BASE:-22} P17_WD=$W/l26bl $HERE/prep_mask.sh 26 $W/l26bl $M3
stage l27_bl 150 g_bl27 env P17_BLOCKLOCAL=1 P17_BL_BASE=${BL_BASE:-22} P17_WD=$W/l27bl $HERE/prep_mask.sh 27 $W/l27bl $M3
log "queue_blocklocal done"
