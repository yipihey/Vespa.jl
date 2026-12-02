#!/bin/bash
# ic-l29: the queued L26 -> L27 -> L29 sequence (DELTA_STORE gates, then the L29 2 R200 anisotropic prep and species).  NOT launched by anyone but the coordinator/Tom.
#   usage:  setsid nohup ./queue_l29.sh > $Q/queue.out 2>&1 &         (Q = /zpool/nvme/data/tabel_scratch/deepzoom/gas/maskic/queue_l29)
#           QUEUE_DRY=1 ./queue_l29.sh                                  prints the plan and the checks, runs nothing
# Every GPU part runs under flock gpu.lock INSIDE the stage scripts (species_gpu.sh, prep_mask.sh take it themselves; the lock is released between stages).
# Each stage: (1) refuses to start when MemAvailable (free -g) or the scratch disk is below the stage's margin, (2) runs under /usr/bin/time -v (HWM + wall into $Q/stages.csv),
# (3) checks its gate and STOPS the queue on failure.  Memory margins: the L29 stages need the 1.2 TB resident finest chain, so they only start with >= 1450 GB available (= L28g finished).
W=/zpool/nvme/data/tabel_scratch/deepzoom/gas/maskic; M=/zpool/nvme/data/tabel_scratch/deepzoom/gas/mask/c5b_lag2_cells.h5; Q=$W/queue_l29; HERE=$(cd $(dirname $0) && pwd)
mkdir -p $Q; DRY=${QUEUE_DRY:-0}
log() { echo "[$(date +%H:%M:%S)] $*" | tee -a $Q/queue.log; }
need_mem() { local av; av=$(free -g | awk '/^Mem:/{print $7}'); [ "$av" -ge "$1" ] || { log "REFUSE $2: MemAvailable $av GB < $1 GB"; return 1; }; }
need_disk() { local av; av=$(df -BG --output=avail /zpool/nvme/data/tabel_scratch | tail -1 | tr -dc 0-9); [ "$av" -ge "$1" ] || { log "REFUSE $2: scratch free $av GB < $1 GB"; return 1; }; }
exit0() { grep -q "===== EXIT 0 =====" "$1" 2>/dev/null; }      # the sentinel the stage scripts append
stage() {      # stage NAME MIN_MEM_GB MIN_DISK_GB GATE_FN CMD...
    local name=$1 mm=$2 md=$3 gate=$4; shift 4
    log "STAGE $name: need MemAvailable >= $mm GB, scratch >= $md GB; cmd: $*"
    [ "$DRY" = 1 ] && return 0
    need_mem $mm $name || exit 10; need_disk $md $name || exit 11
    local t0=$(date +%s); /usr/bin/time -v -o $Q/$name.time "$@" > $Q/$name.out 2>&1; local rc=$?
    local hwm=$(awk '/Maximum resident/{printf "%.0f", $6/1048576}' $Q/$name.time); local wall=$(( $(date +%s) - t0 ))
    echo "$name,$rc,$wall,$hwm" >> $Q/stages.csv; log "STAGE $name done: rc=$rc wall=${wall}s HWM=${hwm} GB"
    [ $rc -eq 0 ] || { log "STOP: $name returned $rc"; exit 20; }
    $gate || { log "STOP: gate of $name FAILED"; exit 21; }
    log "GATE $name passed"
}
export DEEPDISP_OOC_GROUP=1 SPEC_NOVAL=1
# --- 1. L26 DELTA_STORE species gate: stores a hierarchy on NVMe, must reproduce the in-memory species file of the same prep byte for byte
g_l26() { exit0 $W/l26/species_store/species.out && cmp -s $W/l26/species_store/species.jls $W/prof/l26_v3/species.jls; }
stage l26_store 200 100 g_l26 env DELTA_STORE=$W/dstore_l26 SPEC_STORE=b $HERE/species_gpu.sh $W/l26 $W/l26/species_store
# --- 2. L27 gate (same check at the level that is still in-core on the card)
g_l27() { exit0 $W/l27/species_store/species.out && cmp -s $W/l27/species_store/species.jls $W/prof/l27_v3/species.jls; }
stage l27_store 300 200 g_l27 env DELTA_STORE=$W/dstore_l27 SPEC_STORE=b $HERE/species_gpu.sh $W/l27 $W/l27/species_store
# --- 3. L29 2 R200 anisotropic prep (planner: finest patch 2814 x 1854 x 1670 = 8.7e9 cells, 1.41e9 particles; host ~1.2 TB at 140 B/cell, pinned ~0.28 TB, GPU ~1 h, wall ~1.7 h)
g_prep() { exit0 $W/l29/stage_gpu.out && [ -e $W/l29/prep.done ] && [ -s $W/l29/ics.h5 ] && grep -q "PREP DONE" $W/l29/driver.log; }
stage l29_prep 1450 1500 g_prep env P17_ANISO=1 DELTA_STORE=$W/dstore_l29 P17_MUSIC_THREADS=32 $HERE/prep_mask.sh 29 $W/l29 $M
# --- 4. L29 species (baryon crops, 4 species one at a time; ~2 h GPU)
g_spec() { exit0 $W/l29/species/species.out && [ -s $W/l29/species/species.jls ]; }
stage l29_species 1450 1500 g_spec env DELTA_STORE=$W/dstore_l29 SPEC_STORE=b $HERE/species_gpu.sh $W/l29 $W/l29/species
log "QUEUE COMPLETE"
