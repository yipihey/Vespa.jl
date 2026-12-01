# GasZoom through the ADR-0009 `:stream` executor (branch `gaszoom-stream`)

Gap list: `deep_dm_plan.md` §4 (G1-G6).  Tests: CPU, NUMA node 4, 1 thread, `lib/BlockAMR/test/test_stream.jl` (bit-for-bit vs device).

## G1 — RK2 hydro on streamed levels: DONE (CPU bit-identical)
Two chunk passes per hydro substep (`_st_hydro_rk2!`, stream.jl): pass 1 = ghost fill + import of R face buffers + `stage_level!(R→O, w=0)` + fine/coarse C/F capture + export of O cross rectangles, stores O (+ R for a parent: its filled ghost frames persist, children's prolongation reads them); pass 2 = O ghost fill/import + `stage_level!(O→R, w=½)` + captures + K2 + chem + max signal.  Reference kernels run unchanged on chunk Levels.
Costs vs CTU: one extra pass, and O (+ species O) becomes a pinned host store for every streamed RK2 level (host +1x gas; packed leaf levels store packed O).  RK2 coarse capture for parents: `_st_capture_coarse_rk2!` (stream_parent.jl).  Re-stream (regrid) carries the O host keys.
Tests (`stream RK2: ...`): hydro, gas+gravity (MG, reflux), species+chem; leaf L2, parent L1, L1+L2; chunking variants; residency-debug.  All `==` device.
No scheme switch was needed (GasZoom stays RK2).

## G2 — per-level steps with `:stream`: DONE, fine-first AND parent-first (production class)
`set_levelstep!` works under `:stream`.  `_stream_advance_w!` runs the reference order for both modes; chunk C/F captures weigh `1/nsub` (CTU) / `0.5/nsub` per stage (RK2).
Parent-first (GAS_LSPF=1) on a streamed level:
* child side: θ0/θ1 go into the chunk ghost fills (stage 1 at θ0, stage 2 at θ1; CTU at the mean), bcφ arrays go into `_stream_solve_mg!` (resident parent) or are evaluated through the host φ of a streamed parent;
* streamed PARENT: the start state is a host copy of R (`_st_pf_stash!`, after the K1 kick), the children run with the host entries swapped R := start / O := end (`_st_pf_arrange!`, pointer swap, no copy; windows and chunk passes read host R/O), the φ ring is a separate host array that replaces host φ while the children run (`_StRing`, evaluated at θ0 / θ1 before each child solve; a resident child's window φ is refreshed in place); end-of-step φ solve between the hydro and the children as in the reference;
* BAM_SLIM: a streamed level leaves the shared O set (no finalize of the shared arrays, removed from `SharedO.levs`), keeps private host O twins.
Cost: pinned host +1x gas (stash) +2x φ (φ0, ring) per streamed parent; O host store (RK2) as in G1.
Tests (`test_stream.jl`): RK2 and CTU, nfix (3,2), streamed L2 / L1 / L1+L2, gas only, gas+gravity (MG, reflux), species + chem, slim pools: all `==` device.

## G3 — regrid trigger: DONE
`_criterion_violations` no longer returns `nothing` for streamed grid levels: `_stream_criterion!(...; violations = (covmask, octant mask, pattern))` counts flagged, uncovered, refinable leaf cells per chunk on the device (pass 1 only; no gather).  Test: count ≡ device for margins with/without violations, L1 / L1+L2 / L2 streamed.  Regrid in place with RK2 (re-stream, packed O) bit-identical to device over 3 topology-changing steps.  Particle-streamed hz still returns `nothing` (G5).  Not done: measuring the re-stream cost per regrid on the GPU; `grow_only` already passes through `regrid!`.

## G4 — diagnostics / checkpoint accessors: DONE for grid levels
`hostpool(hier, lev, k)` / `devpool(hier, lev, k)` (stream.jl): host copy / device upload of any pool (streamed levels: unpacked pinned store, residency-aware).  `checkpoint_state` (hence `save_checkpoint`), `leaf_cell_densest`, `_level_rhomax`, `gas_uniform_kick!` and `gas_reset_field!` (chunk passes), and all `lev.D/Array(lev.X)` sites of `run_gas.jl` go through them.  Restart: `load_checkpoint`/`restore_checkpoint!` build a resident hierarchy; `run_gas.jl` streams after the restore (`GAS_STREAM`).  Tests: checkpoint_state fields, leaf selection, kicks ≡ device.  `leaf_cells_in_box` works through `_cov_mask!` + positions only (no pool read).  Level 0 is never streamed.

## G5 — streamed particles in GasZoom: step + diagnostics code written; CPU unit test only, NOT run on GPU
`gaszoom_step!`: kick / drift of streamed particles are deferred ops (`_gz_pkick!`, `_gz_pdrift!`: the same kernels and factors as `particles_kick!/drift!`, applied by the next tile pass), the particle CFL limit is a tile pass (`_gz_vmax`), `tier0_envelope`, `gas_restart_state` / `restore_gas_restart_state!` read / write the host store in the original order.  `run_gas.jl`: `GAS_PSTREAM=tile,K` (HybridZoom `pstream`), `core_part` / `hostpart` accessors replace every `hz.parts` read (O(N) host copy per call and field: core_state runs every 4 steps, fine up to ~1e9 particles, should get a cached core-slot index for L29).
Regrid trigger with streamed particles still returns `:stream` (regrid every step): the chunk-wise violation count needs the particle deposit through a `PSel`.  Test: `test_pstream.jl` "GasZoom particle helpers" (kick/drift/vmax ≡ resident).  Not tested: a full GasZoom step with `pstream` (needs a CUDA run or a CPU GasZoom fixture with a hybrid zoom).
## G6 — lean store with streamed grid levels: NOT DONE
`run_gas.jl` errors early when GAS_STREAM and GAS_PSTREAM are combined with the lean store; use `BAM_PLEAN=0` (160-177 B/particle pinned; fits 2 TB up to ~1e10 particles).  The fix needs the static-selection deposits ordered by the FROZEN positions: a per-level index list of members sorted by frozen-position key (4 B/member instead of the 96 B legacy sub-stores) used for the chunk ranges of S8 (1-2 weeks incl. GPU validation).

## Driver
`run_gas.jl`: `GAS_STREAM=l1,l2,..` (+ `GAS_STREAM_CHUNK` 4096, `GAS_STREAM_K` 3, `GAS_STREAM_NRES` 0) streams those levels after setup and right after any regrid that creates them; sets `:stream` memory mode and the block-sparse MG.  `chemfix_run.sh`: `CF_PROJ` overrides the Julia project.  Project for the worktree: `/zpool/nvme/data/tabel_scratch/gaszoom_stream/env_gas` (copy of chem_unified/env_gas with `Vespa.jl-gasstream` paths).

## Tests (CPU, node 4, 1 thread)
New in `test_stream.jl` / `test_stream_parent.jl`: RK2 hydro/gravity/chem leaf+parent, per-level steps, violation count, RK2 regrid, checkpoint/leaf-select accessors, kick: all `==` device.  Test environment note: the default test Manifest pins KernelAbstractions 0.9.42, whose CPU backend lacks `__index_Group_Linear` (all HybridZoom CPU tests error); `/zpool/nvme/data/tabel_scratch/gaszoom_stream/tenv` is a copy with KA 0.9.48 (this worktree).  There: partial suite 761 pass; 6 failures in `test_pstream.jl` (bit-equality streamed vs resident particles), identical on the base commit 7c52f326 (pre-existing); 9 errors are missing helpers of my partial include list.

## GPU acceptance (pending: GPU lock was held by another job)
Queue script `/zpool/nvme/data/tabel_scratch/gaszoom_stream/queue_equiv.sh` (log `queue_equiv.log`; waits on `gpu.lock`): C5 ckpt, 20 steps, `gzdev1`, `gzdev2` (device spread), `gzstr` (`GAS_STREAM=4..8`, chunk 1024), all with `BAM_SLIM=0 GAS_LSPF=0`.  Outputs under `deepzoom/gas/deep/n3/chemfix/gz*/`.  The out-of-core (1.5-2x device) run has not been done.

## GPU equivalence gate (production class: RK2, GAS_LSPF=1, BAM_SLIM=1), status 1 Dec
Setup: C5 checkpoint (step 294, z = 22.0), run to step 314 (`MAXSTEPS` is the absolute step count, 314 = 294 + 20; the first queues used 20 and exited at once), `chemfix_run.sh B`, project `gaszoom_stream/env_gas`.
First queues failed for my bugs, both fixed: (1) `tier0_envelope` streamed branch redefined a local function (broke precompilation, all three runs died), (2) a stale `BAM_SLIM must be 0` guard in `run_gas.jl`.
Device spread (`gzr_dev1` vs `gzr_dev2`, same binary, same config): step 314: blocks 65088 / 65088, per-level blocks identical (2744, 711, 1031, ..., 95), Eth 5.8550e-4 / 5.8551e-4, Ek 3.5883e-1 / 3.5884e-1, dM 3.04e-4 both, nH,max 2081 / 2062 cm^-3 (0.9 %), T(rhomax) 356.8 / 355.8 K, wall 200.9 / 201.2 s (2.52 s/step in the last print; 8.06 s/step mean incl. the first regrid steps), CUDA pool 23.47 / 23.56 GiB.  Leaf fields (snapshot at nH = 1e3, `cmp_snap.jl`): relative L2 spread 1e-8 (L5) rising to ~3e-5 (L13), 6e-5 (L14) in rho, T, vx; xH2 up to 1e-3 max|d|/max.  This is the acceptance band.
Stream run (`gzs_str`, GAS_STREAM=4,5,6,7,8, chunk 1024, same config): queued behind other jobs on `gpu.lock`; result and `cmp_snap.jl gzr_dev1 gzr_dev2 gzs_str` comparison PENDING.  Out-of-core run (1.5-2x device memory) not run.

### Stream run 1 (`gzt_str`) — FAIL, two bugs found and fixed
1. `gzs_str` died at step 294: `diag_fast.jl` (gas_diag) read `lev.D/Ge/sp` of streamed levels directly (empty device pool).  Fixed through `BA.devpool` (+ CPU test); a CPU-backend restart of C5 with GAS_STREAM=4..8 through step 295 (363 s, diagnostics, regrid, cascade) now runs clean.
2. `gzt_str` ran (683 s wall, 22.3 s/step mean 30 s incl. startup, CUDA pool 25.4 GiB vs 2.5 s/step and 23.5 GiB for device) but the topology diverged: 70824 vs 65088 blocks (L7 9307 vs 7810, L8 4676 vs 2070), 20 regrids with 20 `cascade_stuck` vs 8.  The unstreamed levels L9-L14 agreed with the device within its spread (rho rel L2 7.6e-8 ... 3.2e-5), Eth 5.8550e-4 identical, Ek 0.35881 vs 0.35883/4.  Cause: `_stream_criterion!` ignored the Jeans-region block mask (`set_jeans_region!`, GAS_JCONF = 0.3 in this config; `_flag_k!` got all-ones), so the streamed levels flagged Jeans-unstable cells outside the region and refined more (also in the real regrid, not only the trigger).  Fixed (mask sliced per chunk) + CPU test with a region (`nviolJ`).  Rerun `gzu_str` queued.

### Stream run 2-4: three more bugs found by the GPU gate (all fixed, CPU tests added), then PASS (`gzw_str`)
* `gzu_str` (after the Jeans-mask fix) still showed a different snapshot and died at step 297 (out-of-bounds kernel).  CPU-backend restarts (`GAS_BACKEND=cpu`, 1 step, ~5 min, DIAGN=1) of device vs stream gave the diagnosis: block counts matched but per-level leaf-cell counts did not.
* `_cov_mask!` of a level whose CHILD is streamed was stale after regrids (the streamed child keeps no `:res` table that follows the topology): wrong leaf-only masks for chemistry/diagnostics/trigger.  Now keyed by the topology epochs of the level and its child, jobs rebuilt from metadata for a streamed child.
* `gi0/gfr` (block geometry) of a streamed level go stale after a regrid (cap and slot order change, tables not rebuilt): wrong positions in `leaf_cells_in_box` / snapshots / diagnostics (BoundsError on CPU).  New accessor `BA.block_geometry(lev)` (rebuilds for streamed levels); `run_gas.jl`, `diag_fast.jl`, leaf_select use it.
**Gate result (`gzw_str` = levels 4-8 streamed, chunk 1024, parent-first + slim, C5 step 294 -> 314), vs `gzr_dev1/2`:**
| | dev1 | dev2 | stream |
|---|---|---|---|
| blocks, per-level blocks (all 19 levels) | 65088 | 65088 | 65088, identical |
| regrid trigger (checks / regrids / reasons) | 20 / 8 / none 12, first 1, criteria 7 | same | same |
| Eth | 5.8550e-4 | 5.8551e-4 | 5.8551e-4 |
| Ek | 0.35883 | 0.35884 | 0.35883 |
| nH,max [cm^-3] at step 314 | 2081 | 2062 | 2078 |
| T(rho_max) [K] | 356.8 | 355.8 | 356.6 |
| leaf fields in the nH=1e3 snapshot, rel L2 vs dev1 (L5 ... L14) | dev2: 6e-9 ... 3.3e-5 (rho) | | 6e-9 ... 3.5e-5 (rho), vx 6e-8 ... 7e-5, T up to 4.5e-5 (dev2: 7e-6 at L13; one cell 5e-3), xH2 up to 1e-3 max |
| wall for 20 steps / s per step (last print) | 201 s / 2.5 | 201 s / 2.5 | 551 s / 11.1 (mean 23.2 incl. startup + first regrids) |
| CUDA pool in use at the end | 23.47 GiB | 23.56 GiB | 24.83 GiB |
Verdict: PASS (global budget and topology identical; leaf fields within ~1-2x the device run-to-run spread, T at L13 ~6x in L2 norm from a few chemistry-sensitive cells).  Streaming is 4.4x slower per step here because 55k of the 65k blocks are in the forced-streamed levels at chunk 1024 with the bandwidth-bound passes; nothing fits-in-device is gained at this size (the CUDA pool number is the allocator high-water mark, not the live set).

### Out-of-core attempt (`gzx_oc`): not possible through the restart path yet
`JULIA_CUDA_HARD_MEMORY_LIMIT=14GiB` (0.6x the 23.5 GiB the C5 state needs) with GAS_STREAM=4..8 died at startup with `Out of GPU memory trying to allocate 459 MiB`: `restore_checkpoint!` builds EVERY level resident before `stream_level!` can free the pools, so the restart peak (~24 GiB) bounds the device size.  An out-of-core GasZoom run needs the restore/IC path to create the streamed levels pool-less (`defer_level!` / `defer_pools`, as `run17.jl` does for P18) and to fill the host stores (`stream_map!`) -- not implemented.  The memory benefit of streaming is therefore not measured; at C5 size the forced-streamed run uses the same CUDA pool high-water mark (24.8 vs 23.5 GiB).
