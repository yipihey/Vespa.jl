# GasZoom through the ADR-0009 `:stream` executor (branch `gaszoom-stream`)

Gap list: `deep_dm_plan.md` §4 (G1-G6).  Tests: CPU, NUMA node 4, 1 thread, `lib/BlockAMR/test/test_stream.jl` (bit-for-bit vs device).

## G1 — RK2 hydro on streamed levels: DONE (CPU bit-identical)
Two chunk passes per hydro substep (`_st_hydro_rk2!`, stream.jl): pass 1 = ghost fill + import of R face buffers + `stage_level!(R→O, w=0)` + fine/coarse C/F capture + export of O cross rectangles, stores O (+ R for a parent: its filled ghost frames persist, children's prolongation reads them); pass 2 = O ghost fill/import + `stage_level!(O→R, w=½)` + captures + K2 + chem + max signal.  Reference kernels run unchanged on chunk Levels.
Costs vs CTU: one extra pass, and O (+ species O) becomes a pinned host store for every streamed RK2 level (host +1x gas; packed leaf levels store packed O).  RK2 coarse capture for parents: `_st_capture_coarse_rk2!` (stream_parent.jl).  Re-stream (regrid) carries the O host keys.
Tests (`stream RK2: ...`): hydro, gas+gravity (MG, reflux), species+chem; leaf L2, parent L1, L1+L2; chunking variants; residency-debug.  All `==` device.
No scheme switch was needed (GasZoom stays RK2).

## G2 — per-level steps with `:stream`: DONE for FINE-FIRST (parent_first = false); parent-first NOT done
`set_levelstep!` accepts `:stream` with `parent_first = false`; `_stream_advance_w!` runs `_child_nsub` child substeps of `λc = 2λ/n`, and the chunk C/F fine capture weights are `1/nsub` (CTU) / `0.5/nsub` per stage (RK2).  Tests: n = (3, 2) on L1/L2, CTU and RK2, streamed L2 / L1 / L1+L2, with gravity: bit-identical to device.
**GasZoom default is parent-first (`GAS_LSPF=1`, and `BAM_SLIM=1` requires it).**  A streamed level refuses parent-first (clear error); runs with `GAS_STREAM` need `GAS_LSPF=0 BAM_SLIM=0` (this changes the discrete solution class of the gas time integration: frozen-parent fine-first instead of time-interpolated parent-first, Tom to decide).  Porting parent-first: (i) host stash of R (start state, incl. ghost frames) per streamed parent, windows read R=start / O=end, (ii) the φ ring (`_pf_phi_ring!`) for a streamed parent's window, (iii) `th` into the chunk ghost fills (θ0 stage 1, θ1 stage 2).  Leaf streamed levels under a resident parent need only (iii) + `bcφ` into `_stream_solve_mg!`.

## G3 — regrid trigger: DONE
`_criterion_violations` no longer returns `nothing` for streamed grid levels: `_stream_criterion!(...; violations = (covmask, octant mask, pattern))` counts flagged, uncovered, refinable leaf cells per chunk on the device (pass 1 only; no gather).  Test: count ≡ device for margins with/without violations, L1 / L1+L2 / L2 streamed.  Regrid in place with RK2 (re-stream, packed O) bit-identical to device over 3 topology-changing steps.  Particle-streamed hz still returns `nothing` (G5).  Not done: measuring the re-stream cost per regrid on the GPU; `grow_only` already passes through `regrid!`.

## G4 — diagnostics / checkpoint accessors: DONE for grid levels
`hostpool(hier, lev, k)` / `devpool(hier, lev, k)` (stream.jl): host copy / device upload of any pool (streamed levels: unpacked pinned store, residency-aware).  `checkpoint_state` (hence `save_checkpoint`), `leaf_cell_densest`, `_level_rhomax`, `gas_uniform_kick!` and `gas_reset_field!` (chunk passes), and all `lev.D/Array(lev.X)` sites of `run_gas.jl` go through them.  Restart: `load_checkpoint`/`restore_checkpoint!` build a resident hierarchy; `run_gas.jl` streams after the restore (`GAS_STREAM`).  Tests: checkpoint_state fields, leaf selection, kicks ≡ device.  `leaf_cells_in_box` works through `_cov_mask!` + positions only (no pool read).  Level 0 is never streamed.

## G5, G6 — streamed / lean particles in GasZoom: NOT DONE
`run_gas.jl` still indexes `hz.parts` (core_state, coredev, tier0 means, snapshots) and GasZoom uses `fine_idx`/`compensated` on the resident particle arrays; needs the run17 O(chunk) accessors (`pos_host`, `part_host`, `_upos`) and a streamed-aware `gas_restart_state` (errors at zoom_gas.jl for `_PSTREAM`).  Lean store (74 B) with streamed grid levels: still rejected (particle_stream_grid.jl); use `BAM_PLEAN=0` (160-177 B/particle pinned).

## Driver
`run_gas.jl`: `GAS_STREAM=l1,l2,..` (+ `GAS_STREAM_CHUNK` 4096, `GAS_STREAM_K` 3, `GAS_STREAM_NRES` 0) streams those levels after setup and right after any regrid that creates them; sets `:stream` memory mode and the block-sparse MG.  `chemfix_run.sh`: `CF_PROJ` overrides the Julia project.  Project for the worktree: `/zpool/nvme/data/tabel_scratch/gaszoom_stream/env_gas` (copy of chem_unified/env_gas with `Vespa.jl-gasstream` paths).

## Tests (CPU, node 4, 1 thread)
New in `test_stream.jl` / `test_stream_parent.jl`: RK2 hydro/gravity/chem leaf+parent, per-level steps, violation count, RK2 regrid, checkpoint/leaf-select accessors, kick: all `==` device.  Full partial suite: 592 pass, 0 fail; 37 errors are environment ones (HybridZoom tests hit KernelAbstractions `__index_Group_Linear` on the CPU backend; some files need helpers from files my partial include list skipped), none in code touched here.

## GPU acceptance (pending: GPU lock was held by another job)
Queue script `/zpool/nvme/data/tabel_scratch/gaszoom_stream/queue_equiv.sh` (log `queue_equiv.log`; waits on `gpu.lock`): C5 ckpt, 20 steps, `gzdev1`, `gzdev2` (device spread), `gzstr` (`GAS_STREAM=4..8`, chunk 1024), all with `BAM_SLIM=0 GAS_LSPF=0`.  Outputs under `deepzoom/gas/deep/n3/chemfix/gz*/`.  The out-of-core (1.5-2x device) run has not been done.
