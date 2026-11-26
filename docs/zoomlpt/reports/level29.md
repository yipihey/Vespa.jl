# Level 29 preparation (branch `l29-run`, 26 Nov 2026)

Merged `ic-l29` (IC-fast 5) into `l29-run` (d5aefe79). GPU used: ~0.3 h (tests + one 30-step level-28 run). No level-29 ICs generated, no production run.

## 1. Run side: DONE and validated at level 28
- **Lean streamed store** (`lib/BlockAMR/src/particle_lean.jl`, `BAM_PLEAN=0` restores the old store):
  - (mass, mmain, mfine) -> one UInt8 class id + table, expanded on the device per tile (exact, bit-identical values);
  - the six frozen static-refinement sub-stores (px,py,pz,mass per level, ~100 B/particle) -> one frozen position copy (fx,fy,fz) + the refinement tier byte,
    the level selection being a predicate (tier membership, outer-rim trim) evaluated on the device (virtual mass `selm_l`).
  - Not supported with S8 streamed grid levels / S9 per-tile plans (error, use `BAM_PLEAN=0`); level 28/29 at h_top/2^6 do not need S8.
- In-place host sort by default (`BAM_PSG_DBUF=0`, no spare store copy), 64-bit slot indices when n > 2^31 (was Int32: would have failed at 6.4e9).
- `run17.jl`: tier Int8, O(chunk) weighted means / core search (no n-sized Float64 temporaries); v2 IC reader already in (P17_ICS_LEAN=1);
  `scripts/p17/ics_v1_to_v2.jl` converts v1->v2 (p18/prep2 ics.h5 98 GB -> `deepzoom/p19/l28v2/ics.h5` 27.3 GB, 31 B/particle, 82 s).
- Not done (known limits for a level-29 run): `IDS32 = Int32.(0:n-1)` and the QREL32/xrel full-set snapshot/checkpoint paths of run17 (overflow / 12-24 B/particle host); a-store (12 B), c (compensated drift 12 B), q (12 B) kept.
- Tests: `test_overlap` + `test_pstream` (streamed == resident) pass on CPU (114/114) and CPU+CUDA (226/226) with the lean store on.
- **Level 28, 30 steps, P18b settings, v2 ICs** (`deepzoom/p19/l28v2/lean30`) vs P18b (`p18/run3/runL28b`):

| | P18b | lean + v2 |
|---|---|---|
| pinned host | 140.8 GB (160 B/particle) | **65.0 GB (74 B/particle)** |
| host RSS after setup | 300 GB (peak 337/390) | **135 GB** |
| setup to first step | 335 s regrids end | 250 s |
| H2D + D2H per step | 94.8 + 53.0 GB | 86.3 + 53.1 GB |
| s/step (avg over steps 1-25) | 10.8 | 12.7 (+17 %: selection deposits stream the main store, 6 levels per regrid) |
| \|<g'>\| a_start | 8.874e-5 | 8.874e-5 |
| dM per step | O(1e-10..5e-10) | O(1e-10..8e-10) |
| halo centre (box units) steps 0-24 | - | differs from P18b by <= 4e-6 (steps 8,16: 2.6e-7..3.5e-6; step 24: 2e-8) |

No repeat of an identical P18b configuration exists, so "run-to-run spread" is judged from dM (same noise level) and the centre (v2 rounds dxq/prel to Float32, 3e-8 relative).
Level-29 run projection (6.44e9 particles): pinned 74 B -> **477 GB** (rule 600), host ~1.0 TB, grid ~22 GB, device as level 28 (44 GiB).
Traffic ~1.0 TB/step; at level 28's effective ~11 GB/s that is ~90 s/step, 409+ steps to z = 15.5 -> **~10-12 GPU-h** plus ~0.5 h setup.

## 2. IC side: NOT implemented
The level-at-a-time pipeline, "no table-only elements" and the streamed finest DeepDisp level (IC_fast5 §6) touch DeepDisp / NestedSources / table assembly (weeks of work with the validation at 26/27/28); none was started here. Levels 26/27/28 validation was therefore not run.

## 3. Planner (`ZoomLPT.ic_plan`, new kwargs `level_stream`, `no_table_only`, `finest_stream`, `lvl_frac`; `scripts/icfast/icplan.jl` prints them) - projection of the DESIGN, unvalidated
Level 29 (levelmin 10, 10 tiers, finest 3098^3, particles 6.44e9), all round-5 steps + design: host **1287 GB** (peak: finest DeepDisp), pinned 476 GB, device 40 GiB, NVMe scratch ~2.8 TB, wall **~6.5 GPU-h** (conv 1.1 h, DeepDisp 4.8 h, table 0.5 h; more than IC_fast5's 4.5-5 h).
Free host is 1795 GB -> margin 508 GB (rule: >= 300). Rules would be met, but the 8 GPU-h budget allows one attempt only, and the model's `lvl_frac = 0.12` and finest-level terms are assumptions.
Without the design (round 5 only) the planner refuses level 29 (host 2.7 TB, device 277 GiB).
Particle numbers per tier / file sizes at `deepzoom/p19/prep/`: not produced (estimated 6.44e9 particles -> 200 GB in v2).
