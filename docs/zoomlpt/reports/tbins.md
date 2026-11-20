# Hierarchical (block) particle time steps for the deep-zoom runs (ADR-0009 S9)

Branch `blockamr-stream`; design + rejected variants in ADR-0009 S9; data in `/zpool/nvme/data/tabel_scratch/deepzoom/tbins/`
(`run26.sh`, `run28.sh`, `l26/`, `l28/`).  Opt-in `set_particle_bins!(hz; bmax, fac, qref, dlna_cap)` (`P19_BINS=bmax,fac,qref,cap`,
`P19_SORT=1` in `scripts/p17/run17.jl`).  bmax = 0 / no call = the global KDK, bit-identical.

## Tests (`lib/BlockAMR/test/test_pbins.jl`, CPU + CUDA green)
bmax = 0 ≡ global; bins change only at synchronisations; streamed-binned ≡ in-core-binned (1.7·10⁻¹⁸ CPU); real `_binned_factors!` on a Plummer sphere in its
potential: |ΔE/E| 7.6·10⁻¹³ (global 7.3·10⁻¹³), 18 % fewer kicks with 4 bin octaves.  Full BlockAMR suite (CPU+CUDA) 2163 pass; its only failures were two test-harness
slips in the new file (no `quantile`, `==` on GPU atomics), fixed and re-run (CPU+CUDA).

## Level 26 (P16 run A setup, in-core, 18.9 M particles, z = 200 → 15.5; reference crossing a = 0.059624 (z = 15.7718), global rerun here 0.059622)
`bmax,fac,cap` = bins settings; "active" = mean fraction of particles kicked per step over the whole run.

| run | crossing a (Δa/a vs global) | M200(z) max dev | profile dev beyond 0.1 R200 (all 9 snapshots) | active | |x_dyn−x_c|/R_T |
|---|---|---|---|---|---|
| global | 0.059622 | – | – | 1 | 1.73e-3 |
| fac 1 (5,1,0.016) | 0.059569 (−0.09 %) | 0.4 % | ≤ 2 % | 0.40 | 1.83e-3 |
| **fac 2** (5,2,0.016) | 0.059627 (+0.01 %) | 1.7 % (z = 15.5), else ≤ 0.4 % | ≤ 2.6 % | 0.23 | 2.0e-3 |
| fac 3 (6,3,0.032) | 0.059726 (+0.17 %) | 3.8 % (z = 15.5) | 8 % (z = 15.5), 25 % at z = 25 | 0.16 | 1.25e-2 |
| fac 4 (old code) | +0.52 % | – | – | 0.16 | – |

Bin occupancy at the end (fac 1): bins 0…4 = 6, 45, 27, 13, 4 % (fac 2 shifts everything up by one bin; the 0.3 % reference quantile sits in bin 1).  The rebin
count is 158 for 405 steps (B follows Δln a: 0 until z ≈ 27, 3 from z ≈ 24, 4 at z ≈ 16).  **Criteria met by fac ≤ 2** (crossing ≤ 0.3 % in a, profile ≤ 5 % beyond 0.1 R200); fac 3 misses
the profile criterion at z = 15.5 and the frame (CoM) error grows steeply with fac, so **fac = 2 is the recommended setting**.  The frame drift is the cost of stale per-bin sums in g.

Streamed at L26 (1 M tiles): total PCIe is NOT reduced (global 665 GB H2D / 462 GB D2H; fac 3: 691 / 297): the deposit needs every particle's position at every step, so inactive tiles
still load x, c, v, m (≈ 44 of ≈ 73 B/particle); only the write-backs, the gather and the kicks disappear.

## Level 28 (restart from the P18b checkpoint, z = 15.5 → 14.92, 48 steps, streamed 4 M tiles, P18b settings, particles ordered by Lagrangian radius)

| run | s/step mean | s/step (cheap steps) | regrid steps | H2D / D2H per step |
|---|---|---|---|---|
| global (P18b settings) | 11.96 | 10.4 | 15.5 (12 of 48) | 80.7 / 53.1 GB |
| bins fac 2, bmax 6, cap 0.032 | **9.19 (−23 %)** | 4.5 | 15.5 | 96.3 / 43.6 GB |
| bins fac 3 (not recommended) | 8.56 (−28 %) | 4.2 | 15.5 | 92.1 / 35.2 GB |

Occupancy (fac 2): bins 0…5 = 0.3, 7.6, 82, 8.5, 1, 0.15 % of 8.78·10⁸ (period 32 steps); mean active fraction 0.26, mean gathered-tile fraction 0.57.
Steps where only the fast bins are active cost 4.5 s (2.3× cheaper); the global-sync steps of a period and the regrid steps (every 4th step) are as expensive as before, so the
gain is bounded by the regrid/sync steps.  PCIe bytes are not the saving (H2D +19 %: predicted positions need v, c and the bin; D2H −18 %); the gain is the skipped gather/kick
work.  Physics at L28 was not re-validated (48 steps from a collapsed state, no reference crossing); L26 is the physics test.

**Projection, full level-28 run (P18b: 409 steps, 6267 s):** bins are active (B ≥ 1) from z ≈ 27 and B ≥ 3 from z ≈ 24 (L26; the L28 step sizes are similar); with the measured 0.77 on the late steps and ≈ 0.9 earlier,
≈ 5.1–5.4 ks (−15…−20 %).  Larger gains need (i) fewer regrid steps for inactive tiles, (ii) a cached coarse-grid deposit for the slow bins (removes their H2D — the real floor),
(iii) bin-pure tiles (ordering by Lagrangian radius gave a 0.57 gathered-tile fraction at active fraction 0.26) and (iv) dropping `c` for coarse tiles.

## GPU time
≈ 2.5 h of 3 h: L26 runs ≈ 1 h (22 runs × 2.5–3 min), L28 ≈ 1.2 h (4 restarts incl. one killed and one superseded), tests ≈ 25 min.
