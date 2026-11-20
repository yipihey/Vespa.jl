# P18 criteria, FROZEN 2026-11-18 before any production step of the level-28 run

Order (T. Abel): the P13c 3σ, 1.07e6 M☉ target in the 16384 h⁻¹Mpc PANPHASIA universe at **level 28 (0.029 M☉ tier-0 particles)**,
R_f = 2.6 R_L, z = 200 → 15.5 (just past the first M_200m = 1e6 M☉ moment), branch `blockamr-stream`, worktree `~/Projects/Vespa.jl-stream`.
Data: `/zpool/nvme/data/tabel_scratch/deepzoom/p18/` (ICs `prep2/`, run `run/`, movie `movie/`, layout tests `layout/`, logs `logs/`).
Scripts: `lib/ZoomLPT/scripts/p17/` (`run17.jl`, `run17.sh`, `render17.jl`, `mp4_17.sh`, `subs17.py`, `summ17.py`), `p16/analyze16.py`,
`p16/compare16.py`, `p18/` (`layout18.jl`, `mklay18.jl`, `depmass18.jl`). Budget: about 4 GPU-h in total (step 3 ≤ 2.3 GPU-h).

## Known before this file (no production step)
* **Step 1 (layout, K6).** The 9-tier levelmin-10 ICs (`p18/prep/`) fail K6 for tiers 7 and 8 (22.8 % / 92.5 %, `P18_smoke.md` §3). Cause: the
  static hierarchy's nesting rim (projection rim R = 3 cells + the g = R + nbuf = 5 parent-cell dilation of the forced tiles, rounded to blocks)
  is ≈ 13–29 cells of each level, i.e. a fixed number of the tier's OWN spacings, while geometric tier shells (ratio 1.343 per tier, spacing ×2)
  shrink in own spacings outward: 92, 62, 42, 28, 19, 12.6, 8.5, 5.7 for tiers 1–8. Shells below ~18 own spacings let the next-finer level's
  tiles cover the next-coarser tier (tier 6 → tier 7: 28 % synthetic; tier 7 → tier 8: 92 %). The P10c rule (shell ≥ 2B+1 FINEST cells) only
  covers the finest level. **Fix: 8 tiers at levelmin 10** (the "fewer tiers, wider spacing" option; valid per IC_fast4 §1): ratio 1.401, shells
  108, 76, 53, 37, 26, 18.2, 12.8 own spacings; h_top 7.8125 kpc/h, NB 192, L_dom 1.5. CPU layout test (`layout18.jl`, the run's static
  refinement on a synthetic lattice; it reproduces the 9-tier ICs' R_union 0.4719 exactly and K6 22.8 / 92.5 % as 28 / 92 %): **K6 max 0.79 %**
  (tier 7), R_union 0.274 (R_valid 0.556). A run-time-only fix was rejected: with the 9-tier ICs no refinement policy keeps level 1 inside
  r_in(tier 8) = 0.259 without putting tiers 3–6 on levels coarser than their spacing (level 1 must contain level 2 + its ~100–230 kpc/h rim).
* **ICs** regenerated with `prep17_fast.sh` (`P17_LEVEL=28 P17_NTIERS=8`, **`P17_NOISE_GEN=music`**: MUSIC's PANPHASIA dump, the validated
  noise path of the existing level-28 ICs), `p18/prep2/`: hard rules logged by `prepare17.jl` — tier_shell_check, coarse_tile_check,
  ext_validity_check OK, R_f = 2.60 R_L, marg_fac 3, half-box 2 G[2] = 5408 ≤ 8192 (padding 169), final R_T = r_tau = 27.6 R_L (as the 9-tier ICs).
  Result: **878 332 176 particles** (t0 6.570e8 at 0.029 M☉ — identical tier 0 — t1 1.447e8, t2 5.01e7, t3 1.74e7, t4 6.05e6, t5 2.12e6,
  t6 7.46e5, t7 2.27e5), S2(a) partition exact (ΣV ratio − 1 = 0), tiling err 0, max used/inscribed 0.699, table valid to z = 13.97,
  NB 192, h_top 7.8125 kpc/h, L_dom 1.5 h⁻¹Mpc, GPU stage 55.7 min wall, peak RSS 1.12 TB.
* **Step 2 (mass drift), declared protocol.** Hypothesis: the "grid mass drift" (top-grid Σρ / its a_start value − 1, `run17.jl` `msum`) is the
  rounding of the Float32-atomic top-grid CIC deposit (~1e6–1e7 tier-0 terms per fine-region top cell; in exact arithmetic Σρ = Σm, nothing
  leaves the box: `bad` = 0). Option `BlockAMR.TOPDEP64` (env `BAM_TOPDEP64`): Float32 partial grids per 2^20-particle chunk + Float64
  accumulation, no FP64 atomics. Tests (on the prep2 ICs, before the production launch): (a) deposit-only, the real a_start particles in 6
  orders, Float32 atomics vs TOPDEP64 vs a Float64 host reference (`depmass18.jl`); (b) a 16-step run with the Float32 deposit (`drift32`,
  `mass.csv` per step). The production run is launched with TOPDEP64 on if (a)/(b) confirm the hypothesis and its kernel cost is ≤ ~10 % of a
  step; its first 16 steps are then the Float64 arm of (b) (same ICs, same steps). Otherwise the production keeps the Float32 deposit and the
  drift is investigated separately. Either way K2 (≤ 1e-4) is gated on the production run.
* **Two IC-pipeline fixes made on the way (no physics change):** the 8-tier level-27 coarse-footprint solve (P = 1120, 20.96 GiB) overflowed
  the card through its cuFFT work areas (CUFFT_INTERNAL_ERROR, 3 attempts); `DEEPDISP_KA_FFT_GIB=20` routes it to the parity / Path-B solve
  (same DFT, round-off only), after making that env var effective at load time (commit bc439e54: it had been baked in at precompile time).
* Finest cell **0.122 kpc/h = P16 A / P17b**: with h_top 7.8125 kpc/h (= P17b's) this is static level 6; `P18_LSTAT_MAX=6` caps tier 0
  (spacing 0.061 kpc/h, level 7) at level 6, so tiers 0 and 1 both refine to level 6. NDYN = 0, **`P13C_NREF=512`**: dthresh = 512/8⁶ =
  1.95e-3, identical to P17b in code units and in physical density (same h_top, same lstat). With NDYN = 0 no dynamic level exists, so the
  threshold does not act (static levels flag by presence); it is declared for completeness.

## Run (declared)
z_start = 200 → 15.5, dynamic frame (`:gathered`), all-matter Poisson source, fd4amr, lattice hole, compensated drift, dipole OFF, P13c step
rule (`rho10`, η = 0.05, dlna ∈ [2e-4, 0.02]), block-sparse MG, **streamed particles** (`P17_PSTREAM=4194304,3`), the top-grid deposit mode
of step 2, outputs z = 30, 20, 18, 17, 16, 15.5 + `snap_Mcross.h5` (thin tracker every 8 steps + bracket), async movie tap every step, thin
diagnostics, checkpoint at z_end. Binding `numactl --cpunodebind=6 --interleave=all`, `julia -t 16`, OPENBLAS 4, FFTW 1,
`JULIA_CUDA_HARD_MEMORY_LIMIT=44GiB`, one GPU job at a time. Snapshots trimmed after the analysis to particles within ~20 kpc/h (or 1.2 × the
nearest coarse distance) of the halo; the z_end checkpoint is kept.

## Cost gate (declared)
s/step is measured from the first 40 steps and at z ≈ 30; if the projected total (setup + loop + diagnostics) exceeds the remaining step-3
budget (2.3 GPU-h), the run stops at the crossing or with a checkpoint (`P16_MAXWALL`) and is reported. Device memory above 44 GiB aborts.

## Pass/fail criteria (as P17b)
* **K1 (main): ZERO tier ≥ 1 particles within R_200m at every full output and at the crossing snapshot** (`analyze16.py`). "No halo" outputs
  reported as such. Counts within 2 and 3 R_200 and the nearest coarse particle in R_200 reported; tracker counts reported.
* **K2 mass**: particle partition exact (IC); **grid mass drift ≤ 1e-4** (every step, `mass.csv`).
* **K3 containment**: u in (0, 1), Φ_ext footprint ratio < 1 at every output, no NaN/Inf.
* **K4 frame**: <p′>/|p_f| ≤ 1e-9 at a_start; dynamic-frame <g′>/|g_f| ≤ 4e-3; |x_dyn − x_c(table)| ≤ 0.02 R_T at every output.
* **K5**: the change of CoM_V − x_dyn from its a_start value ≤ 1e-5 R_T at every output (the constant offset reported).
* **K6**: tier-j particles in too-fine tiles at a_start **≤ 2 % per tier** (real ICs, `tier_refine_violations`).
* **K7 MG health**: ZERO capped, ZERO reverted, ZERO dense fallbacks per output interval.
* **K8**: outputs written; the 1e6 M☉ crossing located (step, z, N_200).

## Reported, not gated (definitions as P16/P17b)
M_200m history; the crossing (z, N_200; expected ≈ 3.5e7) at levels 25/26/27/28; members' max |q|/R_L; relaxation (offset/R_200, 2K/|W|,
c/a, b/a); profiles at the crossing and z = 16, 15.5 (common bins, `compare16.py`: L28 vs L27 at the matched 0.122 kpc/h cell, r_10 % of ρ and
M(<r), Power radius per run; no inner slope inside max(r_P, r_10 %, 2 cells)); substructure at fixed smoothing mass (`subs17.py`, 59 and
473 M☉); the profiles figure of P17 extended to L28 (≤ 1280 px JPEG); movie (MP4 + iOS poster JPEG), frames inspected.

## Amendment 2026-11-19 (P18b, before the rerun)
P18 level 28 crossed early (z = 16.97) because of mixed Float32/Float64 deposits, fixed in a1ac17ee and a4c45e32 (`diag28.md` §5-7; 50-step control tracks L27 to 0.05 %). P18b reruns the same frozen criteria and ICs (`prep2`) from z = 200 with that code, in `run3/` (single segment; tracker `P15_RSEL` = 8 kpc/h and `P17_BRACKET_MIN` = 3e5 M☉ from the start). Budget about 1.8 GPU-h; stop at the crossing if the projection exceeds it.
