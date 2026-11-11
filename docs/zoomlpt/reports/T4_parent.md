# T4 parent (WP-L): 1 h⁻¹Mpc, 512³ minihalo box at z = 200 → 20, targets, local-criterion radii, chaos floor

Parent side of gate T4 (ADR-0007, "T4 setup and calibration criterion (FROZEN 2026-11-11)"). No zooms or tables were run. Frozen spec unchanged; deviations are listed in §7.
Code: `lib/ZoomLPT/scripts/t4/`. Data: `/zpool/nvme/data/tabel_scratch/zoomlpt/wpL/` (58 GB). Step list: `.../wpL/step_list.csv`.

## 1. Setup as run

| item | value |
|---|---|
| δ field | MUSIC2 + PANPHASIA unigrid 512³ (levelmin = levelmax = 9), L = 1 h⁻¹Mpc, descriptor `[Panph1,L9,(211,347,431),S1,CH-999,VESPA_T4_L1]` (level 9 = the grid level, as L8 for 256³ in T2a), Planck 2018 EE+BAO+SN, CLASS, σ₈ = 0.8102 (T2a normalisation), 1LPT δ output at z_start = 200, **`zero_radiation = true`** (config contains `ZeroRadiation = yes`, checked in the script) |
| MUSIC cost | 535 s, 16 threads, one fresh process; host RAM was never a problem (2 TB; 1.8 TB free) |
| growth check | D₊(MUSIC, z=200) = 0.00633891 = `ZoomLPT.growth_D(1/201; Ωm=0.3099)`, ratio 1.000000. This confirms the ZeroRadiation match of the frozen spec |
| δ(D=1) | ρ/D₊(z_start), cell-centred, rms 10.982, mean −2e-16; `wpL/delta_L1_N512.h5` (attrs: descriptor, conf, MUSIC log, build info) |
| spectrum check | realisation/expectation of binned P(k) (|n| = 2–100) = 1.07–1.13 (median 1.075 against CLASS `P_cdm` calibrated to σ₈ = 0.8102 by my own TH integral); a ~7 % excess I did not chase |
| 2LPT ICs | **on the GPU** (`scripts/t4/lib.jl`): the same DiscoDJNative `compute_core` shapes ψ₁, ψ₂ as the CPU `parent_ics` route, but Float32 on the A6000; x, p are then assembled on the host in Float64 with the `parent_ics` formulas (D, D', a³E dD/da from ZoomLPT). 134M particles, cell-centred lattice, a_start = 1/201. 48 s GPU + 1 s assembly |
| IC validation | vs CPU Float64 `ZoomLPT.parent_ics` on a Fourier-coarsened 64³ copy of this δ: max |Δx| = 7e-8 h_mesh, max |Δp|/rms p = 1.1e-6 (ext = 3N/2) |
| N-body | `gpu_periodic` (CIC + FD4, hi/lo compensated Float32 positions, Float32 CUFFT), 512³ particles on a 512³ mesh, 200 steps uniform in ln a within the segments z 200→30 (165 steps), 30→25 (16), 25→20 (19); z = 30, 25, 20 are exact step nodes |
| GPU cost | 85 ms/step median (82 → 94 ms, rising with clustering), 43.6 s for 200 steps + 23 s snapshot I/O (3 × 3.2 GB Float32 pos+mom, `wpL/parent/snap_z{30,25,20}.0.h5`), + 24 s upload. Total GPU wall ≈ 1.5 min per run. Over the whole WP: 2 PM runs + 2 Float64-final reruns + IC jobs (3 attempts, 2 OOM) + alias test ≈ 12 GPU-minutes |
| GPU memory | **PM run 11.1 GiB nvml (incl. CUDA context) for the parent, 11.6 GiB for the chaos run**, well within the 20 GiB cap. 134M particles × (Xh, Xl, p, acc = 48 B + W 4 B) = 7.0 GB, 5 mesh arrays 2.7 GB, CUFFT + context rest |
| chaos rerun | same ICs plus x += U(−1,1)·1e-6 h_mesh per coordinate (MersenneTwister(20261111)) applied to the Float64 ICs before the hi/lo split (so the perturbation survives the Float32 representation) |

Note: `ext/ZoomLPTCUDAExt.jl` was modified in the working tree by another work package while I ran; md5 of the version I used: `866f16bb4013385ff57b1107ebc24556`. The `t4/Manifest.toml` copy had a stale ZoomLPT entry without the CUDA extension (it came from `t4scout`); I added `CUDA`/`ZoomLPTCUDAExt` to it.

## 2. Targets (FoF b = 0.2 at z = 20, parent snapshot)

FoF: 2441 halos with ≥ 32 particles (largest 12591 particles = 1.19e7 M☉; 915 with ≥ 100; 78 with ≥ 1000). Particle mass 946 M☉ (Ωm = 0.3099, h = 0.67742). Candidates: 566 in bin A (106–315 particles), 64 in bin B (859–2066 particles). Within each bin the two with the largest Eulerian (z = 20 COM) distance to the nearest strictly more massive halo were taken. Full candidate ranking: `wpL/targets_candidates.csv`; IDs, q_c, R_L: `wpL/targets.h5`.

| target | bin | N_p | M [M☉] | R_L vol [h⁻¹kpc] | R_L 90 % [h⁻¹kpc] | r_max [h⁻¹kpc] | q_c [h⁻¹Mpc] | iso (E) / (L) [h⁻¹Mpc] | nearest more massive |
|---|---|---|---|---|---|---|---|---|---|
| A1 | 1–3e5 | 194 | 1.84e5 | 7.01 | 7.55 | 9.14 | (0.2334, 0.0338, 0.1480) | 0.229 / 0.209 | 214 p |
| A2 | 1–3e5 | 133 | 1.26e5 | 6.18 | 6.73 | 8.45 | (0.9949, 0.9781, 0.9175) | 0.206 / 0.205 | 204 p |
| B1 | 0.8–2e6 | 1317 | 1.25e6 | 13.28 | 13.60 | 16.70 | (0.3685, 0.5894, 0.4494) | 0.255 / 0.269 | 4276 p |
| B2 | 0.8–2e6 | 935 | 8.85e5 | 11.85 | 12.74 | 17.43 | (0.6396, 0.0417, 0.8482) | 0.201 / 0.181 | 1207 p |

R_L vol = (3 N_p V_p/4π)^{1/3} (WP-F definition); R_L 90 % = 90th percentile of |q − q_c| (T2a definition); q_c = periodic mean of the cell-centred Lagrangian lattice positions. The most-isolated candidates are isolated only to ~0.2 L: in a 1 h⁻¹Mpc box no halo of 10⁵–10⁶ M☉ is more isolated than that. A1/A2 have a more massive neighbour only barely heavier (214/204 p). The nearest more massive halo's Lagrangian centre is farther than R_S(τ = 0.4) for all four (§3), so no larger FoF halo is engulfed.

**These halos are not yet formed at z = 30.** At z = 30 the FoF group holding most of a target's z = 20 members has 1, 1, 1, 3 particles (A1, A2, B1, B2), at z = 25 it has 3, 5, 263, 225 (`M_ref` column of `chaos_floor.csv`). C2 is therefore not meaningful at z = 30, and for A1/A2 also not at z = 25. Only z = 20 has a halo at the target scale.

## 3. Local-criterion radii r_τ (D(z=20)·δ̄_lin(<r), top hat about q_c)

Exact spectral evaluation (`env2.jl`, 160 log-spaced radii 3 – 490 h⁻¹kpc), evaluated at q_c − h/2 because δ is cell-centred. D(z=20) = 0.0606698 (ZoomLPT.growth_D). Checked against a real-space grid-sphere mean at r = 0.02, 0.05 and 0.1: agree to 0.01–0.3 % (`env_check.jl`). First downward crossing outward from 0.5 R_L; log-r interpolation. `wpL/rtau.csv`, profiles `wpL/env_t4.h5`.

D·δ̄(<r) at R_L, 2, 5, 10, 20, 50 R_L (R_L vol):
- A1: 1.60 / 1.02 / 0.45 / 0.016 / −0.155 / −0.135
- A2: 1.71 / 1.26 / 0.62 / 0.25 / −0.110 / −0.145
- B1: 1.58 / 0.87 / 0.34 / 0.039 / −0.042 / (r > L/2)
- B2: 1.60 / 0.96 / 0.52 / 0.16 / −0.091 / (r > L/2)

r_τ / R_L (R_L vol; in brackets R_L 90 %), r_τ in h⁻¹kpc:

| target | τ = 0.4 | τ = 0.5 | τ = 0.6 | τ = 0.7 |
|---|---|---|---|---|
| A1 | 5.35 (4.97), 37.5 | 4.64 (4.31), 32.5 | 3.86 (3.58), 27.1 | 3.20 (2.97), 22.4 |
| A2 | 6.73 (6.19), 41.6 | 5.73 (5.27), 35.4 | 5.10 (4.69), 31.5 | 4.58 (4.21), 28.3 |
| B1 | 4.32 (4.22), 57.4 | 3.40 (3.32), 45.2 | 2.84 (2.78), 37.8 | 2.47 (2.41), 32.8 |
| B2 | 6.59 (6.13), 78.1 | 5.21 (4.85), 61.7 | 4.11 (3.82), 48.7 | 3.07 (2.86), 36.4 |
| **median** | 5.97 | 4.93 | 3.99 | 3.14 |

**Comparison.** Our medians (z = 20, 1.3e5–1.2e6 M☉) are 3.1 – 5.0 R_L at τ = 0.5 – 0.7 (3.1 / 4.0 / 4.9 at τ = 0.7 / 0.6 / 0.5). That is below report L's 7 – 10 R_L by a factor ~2 – 2.5, below WP-F's z = 30 medians (7.3 / 9.3 / 12.8 for τ = 0.7 / 0.6 / 0.5; 3e5 – 9e5 M☉, D(30) = 0.0413), and 0.75 – 0.81 of WP-F's z = 20 medians (4.2 / 5.1 / 6.1, 1e7 M☉ halos). The comparison at z = 20 is the relevant one for the frozen spec: the criterion uses D(z=20), 1.47 × D(30), so the same linear profile crosses τ at smaller r. Two caveats, not tested here: the D·δ̄ profiles go to zero or negative at 10 – 20 R_L (A1 −0.155 at 20 R_L), because the 1 h⁻¹Mpc box has zero mean and lacks long modes (WP-F estimated that a 2 h⁻¹Mpc box misses 26 % / 36 % of σ² at 10 / 20 R_L, and more here), so these r_τ are lower than the full-P values (WP-F's analytic correction was a factor ~1.5 at z = 30); and there are only four targets, so the spread (±30 %) is not constrained.

**R_S feasibility** (R_S = R_N + w = 1.64 r_τ, t = 4h = 7.8 h⁻¹kpc, requirement R_S + t/2 ≤ 0.35 L = 350 h⁻¹kpc): the largest case is B2 at τ = 0.4 with R_S = 128 h⁻¹kpc and (R_S + t/2)/L = 0.132. **All 16 (target, τ) are feasible; no flags** (limit would be r_τ ≤ 211 h⁻¹kpc). The nearest more massive halo's Lagrangian centre is ≥ 0.18 h⁻¹Mpc away (iso (L)), beyond R_S(τ = 0.4) ≤ 0.128 for all four.

Zone-N particle counts (R_N = r_τ, τ = 0.4 → 0.7): A1 29664 → 6342, A2 40495 → 12777, B1 106503 → 19831, B2 267868 → 27181.

## 4. Filter Λ(z = 20) from the report-I rule, D σ_lin(k < Λ) = 0.82, with this box's spectrum

**No Λ satisfies the rule.** D(z=20) = 0.0606698. Using all 512³ modes of the box (sharp cut in |k|, up to the corner of the Fourier cube):

| | D σ_lin |
|---|---|
| realisation (this δ), all modes | **0.666** (rms δ(D=1) = 10.98) |
| realisation, sphere k < k_Ny = 1608 h/Mpc | 0.656 |
| expectation, CLASS P(k) × box modes (σ₈-calibrated) | 0.664 (cube), 0.652 (sphere) |
| expectation, continuum integral to k_Ny | 0.687 (P_cdm) / 0.681 (P_total) |
| expectation, continuum, to the table's maximum k = 5232 h/Mpc | 0.750 / 0.734 |

The maximum over Λ is below 0.82 even in the continuum up to 5232 h/Mpc (σ grows only logarithmically at these k). For reference, the same quantity at z = 25 and 30 is 0.606 and 0.508 (continuum, to 5232). I propose nothing. The ~7 % high realisation power (§1) would shift these by ~3 %, not enough to reach 0.82.

## 5. Chaos floor (C1 – C6, `metrics.jl`, T2a definitions, parent vs perturbed parent)

Computed for every target and every τ (R_N = r_τ), at z = 30 / 25 / 20, standing for z = 1 / 0.5 / 0 thresholds (C1 0.1/0.1/0.25 h; C2 1/1/3 %; C3 0.02/0.02/0.05; C4 0.1/0.1/0.5 h; C5 0.1 h; C6 0.02). h = h_mesh = 1/512. Table of the maximum over the 4 targets × 4 τ (`wpL/chaos_floor.csv`, all rows):

| z | C1 [h] | C2 | C3 | C4 [h] | C5 [h] | C6 (zone-N particles = full-box particles) |
|---|---|---|---|---|---|---|
| 30 (↔ z=1) | 1.8e-6 | 0 | not evaluable | 2.9e-6 | 1.5e-7 | 2.5e-3 |
| 25 (↔ z=0.5) | 2.2e-6 | 0 | not evaluable | 2.9e-6 | 2.0e-7 | 1.4e-3 |
| 20 (↔ z=0) | 2.2e-6 | 0 | not evaluable | 4.8e-6 | 2.7e-7 | 2.5e-3 |

- **C3 is not evaluable** (as expected): R_200m from the FoF mass is 0.5 – 0.6 cells for A (1.2e-3 h⁻¹Mpc = 0.61 cell for A1) and 1.1 – 1.2 cells for B, so the frozen bins (r_max = R_200 − 2h ≤ h) do not exist. The diagnostic C3d (bins in [h, 8h]) is 0 at the floor.
- **Every criterion is met with orders of magnitude to spare** (C6 by a factor ≥ 8; it is the KS discreteness of the node-density sample, which grows as zone N shrinks: 5e-4 at τ = 0.4 → 2.5e-3 at τ = 0.7 for A1).
- **C2 at z = 30 and 25 is vacuous** (the group is not a halo yet, §2). At z = 20 the target FoF masses are identical between runs (194, 133, 1317, 935).
- **Resolution of the floor.** The Float32 snapshots quantise positions to ~1.2e-5 h (rms), and max |Δx| over the box is 6.1e-5 h at all three z. So the table above is the floor at snapshot precision, not the true dynamical chaos amplification. For that I re-ran both runs and dumped the final z = 20 positions at full hi + lo precision: **the parent–perturbed rms |Δx| is 5.9e-6 h** (median 4.8e-6, 99.9 % 1.9e-5, max 5.9e-5 h) for an initial perturbation of rms 1e-6 h, i.e. growth ×6 over 200 steps. This includes the Float32 atomic non-determinism of the GPU deposit, which I did not separate (no unperturbed rerun compared at Float64). Even this is four orders of magnitude below the tightest displacement threshold (C4 ≤ 0.1 h), so the floor is not a constraint.
- Unlike T2a, **the chaos-floor ICs are bit-identical except for the perturbation** (cached `ics/parent_ics.h5`), so the difference is the perturbation plus run-to-run GPU round-off.

## 6. Reproduce

    cd ~/Projects/Vespa.jl; P="--project=lib/ZoomLPT/scripts/t4"; S=lib/ZoomLPT/scripts/t4
    julia -t 16 $P $S/music_t4.jl                                    # MUSIC + delta(D=1) + provenance (CPU, 535 s)
    export JULIA_CUDA_HARD_MEMORY_LIMIT=20GiB
    julia -t 8 $P $S/validate_ics.jl                                 # GPU-IC route vs CPU parent_ics at 64^3
    julia -t 8 $P $S/ics_gpu.jl 640                                  # 2LPT ICs on the GPU (ext = 5N/4, see §7)
    julia -t 8 $P $S/parent_run.jl parent; julia -t 8 $P $S/parent_run.jl chaos
    julia -t 8 $P $S/targets.jl; julia -t 8 $P $S/env_t4.jl; julia -t 8 $P $S/lambda_t4.jl
    julia -t 8 $P $S/chaos_floor_t4.jl                               # 21 min, single-threaded metrics
    T4_F64FINAL=1 T4_OUTNAME=parent_f64 julia -t 8 $P $S/parent_run.jl parent   # and chaos_f64; then chaos_f64.jl
    julia -t 8 $P $S/alias_check.jl; julia -t 4 $P $S/env_check.jl

## 7. Problems and deviations

1. **Deviation: ICs use de-aliasing extension ext = 5N/4 = 640, not 3N/2 = 768.** At 512³ the 3N/2 `compute_core` ran out of GPU memory under the 20 GiB cap in both `:fast` and `:lean` modes (peak 21 GB on nvml); 5N/4 fits (as WP-F did). The effect measured at 256³ (Fourier-coarsened real δ, 384 vs 320): max |Δx| = 4.6e-5 h_mesh, rms 3.4e-6 h; max |Δp|/rms p = 3.6e-4; ψ₂ differs by 0.37 % rms; ψ₂'s contribution to x is ~1e-3 h. At 512³ the effect should be no larger. This is an IC-side difference (the 2LPT aliasing term), identical for parent and any zoom that uses the same ICs.
2. **The ICs are not made with `parent_ics` itself** (CPU Float64, ~100 GB of temporaries for 134M particles and long single-core FFTs) but with its GPU equivalent (§1). Agreement with `parent_ics`: 7e-8 h at 64³.
3. **Targets are small and sparse in time.** Targets have 133 – 1317 particles; none is a halo at z ≥ 30 (§2), so the C2 and C4-type comparisons at z = 30 and 25 describe dynamically young, unvirialised particles. The R_200 is ≤ 1.3 cells, so the "halo" is the FoF group of a few resolved cells (PM-limited, as WP-F noted).
4. **Box properties.** L = 1 h⁻¹Mpc lacks long modes: the D·δ̄ profiles are negative beyond ~10 – 20 R_L, so r_τ here are lower limits relative to a larger volume (WP-F's finding, now with a smaller box). Realisation power is 7 % above the CLASS expectation I computed (cosmic variance cannot give a constant 7 % over 10 bins; probably a normalisation difference in the MUSIC σ₈ convention or my TH calibration; not resolved).
5. **Mass bins:** A1 and A2 (1.84e5, 1.26e5 M☉) are inside the frozen 1 – 3e5 bin, but A2 is near its lower edge. The candidates with the largest isolation distance were taken; no extra criterion applied.
6. GPU atomics make runs non-deterministic at the last bit; the parent and the chaos run were each run twice (Float32-snapshot run and Float64-dump run); the two parent runs were not compared at full precision. The first-run snapshots are the reference for all metrics.
7. Another agent's process was never on the GPU when I ran (nvidia-smi checked before each job); several of the machine's Julia processes (other users of the 128 cores) were running during MUSIC.
