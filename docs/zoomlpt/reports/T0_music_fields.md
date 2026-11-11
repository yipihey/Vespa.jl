# T0 / WP-C: MUSIC2 + PANPHASIA fields for the LPT outside (ADR-0007, decision D2)

Question: can the zone outside a zoom region come from a second MUSIC2 run with the same
PANPHASIA descriptor and the filtered transfer function T(k)·W(k), with ψ₁ and ψ₂ taken from a
1LPT and a 2LPT run?  Short answer: **yes**, with the conventions and caveats below.  Everything is
measured on a 100 Mpc/h box, EAGLE descriptor
`[Panph1,L16,(31250,23438,39063),S12,CH1050187043,EAGLE_L0100_VOL1]`, z_start = 50, Planck-like
ΛCDM (Ω_m = 0.3099, σ₈ = 0.8159), Eisenstein–Hu transfer function, 64³ and 128³ grids, CPU only.
Code: `lib/ZoomLPT/src/musicfields.jl` (reader + conversions, tests without MUSIC in
`test/test_musicfields.jl`), `lib/ZoomLPT/scripts/` (all numbers below; `scripts/run_all.sh`).
Raw outputs: `/zpool/nvme/data/tabel_scratch/zoomlpt/wpC/q{2,3,4}_raw.txt`.

![phases](T0_music_phases.png)

## 1. Layout of MUSIC2 `format = generic` (src/plugins/output_generic.cc)

| item | content |
|---|---|
| `/header/grid_{off,len}_{x,y,z}` | UInt32 **vectors, one entry per level levelmin..levelmax**. `len` = interior cells of that level. `off` = offset of the level's first cell **relative to its parent level's first cell, in PARENT cells** (MUSIC `grid_hierarchy::offset`). Absolute start (own cells) = 2·(start_parent + off); level levelmin starts at 0. Verified: 3-level zoom, the 2×2×2 block-average of level 8 equals level 7 in the overlap to 0.0000 rms. |
| `/header` attrs | `levelmin`, `levelmax` only. **Not stored**: box length, z_start, D(z_start), and the domain shift (below). |
| datasets `level_LLL_DM_{rho,potential,dx,dy,dz,vx,vy,vz}` | Float64, shape (n+2·nbnd)³, `nbnd = 4` (hard-coded in main.cc `const unsigned nbnd = 4`), written C-order i,j,k with k fastest, so HDF5.jl returns them with reversed dims; the reader permutes to `[x,y,z]`. With baryons off there are no `BA_*` sets. |
| ghost layers | `rho`: zeros. `potential`: filled. `dx,dy,dz,vx..`: **copies of the potential's ghost values (garbage)**, because the displacement grid is a copy of the potential grid and the gradient only writes the interior. All ghosts (4 per side) are stripped by the reader. |
| levels written | all levels 0..levelmax exist in the file; levels < levelmin are empty (zeros) and in a unigrid the level below levelmax is a Fourier-coarsened duplicate. Only levelmin..levelmax are returned. |
| `rho` | **linear δ at z_start** (δ(z_start) = D₊(z_start)·δ(z=0)), cell-centred, mean zero. rms 0.069 at 64³. Identical in the 1LPT and 2LPT runs (max difference 4e-22) when the transfer function has θ = δ (see §3). |
| `dx,dy,dz` | displacement **in BOX units (fraction of boxlength)**, at z_start, MUSIC sign: positions q + d, ∇_box·d = −δ(z_start). In a 2LPT run it is the combined displacement u₁ + (3/7)·u₂-type term (main.cc l. ~1180: `u2LPT *= 3/7`). |
| `vx,vy,vz` | velocities (not used here). |
| `potential` | ∇²φ = δ potential in box units (not used here). |
| grid | cell-centred: cell centre = (index + ½)/2^level (`output_generic`/`cell_pos`). |
| **domain shift** | for a zoom MUSIC translates the whole domain by `shift` levelmin-cells ("Domain will be shifted by (12, 0, −4)" in the log, **not in the HDF5**), so that the region is central. True lattice index at level ℓ = (stored − shift·2^(ℓ−levelmin)) mod 2^ℓ. PANPHASIA phases refer to the TRUE frame (verified: un-shifted zoom level 6 equals unigrid level 6 to 1e-15 away from the patch; without the shift the correlation is 0.004). Parse it with `music_domain_shift(logfile)`. |

Implemented: `read_music_generic(path; boxlength, shift)`, `music_level`, `music_true_start`,
`music_cell_origin`, `music_unshift`, `music_domain_shift`, `music_dplus_start`.

## 2. Conventions versus ours (DiscoDJNative)

Ours: ∇²φ = δ, ψ₁ = −∇φ (∇·ψ₁ = −δ), x = q + D ψ₁ + D² ψ₂, D(a=1) = 1, ψ₂ from
`compute_core(fphi, nlpt_kernels(N, L); n_order = 2)` with the EdS recursion (ψ₂ coefficient
−3/7 on the second-order source), `fphi = rfft(δ, [3,1,2]) · (−1/k²)`.

Unigrid 64³ run, δ_MUSIC/D → fphi → `compute_core`, compared with MUSIC (scripts/q2_conventions.jl):

**(a) ψ₁.** MUSIC 1LPT `dx` × L / D_start vs DiscoDJNative ψ₁ (L = 100 Mpc/h, D_start = 0.0251908):
correlation 1.000000 for all three components, slope 1.00000, rms ratio 1.00000 (rms 4.09/3.95/4.34
Mpc/h); in every |k| band transfer = 1.00000 to 5 digits. (Spectral, because the unigrid path uses
the k-space FFT solver.) ∇·(MUSIC ψ₁) = −δ(D=1): corr 1 − 1e-15, slope 1.0000000.

**(b) ψ₂.** (MUSIC 2LPT − MUSIC 1LPT) × L / D_start² vs DiscoDJNative ψ₂:
sign **+**, amplitude factor **1** (no extra 3/7 or 6/7), corr 0.9649/0.9665/0.9647, slope 0.866/0.872/0.866
(rms ratio 0.90), the deficit entirely at high k. Per band (transfer / corr):

| \|k\|/k_f | 0.5–1.5 | 2.5–4.5 | 4.5–8.5 | 8.5–16.5 | 16.5–24.5 | 24.5–32.5 |
|---|---|---|---|---|---|---|
| transfer | 0.9996 | 0.9986 | 0.9917 | 0.932 | 0.716 | 0.436 |
| corr | 1.00000 | 0.99998 | 0.99971 | 0.9950 | 0.9615 | 0.870 |

Cause: in a unigrid run MUSIC forces `kspace2LPT = false` (main.cc l. ~552–559, overriding any config),
so the 2LPT source is a **finite-difference** stencil (`compute_2LPT_source`, order 4 and 6 use the same
stencil, order 2 is worse: transfer 0.99/0.71/0.21 in the same bands), and has no 3/2-rule de-aliasing, while
DiscoDJNative is spectral and de-aliased. The FFT 2LPT code (`compute_2LPT_source_FFT`) is unreachable
(no C++ change attempted). With the filtered spectrum this is a ≈ 3 % rms effect, 1.5 % amplitude (§3).
The low-k amplitude check (0.9996 at the lowest bin) is the EdS-versus-ΛCDM D₂ difference (Ω_m(a)^−1/143, ≈1e-4 at z = 50).

**Mapping, with D ≡ D₊(z_start)/D₊(1) as printed by MUSIC (`D+_start = 0.0251908` in the log):**

    δ(D=1)   = rho / D
    ψ₁       = + L · (dx,dy,dz)_{1LPT run} / D                      [Mpc/h, our sign]
    ψ₂       = + L · ((dx,dy,dz)_{2LPT run} − (dx,dy,dz)_{1LPT run}) / D²
    x(D)     = q + D ψ₁ + D² ψ₂ ,   q = L·(true cell index + 1/2)/2^level

Implemented as `music_delta`, `music_psi1`, `music_psi2` (analytic plane-wave tests pass).
Use MUSIC's own D: it includes radiation (ZeroRadiation = no). The matter+Λ Heath integral
`lcdm_growth_ratio(50; Om = 0.3099)` = 0.024983, **0.8 % lower**, and would mis-scale ψ by that much.
D itself is not an HDF5 attribute: read it with `music_dplus_start(logfile)`.

## 3. A filtered transfer function keeps the phases

Plugin: **`transfer = camb_file`** (`src/plugins/transfer_camb.cc`) with `transfer_file = …` in `[cosmology]`.
The `music` plugin must NOT be used: it has no `theta_matter`, which the 2LPT branch requests
(main.cc l. ~935), so every 2LPT run throws "Invalid type requested". Column convention of `camb_file`
(13 whitespace columns, `#` lines skipped): 1 k[h/Mpc], 2 T_cdm, 3 T_b, 4–6 unused, 7 T_total, 8–10 unused,
11 T_v,cdm, 12 T_v,b, 13 unused. DM-only 1LPT reads column 7; **2LPT reads the velocity transfer function
(columns 11, 12, combined with Ω_b/Ω_m)**, so the table must carry the same T·W in columns 2, 3, 7, 11, 12 or
the 1LPT and 2LPT runs see different linear fields (a wrong column silently mis-normalises). Check in the data:
δ identical in the filtered 1LPT and 2LPT runs to 8e-17. All entries must be > 0 (log₁₀ is taken), so W is
clamped at 1e-30·T. The table is T_EH from MUSIC's own `input_powerspec.txt` (T ∝ √(P/k^{n_s})), re-sampled
on a 1.5 % log grid (`scripts/filtertable.jl`). The unfiltered table reproduces the `eisenstein` plugin run: corr 1.000000, rms ratio 0.999972.

**Normalisation.** The table plugin is not pre-normalised, so MUSIC normalises to σ₈: a filtered table would be
boosted. Fix: give the filtered run σ₈ = 0.8159·√(I_f/I_u), I = ∫dln k k^{3+n_s} T²W²|W₈(kR)|². The
integral predicts 0.997568; one secant iteration on the measured low-k amplitude gives
σ₈,f = 0.81394481 (ratio 0.997604) and **⟨|δ̂_f/δ̂_u|⟩ = 1.00000000 at |k| ≤ 3.5 k_f**. Residual k-independent
scatter in |δ̂_f/δ̂_u|/W − 1 is 3.6e-5 (spline of two different tables).

Run: unigrid 64³, k_Nyq = 2.0106 h/Mpc, k_c = 0.5 k_Nyq = 1.0053, n = 6 (W(k_Nyq) = e^-64 = 1.6e-28).

| \|k\|/k_f | k [h/Mpc] | W(k) | ⟨\|δ̂_f/δ̂_u\|⟩ | max \|ratio/W − 1\| | max \|arg ratio\| [rad] |
|---|---|---|---|---|---|
| 0.5–1.5 | 0.080 | 1.00000 | 1.00004 | 3.6e-5 | 1e-11 |
| 4.5–8.5 | 0.433 | 0.99139 | 0.99143 | 3.6e-5 | 1e-8 |
| 8.5–12.5 | 0.676 | 0.89970 | 0.89973 | 3.6e-5 | 4e-7 |
| 12.5–16.5 | 0.923 | 0.54039 | 0.54041 | 4.0e-5 | 1e-5 |
| 16.5–20.5 | 1.172 | 0.10318 | 0.10319 | 6.8e-5 | 5e-5 |
| 20.5–24.5 | 1.421 | 1.7e-3 | 1.7e-3 | 1.1e-3 | 6e-4 |
| 24.5–28.5 | 1.672 | 1.7e-7 | 1.7e-7 | – | – |

Phase coherence |Σ δ̂_f (Wδ̂_u)*|/√(ΣΣ): 1 − C = 5.6e-16 (W > 0.1), 6.7e-16 (W > 0.01), 1.0e-15 (W > 1e-4).
So the phases are identical; the phase "error" in the table is round-off relative to the vanishing amplitude. The filter
floors at ~1e-9 relative amplitude (MUSIC noise), irrelevant for W < 1e-8.

ψ₁ of the filtered run = W·ψ₁ of the unfiltered run to 1.1e-3 at W > 1e-3. ψ₂ of the filtered run versus
DiscoDJNative ψ₂ computed from the filtered δ: corr 0.99955, slope 0.9854 (1.5 % amplitude deficit), rms(diff)/rms ≈ 3 % (**≈ 3 % rms ψ₂ error** from MUSIC's
FD source, vs ≈ 27 % rms difference / 10 % amplitude deficit unfiltered), band transfer 0.9993 (|k| < 4.5 k_f), 0.993 (4.5–8.5), 0.972 (8.5–12.5), 0.939 (12.5–16.5).
Filtering reduces rms ψ₁ from 4.13 to 4.02 and ψ₂ from 0.83 to 0.74 Mpc/h.

## 4. Phases across resolution and across levels

### 4a. Unigrid levelmin 6 versus 7 (same descriptor, same T)

Fourier coefficients of the common modes (|k_i| ≤ 31 cycles/box), **after correcting the cell-centred
sampling phase e^{−iπk/N} per axis** (without it the aggregated correlation looks like 0.99 at |k| ≤ 8 k_f
and 0.65 at 40 k_f: that was the earlier "0.99"; the cell-centre half-cell offset differs between 64³ and 128³).
C = |Σ ab*|/√(Σ|a|²Σ|b|²):

| \|k\|/k_f | 0.5–1.5 | 2.5–4.5 | 4.5–8.5 | 8.5–12.5 | 12.5–16.5 | 16.5–20.5 | 24.5–28.5 | 28.5–32.5 | 40.5–54.5 (≥ Nyq₆) |
|---|---|---|---|---|---|---|---|---|---|
| C | 1.000000 | 0.999997 | 0.99997 | 0.99981 | 0.99933 | 0.9982 | 0.9928 | 0.9879 | 0.967 |

Amplitude ratio 7/6 = 1.000 ± 5e-4 in every bin (so no window-function difference). Aggregated: 1 − C =
8.7e-7 (|k| ≤ 4), 1.4e-5 (≤ 8), 2.0e-4 (≤ 16 = k_c), 9.2e-4 (≤ 24), 2.4e-3 (≤ 31). **Degradation grows like
(1−C) ∝ k⁴ and is the same at all |k|** (plot, left). Interpretation: not a bug and not simple top-hat cell
aliasing (that model predicts a decorrelation 10²–10³ times larger than observed and is ruled out);
it matches PANPHASIA's finite-level basis (the level-6 field lacks the level-7 detail functions, whose
Fourier leakage reaches below the level-6 Nyquist). ψ₁ shared-mode relative error between levels:
0.26 % (|k| ≤ 8 k_f), 0.7 % (≤ 16), 1.7 % (≤ 31) rms. I did not separate PANPHASIA-basis truncation from other
effects beyond this scaling; "approximately k⁴, small at k ≤ 0.5 k_Nyq" is the measured result.
For the D2 filter (W bites at k_c = 16 k_f): C ≥ 0.9993 where W ≥ 0.5.

### 4b. Zoom (levelmin 6, levelmax 7, ref_center (0.3,0.5,0.6), ref_extent 0.25) versus unigrid 128³

- Domain shift (12, 0, −4); level-7 patch offsets in the HDF5 (23, 24, 26) parent cells → stored start (46, 48, 52) →
  **true start (22, 48, 60), size 32³**, i.e. box fraction [0.172, 0.422]×[0.375, 0.625]×[0.469, 0.719].
- **Coarse level = unigrid, exactly.** Level-6 δ of the zoom equals the unigrid-64³ δ to 7e-16 at
  Chebyshev distance ≥ 3 level-6 cells from the patch; inside the patch and the 2-cell shell around it
  (the level-7 ghost width) the coarse cells are replaced by the restriction of level 7 (corr 0.93 to unigrid 6).
- Level 7 in the patch versus unigrid 128³ (true-frame slice): **corr 0.99685, rms(diff)/rms 7.9 %, slope 0.994**.
  Independent of distance to the patch edge (8.6 % at the edge, 7.2 % in the interior), independent of `padding`
  (4, 8, 16, 24: identical to 12 digits), so not an edge or kernel-truncation effect. Coarse-grained over 2³/4³/8³ cells
  (1.6/3.1/6.2 Mpc/h): rms difference 3.3/4.1/2.7 %, corr 0.9995/0.9992/0.9997.
  ψ₁ in the patch: corr 0.9995/0.9994/0.9991, rms difference 3.3/3.4/4.4 %, slope 1.006–1.009.
- Spectral location (filtered fields, Hann-windowed patch): P_diff/P ≈ 2–3e-3 at k = 0.4–0.5 k_Nyq(level 6), 1e-4 at 0.16, i.e.
  the mismatch sits where level 6 and level 7 phases decorrelate (§4a) and is 1.5–2× the unigrid 6-vs-7 value; the surplus
  is probably MUSIC's polynomial prolongation of the coarse field (not separated).
  **So a nested zoom and a unigrid run describe the same universe only approximately in the fine patch: 1 − corr ≈ 3e-3, 3–8 % rms.**
- 3-level zoom (6,7,8, extent 0.12): level 8 block-averaged = level 7 to 0.0000 (exact nested consistency),
  level 7 vs unigrid 128³: corr 0.985, 17 % rms (smaller patch, more edge).

### 4c. Displacements in a nested run (FD, not spectral)

Away from the patch the level-6 *density* is the unigrid one, but the *displacement* is not: nested runs
use the hybrid/multigrid FD gradient. Unfiltered: ψ₁ differs from the unigrid FFT result by 4.9 % rms (corr 0.9988), ψ₂
by 6.7 % (corr 0.9978). **Filtered (k_c = 0.5 k_Nyq): ψ₁ 0.47 % rms (corr 0.999989), ψ₂ 1.2 % (corr 0.99993)**, δ 1e-7.
The filter confines the field to where the FD stencils are accurate.

## 5. Recipe for the outside fields

    # same box, cosmology, z_start, descriptor, levelmin as the inside run; use levelmax = levelmin (unigrid, spectral ψ₁)
    [setup]  boxlength = L ; zstart = z ; levelmin = levelmax = Lm ; baryons = no ; use_2LPT = no|yes   # run twice
    [cosmology]  ...same...; transfer = camb_file ; transfer_file = T_times_W.txt ; sigma_8 = 0.8159·√(I_f/I_u)·(1 + secant fix)
    [random] generator = PANPHASIA ; descriptor = [same descriptor]
    [output] format = generic ; filename = ic.hdf5
    [poisson] (defaults; unigrid forces FFT)

1. Table: `scripts/filtertable.jl` (T_EH from `input_powerspec.txt` of a plain run; columns 2,3,7,11,12 = T·W, clamp W ≥ 1e-30).
2. σ₈ for the filtered run from the integral ratio, then verify the low-k |δ̂_f/δ̂_u| = 1 and iterate once (done above: 1e-8).
3. Run 1LPT and 2LPT (workdir scratch; MUSIC writes wnoise/temp files to CWD), read both with `read_music_generic`
   (+ `music_domain_shift` for a zoom, + `music_dplus_start`), then `music_psi1(lev1, L, D)`, `music_psi2(lev2, lev1, L, D)`.
4. Choose levelmin_outside = levelmin_inside: the outside is then the exact coarse level of the inside's nested hierarchy
   (the zoom's coarse levels equal the unigrid fields bit-for-bit, §4b), so no phase mismatch at all
   except the nested-vs-unigrid FD ψ.
5. Pick levelmin so that k_c = 0.5 k_Nyq covers the modes needed (ψ₁ rms mismatch of the phases at k ≤ k_c ≲ 0.7 %).

## 6. What remains uncertain

- ψ₂ accuracy is limited by MUSIC's FD 2LPT source: ≈ 3 % rms (1.5 % amplitude; filtered, k_c = 0.5 k_Nyq), ≈ 27 % rms unfiltered; the spectral
  FFT 2LPT path exists in main.cc but is switched off in unigrid mode. If 3 % ψ₂ matters, either use DiscoDJNative (spectral,
  periodic unigrid, `compute_core` on MUSIC's δ, §2a: exact) for the outside, or raise k_c/N, or change C++ (not done).
- 2LPT time dependence: MUSIC uses 3/7 D² (≈ EdS, error ~Ω_m^{−1/143}); no ΛCDM D₂ correction. Matches our D-time convention.
- The nested-vs-unigrid mismatch in the fine patch (3–8 % rms) is measured, its two contributors are not cleanly separated.
- Only one descriptor/box/region and z_start = 50 tested; one hang of MUSIC/PANPHASIA in the same process after repeated runs
  (~2 of 40; `common.jl::run_music` now spawns fresh processes with a watchdog).
- The `generic` output has no header record of box length, D, domain shift: they must be carried with the run metadata (config + log).
