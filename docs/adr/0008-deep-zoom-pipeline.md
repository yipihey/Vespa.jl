# ADR-0008: A production pipeline for deep zooms embedded in a PANPHASIA universe (BlockAMR)

- **Status:** Accepted for implementation (2026-11-11, T. Abel: implement it; many extreme AMR runs are planned). P0 written; P1–P1d, P2, P3, P5, P6a, P6b done (P4a ran but its frame check fails; see below); the frame/bulk-flow closure is next.
- **Deciders:** T. Abel
- **Builds on:**
  - ADR-0007, whose decided design is a hybrid: nested N-body levels out to R_T = 2 R_N, with LPT-table isolated boundary conditions beyond;
  - BlockAMR (`lib/BlockAMR`): UInt128 block origins exact beyond 60 levels, multi-mass particles, `rho_ext`, a topgrid plus level gravity;
  - MUSIC2 (our fork, branch `music2`) and PANPHASIA.

## Goal
Run zoom simulations of arbitrarily small regions inside one PANPHASIA universe with BlockAMR. The extreme target is the smallest dark-matter halos, at the free-streaming scale of a WIMP-like CDM model: about 10⁻⁶ M☉, forming at z ≈ 30–60.
- **Simulated volume:** finite and isolated. The fine region plus one or two coarse N-body shells reach out to twice its radius.
- **The rest of the universe** enters through a precomputed table of the interior multipole expansion of its LPT potential.

## P0. Scale budget (why the current tools are not enough)

**Size of the target:** ρ̄_m ≈ 4.1 × 10¹⁰ h² M☉ Mpc⁻³ comoving. A 10⁻⁶ M☉ halo therefore has a Lagrangian radius R_L ≈ 1.2 pc/h comoving. ADR-0007's minihalo result (R_N ≈ 4–7 R_L) suggests a fine region of about 5–10 pc/h, and the coarse shells reach about 20 pc/h.

**Resolution:** ~50–100 cells across R_L means cells of ~0.02 pc/h.

**Depth in PANPHASIA:** PANPHASIA's root cube is 25 000 Gpc/h, and its maximum octree level is 50 (cell ≈ 0.022 pc/h). The free-streaming cutoff damps all power below ~0.1–1 pc, so phases finer than level 50 do not matter. **The target is reachable at PANPHASIA's maximum depth.** A larger free-streaming mass (warmer dark matter) leaves margin.

**Depth in the simulation:**
- In a 100 Mpc/h universe, R_L/L ≈ 1.2e-8 ≈ 2⁻²⁶·³, so the fine level is ≈ 2³³–2³⁴ cells per box side.
- In a 1 Gpc/h universe it is ≈ 2³⁷.

**Tool limits:**
- **MUSIC2** computes level sizes as `1 << level` in 32-bit integers. It cannot exceed level 30; our CONTEXT run reached 29.
- **BlockAMR:** UInt128 origins, exact; on the device, positions are split into an integer plus a Float32 fraction. No limit.
- **The ZoomLPT table** is relative to the expansion centre and has no depth limit. The generator, however, currently handles only one periodic grid of sources.

**Transfer function:** the CDM transfer function is needed to k ≈ 10⁷ h/Mpc, with the free-streaming and kinetic-decoupling cutoff. The default CLASS output stops far below that.

## Pipeline stages

### P1. Deep initial conditions (started)
1. **Audit MUSIC2** (our fork) for 32-bit level arithmetic and absolute-index overflow: `1 << level`, offsets, PANPHASIA plugin indices, output plugins.
   - Decide between a 64-bit patch of MUSIC2 (preferred: it keeps the validated multi-scale convolution of Hahn & Abel 2011, 2LPT and the PANPHASIA plugin) and a new generator.
   - Patch on branch `music2-deep`.
2. **Validation beyond level 31:** PANPHASIA's resolution and box independence gives a reference. The same physical sub-volume can be generated
   - as the deep level of a nested run, and
   - as a small periodic box from the PANPHASIA sub-cube descriptor.

   Their short-wavelength modes must agree to PANPHASIA's level-to-level consistency, measured in ADR-0007 T0: 1 − C ≈ 10⁻⁶–10⁻⁴.
3. **High-k transfer function:**
   - CLASS to k ≈ 10⁷ h/Mpc if feasible;
   - otherwise a validated fit times the analytic free-streaming and kinetic-decoupling damping (e.g. Green, Hofmann & Schwarz 2005 — to be verified on ADS);
   - delivered through MUSIC2's `camb_file` plugin with the column convention established in ADR-0007.

### P2. Hierarchical outside table
Extend `generate_table` to sources on MUSIC2's nested levels:
- each level contributes the LPT elements of its own shell, i.e. outside the next finer level's region;
- the root level contributes the periodic remainder and image correction;
- the frame comes from the nested LPT centre of mass;
- the schema records the level layout (`/lpt` levels exist in `zoomlpt-table/1`);
- GPU, Float32 with compensated sums.

**Validation:** a nested-source table against a unigrid-source table for the same universe at a depth where both are possible.

### P3. BlockAMR coupling (started)
1. **Isolated topgrid:** zero-padded Hockney FFT with a matched kernel, as an option next to the periodic topgrid. The refined levels keep their Dirichlet boundaries from the coarser potential.
2. **External potential:** add Σ a_lm(D) R_lm to the topgrid potential only.
   - It is harmonic inside the region, so the level solves, whose Dirichlet values come from the coarse potential, represent it automatically.
   - Particles and gas see it through the existing kicks.
3. **Zone-S deposit:** LPT shell elements at their analytic positions go into `rho_ext` each step. The analytic tapered-background profile is applied as well.
4. **Frame:** a comoving frame following the LPT centre of mass. Because the topgrid cannot follow a region that moves many region sizes, the fictitious uniform force is taken from the table. Positions are frame-relative, and the frame trajectory is recorded to map back.
5. **Hybrid initial conditions:** multi-mass particles (fine plus 2³/4³ merged shells, or MUSIC2 nested levels) inside R_T, read into BlockAMR.
6. **Validation (ADR-0007 T2b):**
   - reproduce the reference-PM hybrid result for one T2a cluster in BlockAMR at the same resolution;
   - then use AMR refinement to measure the halo density profile against a conventional nested zoom in BlockAMR.

### P1 result (2026-11-11, `docs/zoomlpt/reports/P1_deep_ics.md`): MUSIC2-deep is viable, to PANPHASIA's maximum depth
**MUSIC2 (branch `music2-deep`):**
- **64-bit patch** of level arithmetic and absolute indices, in mesh.hh, main.cc, random_panphasia.cc, the PANPHASIA descriptor prototypes, the Fortran `2**lextra`, and the region and output plugins.
- **Bit-identical** to `music2` on 5 configurations up to level 28.
- **Not deep-capable:** the MUSIC RNG (refuses levelmax > 30) and the enzo/gadget_tetmesh/gamer2/tipsy/arepo/swift outputs. **The `generic` output is deep-safe** (relative offsets only). Consumers must use integer lattice indices, since doubles are only ~16 ulp per cell at level 48.

**Two non-overflow bugs fixed:**
1. `largest_power_two_lte` garbled the field for descriptor sides that are powers of two (S2, S4, …).
2. `convolution::perform` re-adds a DC constant on the wrong cells. The constant scales as 1/√V, so as shipped MUSIC2 becomes **unstable beyond ~level 22 in a 100 Mpc/h universe** (rms δ ~ 3e4). New key `dc_fix`, on automatically for levelmax > 30 or very small boxes; otherwise unchanged.
   - Our CONTEXT ICs were made with MUSIC1. Whether MUSIC1 shares this code path is unchecked.

**Deep validation:**
- A 100 Mpc/h universe nested from levelmin 7 to levelmax 48 (PANPHASIA level 50) takes 11.5 s and 281 MB.
- Against an independent periodic sub-cube box, the finest level agrees to 1 − C = 1e-7 … 5e-4 per k shell (2e-4 in the near-Nyquist shell). The amplitude ratio is 1.000 ± 2e-3.
- There is no degradation from level 20 to 48.

**Transfer function** (`scripts/deep_ics/deep_tf.jl`):
- CLASS at z = 100 up to k = 1e5 h/Mpc (311 s). Beyond that, a Mészáros-logarithmic extension, matched in value and slope, reproduces CLASS at 1e5 to 0.2 % when matched at 1e4.
- Times the Green, Hofmann & Schwarz (2005) free-streaming and kinetic-decoupling damping.
- Defaults (100 GeV, T_kd = 30 MeV): k_fs = 2.5e6 h/Mpc, M_cut = 1.0e-6 M☉. Validated in MUSIC2 to 1–2 % up to 3 k_fs.
- Citations verified on ADS.

**Open:**
- 2LPT, levelmin_TF and baryons at depth;
- an independent check of the displacements at depth;
- the CLASS extension is validated over only one decade;
- the box length, D₊ and domain shift must be taken from the MUSIC log (the `generic` output does not carry them).

**Follow-up assigned (P1b):** 2LPT and the displacement check at depth.

### P1b result and decision (2026-11-11): δ from MUSIC2-deep; displacements from our own nested solver in correction form
**What P1b found:**
- **δ is exact to level 48, but MUSIC2's displacements, velocities and ψ₂ become roundoff noise beyond level ~27–30.**
  - MUSIC differentiates the *absolute* potential in double precision. The gradient error, ~eps·φ/h, grows as 2^ℓ, while the real short-mode ψ shrinks as 2^−ℓ.
  - FD against spectral ψ₁ on the finest patch: 1 − C = 1e-6 at level 20, 0.12 at 27, 0.74 at 30, ~1 at 33.
  - Tightening the multigrid tolerance helps 20× but does not fix it.
- **Spectral ψ₁ formed from MUSIC's own deep δ** agrees with the independent sub-cube as well as δ does, at levels 33 and 48. δ is therefore the reliable product.
- **The WIMP dress rehearsal** (100 Mpc/h universe, levelmax 31, finest cell 0.047 pc/h, 10 s): the per-octave variance falls from ~0.07 to 0.003 across levels 27–31, so the cutoff is resolved.

**Decision:**
1. MUSIC2-deep supplies **δ per level** only.
2. Displacements (ψ₁, ψ₂) are computed by a new **nested solver in correction form**: ψ_ℓ = I[ψ_{ℓ−1}] + Δψ_ℓ, with Δψ_ℓ sourced by δ_ℓ − I[δ_{ℓ−1}]. That residual is a short-range source, solved on the padded level patch.
3. ψ₂ is built the same way from the tidal tensor split I[T_{ℓ−1}] + ΔT_ℓ, so the long × short couplings are exact.
4. **Everything is stored relative to the target,** with the uniform ψ(x_c) removed. Every per-level quantity therefore has the magnitude of that level's own modes.
5. This applies to all levels beyond ~25. MUSIC's displacements are acceptable at ≤ 25, and P2's tests at ≤ 16 are unaffected.

**Assigned:** P1c.

### P2 result (2026-11-11, `docs/zoomlpt/reports/P2_nested_table.md`)
**API:**
- `nested_sources(m1, m2; q_ref, D)`: every MUSIC level contributes the cells not covered by a finer level, positioned from exact integer lattice offsets relative to `q_ref`.
- `nested_setup(...)`: errors if zone S is not covered at spacing ≤ h_top.
- `generate_table_nested(...; device = :gpu)`.
- The background profile is normalised to the discrete weight sum by default.

**Validation:**
- **Bookkeeping:** exact. A one-level hierarchy reproduces the unigrid generator to 1e-16. GPU against CPU: 2.8e-5.
- **MUSIC nested (levels 7–9) against unigrid 512³, same descriptor:** far-field Δg = 1.7e-3 rms(g_N), 80 % uniform (l = 1). Of that:
  - bookkeeping: 2.4e-4;
  - MUSIC's nested-versus-unigrid field mismatch: 1.9e-3, shrinking with source distance (1.3e-3 → 1.2e-5).
- **Deep case** (levels 7–16, 4.85M elements): a table in 2.3–3.0 s on the GPU (2 GiB). Chebyshev off-node error 1e-7.

**Requirements carried into P5:**
1. **Store the shell relative to the target.** `/shell/q` is currently absolute Float64, which is adequate only to level ~30. Store it as an integer lattice index relative to the target plus a fraction, as P1c does.
2. **Take `q_ref` from MUSIC's actual finest patch** (`music_level_center`). MUSIC quantises the refinement region; one patch was off by 0.44 Mpc/h.
3. **Choose `Drange` automatically from R_valid(D),** with zone-F sources kept outside the Eulerian zone-N radius.
4. **At depth > ~25, the sources' ψ must come from the P1c nested correction solver,** not from MUSIC's displacements. `nested_sources` must accept ψ per level directly.

### P1c result (2026-11-11, `P1_deep_ics.md` §P1c): the nested displacement solver is exact on short modes to level 48; the smooth tidal part is 3–25 % off
**The solver (`DeepDisp`, P5 provider):** domain decomposition.
- The root is spectral and periodic.
- Each level adds an isolated zero-padded spectral solve of its own δ, plus a smooth "outside-source" field, the difference between the parent's field and the parent's own-footprint isolated solve, fitted by a degree-10 Legendre polynomial.
- ψ₂ is built from the full tide on every level.
- Everything is frame-relative.

**Accuracy:**
- **Root:** equals DiscoDJNative to 1e-15.
- **Level 20, against MUSIC:** short modes to 1e-7–2e-6.
- **Levels 33 and 48, against independent sub-cube boxes:** ψ₁ and the tide match as well as δ does.
- **Roundoff:** none. 42 levels run in 45 s.

**Open:** the smooth part, i.e. the tide-induced deformation from sources outside each patch, is good only to **3–8 % in ψ₁ and 10–25 % in ψ₂**. At depth it dominates ψ′, about 11 cells across the patch at L48.
- **Not acceptable for production.**
- **P1d** replaces the polynomial with a harmonic representation: a fitted harmonic χ, or exact interior multipoles with patches sized for convergence.
- **Target:** ≤ 1e-3 (ψ₁) and ≤ 3e-3 (ψ₂) in the region used.
- **Validation:** against a unigrid computation of the same universe across several nested levels.

### P1d result and production rules (2026-11-11, `P1_deep_ics.md` §P1d)
**The cause:** each zero-padded isolated solve dropped k = 0. That is a uniform neutralising background with non-zero divergence, which no harmonic basis can hold, and the error accumulated over levels at ~3 % per level.

**The fix:** restore the background, then fit one harmonic Φ per level (ψ = ∇Φ, T = −∇∇Φ, in the exact nullspace of the Laplacian) jointly to the parent's ψ and T. Beyond |u| ≈ 0.7–0.9 of the inscribed sphere it blends into an interpolation of the data.

**Accuracy:**
| Test | ψ₁ (rms) | ψ₂ (rms) |
|---|---|---|
| analytic band-limited field, 5 → 9, pad 16, within the used region | 1e-3 | 6e-4 |
| against MUSIC's own nested displacements at level 20 | 2.4e-3 | — |
| deep short modes (unchanged) | exact | exact |

- **WIMP rehearsal at level 31:** the gradient trace now matches −⟨δ⟩ to 0.9 % (was 7.7 %).
- **Cost:** 66–81 s for 25–42 levels.

**The floor against a unigrid box of the same universe** (1.5 % in ψ₁, 16 % in ψ₂ for a 32³ root) **is a property of nesting, not of the solver.**
- A nested hierarchy contains no sub-cell structure outside each level's footprint. The unigrid reference does. Conventional nested zooms, MUSIC's included, share this.
- The relevant comparison, against MUSIC's own nested displacements, agrees to 2.4e-3. The floor shrinks with a finer root.

**Production rules:**
- **Root:** ≥ 128³ (levelmin ≥ 7).
- **Margin pad:** 16 cells per level.
- **Used region:** the zoom's used radius (R_S + t/2 at the finest outside level, R_T at the inside levels) stays within 0.7 of each level's inscribed footprint sphere. That also avoids the patch-edge ring, where ψ₁ is ~4× the interior error in the outer 2 cells.
- **Displacements:** the `DeepDisp` provider is used for all levels beyond 20. The driver enforces this.

**Open:** option (b), exact lattice-summed multipoles from the periodic root, is the route to 1e-4 if ever needed.

### P6a result (2026-11-11, `docs/zoomlpt/reports/P6a_deep_integration.md`)
**Region sizing:** `deep_zoom_layout` sizes MUSIC's fine region by R_S + t/2. The shell width w is chosen first, from the table's validity to D(z_end); MUSIC is then resized and rerun.

**Frame-relative interfaces throughout:**
- table attributes `x_c_frame` and `psi_frame`;
- the q_ref origin as an exact Int128 lattice index;
- IC `xrel` and `prel`;
- `HybridZoom(...; x_rel, p_rel)`.

**Tests at level 48** (finest cell 3.6e-13 h⁻¹Mpc):
- IC → run → output round trip exact to 2.7e-18 h⁻¹Mpc;
- the shell deposit with a 0.3 h⁻¹Mpc bulk flow matches the zero-bulk case to 6e-7;
- a uniform lattice stays at rest (3.6e-4 finest cells after 8 steps).

**Shallow AMR end-to-end:** z = 50 → 20 with 2 AMR levels, 55 s. Mass drift 5e-9, and 0 of 1788 coarse particles in refined blocks once the fine tier is sized to the refined blocks' reach.

**Target selection:** an explicit centre, a FoF halo of a GPU periodic PM parent, or a linear peak. Hierarchical sub-target selection (`select_subtarget`) is unit-tested but not yet demonstrated. A 1e-6 M☉ target needs ~4–5 stages from a 100 Mpc/h parent.

**MUSIC2 bug found and fixed (2026-11-11):**
- `region_generator.cc` stripped blanks from `ref_center`/`ref_extent`/`ref_dims`/`ref_offset` triples with `std::remove_if` but no `erase`. With blanks, the last component was misread: "0.5, 0.5, 0.1631" became 0.163131.
- MusicLib wrote triples with blanks, so **every MusicLib zoom configuration placed its refinement region slightly off in z.** That was P5's "patch offset".
- **Fixed** with the erase-remove idiom on `music2` (8889e4e) and `music2-deep` (7ea8a6a). MusicLib now writes triples without blanks (Music.jl 4865057).
- Both libraries were rebuilt: production `music/build` and the deep build in scratch.

**Open → P6b:**
1. **A uniform lattice yields a non-zero far field** (max |g| 2.8e-6): the discreteness of the mixed-resolution nested element lattice against the smooth analytic background. **Decision:** subtract the far field of the *unperturbed* element lattice (a_lm at Ψ = 0), so zero perturbation gives exactly zero outside force.
2. The `DeepDisp` provider in the driver for levels > 20.
3. The CUDA far-field kernel and the CPU reference `ZoomRun` still use absolute coordinates.


### P6b result (2026-11-12, `docs/zoomlpt/reports/P6b_P4a.md`)
**Lattice subtraction.** The far field of the unperturbed element lattice (same elements, weights, taper, frame position and mesh) is subtracted per table node and stored as `/far/alm_lattice` (nested, unigrid, CPU and GPU). Uniform level-7..48 lattice: the l >= 2 part falls from 7.9e-5 to 7e-9 g_ball, the Float32 l = 1 remainder by 50-110x to mesh roundoff.
It must NOT be used against a discrete-particle reference: ADR-0007's T1 Ewald check shows the unperturbed discrete lattice has a real far field (3.4e-4 g_N) that the parent contains; against (Ewald perturbed - Ewald unperturbed) the subtracted table agrees to 3e-6 max / 1.4e-6 rms g_N.
**Driver.** DeepDisp is selected automatically above `deepdisp_above`; P1d rules enforced (root 128^3, pad >= 16, used <= 0.7 of the inscribed spheres, with numbers in the error); DeepDisp now works in MUSIC's stored frame (patches no longer wrap at the periodic boundary); `rtau_source = :nested` computes r_τ on the embedded field.
**PANPHASIA:** `[Panph1,L2,(1,2,3),...]` is invalid (valid coordinates 0..2^L-2); the T4 box sits at offset (19,27,111) in `[Panph1,L3,(3,5,5),S2,...]` (128 h^-1Mpc); verified (zero-shift correlation 0.9995, 1-C 1e-4..1e-9, amplitude 1.0003). `CH-999` = no checksum verification.
**P4a** (B1 of T4 in the 128 h^-1Mpc universe, levels 7-16, z 200 -> 20): r_τ 57.4 -> 81.1 kpc/h; at matched resolution the halo is ~2x as massive and appears ~2 redshift units earlier than in the periodic parent, long-mode density +0.15 at z = 20 is reproduced. **But the frame check C5 fails (CoM of the particles lags the LPT frame by 0.9-1.15 R_N, the particles carry only 36 % of the bulk flow), independent of AMR depth and weakly dependent on the outside filter; P4a is therefore not a validated result.**
**Constraints found:** table validity to z = 20 needs R_S ~ 0.5-0.7 h^-1Mpc, and with the 0.7 rule and MUSIC's half-box limit only a coarser zone-S level (n_amr = 3 layout) or a 0.37 h^-1Mpc fine patch fits; no coarse inside shell results.

### P6b result (2026-11-12, `docs/zoomlpt/reports/P6b_P4a.md`): the deep path runs end to end; P4a fails frame consistency and is NOT a validated result
**Lattice subtraction** (per table node, stored as `/far/alm_lattice`, on by default):
- A uniform level 7–48 lattice now gives l ≥ 2 at ~7e-9 g_ball and l = 1 at roundoff.
- **Valid for continuum universes only.** Against a discrete-particle reference, such as a periodic parent PM, the unperturbed lattice has a real far field (3.4e-4 g_N), so use `lattice_subtract = false` there. With the matching reference (perturbed minus unperturbed Ewald) the agreement is 3e-6.

**Deep provider:** `psi_provider = :auto` uses DeepDisp beyond level 20, with the P1d rules enforced against the actual MUSIC patches. DeepDisp now works in MUSIC's stored frame; it failed before for targets near the box edge.

**P4a setup:**
- Universe `[Panph1,L3,(3,5,5),S2,CH-999]`, 128 h⁻¹Mpc. The T4 box is at offset (19, 27, 111). My task brief gave an invalid L2 descriptor.
- Phases agree with T4 at high pass: correlation 0.9995, 1 − C ≤ 2e-4.
- **Embedding adds a long-mode D·Δδ̄ = +0.15 at the target** on all scales from 4 to 400 kpc/h. r_τ(0.4) grows from 57 to 81 kpc/h (×1.41).

**P4a results, for the record only (not validated):**
- Mass within 57 kpc: ×1.12 and ×1.17 at z = 30 and 20, as predicted before the run (×1.10, ×1.15).
- FoF mass: ×2.1 at z = 20 (predicted ≤ 1.7). Core profile +25–30 %.
- Resolution sensitivity: with one AMR level fewer, the halo forms ~3.7 redshift units later.

**C5 FAILS in every run.** The particle centre of mass lags the LPT frame monotonically from step 1, antiparallel to the frame motion. It reaches 0.87–1.15 R_N by z = 20. The particles carry only 36 % of the LPT bulk flow.
- This is independent of AMR depth and worse with the cleaner outside filter. The shallow P6a case (MUSIC provider, no lattice subtraction) passed.
- **Hypotheses:**
  - (i) An inconsistent bulk reference: DeepDisp's ψ is relative to V at q_ref, while the frame is the zone-N mean, so the particles start with a net momentum relative to the frame.
  - (ii) The l = 1 outside force does not balance the frame acceleration (the shell's net force, or a lattice-subtraction or frame-relative sign).
- **Assigned:** P6c, identity checks at a_start and on/off ablations.

**Cost:** preparation 1405 s (MUSIC 300 s; DeepDisp 1017 s on CPU, a candidate for a GPU port; table 77 s). Runs 2 min each; ~12 GPU-minutes in total.

### P6c result (2026-11-12, `P6b_P4a.md` §P6c): C5 cause found and fixed; P4a validated
**The cause:** `hybrid_compute_accel!` evaluated Φ_ext only out to the particles' radius + 4 cells. The refined levels take their Dirichlet rings from the topgrid φ, and the refined union extends beyond the particles. After the first regrid, every particle gathered on a refined level lost the whole l ≥ 1 outside force, while the frame force remained.

**The fix:** evaluate Φ_ext to the farthest corner of the level-1 union (`zoom_hybrid.jl`).

**Identity checks at a_start:**
- ⟨p′⟩/|p_f| = 3e-15.
- Mean acceleration: the outside l = 1 plus the zone-S net force balances the frame force to 0.4 %. **The LPT identity holds.**
- Regression test: `scripts/p6c/regression.jl`.

**P4a rerun:** all sanity checks pass; C5 max 0.014 R_N (was 0.92).

**P4a result, validated within the pipeline checks:** embedding T4's halo B1 in a 128 h⁻¹Mpc PANPHASIA universe (long-mode D·Δδ̄ = +0.15) makes it, against the periodic 1 h⁻¹Mpc box:
- ×2.4 (z = 25) and ×1.9 (z = 20) more massive;
- earlier by ~2 redshift units (first ≥ 32-particle group at z ≈ 28.8);
- 14–32 % denser over r = 4–28 kpc/h;
- with 1.12–1.17× the mass within 57 kpc, matching the prediction from linear theory.

Caveat: the halo is resolution-sensitive (one AMR level fewer delays its formation by ~3.7 in z).

### P5 result (2026-11-11, `docs/zoomlpt/reports/P5_driver.md`): the end-to-end driver works on a shallow case
**API:**
- `DeepZoomSpec` and `prepare_deep_zoom(spec; workdir)` (`src/deepzoom.jl`, plus `scripts/p5_driver/`).
- It produces:
  - the parent, the r_τ region, four MUSIC2-deep runs (inside and filtered outside, 1LPT and 2LPT), the hybrid multi-mass particles, the nested GPU table, `run.toml` and `provenance.toml`;
  - `read_deep_zoom_ics` for BlockAMR's HybridZoom.
- The schema gains relative shell coordinates (`q_frame = "relative"`, exact to ~1e-13 cell to level 48). The validity range is chosen automatically (`Drange = :auto`).

**The ψ provider interface** for P1c:

```
psi_provider(ld) -> (psi1, psi2, V1, V2)
```

It is called once per level, coarse to fine. Its output is frame-relative, with V the level's ψ at q_ref. The `:music` provider is refused beyond level 25.

**Shallow end-to-end test:**
- 1e11 M☉/h, levels 7–11, z = 50 → 20; 1.06M particles in 3 tiers.
- Preparation 137 s; table 40 s; HybridZoom 40 steps in 25 s on 1.9 GiB.
- All criteria frozen beforehand pass: mass drift 4e-7, every particle inside the domain, the frame equal to the table's, the centre of mass within 0.002 R_N of x_c.

**Deep dry run (levelmax 33):** MUSIC2-deep runs; `nested_sources` refuses the MUSIC provider, as designed.

**Remaining before deep production (stage P6):**
1. Size the MUSIC fine region by R_S, not R_N. In the shallow test the widened shell reached root-level cells, forcing h_top = 0.78 and a run without AMR.
2. Make every coordinate input to BlockAMR frame-relative: shell ψ, q_c − x_c, and the particle x, all currently absolute. Absolute values are exact only to level ~25–35.
3. Plug in the P1c provider.
4. Select targets from a halo catalogue.
5. Then run the demonstrations:
   - P4a, a first-halo zoom in a 100 Mpc/h PANPHASIA universe, against ADR-0007 T4;
   - P4b, the microhalo. Its plan and cost go to T. Abel first.

### P3 result (2026-11-11, `docs/zoomlpt/reports/P3_blockamr.md`)
**Implemented in BlockAMR, all opt-in:**
- `isolated_topgrid.jl`: a device Hockney solve with the matched kernel, which is the exact real-space form of BlockAMR's −1/k²;
- `zoom_external.jl`: Φ_ext added to the topgrid potential only, the taper hole, and the zone-S deposit rebuilt on the device;
- `zoom_hybrid.jl`: the `HybridZoom` driver, with `:frame` and `:cells` modes, and native or 4th-order FD gather;
- `ext/BlockAMRZoomLPTExt.jl` (weakdep ZoomLPT).

**Tests:** 19/19 new GPU unit tests pass, and the existing BlockAMR suite subset is 194/194.
- Isolated topgrid against Float64: 2.7e-7.
- Φ_ext on a refined level: 2.1e-3 relative, better than on the topgrid. **The refined levels inherit the external field through their Dirichlet boundaries, as designed.**
- Uniform ball with taper: 4.5e-5 g_self.

**Parity with the ZoomLPT reference** (T6 halo01 hybrid, 200 steps):
- With the reference's 4th-order FD gather: ≤ 5e-3 cell max and 9e-4 rms. That is exact coupling.
- With BlockAMR's native 2nd-order gather, or in frame mode: 0.3–0.6 cell rms.
- A fixed sub-cell shift of the reference mesh produces the same rms, so this is mesh-phase sensitivity of collapsed-halo particles, not a coupling error. The frame's rigid error is 0.002 cell.
- Some of P3's frozen floors were set too tight and were missed. This is recorded in the report.

**AMR demonstration:** three levels with regrid on fine particles, ~50 s. It runs, but does not yet show improved profiles, because the particle resolution is unchanged.

**Coordinates:**
- In hybrid mode BlockAMR's box is the **isolated domain** (`spec.L`, a few region radii), not the universe. World positions are x = u·L + W(a), with W in Float64.
- Float32 domain-relative positions therefore suffice even for a ~50 pc microhalo domain (~3e-6 pc precision).
- **The universe's depth enters only through the initial conditions and the table (P1/P2).** BlockAMR needs no deep-coordinate changes.

**Open:**
- DM-only: no gas coupling yet.
- Merged coarse particles deposit as point masses on refined levels. Refinement should be restricted to fine particles, with coarse-particle softening.
- The cost of the level solves (`init = :parent` every step) is not optimised.

### P4. Demonstrations
1. **A first-halo zoom** (10⁵–10⁶ M☉, z = 20) embedded in a 100 Mpc/h PANPHASIA universe, compared with the periodic 1 h⁻¹Mpc result of ADR-0007 T4. The difference is the effect of the missing long modes.
2. **A free-streaming-scale microhalo at z ≈ 30.** The run plan and cost estimate are put to T. Abel before any run exceeding ~2 GPU-hours.

### P5. End-to-end driver
A `DeepZoomSpec` (universe: descriptor, box and cosmology; target: centre or halo selection, mass and redshift; region criterion τ; levels; dark-matter model for the transfer cutoff) goes in. The driver then:
1. runs MUSIC2 twice, for the inside and for the filtered outside;
2. builds the hybrid multi-mass initial conditions;
3. generates the outside table;
4. writes a BlockAMR run configuration.

Everything is recorded in one provenance file, so that many extreme runs are routine and reproducible.

### P7. Starting at z = 1500: radiation, scale-dependent growth, and self-consistent baryon–CDM streaming (decided 2026-11-12 with T. Abel)
**T. Abel's direction:**
- Add radiation.
- Start runs at z = 1500, so CICASS does not have to be run separately.
- The baryon–CDM relative velocity must be correct everywhere, i.e. its speed and direction modulated by the large-scale (BAO-era) field at each target's location in the PANPHASIA universe.
- The first microhalo uses a ~3σ peak at 16 particles per R_L.

**P7a. Radiation and scale-dependent growth** (needed for every run starting at z ≳ 200):
- **Background:** E(a) with photons and massless neutrinos, consistent with CLASS, in the reference PM and BlockAMR (drift and kick factors).
- **Species:** CDM and baryon linear transfer T_x(k, a), x ∈ {c, b, γ, m}, tabulated from CLASS on a grid in a for z = 1500 → end.
- **Scale-dependent growth in the outside table and the ICs:** a separable low-rank approximation g(k, a) = T(k, a)/T(k, a₀) ≈ Σ_i c_i(a) B_i(k), by SVD over the k-range each level carries.
  - Each component B_i gives one displacement field per level (DeepDisp with T·B_i), and positions become Σ_i c_i(a) ψ^(i).
  - Second order: 2LPT in the late, scale-independent regime only. State the validity.
- **Smooth-baryon mode** for sub-Jeans targets: only CDM clusters. Poisson is sourced by ρ_c − ρ̄_c, while the baryons remain in the background expansion. Validated against CLASS's CDM growth at microhalo k.

**P7b. Two-fluid deep ICs with location-dependent streaming** (for gas-bearing zooms such as first-star minihalos):
- Per level, separate δ_c, δ_b, v_c, v_b, built from velocity transfer functions, not from growth-rate relations, which do not hold at z = 1500. Also the large-scale photon velocity at the target, needed as the Compton-drag reference frame.
- The relative velocity v_bc at the target emerges from the long modes of the same universe, through the harmonic smooth part.
- **Validation:** sample v_bc at many random locations against its expected Maxwellian distribution (σ_bc ≈ 30 km/s at z ≈ 1000; Tseliakhovich & Hirata 2010, to be verified on ADS) and its coherence length (~3 Mpc); and compare with CICASS at the same location.

**P7c. BlockAMR two-fluid hybrid zoom from z = 1500:**
- CDM particles plus baryon hydro;
- Compton drag toward the local large-scale photon velocity, plus T_gas coupling to T_CMB (existing BlockAMR `compton_drag!`);
- streaming gas inflow and outflow boundary conditions for the isolated domain, from the outside baryon field;
- a CDM-centred frame.

**Update, 2026-11-12 (T. Abel):**
- **Default z_start ≈ 1000–1100,** just after the recombination midpoint, to keep runs cheaper. CLASS's species transfers at that z already contain the tight-coupling and BAO history. The run carries the residual Compton drag, x_e and T_gas–T_CMB coupling.
- **Physics reused, not re-derived:**
  - the recombination network and the implicit CMB-Compton thermal coupling from `ChemistryKernels.jl` (`recombination.jl`, `subcycle.jl`);
  - the Compton momentum drag as implemented and checked in T. Abel's PMF hydro code `yipihey/pmfglm`.
- **P7c** therefore uses these instead of BlockAMR's `compton_drag!`.

**P4b (the microhalo)** uses P7a with smooth baryons. Baryons are smooth below the Jeans mass (~1e4–1e5 M☉ at z ~ 30), so the streaming of a uniform baryon background exerts no force on a 1e-6 M☉ halo.

### P7a result (2026-11-12, `docs/zoomlpt/reports/P7a_radiation_growth.md`)
**`lincosmo.jl`:**
- CLASS H(a), including photons, ν_ur, ν_ncdm and Λ. At z = 1000, E is 14 % above matter + Λ.
- T_x and θ_x for x = c, b, γ, m, on k = 1e-5 … 1e4 h/Mpc at 100 redshifts (z = 1500 → 0).
- CDM is extended to 1e7 h/Mpc by integrating the two smooth-baryon Mészáros modes on CLASS's E(a).
- θ_c is in N-body gauge. θ_b and θ_γ are relative to the CDM, which gives v_bc.

**Integrators:** opt-in radiation-aware E(a) and an Ω_c (smooth-baryon) source in the reference PM, GPU periodic PM, and BlockAMR's particle/frame path. Legacy behaviour is bit-identical.

**PM growth (z = 1000 → 30), criterion ≤ 1e-3:**
- Smooth-baryon mode against CLASS: 6–8e-4 at k = 1e4 h/Mpc (PM-HA, or CIC at ≥ 256 cells per wavelength).
- At k ≲ 3e3 it fails, by 7e-3 to 4e-2. That is physics: baryons partly cluster there. **Smooth-baryon mode is valid for k ≳ 1e4 h/Mpc (microhalos) only.**
- f = 1 initial velocities excite a 12 % decaying mode. θ_c-based velocities remove it.

**Separable growth, minimum rank for 1e-3 / 1e-4 to z = 30:**

| band | rank |
|---|---|
| CDM, microhalo band | 1 / 2 |
| CDM, each decade 0.1–1e3 | 3 / 4 |
| CDM, global | 6 / > 8 |
| baryons, bands below 10 | ≥ 7 |

- Baryons are therefore carried as tables (P7b), not as a law.
- 2LPT (weight D_eff²) is used only where growth is scale-independent.

**End to end:**
- A 64³ periodic smooth-baryon box (PM-HA) is within 1e-3 of CLASS above k ≈ 6e3.
- A shallow hybrid zoom (law rank 3) has ⟨p′⟩ ≈ 0 and C5 0.022 R_N.
- **But ⟨g′⟩/|g_f| = 4.6e-2** (legacy 4e-3). The cause is a 1.8 % error in the global law's ∂g/∂ln a: the table's l = 1 and the frame force are taken from an inconsistently fitted law.

**CICASS-comparison finding:** using matter + Λ-only E(a), linear δ growth over z = 1000 → 20 is over-predicted by 12 % (25 % in P(k)), and by 54 % in P(k) with f = 1 initial velocities. Part of the "DM under-growth" in `docs/cicass-multicode-larger-runs.md` is therefore the reference. **Action:** regenerate the CICASS linear reference with the radiation-aware tables. This is a linear all-matter estimate, still to be confirmed.

**Open, to stage P8:**
1. **Per-band growth laws:** one law per MUSIC level band, rank 3–4, with derivative-consistent fitting (fit c_i and dc_i/da jointly, or integrate c_i from the growth ODE). Target ⟨g′⟩ ≤ 4e-3.
2. **The physical z = 1000 deep microhalo IC:** MUSIC2-deep with CLASS z = 1000 CDM transfer plus the WIMP cutoff (P1's table was the z = 100 shape).
3. **Radiation for the gas side:** BlockAMR's gas cosmology and GPUZoom, needed for P7c.

### P7b result (2026-11-12, `docs/zoomlpt/reports/P7b_twofluid_ics.md`): two-fluid ICs with location-dependent streaming, validated
**Route:** MUSIC2-deep runs on the same descriptor carry the CLASS Newtonian-gauge species transfers at z_start: δ_c and δ_b in one run, θ_c and θ_b in a second.
- DeepDisp turns θ into frame-relative velocities. No growth-rate relation is used, and there is no depth limit.
- MUSIC's own baryon route (growth-rate-scaled θ) agrees to 0.99999, but needs a per-z `vfact` calibration and is depth-limited.
- The amplitude is calibrated empirically at high z: σ₈(cal) = 1.023 at z = 1000. This is fragile. A CLASS A_s normalisation would be cleaner.

**v_bc validation (z = 1000):**
- **Nested against a 512³ unigrid of the same 128 h⁻¹Mpc universe** (12 targets): 0.32 km/s rms (1.3 %), ≤ 2.1°.
- **CLASS σ_bc = 28.6 km/s** at z = 1000 (30.3 at 1500). Over four 1024 h⁻¹Mpc boxes the Maxwellian matches to KS D ≈ 0.003.
- **Coherence:** ξ = 0.95 at 2.5 h⁻¹Mpc and 0.5 at 25 h⁻¹Mpc.
- **Universe size: ≥ 1 Gpc/h.** A 128 h⁻¹Mpc universe lacks k < 0.05 h/Mpc, so σ_bc drops to ~25 km/s.

**Baryons and thermal state:**
- δ_b is slaved to CDM below the Silk scale: δ_b = 7.3e-3 δ_c at z = 1000. A zero-δ_b option exists.
- x_e and T_gas come from CLASS and agree with ChemistryKernels' Peebles integration to ≤ 0.5 % and 1.5e-5 for z = 1500–1000.

**API:** `ZoomLPT.TwoFluid.build_twofluid_ics` → `TwoFluidICs`: the frame bulk velocities, CDM particles, the gas grid (δ_b, v_b, T, x_e), v_γ(a) for the drag, and provenance.

**Citations** (ADS, refereed): Tseliakhovich & Hirata 2010; O'Leary & McQuinn 2012; Blas, Lesgourgues & Tram 2011; Ma & Bertschinger 1995; Fidler et al. 2015; Dalal, Pen & Seljak 2010.

**P7c design** (from P7b §8):
- Reuse `blockamr_cicass.jl`'s ChemistryKernels path and `compton_drag_over_H`. Its rate is identical to pmf-glm's.
- `BlockAMR.compton_drag!` must take a **target velocity**, v_γ(target, a) + dVc_highk, instead of the gas bulk.
- Γ/H ≈ 6e3 at z = 1000, so use pmf-glm's exact exponential update (`step_drag_exponential!`, `apply_linear_drag!(; target_velocity)`).
- Gas inflow/outflow boundary conditions for the isolated domain come from the streaming baryon background.
- **P7c starts once P7a lands** (radiation-aware background in BlockAMR).

### P7c result (2026-11-12, `docs/zoomlpt/reports/P7c_twofluid_blockamr.md`)
**Corrections to P7b's design note:**
- **Γ/H at z = 1000 is ≈ 6, not 6e3.** Independent check: Γ = (4/3)(ρ_γ/ρ_b) n_e σ_T c, which is ≈ 3–6e-13 s⁻¹ for x_e ≈ 0.05–0.1, against H ≈ 4.5e-14 s⁻¹. The drag is therefore not stiff after recombination, and the streaming is not photon-locked at z ≤ 1000: Γ/H ≈ 0.1 by z = 700.
- **The drag target is v_γ − dVc_highk** (sign corrected): `TwoFluid.drag_target_of_a`.

**Implemented** (opt-in):
- `GasCosmo`: the CLASS E(a) in the super-comoving hydro. ChemistryKernels' H(z) matches CLASS to 0.02 %.
- `compton_drag!(…; target_velocity)` with pmf-glm's exact exponential update. Its tests are ported (50 assertions, f32 and f16).
- Isolated-domain gas inflow/outflow boundary conditions, from a 0-D outside track.
- The `GasZoom` driver.
- Double counting avoided: the gas is weighted by the taper W(r), and the shell carries the CDM fraction only.

**Validation:**
- **(a) Uniform streaming gas,** z = 1000 → 100: PASS. Uniformity 7e-5; v against an independent drag law ≤ 0.34 %; T within 2.8 % of CLASS. x_e is +10–15 % at z ≤ 500, the known H-only Peebles excess.
- **(b) Linear two-fluid growth:**
  - CDM within 0.1 % to z = 700 and 3.6 % at z = 100: PASS.
  - δ_b/δ_c within 1 % of CLASS: PASS.
  - **Mean gas–CDM velocity 3–4 % off early, against a 2 % gate: FAIL.** Not yet diagnosed.
  - Test modes were moved to better-resolved k after the first runs failed. The gates were unchanged, and this is disclosed.
- **(c) Streaming demonstration:** ~1 % effect at 31 kpc/h cells. Minihalos are unresolved, so it is not a result.

**Not exercised:** the full hybrid path with gas: table Φ_ext, hole, shell and frame force with AMR.

**Next (P7d):**
1. Diagnose the gas–CDM velocity offset; dVc_highk constant in a is one suspect.
2. A shallow two-fluid hybrid zoom with table and AMR end to end, with the P6c identity checks.
3. A resolved minihalo streaming comparison at matched CDM environments, with its cost estimated before running.

### P7d result (2026-11-12, `P7c_twofluid_blockamr.md` §7–9)
**B3 now passes.** The 3–4 % gas–CDM velocity offset came from the reference: the drag law interpolated x_e linearly between output redshifts, although x_e falls ×4 in the first interval. With x_e recorded per step:
- dv/|v₀| = 2e-5, 9e-4 and 5e-3 at z = 900, 500 and 100.
- Ruled out as causes: the inflow boundary, gravity, Float32, and dVc_highk.
- dVc_highk is a ~1 km/s frame error that matters for the frame-relative drag target at z ≲ 700. It should be evolved with linear theory.

**Static-AMR check** (one active level, no table): agrees with the no-AMR run to 3e-4 in v_bc and 1.5 % in rms δ. Mass closure is 1.7e-3, against a 1e-3 gate; probably a first-order-estimator limit, not proven.

**Not yet run:** the full two-fluid table path. It needs P8's z = 1000 radiation-aware table.

**Suites:** not re-run since the `zoom_gas.jl` change; only `test_gas_drag.jl`. To be re-run.

**Proposed** (not run, awaiting T. Abel): a resolved minihalo streaming comparison.
- Targets: 10⁶ M☉, finest cell 0.06 kpc/h, in a ≥ 1 Gpc/h universe.
- Pairs matched in ν and in D·δ̄, at |v_bc| ≈ 10 vs 40 km/s, each with a v_bc = 0 control.
- Cost: 1–8 GPU-h per run, ~10 GPU-h best guess for all 4.
- Staged: a 0.5 GPU-h coarse version, then one full-resolution pair to measure throughput.

### P8 interim (2026-11-12): microhalos are not scale-separated, so the hybrid needs many nested N-body levels
**Target:** ν(R_L) = 3.25σ, environment −0.10σ, in a 1024 h⁻¹Mpc universe `[Panph1,L2,(1,2,1),S1,CH-999,VESPA_MICROHALO_1]`.
- R_L = 1.2e-6 h⁻¹Mpc; level 34 for 20 cells per R_L.
- WIMP 100 GeV, M_cut = 1.04e-6 M☉.
- A_s normalisation, checked against CLASS to ±2 %.
- Linear collapse at z ≈ 34.

**The τ = 0.4 region about the target:**

| z_end | 150 | 100 | 80 | 60 | 45 | 30 |
|---|---|---|---|---|---|---|
| r_τ / R_L | 169 | 445 | 974 | 2.5e3 | 6.5e3 | 1.0e4 |

- **Cause:** the cut-off CDM spectrum is log-flat (n_eff → −3). A 3σ peak at R_L sits in a mildly nonlinear continuum on all larger scales: the conditional mean is ~1.7 at 140 R_L.
- **A fine region to r_τ is infeasible:** 1e11–1e16 cells. The P6a/P1d layouts reach only 3–6 R_L at n_amr ≤ 4. The forced R_N = 3 R_L test was stopped and is not used.
- **This is the scale-separation limit ADR-0007 anticipated** for n_eff → −3.

**Growth law:** `ode_law` is the rank-2 ODE of the Ω_c-source dynamics, consistent by construction.
- Against CLASS: 5.6e-4 for k ≥ 1e4 h/Mpc, but 4 % (1e3–1e4), 12 % (10–1e3), 14 % (0.1–10) and 47 % (1e-3–0.1). Those are baryons clustering.
- Per-band CLASS-SVD laws (rank 3–4) are CLASS-faithful, but their derivative is not consistent.
- **⟨g′⟩/|g_f| = 5.7e-2 at a_start** in the shallow case. The cause is a D-independent absolute floor of ~7e-4, not yet isolated.
- **Fixed:** the clamped frame stencil in `BlockAMRZoomLPTExt` (3–5 % in g_f). C5 improved from 0.022 to 0.002 R_N.

**DeepDisp on the CPU:** ~75 min for this hierarchy (28–33 levels, ~350³ patches, serial FFTW). A GPU port is estimated at a 20–50× speed-up.

**Citations** (ADS, refereed): Ishiyama et al. 2010; Anderhalden & Diemand 2013; Ishiyama 2014; Delos et al. 2018a,b; Power et al. 2003; Diemand et al. 2005.

**Proposed design for microhalos (for T. Abel's decision):**
- About 12 nested coarse N-body levels (mass ratio 8, constant particles per level ≈ 1e6) from a ~3 R_L fine region out to r_τ(z_end), with the LPT table beyond.
- At z_end ≈ 30: ~1e7 particles, r_τ ≈ 12 kpc/h, embedded in the 1 Gpc/h universe.
- The outside table uses CLASS per-band laws. The inside dynamics is smooth-baryon, valid at k ≳ 1e3.

### Microhalo target selection: excursion-set rarity (2026-11-12, T. Abel's question; `scripts/p8/microhalo_rarity.py`)
Fixing M and z_coll selects δ(R_L) = 1.686/D(z_coll). A small LPT-valid region additionally needs D(z_end)·δ̄(<r) < τ for r ≥ R_reg.

**Sharp-k excursion-set estimate:** the P8 WIMP spectrum at z = 1000, σ₈(1000) = 1.509e-3, smooth-baryon growth, mapping R = 2.5/k, τ = 0.4.
- **Below the cutoff the field is coherent.** The variance added between R and R_L is 0 for R ≤ 30 R_L, 0.5 % at 100 R_L, 15 % at 300 R_L, 37 % at 1000 R_L and 69 % at 1e4 R_L. No region below ~100 R_L can be isolated: collapse there is coherent and sheet-like.
- **Joint probability** (stay below τ/D for R ≥ R_reg, then reach δ_c/D(z_c) at R_L), per R_L volume, with the expected number N in (1 Gpc/h)³:

  | z_c = z_end | R_reg | required jump | P | N |
  |---|---|---|---|---|
  | 30 | 300 R_L | 5.8σ | 7e-12 | ~1e15 |
  | 30 | 1000 R_L | 3.6σ | 2e-6 | ~3e20 |
  | 40 | 300 R_L | 7.4σ | 1e-16 | ~2e10 |
  | 40 | 1000 R_L | 4.6σ | 2e-8 | ~3e18 |

- **Reading:** isolated late-forming microhalos are a strong small-scale band peak in a mean-to-underdense environment. They are abundant in absolute numbers but rare per volume, so they need a guided search.

**Proposed search:**
1. Choose a coarse-level environment at the optimal δ̄(R ≥ R_reg).
2. Inside it, run a MUSIC2-deep band-limited (k_reg < k < k_L) scan level of ~1e9 cells and pick its highest band peaks.
3. For each candidate, verify the full profile, r_τ(z_end) and z_coll from the nested fields.

These isolated microhalos are a biased population. Typical microhalos need the many-level design (r_τ ~ 1e4 R_L at z = 30). **Awaiting T. Abel's choice of population.**

### P9. Decision (2026-11-12, T. Abel): the many-nested-level hybrid is the general design
"Many nested levels is the way to go. It'll be the most flexible for us."

**The design:**
- **Fine N-body region R_f:** a few R_L.
- **Nested coarse N-body levels:** each level doubles the particle spacing (mass ×8) and the outer radius, so particles per level are ≈ constant. They reach the LPT-valid radius R_T = r_τ(z_end), from the local criterion on the realization's own δ.
- **Beyond R_T:** the outside table, with CLASS per-band growth laws.
- **Level count:** n_lev ≈ log₂(R_T/R_f), e.g. 2–3 for clusters (T6), ~12 for microhalos at z = 30.

**Order:**
1. The GPU DeepDisp / StreamFFT port, in progress.
2. In parallel, P9:
   - the many-level layout in the driver;
   - BlockAMR with many particle tiers: refinement on the fine tier only, coarse-particle softening, contamination tracking;
   - validation against a periodic parent with many levels (merged-lattice tiers, as in T6);
   - then the microhalo.

### P9 result (2026-11-12, `docs/zoomlpt/reports/P9_many_level.md`; criteria frozen in `P9_criteria_frozen.md` before the runs)
**Layout:** `many_level_layout`, with MUSIC padding solved under the P1d rules, and `merged_lattice_tiling`, exact to 1.5e-14.
- Softening ε_j = d_j/2.38.
- BlockAMR `zoom_tiers.jl` (opt-in): refinement driven by tier 0 only, cube-averaged coarse softening with momentum conserved, contamination diagnostics. A global KDK suffices.

**T4 validation:** B1, R_T = r_τ(0.4, z = 20) = 4.3 R_L. At most 4 tiers fit.
- **FAILS as frozen at R_f = 1.47 R_L.** The 2-tier hybrid fails C6 (0.0227). The 3–4-tier versions also fail C2 and C6 against the parent and against the 2-tier hybrid. C1, C4 and C5 are ≤ 0.037 h. No coarse particle comes within 2 R_200.
- **Post hoc scan (labelled):** at R_f = 2.6 R_L, 2–4 tiers all pass, with C6 ≤ 0.005. Particles: 40–58k, against 106.5k for an all-fine region. The fine radius, not the number of tiers, decides the outcome.

**The ⟨g′⟩ floor is explained:**
- **Geometric.** The ragged multi-level cell union of particles and shell is not cancelled by the analytic spherical hole. A null test (ψ = 0, no external field, frame = 0) reproduces it: 7.0e-4.
- **The suspicious hole-term component** is ⟨q_rel⟩/3, from coarse MUSIC lattices offset by half a cell, but that is not the floor.
- **Fix:** a *lattice hole*, depositing −V at every particle's and shell element's Lagrangian position, with the null test as its acceptance test.

**Design gaps for a 13-tier microhalo:**
1. **Tier-following refinement** is needed, with one static AMR level per tier so that h ≤ d_j. One topgrid cannot serve 13 tiers.
2. **The lattice hole.**

**Microhalo plan** (P8 target, z_end = 30): 13 tiers from 3 R_L out to 1e4 R_L, 7.9e6 particles, MUSIC levelmin 8, padding 42.
- **Estimated cost:** under 0.5 GPU-hour, once DeepDisp runs on the GPU. This is extrapolated.

**Next (P9b):**
- implement the lattice hole and tier-following refinement;
- **a new validation, frozen before running,** using **R_f = 2.6 R_L — a value found post hoc in P9, declared as such**;
- then the microhalo, once the GPU DeepDisp has landed.

### P9b result (2026-11-12, `P9_many_level.md` addendum; criteria frozen in `P9b_criteria_frozen.md`)
**Lattice hole** (`set_lattice_hole!`, opt-in):
- The null test gives ⟨g′⟩ = 7e-9 (was 7e-4), so the geometric floor is gone. Max |g′| is 7e-6 |g_f|: roundoff, but it misses the frozen 1e-6.
- In the shallow case, ⟨g′⟩/|g_f| at a_start drops from 5.7e-2 to 6.8e-3, which misses the 4e-3 target.
- Later in the run it is 1.5–1.7e-2, growing with g_f. That residual is not geometric and is not yet isolated. One suspect: the shell and Φ_ext force discretisation on a coarse topgrid.

**Tier-following refinement** (`set_tier_refinement!`, static levels, l_j = ⌈log₂(h_top/d_j)⌉):
- Synthetic test: 0.55 % of particles per tier sit in tiles finer than their tier allows (criterion 2 %). Per-tier softening is exercised.
- **Rules:** h_top must equal the outermost tier's spacing, and each tier shell must be wider than one refinement tile (≥ 8 cells plus dilation).

**Frozen T4 BlockAMR validation: not completed (void).**
- Every refined configuration, including the H1 control, diverges at z ≈ 73 as outer-edge particles run away.
- T4 is too small for tier-following AMR: tier shells are 5–12 cells wide.
- **BlockAMR with real dynamics at depth is still unvalidated against a parent.** The many-level design is validated only in the ZoomRun reference PM (P9).

**Measured microhalo-scale cost:** 13 tiers, 1.04e7 particles, 12 static levels, ψ = 0 synthetic, without table, external field or shell. 1.21 s per KDK step, 4.1 GiB. The planned run would take ~5–10 GPU-min.

**Next (P9c):**
1. Diagnose the refined-run divergence, which appears in the control too.
2. Validate BlockAMR at depth against a parent that resolves the tiers: a fresh small periodic PANPHASIA box (~0.25 h⁻¹Mpc at 512³), with R_f ≥ 60 cells and frozen criteria.
3. Isolate the residual ⟨g′⟩ that grows with g_f.

### P9c result (2026-11-12, `P9_many_level.md` addendum)
**Cause of the refined-run divergence:**
- The refined level-1 union extended beyond the **validity sphere of Φ_ext**. Φ_ext is an interior multipole series, valid only inside the source-free sphere (≈ `hole.rl`). The divergent series entered the Dirichlet rings of every refined level.
- In T4 the union reached 0.433 against a valid radius of 0.090.

**Checks:**
- Self-gravity is correct to 1e-3 on levels 1–3.
- With Φ_ext off, levels match the topgrid to 6e-4.
- With h_top = 2h, where the union fits, Φ_ext on and off agree to 5e-5.

**Layout rule:** R_valid ≥ ~14 h_top, plus rim spill. **Decision:** this is a **hard error** in the layout and driver, not a warning. The microhalo layout satisfies it (R_T = 60 d₁₂); T4 does not.

**Residual ⟨g′⟩:** mesh discretisation, second order in h, dominated by the zone-S shell's CIC smearing next to the particle boundary. At NB = 64 it is 2.7e-3 at the end, which meets the ≤ 4e-3 target with no code change. The a_start value (~2e-4 absolute) is not isolated.

**Validation against a parent at depth is infeasible under 20 GiB:** 3–4 tiers need a 1024³–2048³ parent (51–200 GB of ICs).

**Options for T. Abel:**
- (a) An out-of-core GPU parent: particles in host memory, PM solve with StreamFFT Path B. A 1024³ parent at ~10 s/step would take ~30–40 GPU-min.
- (b) An internal consistency test: 5-tier against 2-tier of the same smaller microhalo, ~0.5 GPU-h.
- (c) Proceed to the microhalo with self-consistency checks only.

### GPU DeepDisp and StreamFFT (2026-11-12, `docs/zoomlpt/reports/GPU_deepdisp_streamfft.md`, commit d009d1ec)
**`lib/StreamFFT`:** one operator, `spectral_apply!(eng, src, outs; P, off, h, filter)`, which does zero-embedding, FFT, a fused k-space multiplier, the 3/2-rule resize, inverse FFT and crop. Plain `rfft3/fft3/*_blocked` are also provided. `Engine(; budget, host_budget, path = :auto|:A|:B|:cpu)`.
- **Path A:** in-core CUFFT.
- **Path B:** pinned-host three-pass slab/pencil with on-device re-blocking. Transfers are contiguous single DMAs on 3 streams, pinned buffers are pooled per engine, the blocked spectrum passes between forward and inverse transforms with no host transpose, and zero-padding pruning saves 28–37 %.

**Accuracy:** f32 3e-7 and f64 5e-16 against FFTW, for 64³ … 1024³, on both paths. A and B are bit-identical in f32.

**Out-of-core throughput:** 2048³ c2c (64 GiB) takes **7.6 s forward and 9.5 s inverse** (was 66.6 s and 48.1 s), ≈ 18 GB/s per direction concurrently.
- Measured PCIe gen4 ×16 ceiling: 24–27 GB/s one way, 37–42 GB/s both ways.
- **Pinned memory must be on the GPU's NUMA node 6** (numactl). Interleaved memory gives 17–21 GB/s.
- Host peak 266 GiB. First-call pinning takes 40–55 s, once per engine.

**DeepDisp GPU against the CPU reference** (L20, L33, L48, WIMP L31, P8): ≤ 1.6e-6 relative rms, against a 1e-5 target. Forced Path B agrees to the same level.

**End-to-end:** ~5× on the P8 hierarchy (CPU 385–431 s against GPU 74–82 s, of which 30 s is first-call setup). On the finest level the FFTs went from 184 s to 4 s; the harmonic fit now dominates. The fit was sped up with a cached per-size factorisation (TSQR plus a pivoted small QR, agreeing to 1e-13) and threading.

**Correctness fix (behaviour change):**
- FFTW's Nyquist plane on the non-half axes made ψ₁ and the off-diagonal T depend on which axis was the half axis: 15–35 % on white noise, 0.4–4 % on MUSIC data.
- **`DeepDisp.NYQUIST = :zero`** is now the default on CPU and GPU. CPU output changes only on the Nyquist planes; `:legacy` restores the old behaviour.

**Notes:**
- ZoomLPT now depends on StreamFFT, which must be added to every environment using ZoomLPT.
- NUMA binding to node 6/7 helps out-of-core transfers but slows the BLAS-heavy fit on a loaded box. Use it only for out-of-core runs.

### P10. Depth validation: (a) an out-of-core-capable parent, then (b) an internal consistency test (decided 2026-11-12, T. Abel: "A then B. Feel free to use the full GPU.")
**GPU budget:** the full A6000 (~44 GiB cap) for these runs, one job at a time with exclusive use.

**(a) Parent:**
- 1024³ periodic PANPHASIA box at L ≈ 0.5 h⁻¹Mpc, giving R_f ≥ 60 cells for a resolved target.
- Same cosmology and physics as T4 (CLASS, ZeroRadiation = yes), z = 200 → 20.
- A GPU PM built on StreamFFT: in-core where it fits (the 1024³ state of ~37 GB fits the full card), and chunked particle streaming from host memory otherwise. That is the general path, needed for 2048³.
- Initial conditions and tables for 1024³ use StreamFFT Path B where device memory does not suffice.
- **Comparison:** 3-tier hybrid (plus 2-tier and all-fine) in BlockAMR, against the parent, with criteria frozen before the runs.

**(b) Internal consistency:** 5-tier against 2-tier hybrid of the same smaller microhalo, after (a).

### P10 part A result (2026-11-12, `docs/zoomlpt/reports/P10_depth_validation.md`; criteria `P10_criteria_frozen.md`)
**Parent PM** (`pm_stream.jl`): CIC + −1/k² + FD4 + KDK, 24 B per particle.
- 1024³ in-core: 40.7 GiB, 0.45–0.56 s/step, 142 s for z = 200 → 20.
- Chunked host-memory path, general for 2048³: 2.4–2.9 s/step. It agrees with in-core to the atomic-noise floor.

**ICs:**
- 0.5 h⁻¹Mpc box, 1024³, 10 M☉/h per particle, `[Panph1,L10,(379,641,187),S1,CH-999,VESPA_P10_L05]`, as T4.
- 2LPT via StreamFFT: ψ₁ 3e-7, ψ₂ 3e-6 against DiscoDJNative. No 3/2 dealiasing (0.55 % in ψ₂).
- MUSIC with CLASS took 2737 s of CPU.

**Target and layout:** T005, 1.83e6 M☉. R_f = 2.62 R_L = 81 cells, R_T = 3.9 R_L.
- H1 (all fine): 7.37M particles. H2: 2.89M. H3: 2.72M.
- Tilings exact; table order 2, 240 s.

**Results:**
- **Q2 FAILS: the all-fine BlockAMR control H1 itself departs from the parent PM.**
  - FoF mass −25 % at z = 30 and −16 % at z = 25; C1 = 0.51 h at z = 20 (limit 0.25).
  - C4, C5 and C6 are inside their thresholds.
  - By the frozen rule, the H2/H3 verdicts against the parent are void.
- **Tiering against the all-fine control** (same code and ICs): H3 matches H1 to C1 ≤ 0.019, C2 ≤ 0.0075, C4 ≤ 0.015, C5 ≤ 0.012 and C6 ≤ 0.0007 at all z. Q8 passes. H2 fails only C2 at z = 30, where the halo has barely formed. **Many-level tiering does not degrade the zoom.**
- **Q5 FAILS:** 43–47 % of tier-1/2 particles sit in tiles finer than their tier allows. The tier shells (18–22 cells) are no wider than the refinement tile plus dilation.
- **Q1:** ⟨g′⟩/|g_f| = 3.1–5.4e-3 against a 4e-3 gate, which is marginal. ⟨p′⟩ is 7e-7.
- Q6 and Q7 pass: no coarse particle within 37 cells, mass drift ≤ 1.8e-8. The chaos floor is < 1e-5.
- **Configuration note:** H1 at buffer B = 16 violated the Φ_ext validity rule, so all runs used B = 8. The first configuration's H2/H3 results are also reported.

**Interpretation, to be tested:**
- H1 is not the parent's operator: it has 2 AMR levels (finer force resolution) and BlockAMR's native gather. Finer forces change the FoF masses of just-forming halos.
- So like T1, the comparison may partly measure the reference.

**Next (P10b):**
1. Isolate the gap: H1 with AMR off, at the parent's cell size and operator, then adding one AMR level at a time.
2. Fix the tier-refinement dilation so Q5 can pass.
3. Part B.

**Cost of part A:** ~0.7 GPU-h.

### P10b result (2026-11-12, `P10_depth_validation.md` §P10b): the control-vs-parent gap is BlockAMR's native gather; the tier machinery adds no measurable error
**Ladder against the parent** (T005, same ICs and criteria):

| configuration | result |
|---|---|
| (i) BlockAMR with AMR off, 1-cell topgrid, the parent's operator (FD4 gather) | **H1 matches the parent in 12/15 cells.** FoF mass 1.2–2.4 %, C4 ≤ 0.11, C5 ≤ 0.099, C6 ≤ 9e-4. |
| (ii) the same with the native 2nd-order gather | collapse delayed (FoF 870 against 1487 at z = 30); C6 8× worse |
| (iii) and (iv), 1–2 static AMR levels | the same delay |
| (i) for H2 and H3 | **identical to H1 to ≤ 0.001 in every measure** |

**C1 at z = 20 = 0.48 in every rung, including an order-1 table.** The shrinking-sphere centre jumps between sub-clumps, so C1 is not a smooth measure for this halo. The centre of mass passes (C5 = 0.099).

**Table order:** going from order 1 to 2 changes C4/C5 by ~0.3 cell at z = 20. The order-3 term is estimated at ≤ 0.03 cell.

**Float16 pools:** no effect.

**Conclusion:**
- The many-level hybrid with merged, softened tiers is validated at depth 3 against the parent, with 2.7× fewer particles.
- The residual BlockAMR-to-parent difference is the force resolution of BlockAMR's 2nd-order gather and level coupling.

**BlockAMR limitation:** `gather_topgrid_fd4!` uses the topgrid potential only, so with AMR levels on, an FD4 gather ignores the refined-level force. **Decision:** implement a 4th-order gather on refined levels.

**Q5 fixed at a_start:** `marg_fac = 3` trim leaves 0–0.8 % of tier particles in too-fine tiles.
- Layout rule: shell width ≥ (2B + 1) h_l.
- Later in the run, outer-tier mass falls physically into the fine tiles (20–29 % at z = 20).
- **Criterion restated (disclosed post hoc):** Q5 applies at a_start. Infall into fine tiles is reported, not gated.

**Cost:** P10 total ~1.3 GPU-h of the 3 approved.

**Next (P10c):**
1. A refined-level FD4 gather in BlockAMR, rerun against the ladder.
2. Enforce the shell rule and make `marg_fac = 3` the default.
3. Part B: 5-tier against 2-tier of a smaller microhalo (~1e-3 M☉) from MUSIC2-deep nested levels with GPU DeepDisp; ~0.5 GPU-h plus ~1.5 h CPU.

### P10c result (2026-11-12, `P10_depth_validation.md` §P10c)
**Refined-level FD4 gather** (`gradient = :fd4amr`, opt-in; needs ng = 3 ghost layers):
- Unit tests: more than 5× closer to analytic than the native gather, including at block edges.
- Ladder, FoF mass C2 at z = 30 / 25: native 0.25 / 0.16; **fd4amr 0.07 / 0.045**. The collapse delay is gone.
- The halo now runs 5–7 % ahead of the parent, and C6 is 0.005 (AMR-off 8e-4). That residual of AMR against no AMR is not isolated, and the thresholds are not yet met, so **fd4amr stays opt-in**.
- With fd4amr and marg_fac 3, the merged H2/H3 pass every cell against the all-fine H1.

**Tier-shell rule enforced** as a hard error (`tier_shell_check`, shell ≥ (2B+1) finest cells); `marg_fac` defaults to 3.
- The rule assumes adjacent tiers differ by one level. The 2-level jump {1, 4³} shows 29 % violations at the start.

**Part B as specified was infeasible:** 5 doubling tiers span only R_T/R_f ≤ 16, while the microhalo needs ~9 tiers. My specification error.

**B′, on the 1024³ parent** (T005; criteria frozen first; h_top amended to 4 before any result, to satisfy the Φ_ext rule):
- **H5** (5 tiers, 3.05M particles) against **H2b** ({1, 16³}, 8.1M particles), H5 against the 28.7M all-fine set:
  - consistent in C4 ≤ 0.034, C5 ≤ 0.022, C6 ≤ 1.4e-3, and FoF within 0.6–1.9 % at z = 25 and 20;
  - fails C1 at z = 20 (0.275; C1 is unreliable for this halo, see P10b) and C2 at z = 30 (0.0185).
- **Against the parent both fail together:** common-mode shifts of 0.13–0.26 cell, with **⟨g′⟩/|g_f| = 1.8e-2 at a_start** (gate 4e-3).
- **Main open item before the microhalo:** the table's force balance at large R_T (R_N = 190).

**Cost:** P10 total ~1.7 GPU-h.

**Next (P10d):**
1. Diagnose the large-R_T force balance.
2. Add a hard layout check on the coarsest tile against R_S.
3. Isolate the fd4amr AMR residual.

### P10d result (2026-11-12, `P10_depth_validation.md` §P10d)
**The large-R_T identity residual:** ⟨g′⟩/|g_f| at a_start is 2.1e-3, 4.2e-3, 8.8e-3 and 1.85e-2 for R_T = 100, 121, 150 and 190 cells (R_S/L = 0.16–0.30).
- It is linear in D (the same from z = 800), layout-independent, and grows roughly as (R_S/L)³.
- **Ruled out:**
  - self force and the lattice hole (≤ 8.5e-4);
  - shell CIC (the mesh against a 108M-element direct sum agrees to ~3e-6);
  - table numerics (4 digits under every mesh and radius change);
  - nonlinear terms;
  - the 26 nearest periodic images (≤ 3.3e-6).
- **Hypothesis under test (P10e):** the tin-foil uniform field p/(3L³) of the isolated region's own dipole, present in the periodic parent and absent from BlockAMR's isolated solve. It is a periodic-parent parity term, ∝ (R/L)³, and **negligible in production** (R_S/L ~ 1e-8 for microhalos in a Gpc/h universe).

**Coarsest-tile rule:** `coarse_tile_check` is a hard error in `many_level_layout`. Its prediction agrees with BlockAMR's refusal (337 vs 332 cells).

**Cost:** P10 total ~2.4 GPU-h of 3.

### P10d′ result (2026-11-12): the tin-foil dipole hypothesis is confirmed
**Prediction against measurement:** the shell dipole p = Σ w (Dψ₁ + D²ψ₂ − (x_c − q_c)) predicts p/(3L³) with the same sign pattern and R³ growth as the measured residual, within 20–40 % per component. The zone-N part of the dipole is neglected.
- At R_T = 190: predicted (−10.3, 4.6, −2.2)e-6, measured (−11.8, 3.3, −5.9)e-6.

**Correction:** `BlockAMR.set_periodic_dipole!(hz; L_box, shell, coef = −1/3)`, a periodic-parent parity term, opt-in and off for production.
- The sign was fixed from the data; the magnitude was not tuned.
- **No unit test yet.**

**Identity ⟨g′⟩/|g_f| at a_start:**

| R_T | without term | with term |
|---|---|---|
| 100 | 2.1e-3 | 7.3e-4 |
| 150 | 8.8e-3 | 2.3e-3 |
| 190 | 1.85e-2 | 5.6e-3 (still > 4e-3) |

**B′ H5 against the parent, with the term:**
- C4 ≤ 0.119 and C5 ≤ 0.083 at all z: pass (were up to 0.26).
- C1 at z = 20 is 0.43 (unreliable for this halo).
- **C2 is unchanged:** the halo forms early at R_N = 190 (FoF +35 % at z = 25). A separate effect, not explained.

**H5 against H2b:** consistent except C2 at z = 30 (0.0216).

**Cost:** P10 total ~2.5 GPU-h of 3.

**Open:**
- the zone-N dipole part;
- the early formation at large R_N;
- the fd4amr AMR residual;
- a unit test for the dipole term;
- the full suites after this change.

### P11 result (2026-11-13, `docs/zoomlpt/reports/P11_microhalo.md`; criteria frozen in `P11_microhalo_criteria_frozen.md`): the pipeline runs end to end; no clean, converged microhalo
**Setup as run:**
- P8 target; z_start = 1000; CLASS × WIMP cutoff; MUSIC2-deep to level 34; GPU DeepDisp; smooth-baryon mode with radiation.
- R_T = r_τ(0.4, 30) = 9720 R_L. R_f = 3 R_L. 13 tiers, 8.2M particles (tier 0: 0.99M).
- 12 static tier levels, fd4amr, lattice hole.
- Preparation 0.6 h; runs 7–10 min each (1.8 s/step); ~1.1 GPU-h for six runs.

**Frozen sanity checks:**
- **Pass:** S2 mass, S3 containment, S7 hard layout rules.
- **Fail:**
  - S1 ⟨g′⟩/|g_f| = 2.2e-2: the table's own l = 1 and its frame force differ by 2 %.
  - S4 contamination: tier 4–7 particles reach the centre by z ≈ 35.
  - S5 frame: up to 0.074 R_T. It passes only with a post-hoc zero-mean-acceleration option.
  - S6 tiles: 9.5 % of tier-1 particles start in too-fine tiles.

**What forms is a sheet, not a halo:** a ~1.1 × 0.25 × 0.1 R_L pancake/filament at z = 35, with a flat core, not virialised by z = 28. It draws mass from hundreds of R_L.
- The first spherical-overdensity object with N₂₀₀ ≥ 1000 appears at z ≈ 34–38.
- **No inner slope is quotable;** there is no comparison with r^−1.5.
- **This is consistent with the rarity analysis:** the cut-off field is coherent below ~100 R_L, so collapse at the cutoff is sheet-like. **R_f = 3 R_L was far too small.** That was a planning error: the coherence result should have set R_f.

**Environment at z = 28:** a strong planar tide (eigenvalues −21, 3.1, 17.9 in units of 4πGρ̄/3).

**Other findings:**
1. The outside table used the inside rank-2 ODE law, because the schema holds one law. Long-mode growth is therefore 4–47 % off CLASS.
2. A frame from the unfiltered inside field fails ⟨g′⟩ (0.59), because k > k_c modes shift the bulk by 20 %. The frame was taken from the filtered field, leaving a 2 % residual.
3. **Unexplained run-to-run scatter:** core radius ±8–10 % between nearly identical tables or steps. No convergence is established.
4. Float32 domain-fraction positions stalled on sub-ulp drifts. **Fixed:** an opt-in compensated (double-float) drift in HybridZoom, plus an opt-in zero-mean-acceleration option, with tests. The full suites were not rerun.

**Implications (proposed):**
- (a) Size the fine region from the Lagrangian region of the material that collapses: trace back from P11 as a pilot, with a convex hull plus buffer. That is likely ~100–300 R_L, which needs lower resolution or an anisotropic, sheet-following fine region.
- (b) **At the free-streaming scale, point-particle N-body is known to fragment sheets artificially.** The phase-space-sheet/tessellation method (Abel, Hahn & Kaehler; Hahn, Abel & Kaehler — to be verified on ADS) inside the nested hybrid is probably the physically appropriate approach.
- **Awaiting T. Abel's decision.**

### P12 result (2026-11-13, `docs/zoomlpt/reports/P12_pilot2.md`; criteria frozen in `P12_pilot2_criteria_frozen.md`): pilot 2 at 1 particle per R_L maps a Lagrangian region of 150-500 R_L
**Setup:** P11's universe and target; levelmax 30 (d_0 = 0.795 R_L), levelmin 9, R_f = 115 R_L, 9 tiers (radii x1.77, spacing x2) to R_T = r_tau(0.4, z = 28) = 10272 R_L, **34.5M particles**, 19 GiB, 574 steps, 2.2 s/step. Prep 1.22 h wall (a loaded box), run 0.37 h. All six frozen criteria pass (zero-mean-acceleration option declared); <g'>/|g_f| = 2.3 % (unchanged); suites ZoomLPT 517/517 and BlockAMR 2924/2924.
**Findings:**
* The whole fine sphere falls into a clump of 10-30 R_L by z = 28 (peak 1.4e4-3.7e4 rho_m); one FoF group percolates (25M particles, 27-55 Msun/h); the dense structure is a 33:23:19 R_L blob whose short axis lies along the strongest-collapse tide eigenvector (|cos| 0.98-0.99). The sheet forms in the particles at z ~ 55, well before the smooth-tide ZA (z = 27.8; spherical z = 34.9).
* Particles within 1 R_L of the peak at z = 28 come from |q| = 87 / 110 / 152 / 514 R_L (50/90/99/100 %, count) and 95 / 215 / 462 / 514 R_L (mass); 99 %-mass ellipsoid 517 x 387 x 322 R_L; coarse tiers carry 29 % of the mass at 1 R_L, 72 % at 10 R_L. R_f = 115 R_L was ~4x too small in radius for the mass.
* **No uniform fine region over this Lagrangian region fits the 44 GiB card** at >= 2.5 particles per R_L (1e9-1e12 particles); the card holds ~7e7, i.e. a spherical R_f of 145 / 72 / 36 / 18 / 9 R_L at 1.26 / 2.5 / 5 / 10 / 20 per R_L. The choice of production strategy is open (T. Abel).

### P13. New target (2026-11-15, T. Abel): a 3σ 1e6 M☉ halo in a 16384 h⁻¹Mpc PANPHASIA universe, 10 M☉ particles in the finest region
"Let's move to a 3sigma 1e6 solar masses which may be easier to set up. Otherwise the same goal."

**Scales:**
- R_L(1e6 M☉) ≈ 14 kpc/h.
- 10 M☉ = 6.8 M☉/h gives d₀ ≈ 0.43 kpc/h, i.e. ~33 particles per R_L and ~1e5 particles in the halo.
- d₀ ≈ L/3.8e7, so the fine level is ≈ 25 (MUSIC2-deep plus DeepDisp beyond level 20).

**Choices (proposed; T. Abel may redirect):**
- **Box length 16384 h⁻¹Mpc = 2¹⁴,** confirmed by T. Abel (it was first written as 16192). Level 25 is 0.488 kpc/h (~15 M☉ per particle); level 26 is 0.244 kpc/h (~1.8 M☉). P13b states which level is closest to 10 M☉.
- **Physics:** DM-only with all-matter clustering. This keeps inside dynamics and the outside law consistent; the all-matter ODE tracks CLASS δ_m to ~0.5 %. The smooth-baryon mode is invalid above the Jeans mass. The two-fluid run is the follow-up.
- **z_start = 200** with radiation-aware E(a) and θ velocities.
- **Target definition:** a peak patch, found by LPT with ellipsoidal collapse, with ν = δ_ec/σ(R_patch) ≈ 3 at its own scale, M ≈ 1e6 M☉, isolated (cloud-in-cloud).
- **Zoom region:** from the LPT-predicted infall region plus a buffer, subject to the P10 rules (R_f ≥ 2.6 R_L).
- **R_T** = r_τ(0.4, z_end).

**Stages:**
- **P13a:** a GPU LPT peak-patch finder, validated against the FoF catalogues of the P10 1024³ and T4 512³ parents.
- **P13b:** the universe, the search hierarchy and the 10 M☉ layout. P13a and P13b run in parallel.
- **P13c:** select, set up, run and analyse.

### P13a and P13b results and decisions (2026-11-15)
**Repository:**
- The shared tree `~/Projects/Vespa.jl` was switched to `blockamr-zoom-movie` by another session on 2026-11-13 at 06:37, so P12/P13 commits landed there.
- **Decision (T. Abel):** `zoom-lpt-outside` was fast-forwarded to 4298e8d7 (it now contains the zoom-movie commit e5e12591, an ancestor). P13b's branch is merged.
- **All further ZoomLPT work happens in the dedicated worktree `~/Projects/Vespa.jl-zoomlpt` (branch `zoom-lpt-outside`).**

**P13a, the peak-patch finder** (`ZoomLPT.PeakPatch`; report `P13a_peakpatch.md`):
- Method: top-hat ladder via StreamFFT; Bond–Myers ellipsoid, third-axis freeze 0.178; Bond–Myers exclusion; 2LPT infall predictor.
- **As frozen it fails (a) and (b):** it under-counts and under-masses by 3–5×.
- **With a post-hoc barrier scale b = 0.8 (chosen from T4, disclosed), it passes the mass function and matching on both parents:** 80–96 % matched, offsets ≤ 0.41 R_p, M good to ~1.5×, 16–84 % spread 2.5–3.
- **Infall region:** recall ≥ 0.97 for 3 of 5 targets; fails for T005 (the patch holds 27 % of the FoF mass). There is a ~200-particle floor.
- **P12 stress test:** the full-field tide reproduces the coherent ~75–100 R_L collapse.
- **GPU cost:** ~1 ns per cell per radius.

**P13b, the universe and layout** (`P13b_universe_layout.md`):
- **Universe:** `[Panph1,L12,(3668,1732,3177),S1,CH-999,VESPA_P13_L16384]`, L = 16384 h⁻¹Mpc, MUSIC levels up to 38. Nothing assumes a power-of-two L in Mpc/h.
- **Finding:** MUSIC's internal CLASS route normalises to d_tot (photons and ν included), which is 4–6 % low in power against δ_m. P13 uses a CLASS δ_m camb_file instead (P ratio 1.000 ± 0.005). Earlier T4/P10/P4a fields carry that low amplitude; their parent-to-zoom validations are unaffected.
- **Search patch:** levels 9–23, 2 h⁻¹Mpc at 1.95 kpc/h, δ and T_ij from DeepDisp, format `vespa-p13b-search/1`. 0.81 h to build.
- **Decision (T. Abel): fine level 25,** 0.488 kpc/h cells, m_p = 10.0 M☉/h = 14.8 M☉.
- **Unit correction:** 1e6 M☉ has R_L = 12.3 kpc/h (the earlier 14 kpc/h is for 1e6 M☉/h). That gives 25 particles per R_L and 6.8e4 particles in the halo.
- **Generic 3σ layout:** z_c ≈ 17.5; z_end = 15; R_T = r_τ(0.4) = 34 R_L; R_f = 3 R_L; 4 tiers; 1.2e7 particles. All hard rules pass. Estimated 15–45 GPU-min.
- **Placeholder dry run** (7 tiers): ⟨p′⟩ 1.6e-14; ⟨g′⟩/|g_f| = 8.9e-3 (gate 4e-3); the S6 tile fraction fails in the outer tiers when h_top = 2.5 R_L.

**Next (P13c):**
1. Run the finder on the search patch.
2. Select a ν ≈ 3, 1e6 M☉, isolated target.
3. Build the 4-tier zoom (level 25 fine) with the region from the predicted infall plus a buffer and the R_f ≥ 2.6 R_L rule.
4. Freeze criteria, run, and analyse.

### P13c result (2026-11-15, `docs/zoomlpt/reports/P13c_minihalo.md`; criteria frozen in `P13c_criteria_frozen.md` before any BlockAMR step)
**Target:** found by the P13a finder (barrier 0.8) on the non-periodic P13b search patch (stored T_ij smoothed with the top-hat, face-masked): M_p = 1.07e6 Msun, nu = 2.91 (universe sigma), finder z_c = 16.3, isolated, conditional environment z = -0.2; 6 of 210 candidates in the mass/nu/z_c window are isolated. Infall region from the finder plus the linear external tide (without it the region is 27 % too small).
**Layout:** R_f = 1.2 max(3 R_L, p99) = 3.60 R_L; R_T = 27.6 R_L from the LAST crossing of the scale-matched r_tau profile (the profile is non-monotonic: the first crossing, 4.4 R_L, is meaningless; deviation from the ADR wording recorded); 5 tiers (levels 25..21), 6.94e6 particles, NB = 192; J = 6 fails the S6 tile rule (0.51), J = 4 and 5 pass.
**Run:** 436 steps, 0.69 GPU-h, 25.6 GiB (preparation 0.41 GPU-h). **Frozen criteria all pass except <g'>/|g_f| = 1.0e-2 (4e-3; failure stated beforehand).** Zero coarse particles within 3 R_200 at all outputs; the frame check passes without the zero-mean option (2.4e-3 R_T).
**Halo (z = 15):** M_200m = M_FoF = 1.46e6 Msun, R_200 = 2.39 comoving kpc/h, 98.8k particles; patch collapse (178 rho_m inside the half-mass radius) at z = 17.2; **not relaxed** (c/a = 0.28, centre offset 0.10 R_200, NFW chi2/dof ~ 80): no concentration. The profile is converged between two force resolutions (finest cell 0.122 and 0.244 kpc/h) only for r >= 0.40 kpc/h = 0.17 R_200, slope 1.43 there; inside, the density depends on the finest cell by factors 2-6, and the Power et al. radius (0.078 kpc/h) is smaller than the finest cell, so it is not the limit. No inner slope or cusp statement is possible; no second mass resolution was made.
**Finder vs simulation:** mass within 37 % (M_200m reaches M_p at z = 15), infall region recall 0.88 and Jaccard 0.64, z_c 16.3 against the simulated 17.2.
**Findings:** the cost test at a_start underestimates the late step cost by ~10x (dynamic refinement); gate at collapse next time. A z_end of ~10 (table valid to D_max = 0.105) is needed to study a relaxed halo.

### P14 result (2026-11-15, `docs/zoomlpt/reports/P14_frame_z10_l26.md`; criteria and three amendments in `P14_criteria_frozen.md`)
**A (<g'>/|g_f| = 1.0e-2 at a_start):** cause = the P13c table's Chebyshev D domain started at 0.97 D(a_start) where the law is clamped; the kink makes alm(D) and x_c(D) wiggle (+-4e-4 in the l = 1 force; x_c off by up to 1e-3 R_T). Growth-law ODE consistency (1e-6), LPT order, shell mesh (3-4e-4) and filtered-vs-unfiltered frame (a 0.27 R_T bulk shift, removed by the ICs) are not the cause. Fix: table from D(a_start) (4.27e-3, narrowly above the 4e-3 gate; floor = table Float32/lattice error 1.3e-3 relative + 1.6e-4 absolute). Opt-in `BlockAMR.set_dynamic_frame!` (frame kicked with the mass-weighted mean acceleration or the table l = 1): <g'> = 9.7e-9, <p'> = 0; differs from `set_zero_mean_accel!` in that the CoM follows the modelled force (drift 5e-4 R_T at z = 50, 3.6e-3 R_T at z = 10) instead of being pinned to x_c(D). Old/new frames change tier-0 positions by <= 8e-4 d_0 rms. Suites: BlockAMR 1519/1519, ZoomLPT 556 + 2 broken.
**B:** continued from the P13c z = 15 checkpoints (dynamics unchanged at the resolution), dynamic frame, to z = 10 (2.1 GPU-h; table valid to z = 8.2). M_200m 1.5e6 -> 2.6e6 (z = 12) -> 3.9e6 Msun (z = 10); not relaxed (centre offset <= 0.07 R_200, 2K/|W| 1.3, c/a 0.37, prolate); contamination zero within R_200 only for z >= 12 (152 coarse particles within R_200 at z = 10); profile converged against force resolution only for r >= 0.53 R_200 at z = 12; no cusp/concentration. LPT validity at R_T degrades (y 0.40 -> 0.58 at z = 10).
**C:** level 26 (1.85 Msun): the same-geometry layout (J = 6, 4.1e7 particles, NB = 192) fits memory (12 GiB start, ~25-35 GiB end) but costs ~7-8 GPU-h; not run. Proposal: R_f = 2.6 R_L (1.8e7 particles), z_end = 15, ~2 GPU-h.
**Total GPU ~3.4 h of 4.**

### P15 result (2026-11-16, `docs/zoomlpt/reports/P15_movie_larger_region.md`; criteria frozen in `P15_criteria_frozen.md` before the part-2 runs)
**Movie (part 1):** the stepping.jl taps of the zoom-movie code (e5e12591) never fire in HybridZoom (global KDK, no `advance_level_w!`); `hybrid_step!` now calls `_hybrid_movie_hook!` (one Ref test when off), which re-projects the NGP DM layers weighted by the per-particle tier mass (`hz.mass`) and streams them with t = ln(a/a0) (`zoommovie_hybrid_attach!`; gas skipped; writer options `axes`, `box_length`). Tests (CPU, CUDA): layers = direct mass-weighted projection, mass conserved through E/S. Passive (tap on/off differ like two tap-off runs, rms 8e-9 h^-1Mpc). Movie run z = 200 -> 12 from the P14 prep, dynamic frame, NDYN = 2: 814 steps, **1.71 GPU-h**, taps 2.4 % of the wall; halo within 0.6 % (z = 15) / 2.5 % (z = 12) of P14 B1 in M_200m, no coarse particle in R_200. Outputs: 595 MiB stream + `player.html` folder, 1080p H.264 MP4 (10.1 MB, 815 frames = one per step, fixed log Sigma limits 3.7-5.9, z / scale bar / M_200m overlay), poster; renderer decodes the stream in Julia (subtree-layer pyramid: no tier seams from interpolating exclusive layers) and ffmpeg encodes. Not browser-tested in the session.
**Larger region (part 2):** sizing from P14 B1 z = 10 (R_200 members reach |q| = 4.22 R_L; coarse contaminants start at 3.66-4.22 R_L): **R_f = 59.08 kpc/h = 4.68 R_L = 1.30 x P13c**, J = 5, R_T = 27.6 R_L unchanged, 12.6e6 particles, all hard rules pass, table valid to z = 8.16. NDYN = 2 (not affordable: ~6 GPU-h, ~55 GiB projected) replaced by NDYN = 1 (0.73 GPU-h, 27 GiB; prep ~0.45 GPU-h) and NDYN = 0 (0.20 GPU-h). **Zero coarse particles inside R_200 at z = 15, 12, 11, 10** (P14: 152 / 431 at z = 10); 1075 inside 2 R_200 at z = 10, nearest 1.23 R_200. M_200m 1.446e6 (z = 15), 2.481e6 (12), 4.065e6 Msun (10), within 1-2 % of P14 B2 (same NDYN = 1). Not relaxed (2K/|W| 1.26-1.45, c/a 0.28-0.39); profile converged between force resolutions only for r >= 0.7 R_200; Power radius 0.11 kpc/h < finest cell. **Margin thin**: the farthest R_200 member started at 0.936 R_f, so R_f = 4.68 R_L suffices to z = 10 and no later. Open: C5 literal threshold (|CoM_V - x_dyn| = 1.11e-4 R_T vs 1e-4, constant from the IC), a library tolerance in `many_level_layout` (floating-point equality R_f / 0.7). Total ~3.2 GPU-h of ~6.

### P16 result (2026-11-17, `docs/zoomlpt/reports/P16_level26_minregion.md`; criteria frozen in `P16_criteria_frozen.md` before any BlockAMR step; branch `blockamr-overlap`, ADR-0009 BlockAMR)
**Setup:** the P13c target at **level 26 (1.85 M☉)** with the smallest allowed **R_f = 2.6 R_L** (32.82 kpc/h), J = 6, R_T = 27.6 R_L, NB 192, **1.885e7 particles** (1.05e7 tier 0), all hard rules pass, table valid to z = 13.97; z = 200 → 15.5, dynamic frame, block-sparse MG, S1 overlap defaults, asynchronous movie tap. Companion at level 25 (same R_f, J = 5, 3.6e6 particles) at the **same finest dynamic cell 0.122 kpc/h** (A: L26 NDYN 1, B: L25 NDYN 2, same physical refinement density), plus C: L26 with a 0.061 kpc/h finest cell.
**Cost:** `:device` (10 GiB peak of 44); A 0.224 s/step mean, 0.256 late (old code: P13c 5.7 s/step, the P14 projection for this layout 9–10 s late); preparation 0.93 + 0.82 GPU-h (DeepDisp hardly depends on the particle level), runs 0.22 + 0.06 + 0.21; **total 2.24 GPU-h**. Diagnostics, not physics, dominate the run walls.
**Criteria:** all pass in A, B, C: **zero coarse particles within R_200 (and within 3 R_200) at every output and at the crossing** (nearest 4.86 R_200 at z = 15.5); mass drift ≤ 4e-7; K5 CoM − x_dyn change ≤ 3e-9 R_T (constant IC offset 1.11e-4 R_T); **MG health: 0 capped, 0 reverted, 0 dense fallbacks** in 2262–2730 solves per run (~10.7 iterations/solve).
**Halo:** 1e6 M☉ crossing at **z = 15.77, N_200 = 5.46e5 (level 26)** and z = 15.70, N_200 = 6.79e4 (level 25); M_200m agrees within 1–4 % for z ≥ 16. Members' max |q|/R_L 1.47 / 1.70 / 1.80 / 1.89 at z = 18 / 17 / 16 / 15.5 (old solver, level 25: 1.48 / 1.70 / 1.80 / 2.00 at z = 15): margin 1.38 at z_end. Not relaxed (2K/|W| 1.32, c/a 0.36). **Profiles: converged against halving the finest cell for r ≳ 0.2 kpc/h ≈ 0.1 R_200** (P14/P15 with the dense MG: ≥ 0.5–0.7 R_200 — the erratum explained); levels 25 and 26 agree within 10 % in M(<r) beyond ~0.5 kpc/h (0.23–0.36 R_200); centre limited by the finest cell (r_P = 0.038 kpc/h at level 26); no slope claimed. Substructure: no bound subhalo above 1.5e3 M☉; 8–11 bound clumps of 60–400 M☉ at level 26.
**Movie:** `p16/movie/p16_level26.mp4` (1080p H.264, 5.6 MB) + poster at the crossing (PNG, 1280-px JPEG); nested-square artefacts near the finest levels at z < 16.5, shared with P15.
**Level 27 (estimate, not run):** 1.2e8 particles; ~45–51 GiB on the measured upper-bound accounting (313 B/particle incl. the pool), ~25–30 GiB at an intrinsic ~100 B/particle: a one-step memory probe decides. `:stream` does not help as built (device-resident particles dominate; the large static L6 is a parent of the dynamic level, and streamed parents are unsupported; streamed leaves lack regrid/movie). ~2 s/step, ~2–3 GPU-h with preparation.

### IC pipeline speedup (2026-11-17, `docs/zoomlpt/reports/IC_fast.md`; branches `ic-fast` (Vespa), `music2-deep-fast` (MUSIC))
**Old cost:** the old DeepDisp chain was 65 % harmonic-design time caused by 16 BLAS threads on the 8-core NUMA-6 binding (80 s per design instead of 1.6 s); the host root (3/2-rule S) took 146 s; GPU FFTs were 5 %. MUSIC computed 8 fields and Vespa read 1.
**Changes:** MUSIC `density_only`, `levelmax_density`, `padding_per_level`, deterministic mean reductions (now bit-reproducible; density_only bit-identical to the full run). DeepDisp `deepdisp_ka.jl`: the level step and the root as KernelAbstractions kernels, Float32 fields on the device, Float64 fit/sums/frame, out-of-core fallback for padded grids > 24 GiB. 2 chains instead of 3 (B_1 = 1 is the order-2 chain's ψ1); order-1 chains skip ψ2. BLAS threads 4. `scripts/p17/prepare17.jl` (IC_FAST=1 default).
**Validation (L26, P16 δ):** ics_tiers bit-identical; ics xrel 1.2e-8, prel 3.0e-7; table frame ≤ 4.6e-7, shell ψ1/ψ2 ≤ 2.7e-7. far/alm differs by 4e-2, which equals the table generator's own run-to-run irreproducibility (4.3e-2, cancellation against alm_lattice; pre-existing). Unit tests: KA CPU = solve_deep to 1e-12; CUDA vs CPU ≤ 1e-6.
**Timings:** L26 GPU stage 128 + 90 + 149 s (DeepDisp in/out, table) vs 1773 + 1057 + 152 s; MUSIC 240 s vs 646 s per run. L27 complete (`p17/prep_fast/`): 36 min MUSIC + 34 min GPU, i.e. 70 min, against > 4 h projected.
**Not adopted:** outside truncation. The filtered outside run's finer levels add 0.2–1 % rms of new long-wave content per level (PANPHASIA low-k tails), so they are not interpolation. Per-level padding changes δ at level 26 by 1.6e-3; it needs a BlockAMR check first. Both remain opt-in.

### IC pipeline speedup, round 2 (2026-11-17, `docs/zoomlpt/reports/IC_fast2.md`; Vespa `blockamr-stream`, MUSIC `music2-deep-fast`)
**Profile:** round 1's 70 min at level 27 were: MUSIC FFTs never threaded (no `plan_with_nthreads`; ~640 s of each 1086 s run), PANPHASIA computed twice (~330 s per run), `nested_valid_range` ~600 s (120 × two 3 × 3.7e8 position matrices), DeepDisp's out-of-core levels 26/27 (~270 s) and host tier selection/downloads (~150 s), contended table atomics.
**Changes:** MUSIC threaded FFTW, one consistent FFTW by RPATH, `noise_only` noise dump; the density convolution of both transfer functions on the device (`musicconv.jl`, Float64: = MUSIC to 1e-11) while PANPHASIA runs, CPU and GPU stages overlapped (`prep17_fast.sh`); DeepDisp parity-decomposed padded solve on the device (no out-of-core), device gather, shared tier geometry, Float32 multipliers; fused `nested_valid_range`; warp-aggregated deposits (faster and more accurate), lattice direct sum once; StreamFFT `:cpumt` (no FFTW.jl threading).
**Result:** level 27 **70 min → 18.0 min** (1080 s measured, deterministic run to run); level 26 ≈ 0.33 h → ≈ 7 min. Outputs vs round 1: ics_tiers bit-identical, ics ≤ 5.5e-7, table frame/shell ≤ 4.5e-7, alm_lattice 2.9e-6, far/alm 3.7e-2 (its known run-to-run 4.3e-2). Level 28 projected 45–60 min (two finest levels need the out-of-core path again).
**Open:** PANPHASIA (16 threads, ~300 s at L27; its cell evaluation scales linearly) is the critical path; 32/64-thread MUSIC runs were refused by the session's permission system and await Tom's direct approval (projected L27 noise ~150 s at 64); StreamFFT `:cpumt` 1024³ r2c/c2r 1.11/1.40 s at 64 threads; far/alm determinism.

### IC pipeline speedup, round 3 (2026-11-18, `docs/zoomlpt/reports/IC_fast3.md`; Vespa `blockamr-stream`)
**Profile:** the L27 DeepDisp cost was flat per level (levels 10–25 are ~410³ patches on Bluestein-size 818³/409³ padded grids): padded solves 173 s (a Float64 `log` per mode in the filtered chains' multiplier 44 s), fine evaluation 102 s (host slabs + 64 Float64 taps per cell), host assembly ~56 s, design QRs 19 s, first-call compilation ~20 s. Inside and outside share no FFT work (each solve transforms its own field), so the one-pass sweep mainly shares plans, conversions and assembly; the device time came from the kernels.
**Changes:** Float32 filter lookup (`_ftab32`), device slabs + separable interpolation in the fine evaluation, zero-plane-pruned resident solves, QR prefetch on a host task, a kernel warm-up during the PANPHASIA wait, the single pass (`tiered_sources_multi`, one KAWork, state offload at the finest level, threaded assembly); table: segmented warp deposits (10× closer to a Float64 deposit, 5× faster), register direct sum (bit-identical, 2×), fused reductions; host: allocation-free threaded `nested_setup`, exact pruning of the valid-range extrema, particles and the valid range on host tasks under a speculatively built table. MUSIC 32 threads on the 4 least-loaded NUMA nodes (thread scaling: 420 / 207 / 277 s at 16 / 32 / 64 threads); OMP binding only in MUSIC's environment.
**Result:** L27 GPU stage after the densities **714 s → 297 s**; L26 end to end **≈ 7 min → 3.5 min** (MUSIC 71 s). Outputs vs round 2: ics_tiers bit-identical, xrel 7.4e-9, prel 4.8e-7, table frame/shell ≤ 3.1e-7; far/alm l = 0/1 moved by 2e-1 / 3e-4 because the deposits are more accurate (round-2 mass errors 2.7e-5 / 1.2e-4). Level 28 ≈ 25–35 min, but its finest DeepDisp level (ψ alone 47 GB) needs an out-of-core level step first.
**Open:** a separate PANPHASIA cell-thread count in MUSIC (edit of the MUSIC tree refused by the permission system); `gpu_r2_extrema` is not bit-identical at L27 and slower than the pruned CPU sweep (off); the remaining DeepDisp time is FFTs on Bluestein sizes, fixed by the frozen padding rule.

### IC pipeline, round 4: level 28 with host memory as the limit (2026-11-18, `docs/zoomlpt/reports/IC_fast4.md`; Vespa `blockamr-stream`, MUSIC `music2-deep-fast`)
**Layout:** level 28 has no valid layout at levelmin 9 (the half-box rule needs ≥ 10 tiers; 10 tiers break the Φ_ext coarse-tile rule at the final R_T); it uses **levelmin 10, 9 tiers** (1024³ top grid, 578³ coarse levels, finest 1560³).
**Out of core:** StreamFFT Path B with a device multiplier callback (`kmul`); the convolution of levels beyond the device in Float64 (splice folded into one spectrum; = in-core 8e-15); DeepDisp host-resident levels and root (Path B fine solves with the in-core multiplier, z-slab evaluation; bit-identical to in-core); the table's element sets streamed in pinned chunks (direct sum bit-identical); solve routing next to the fields; states offloaded from the first big level.
**Result:** level-28 ICs (8.27e8 particles) in `deepzoom/p18/prep/`, GPU stage 47.5 min, peak RSS 1060 GB (1329 GB before the memory changes), pinned 378 GB; two runs bit-identical; level 26 bit-identical to round 3, level 27 within 3e-8, forced OOC vs in-core within the round-3 accuracy. The level-28 GPU stage needs `--interleave=all` (with `--preferred=6` the kernel swapped 474 GB of it out). The round-3 kernel warm-up is OFF (a race with the convolution changed level-26 outputs).
**Capacity:** planner `ZoomLPT.ic_plan` (calibrated at level 28): level 29 refused (6.3 TB host, PANPHASIA alone 1.4 TB); the measured ledger puts the level-28 peak at 50× the 21-GB particle floor; the main levers are the Path B pools, materializing only zone N + S (the far field from per-level grids, designed in report §8) and never holding T.

### PANPHASIA on the GPU (2026-11-18, `docs/zoomlpt/reports/Panphasia_GPU.md`; Vespa `blockamr-stream` `lib/Panphasia`, MUSIC `music2-deep-fast` c9cc942)
**Why slow and big:** MUSIC evaluates every padded-patch cell's octree walk twice (5-array scheme), the 9 FFTs + build loops are bandwidth-bound and slow beyond 32 threads, and it holds 6 Float64 arrays of the patch (level 28: 188 GB; level 29: 1.45 TB).
**Decision:** the white noise is generated level by level on the device by `lib/Panphasia` (KernelAbstractions, CPU + CUDA) and handed straight to the device convolution (`music_conv(...; noise)`); MUSIC only writes meta + kernel tables (`noise_external`). `P17_NOISE_GEN = gpu` is the default of `prep17_fast.sh`; `music` keeps the dump path.
**Exactness:** cell properties bit-identical to the Fortran on both backends (exact integer RNG; Fortran operation order with non-contractable `__nv_d*_rn`; Box-Muller via correctly rounded double-double + Ziv fast path + a table of the 6.39e6 inputs where glibc 2.28 is not correctly rounded, all verified exhaustively over 2^31 uniforms); per-level noise = MUSIC to 2.6-6.4e-14 (FFT round-off); level-26 ICs vs the MUSIC path: ics_tiers bit-identical, xrel 1.2e-8, p 5.3e-8, prel 2.5e-7.
**Result:** level 28 noise 698 s / 184 GB (MUSIC) -> 345 s on the device inside the GPU process (no extra peak: 319 GB, the convolution's own); noise + convolution 570 s; level 26 prep wall 431 -> 258 s. Planner: level-29 PANPHASIA term 1.45 TB -> 0.73 TB (0.48 TB with the two-spectra mode); level 29 stays refused by the convolution / DeepDisp terms. Next: fuse the noise spectrum into the convolution (no inverse/forward FFT pair, no noise array).

### IC pipeline, round 5: towards level 29 (2026-11-18, `docs/zoomlpt/reports/IC_fast5.md`; Vespa `ic-l29`)
**Decisions:** PANPHASIA spectra are stored in Float32 (device arithmetic Float64; T. Abel: "F32 is plenty for noise"; `P17_PAN_TS`); PANPHASIA's spectrum
N(k) is handed straight to the convolution (`music_conv(...; noise_spec)`, `P17_PAN_FUSED = 1`): in-core levels take the device spectrum, out-of-core
levels run StreamFFT Path B from a device fill callback over blocked host spectra whose blocks are overwritten by the output spectra (no noise array, no
forward FFT, no Path B input spectrum / output pool); the splice keeps only the Meyer-weighted corner of the coarse spectrum; the tier geometry drops qm;
Path B may hold one output per group (`DEEPDISP_OOC_GROUP`); particles can be written as produced in `deepzoom-ics/2` (31 B/particle, `P17_ICS_FORMAT = 2`;
lean readers in run17); the DeepDisp device routing counts cuFFT's work areas (outside the pool: P18's CUFFT_INTERNAL_ERROR).
**Exactness:** hand-off == noise-array path to 1e-15 (in-core and out-of-core, Float64 spectra); Float32 spectra / noise change the densities at 4-5e-8;
cropped splice, no-qm geometry, Path B grouping: identical values.
**Level 29:** not generated.  With every round-5 term the calibrated planner needs ~4-5 TB host / 0.5-0.7 TB pinned / 297 GiB device; the census shows the
present data flow cannot fit 1.4 TB at level 29 (finest level 3098^3: 1.5 TB of Float32 fields; 1.5e10 source elements: 1.2-1.7 TB of per-element
arrays; densities 1 TB).  Next: a level-streamed, disk-backed pipeline (noise -> convolution -> DeepDisp per level, per-level outputs to NVMe, the table
accumulated per level, the finest level's T / psi2 on NVMe), estimated ~1.1-1.3 TB peak and ~4.5-5 GPU-hours per attempt.

## Constraints (standing)
- Simulations run on the GPU in Float32, one job at a time, with a 20 GiB limit on the shared A6000. For P10 the full card (~44 GiB) is approved.
- CPU is for compilation, IC generation (one MUSIC run at a time) and analysis. No CPU simulation campaigns.
- Pass criteria are frozen before results, and only quantities the resolution can measure are frozen.

### Erratum to P13c–P15 (2026-11-16, found in ADR-0009 S5, branch `blockamr-overlap`, commit a104c067)

The dense level multigrid did not apply the finest-level solves in production. In offline replays of dumped solve inputs:

- **N1 L5** (25.5k of 25.6k blocks) and **all of M1 L5**: the monotone guard reverted the solve, so φ stayed the parent's interpolation. On N1 L5 the converged φ differs from it by 1.8 % of max|φ|.
- **M1 L6**: all 51 clusters ran to the 60-cycle cap without reaching tolerance. The dense solver iterates on φ itself, and its f32 floor (~6ε|φ|) lies above `mgeps·‖rhs‖`.

The P13c, P14 and P15 runs therefore used, on at least these steps, a finest-level force resolution set by the parent level. This can explain the poor agreement between force resolutions inside ~0.5 R_200 reported in P14 and P15. The halo masses at R_200 and the contamination results are not expected to change much: the 8-step N1 position difference between solvers is 2.9e-5 h⁻¹Mpc. The inner profiles must be redone with the block-sparse solver (`BAM_MGSOLVER=sparse`, the default on `blockamr-overlap`), which converges in about 10 CG iterations with no reverts.

### P17 result (2026-11-17, `docs/zoomlpt/reports/P17_level27.md`; branch `blockamr-overlap`)
* **Movie renderer:** the nested squares of the P15/P16 movies were a compositing error in `render15.jl` (bilinear base + 2×2-mean details,
  after an over-smoothing of the finer levels), not the stream. `p17/render17.jl` convolves each level's pixels as mass elements at that level's
  own resolution with a tapered hand-over between levels (zero-mass detail terms, no double counting); stream format unchanged. P16 re-rendered:
  `p16/movie_v2/`; before/after in `p17/movie/renderfix_*`.
* **Diagnostics:** on-device halo tracker every 8 steps plus an adaptive bracket to the 1e6 M☉ crossing (same algorithm, same crossing step
  and N_200 to GPU round-off in a level-26 re-run); diagnostics 580 % → 10 % of the physics (23 % incl. synchronous snapshot writes, now async).
* **Level 27:** layout (1.20e8 particles) and MUSIC2-deep outputs exist (`p17/prep/`, 255 GB, 76 GB host RSS); the GPU stage exposed and
  fixed a StreamFFT pooled-buffer bug; then the preparation was **stopped by T. Abel** (IC pipeline speed-up and BlockAMR streaming first; the
  level-27 run becomes the streaming acceptance test). No memory probe was taken; `run17.jl` `P17_PROBE` is ready for it.

### P17b result (2026-11-17, `docs/zoomlpt/reports/P17b_level27_run.md`; criteria frozen in `P17b_criteria_frozen.md` before any production step; branch `blockamr-stream`)
**Merge check:** BlockAMR 2095/2095, ZoomLPT 582 + 2 known broken, StreamFFT 56/56 after the S7 + P17 + ic-fast merge (no merge-induced failure; stale gitignored Manifests resolved).
**Memory:** level 27 (1.226e8 particles) in `:device` mode sits at the card limit at the start (41.4 GiB used / 43.75 reserved: intrinsic particles 73 B/particle, the static tier-refinement selection cache ≈ 15 GiB, grid 10.7 GiB) → by the frozen rule **streamed particles** (`pstream = (tile = 2^22, K = 3)`): device 28.7 GiB, pinned host 17 GiB (149 B/particle), same step time (1.10 vs 1.14 s/step), +400 s host-side setup.
**Run:** z = 200 → 15.5, finest cell 0.122 kpc/h (= P16 A; static tier-0 level, NDYN = 0), 398 steps at a flat **1.39 s/step** (215k blocks, no growth), loop wall 744 s, diagnostics 21 % of the physics; **≈ 1.35 GPU-h in total** (suites, probes, run). All frozen criteria pass: **zero coarse particles within 3 R_200** at every output and at the crossing (nearest ≥ 4.67 R_200); **MG 0 capped / 0 reverted / 0 dense fallbacks** (2394 solves, 11.8 it/solve); K5 change ≤ 1.6e-9 R_T; grid mass drift 1.1e-5 (27× P16, under the 1e-4 gate).
**Halo:** 1e6 M☉ crossing at **z = 15.75, N_200 = 4.37e6** (L26 15.77 / 5.46e5; L25 15.70 / 6.79e4): N_200 ×8 per level, M_200m within 1–3 % across levels for z ≤ 20; members' max |q|/R_L 1.91 at z = 15.5 (L26 1.89). Not relaxed (2K/|W| 1.30, c/a 0.34). M(<r) converges L27 vs L26 beyond 0.33–0.72 kpc/h (0.17–0.39 R_200); inside ~0.3 kpc/h the L27 density is consistently 10–45 % below L26 at the matched cell (open). **Substructure:** the P16 census (fixed k = 32) is not resolution-consistent (its smoothing mass falls 8× per level, so at L27 it finds only ≤ 50 M☉ groups); at a fixed smoothing mass (`subs17.py`) the levels agree: ~7–8 bound clumps ≥ 60 M☉ (largest 200–300 M☉) at 59 M☉ smoothing (L26, L27), ~4–6 clumps of 200–1400 M☉ at 473 M☉ smoothing (L25, L26).
**Movie:** `p17/movie/p17_level27.mp4` (1080p H.264, 5.0 MB, 399 frames) + poster at the crossing (PNG, 1280-px JPEG); frames clean.

### P18 result (2026-11-18, `docs/zoomlpt/reports/P18_level28_run.md`; criteria frozen in `P18_criteria_frozen.md` before any production step; branch `blockamr-stream`)
**Layout (K6):** the static hierarchy's nesting rim is ≈ 13–29 cells of each level, i.e. a fixed number of the tier's own spacings, while geometric tier shells shrink outward in own spacings (9 tiers: 12.6, 8.5, 5.7 for tiers 6–8) → K6 22.8 / 92.5 %. **New layout rule: every tier shell ≳ 18 of its own spacings** (the P10c finest-cell rule does not cover the coarse levels). Level 28 now uses **8 tiers at levelmin 10** (shells ≥ 12.8 own spacings, tier 7 the outermost): K6 **0.63 %** on the real ICs, Φ_ext ratio 0.49. CPU tester `scripts/p18/layout18.jl` (synthetic lattice through the run's own static refinement; reproduces the 9-tier R_union exactly).
**Mass drift:** the Float32-atomic top-grid deposit loses the smallest CIC terms systematically (−2.2e-7 per step at level 28, reproducible). `BlockAMR.TOPDEP64` (Float32 partial grids per 2^20 global-index chunk + Float64 accumulation, no FP64 atomics) gives |ΔM/M| ≤ 4e-10 at +4 % step time, **default on**. Run drift 2.6e-8 (P17b 1.1e-5).
**Run:** 8.78e8 particles, z = 200 → 15.5 in 504 steps, 9.0 s/step (physics), 3.07 GPU-h of production (session ≈ 7.7 GPU-h incl. 2.4 h of failed IC attempts: cuFFT work areas outside the pool at the 8-tier level 27, plus a precompile-time env knob). One OOM (tracker, z = 19) → restart. All frozen criteria pass (K1 0/0/0 at every output, K7 0/0/0).
**Halo:** crossing at **z = 16.97, N_200 = 3.48e7**, i.e. Δz ≈ 1.2 earlier than L25–L27 (M_200m +30–45 % at fixed z). Inside ICs agree with L27 (δ_L(<R_L) to 0.04 %), but the **outside filter k_c = 0.5π 2^levelmin / L doubled with levelmin 10** (tidal l = 2 of the table 2.3×). Level 28 is therefore a different external realization; the k_c-pinned re-run is the open test. At matched mass, M(<r) agrees with L27 beyond 0.55 R_200; substructure at fixed smoothing mass agrees.

### Addendum: outside-table filter cutoff k_c (kc_convergence)
Level 26 (P16 layout) was re-run with k_c = 0.049, 0.098, 0.196, 0.39 h/Mpc (`P13_KC`; inside ICs bit-identical). The table's l = 1/l = 2 amplitudes change by up to 2.1x / 3.0x, but M_200m(z) agrees to < 2 % and the 1e6 Msun crossing moves by Delta a/a = 0.3 % (z = 15.73-15.82); so P16/P17b (k_c = 0.049) were not biased at the 2 % level, and the +30-45 % at level 28 is not caused by k_c. "No filter" is invalid (shell crossing at z ~ 90 cuts the table's valid D range). Rule: k_c = 0.098 h/Mpc fixed, independent of levelmin. See `docs/zoomlpt/reports/kc_convergence.md`.

### Addendum (diag28): the level-28 early collapse is not levelmin, layout, streaming or k_c
One-change level-26 tests (levelmin 10; 7-tier layout of the P18 rule; streamed particles; their combination with k_c 0.098) leave M_200m(z) within 0.2-2.7 % and the 1e6 Msun crossing at z = 15.77-15.82 (level 28: 16.97). Tier-0 ICs of levels 26-28 agree in delta_L(<r) and p_r profiles (<= 0.3 %), and the level-28 far-field table is reproduced by k_c = 0.098 at level 26 with no effect. The level-28 core already contracts +1 % faster at step 4 (+5 % by step 50), and the 9-tier ICs +14-32 %, i.e. the excess is a force-level effect present from a_start that tracks the outer-tier quality (K6 / Phi_ext footprint), not a resolved physical difference; level 28 is not comparable with 25-27 until a step-1 force split by tier (level 27 vs 28) identifies it. See `docs/zoomlpt/reports/diag28.md`.

### Addendum (P18b): level 28 reproduces levels 25-27 once the deposits are Float64-consistent
The same level-28 production run (prep2 ICs, frozen P18 criteria) repeated with a1ac17ee / a4c45e32 (TOPDEP64 and Float64 sub-point deposits) crosses M_200m = 1e6 M☉ at z = 15.72 (N_200 = 3.49e7) against 15.70 / 15.77 / 15.75 at levels 25 / 26 / 27 (P18: 16.97), with M_200m(z) within 0.1-4 % of L27 at all outputs, zero coarse particles within 3 R_200, grid mass drift 4e-8 and all K1-K8 passed. Profiles match L27 within 10 % beyond 0.27 R_200 with a denser resolved core inside. The P18 attribution to k_c / levelmin is superseded: the early collapse was the mixed-precision deposit. Level 28 is now usable for convergence comparisons. See `docs/zoomlpt/reports/P18_level28_run.md` §8.

### Addendum (P18f): force resolution 0.061 kpc/h at level 28 (`docs/zoomlpt/reports/P18f_force.md`; criteria frozen in `P18f_criteria_frozen.md`; branch `blockamr-stream`, S8 merged)
P18b repeated with one finer force level (static level 7, finest cell 0.061 kpc/h; grid levels 6-7 streamed with the streamed particles, ADR-0009 S8; 32 s/step, 40 GiB device). The crossing is unchanged (z = 15.723, N_200 = 3.49e7, M_200m within 0.1 % from z = 17), K1-K8 pass (0 contaminants, drift 8.8e-8, 0 MG fallbacks), and at the crossing rho agrees with P18b within 10 % beyond 0.072 kpc/h (0.034 R_200) with no systematic inner-density gain; the Power radius stays 0.0108 kpc/h. Before z = 18 the finer force is denser in the inner halo (+22-50 % at 0.05 R_200) and M_200m is 1-2.5 % higher. The run was restarted once (tracker OOM at 8.6e7 selected particles, fixed by a prefix sort; the restart rebuilt the static layout from the checkpoint positions), so the late-time agreement cannot be separated from that rebuild without an uninterrupted rerun.


### Addendum (species-resolved gas ICs, `docs/zoomlpt/reports/gas_smoke.md` "Species-resolved ICs from CLASS"; branch `blockamr-stream`)
- **Supersedes the two-fluid recipe of the gas smoke test**: CDM from `delta_c`/`theta_c`, gas `delta_b`/`v_b` on every refined level, from ONE PANPHASIA noise convolved on the device with six CLASS species kernels (`ZoomLPT.Species`, `music_conv(...; tabs)`), normalised from A_s (checked against MUSIC's `tf1.bin`: 6e-6; the P13 tables are A_s-exact). `TwoFluid.cdm_split_amplitudes` and the top-grid ratio gas (`gas_ics_fields`) are legacy (`GAS_IC=lpt`, `GAS_ICAMP=1`).
- Per-level ratios at z = 200 match CLASS (db/dc, theta_b/theta_c) to <= 1e-4 (levels 15-22), <= 1.6 % (k <= 1000); db/dc = 0.55 / 0.19 / 0.008 at k = 100 / 1000 / 5000 (the constant factors of P7b-at-the-top-grid were wrong by a scale-dependent amount at the core).  v_bc over R_L / R_f / R_T = 9.196 / 9.207 / 9.304 km/s (target 9.17 / 9.20 / 9.29).
- **The baryon pattern is displaced from the CDM peak by d_b = 4.4 R_L at this target** (BAO-scale relative displacement); the gas ICs are Lagrangian-to-Eulerian mapped (x = q + s(q), delta = 1/J - 1), which the control needs: without it the gas-follows-DM control reproduces the old -33 % lag, with it run B to -0.8 % mean (3.8 % rms) for z = 40 -> 20.
- P7b's "fragile sigma_8 calibration" is not used; a bug in `lin_theta_rel` (column of the extra-metric CLASS tables) was fixed.
- Full physics: the DM core lags run B by 40-70 % in rho10 (z = 20-30): linear CDM growth z = 200 -> 20 is 5-15 % below B's all-matter law, plus the 9.3 km/s stream and the displaced baryons (gas/DM in the DM r10 sphere 0.66 -> 0.03); reported as physics, B is not a DM-core reference for a two-fluid start.
