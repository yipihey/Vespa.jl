# First-star zooms from GitHub alone

Everything here is made from public repositories. No files from our machine are needed.

    mkdir firststars && cd firststars
    git clone --branch firststars-ics https://github.com/yipihey/Vespa.jl.git       # keep the name Vespa.jl
    Vespa.jl/lib/ZoomLPT/scripts/firststars/setup.sh                           # clones the other repositories here, builds MUSIC, unpacks the CLASS tables
    Vespa.jl/lib/ZoomLPT/scripts/firststars/run_l25.sh $PWD/run_l25

## Level 25, dark matter only

`run_l25.sh` makes the initial conditions of the P16 target (1.07e6 M☉, z = 200) with MUSIC2, prepares the zoom, and runs it to z = 15.5.
The stages `music` (CPU), `prep` (GPU) and `run` (GPU) can be called one by one: `run_l25.sh <dir> music`.
Run one MUSIC at a time. The GPU stages stop with "GPU busy" if another process uses the card.

**Compare** `run_l25/runB/crossing.txt` with run B in `docs/zoomlpt/reports/P16_level26_minregion.md`:
1e6 M☉ is reached at step 386, z = 15.70, with N200 = 67914.

**These are not the initial conditions of `music/examples/vespa_p13`.** Same box, phases, cosmology and target, but this older path
normalises with sigma_8, uses `ZeroRadiation = yes` and `dc_fix = yes`, and takes only the density from MUSIC; Vespa computes the displacements.

## Levels 28 and 29, dark matter and baryons

`make_ics.sh` makes the complete initial conditions at z = 200 with the GPU port of MUSIC2. They use the CLASS normalisation A_s, separate
transfer functions for dark matter and baryons, and the full CLASS velocities (radiation included).

    Vespa.jl/lib/ZoomLPT/scripts/firststars/make_ics.sh 28 $PWD/ics_l28

The stages can be called one by one: `make_ics.sh 28 <dir> noise`, then `layout`, `table`, `gpu`, `post`, `check`.

| level | particles | GPU stage | force table | final files | GPU memory |
|---|---|---|---|---|---|
| 28 | 194 672 424 | 17 min | 30 min, about 0.8 TB of host memory | 3 min | 40 GB |
| 29 | 1 358 845 114 | 60 min | 13 min | 20 min | 48 GB |

Times are for one RTX A6000 and an EPYC 7763. On a machine with several NUMA nodes set `NUMA`, for example `NUMA="numactl --cpunodebind=6 --preferred=6"`.

**Results:** `ics/run.toml` (names all files), `ics/ics.h5` (total matter), `species/species.jls` (dark matter and baryons), `table.h5` (far-field forces).

**Check.** The last stage compares 8192 particles with samples of our own files (`data/reference_l<level>.h5`): layout exact, fields to 1e-3 rms.
Layout and noise are reproducible; the fields agree to rounding of the GPU sums, not bit by bit.

**Halo and mask.** `target_l28.toml` is the halo, for both levels. `data/mask_c5b_lag2_cells.h5` lists the level-24 cells that end up within 2 R200 of it.
We found them with an earlier level-24 dark-matter run (`gas/deepdm_lagrangian.py`, `mask/make_mask.jl`; report `docs/zoomlpt/reports/ic_mask_l29.md`).
For another halo, make that run first.

**PANPHASIA table.** The first run builds a table of rare noise cells in `~/.cache/panphasia_exceptions.bin` (26 MB, about a minute; `PANPHASIA_EXCEPTIONS` sets another path).
It depends on the `log` and `sincos` of the C library; ours was made with glibc 2.28.

## Settings

**MUSIC build.** `music/deps/build_music_linux.sh` expects GSL, HDF5 and libtirpc in `/usr/lib64` (Red Hat type systems); change the paths there for others.

**CLASS tables.** `setup.sh` unpacks them from `music/examples/vespa_p13/class` to `class_tables/`; `make_tables.sh` there recomputes them with CLASS.

Paths can be set with `VESPA_CLASS_DIR`, `VESPA_MUSIC_EXE` (level 25), `P17_MUSIC_EXE` (levels 28 and 29) and `MUSIC_LIB`. `VESPA_MUSIC_NOWAIT=1` skips the wait for other MUSIC jobs of the same user.
