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
| 29 | 1 358 845 114 | 60 to 70 min | 13 to 21 min | 23 min | 48 GB |

Times are for one RTX A6000 and an EPYC 7763. On a machine with several NUMA nodes set `NUMA`, for example `NUMA="numactl --cpunodebind=6 --preferred=6"`.

**Results:** `ics/run.toml` (names all files), `ics/ics.h5` (total matter), `species/species.jls` (dark matter and baryons), `table.h5` (far-field forces).

**Check.** The last stage compares 8192 particles with samples of our own files (`data/reference_l<level>.h5`): layout exact, fields to 1e-3 rms.
Layout and noise are reproducible; the fields agree to rounding of the GPU sums, not bit by bit.

**Halo and mask.** `target_l28.toml` is the halo, for both levels. `data/mask_c5b_lag2_cells.h5` lists the level-24 cells that end up within 2 R200 of it.
We found them with an earlier level-24 dark-matter run (`gas/deepdm_lagrangian.py`, `mask/make_mask.jl`; report `docs/zoomlpt/reports/ic_mask_l29.md`).
For another halo, make that run first.

**PANPHASIA table.** The first run builds a table of rare noise cells in `~/.cache/panphasia_exceptions.bin` (26 MB, about a minute; `PANPHASIA_EXCEPTIONS` sets another path).
It depends on the `log` and `sincos` of the C library; ours was made with glibc 2.28.

## Gas runs

`run_gas.sh` runs dark matter and baryons from the level-28 initial conditions, with H2 and HD chemistry and adaptive refinement (64 cells per Jeans length).

    Vespa.jl/lib/ZoomLPT/scripts/firststars/run_gas.sh $PWD/ics_l28 $PWD/gas_l28 start
    Vespa.jl/lib/ZoomLPT/scripts/firststars/run_gas.sh $PWD/ics_l28 $PWD/gas_l28 collapse

| phase | range | time | host memory |
|---|---|---|---|
| `start` | z = 200 to nH = 1e3 cm^-3 (z = 21) | about 3 h | 110 GB |
| `collapse` | from the last checkpoint of `start` to nH = 1e7 cm^-3 (z = 20.2) | about 30 h | 190 GB, plus 0.1 TB of disk per checkpoint |

Both need a 48 GB GPU. Times are for one RTX A6000; the one of `collapse` is an estimate from our run of 21 December 2026 (27 h).
That run resolved the Jeans length only in a smaller region around the halo; now it is a sphere of 20 h^-1 kpc (comoving), which gives about 1 % more blocks at the
start of `collapse` and 20 % more time per step.

**Streaming velocity.** Baryons and dark matter start with their own density and velocity fields (`species/species.jls`), so the relative velocity is part of the
initial conditions: 9.08 km/s at z = 200 in this region, about 1.5 times the cosmic rms. It falls as 1/a (column `vbc_kms` of `steps.csv`; 1.04 km/s at z = 22).
The gas is computed in the frame of the mean baryon velocity, which reduces numerical diffusion.
The log prints `v_bc(species)` and `v_bc0` at the start; check them first.

**Control run.** `run_gas.sh <ics> <new directory> start GAS_VBC=0` removes the mean streaming velocity and the mean displacement between baryons and dark matter that it
has caused by z = 200. The fluctuations of the relative velocity stay. `collapse` takes the choice over from `start`.

**Limits.** Do not trust the gas above nH of about 1e8 cm^-3 yet: the time step has a lower limit, and gravity is updated too rarely there.
We are changing the time stepping (each level takes its own step and refines its children at every step). Results near the end of `collapse` can change with it.

**Settings.** Any setting of the driver can follow as `NAME=value`, for example `GAS_NHSTOP=1e5`, `MAXSTEPS=20` or `GAS_JEANS=32`; the first lines of
`lib/GasZoomRun/src/driver.jl` explain them. Exception: the slope limiter (MC) is fixed when the package is compiled; `BAM_LIMITER=minmod` stops with an explanation. The mean ionization and baryon temperature at the start come from CLASS (`lib/GasZoomRun/data/class_thermodynamics.dat`;
another file: `GAS_THERMO`).

## Settings

**MUSIC build.** `music/deps/build_music_linux.sh` expects GSL, HDF5 and libtirpc in `/usr/lib64` (Red Hat type systems); change the paths there for others.

**CLASS tables.** `setup.sh` unpacks them from `music/examples/vespa_p13/class` to `class_tables/`; `make_tables.sh` there recomputes them with CLASS.

Paths can be set with `VESPA_CLASS_DIR`, `VESPA_MUSIC_EXE` (level 25), `P17_MUSIC_EXE` (levels 28 and 29) and `MUSIC_LIB`. `VESPA_MUSIC_NOWAIT=1` skips the wait for other MUSIC jobs of the same user.
