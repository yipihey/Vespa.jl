# Dark-matter-only zoom from GitHub alone

Everything here is made from public repositories. No files from our machine are needed.

    mkdir firststars && cd firststars
    git clone --branch nj-evolve https://github.com/yipihey/Vespa.jl.git       # keep the name Vespa.jl
    Vespa.jl/lib/ZoomLPT/scripts/firststars/setup.sh                           # clones the other repositories here, builds MUSIC, unpacks the CLASS tables
    Vespa.jl/lib/ZoomLPT/scripts/firststars/run_l25.sh $PWD/run_l25

`run_l25.sh` makes the initial conditions of the P16 target (1.07e6 M☉, z = 200) with MUSIC2, prepares the zoom, and runs it to z = 15.5.
The stages `music` (CPU), `prep` (GPU) and `run` (GPU) can be called one by one: `run_l25.sh <dir> music`.
Run one MUSIC at a time. The GPU stages stop with "GPU busy" if another process uses the card.

**Compare** `run_l25/runB/crossing.txt` with run B in `docs/zoomlpt/reports/P16_level26_minregion.md`:
1e6 M☉ is reached at step 386, z = 15.70, with N200 = 67914.

**These are not the initial conditions of `music/examples/vespa_p13`.** Same box, phases, cosmology and target, but this older path
normalises with sigma_8, uses `ZeroRadiation = yes` and `dc_fix = yes`, and takes only the density from MUSIC; Vespa computes the displacements.

**CLASS tables.** `setup.sh` unpacks them from `music/examples/vespa_p13/class` to `class_tables/`; `make_tables.sh` there recomputes them with CLASS.

Paths can be set with `VESPA_CLASS_DIR`, `VESPA_MUSIC_EXE` and `MUSIC_LIB`. `VESPA_MUSIC_NOWAIT=1` skips the wait for other MUSIC jobs of the same user.
