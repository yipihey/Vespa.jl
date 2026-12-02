"""
    ZoomLPT

"Exact inside, LPT outside" cosmological zooms (ADR-0007): the dark matter in one
Lagrangian region is evolved with N-body; the near outside enters as an LPT-placed
density on the region's isolated mesh, the far outside as a tabulated interior
multipole expansion a_lm(D) of its potential.

Potential convention everywhere in this package: the *reduced* comoving potential
Φ̂ with ∇²Φ̂ = δ, lengths in comoving h⁻¹Mpc. The physical comoving potential is
φ = (3/2) Ω_m H0² a⁻¹ Φ̂.

Work packages (one file group each, see docs/adr/0007-zoom-lpt-outside.md):
- multipoles.jl, timetable.jl, ball.jl, schema.jl — WP-A (T0 math + storage)
- pm.jl                                            — WP-B (reference PM: isolated + periodic)
- musicfields.jl                                   — WP-C (MUSIC2/PANPHASIA field extraction)
- generator.jl                                     — WP-D (zone split, LPT elements, a_lm(D) table)
- zoom.jl                                          — WP-E (zoom driver, oracle control)
"""
module ZoomLPT

using LinearAlgebra, Printf, Random, Statistics
using FFTW, HDF5, SHA

"IC-fast 4: bytes page-locked outside StreamFFT's pools (the streamed table's host chunks); read by the prepare17 memory sampler"
const PINNED_EXTRA = Ref(0.0)

# WP-A
include("multipoles.jl")
include("timetable.jl")
include("ball.jl")
include("schema.jl")
# WP-B
include("pm.jl")
# P7a (ADR-0008): radiation-aware background and scale-dependent linear growth (CLASS tables)
include("lincosmo.jl")
# WP-C
include("musicfields.jl")
# WP-D (table generator; nLPT via the DiscoDJNative package extension)
include("generator.jl")
# P1c/P1d (ADR-0008): nested displacement solver (psi1, psi2, T per level from MUSIC delta) and its nested_sources provider
include("deepdisp.jl")
# P13a (ADR-0008): LPT peak-patch target finder (GPU kernels in the CUDA extension)
include("peakpatch.jl")
# P7b (ADR-0008): two-fluid deep ICs with location-dependent baryon-CDM streaming
include("twofluid.jl")
include("species.jl")
# P5 (ADR-0008): end-to-end deep-zoom driver core
include("deepzoom.jl")
include("tiermask.jl")          # ic-l29: mask-shaped fine tiers
include("levelstream.jl")        # ic-l29 Task B: level-streamed disk-backed sources + ICs writer
include("deepzoom_ics2.jl")      # deepzoom-ics/2: compact particle format, streamed writer, lean readers
include("icplan.jl")
# WP-E (zoom driver, oracle control, T1)
include("zoom.jl")
# P10 (ADR-0008): GPU periodic parent PM, in-core or chunked from pinned host memory
include("pm_stream.jl")
# FFTW.jl#236: pinned spawn callback (also installed globally by ~/.julia/config/startup.jl)
include("fftw_safe.jl")
__init__() = (install_fftw_safe_callback(); nothing)

end # module
