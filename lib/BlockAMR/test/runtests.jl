# BlockAMR test suite.  Run directly against the test project (NOT via Pkg.test):
#   <julia> --project=lib/BlockAMR/test lib/BlockAMR/test/runtests.jl
#
# CPU always runs; a GPU layer lights up when its package loads AND a functional
# device is present — `using CUDA` adds :cuda (NVIDIA), `using Metal` adds :metal
# (Apple).  BACKENDS below picks up whichever registered.
using BlockAMR
using Test

try; @eval using CUDA; catch; end
try; @eval using Metal; catch; end

const BACKENDS = (:cpu,
                  (has_backend(:cuda) ? (:cuda,) : ())...,
                  (has_backend(:metal) ? (:metal,) : ())...)
@info "BlockAMR tests" backends = BACKENDS

@testset "BlockAMR" begin
    include("test_topology.jl")
    include("test_transfer.jl")
    include("test_hydro.jl")
    include("test_regrid.jl")
    include("test_subcycle.jl")
    include("test_levelstep.jl")    # ADR-0009 S10: per-level adaptive time steps
    include("test_fresh_pghost.jl")   # M9: BAM_FRESH_PGHOST
    include("test_ctu.jl")
    include("test_checkpoint.jl")
    include("test_f16.jl")
    include("test_gravity.jl")
    include("test_chem.jl")
    include("test_chem_highdens.jl")  # chem_level!(highdens = ...) vs a direct ChemistryKernels solve (needs ChemistryKernels@high-density)
    include("test_gravsolve.jl")
    include("test_collapse.jl")
    include("test_particles.jl")
    include("test_gas_drag.jl")
    include("test_tiers.jl")
    include("test_gas_outer.jl")
    include("test_gas_species.jl")
    include("test_dynframe.jl")
    include("test_baryon_frame.jl")
    include("test_frame_follow.jl")
    include("test_zoommovie.jl")
    include("test_overlap.jl")      # ADR-0009 S0/S1: instrumentation, host-wait removal, async regrid (bit-identical gates)
    include("test_psort.jl")        # ADR-0009 S2: particles sorted by owner block
    include("test_bsmg.jl")         # ADR-0009 S5: block-sparse masked multigrid vs the dense solver
    include("test_stream.jl")       # ADR-0009 S3/S4: pinned staging executor (:stream) ≡ device mode, residency plan
    include("test_pstream.jl")      # ADR-0009 S7: streamed particles (HybridZoom) ≡ device-resident
    include("test_pbins.jl")        # ADR-0009 S9: hierarchical particle time steps
    include("test_stream_parent.jl")  # ADR-0009 S7: streamed parents, regrid with streamed levels
    include("test_subregrid.jl")      # M20: per-substep growth, resident subcycling tail under a streamed prefix
    include("test_cfl_limit.jl")      # RK2 in 3D: stable only for cfl <= 1/3
    include("test_evolve.jl")         # M21 S1: variable hydro steps (set_evolve!)
    include("test_evolve_dm.jl")      # M21 S3b-1: DM particles on per-level steps (A7, A4(DM), A8; long versions: BAM_EVOLVE_DM=1)
    include("test_evolve_zoom.jl")    # M21 S3b-2a: EvolveLevel gas steps under a root step of the two-fluid zoom (E1-E4; E3 three step sizes: BAM_EZ_FULL=1)
    include("test_evolve_wset.jl")    # M21 S3b-2b: nested DM working set under a root step (F1-F5; long variants: BAM_EW_FULL=1)
    include("test_winstage.jl")      # M14: staged window copies, CPU emulation of the staging hooks (keep after the stream tests)
    include("test_topdep64.jl")     # P18: Float64-accumulated top-grid deposit (TOPDEP64)
    include("test_gamma_eff.jl")    # per-cell effective gamma(x_H2, T): chemistry-consistent Γ₁, two-gamma Sod vs exact, conservation, CPU == CUDA
    include("test_slim.jl")         # slim pools: shared O twins / chem scratch / pool trimming ≡ private pools (RK2 parent-first)
    include("test_leaf_select.jl")  # device-side ordered leaf-cell selection ≡ host loops (snapshot writer)
    include("test_pstream_grid.jl")   # ADR-0009 S8: streamed particles + streamed grid levels
    include("test_depint.jl")       # BAM_DEPINT: Int64 fixed-point deposits, bit-reproducible
    include("test_deepgeom.jl")     # W-geometry: exact block geometry to level 30, prolongation/restriction/C-F hydro ≡ shallow, Float32 φ force error per level
    include("test_plmax.jl")        # BAM_PLMAX: configurable particle depth, Int128 keys, double-float fine levels
    include("test_nrefp.jl")        # GAS_NREFP: DM threshold in real tier-0 particles per cell (dm_pmass)
    get(ENV, "BAM_LAYOUT_S1", "0") == "1" && (include("test_layout_s0.jl"); include("test_layout_s1.jl"); ls_testsets_S1(:cpu); ls_testsets_S1_regrid(:cpu))   # layout-a stage S1 (slow; see test_layout_s1.jl)
    get(ENV, "BAM_LAYOUT_S0", "0") == "1" && (include("test_layout_s0.jl"); ls_testsets_A(:cpu); ls_testsets_B(:cpu); ls_testsets_C(:cpu); ls_testsets_D(:cpu); ls_testsets_E(:cpu))   # layout-a stage S0 (slow; see test_layout_s0.jl)
end
