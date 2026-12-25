"""
    BlockAMR

Lean block-based adaptive mesh refinement for the Vespa patch-grid stack —
fully KernelAbstractions-driven (one source, CPU + CUDA), built for extreme
dynamic range (60+ levels) gravitational collapse at GPU speed.

Design contract:

  * **Exact integer topology.** A block is B³ active cells (+2 ghosts/side) whose
    position is defined ONLY by an integer offset inside its parent block; global
    origins are `UInt128` triples in level-`l` cell units (exact far beyond 60
    levels), `dx_l = box/(nbase·2^l)` is always derived. No float grid coordinates
    exist anywhere in the topology; kernels see only `Int32` tables built at regrid.

  * **One global λ = dt/dx.** Strict 2:1 binary subcycling (the finest level's CFL
    sets dt; every coarser level takes dt×2 per level) makes `dt_l/dx_l` the SAME
    fraction on every level: fluxes are computed length-unit-free and the
    conservative update multiplies by the single f32 scalar λ.

  * **Per-level fused launches.** All blocks of a level advance in ONE kernel
    launch (workgroup = tile, group id decodes (slot, tile)); ghost fill,
    prolongation, restriction and reflux are batched rectangle-job kernels driven
    by precomputed `Int32` tables. Throughput comes from batching, not per-block
    dispatch.

  * **f16 storage, f32 compute, per-block power-of-two scales.** Physical
    variables are stored `Float16` scaled per block per class (`Dsc`, `Ssc`,
    `Esc`), `stored = phys / 2^e` with max|stored| windowed into [1,2); power-of-two
    scales make every rescale bit-exact. Species are UInt16 log₂ mass fractions
    (`ChemistryKernels` codec, absolute range — no scales needed).

  * **Backend by name.** `backend(:cpu)` always works; `backend(:cuda)` after
    `using CUDA` (extension). Allocation via `device_zeros`/`to_device`/`to_host`.

Overlap and out-of-core (ADR-0009, `docs/adr/0009-blockamr-overlap-out-of-core.md`, "How to use"):

  * **No host waits inside a step, concurrent regrid** (`set_overlap!`, `BAM_OVERLAP`): device-resident reductions read one step late,
    asynchronous regrid table builds on CPU threads (run with `julia -t 16`), in-place compaction registries.
  * **Block-sparse multigrid** (`set_mgsolver!(:sparse)`, the default) for the level solves.
  * **Memory modes**: `set_memory_mode!(:device | :stream | :managed)`.  `:stream` keeps the streamed leaf level's pools in pinned host
    memory (NUMA-bind the run to the GPU's node: `numactl --cpunodebind=6 --preferred=6`) and pipelines H2D / compute / D2H through K slot
    sets; plan it with `stream_autotune(hier; budget)` (cost model `stream_predict`), apply with `stream_apply!`, inspect with `memory_report`.
  * **Particles**: `enable_psort!(hz)` / `psort_particles!(hier, parts)` sort the SoA by owner block (a streamed chunk's particles are one
    range); `compact_roundtrip!` is the 12 B/particle format (opt-in, study only); `zoommovie_async!(w)` moves the movie tap's readbacks and
    compression off the step.
  * Diagnostics: `enable_timers!`/`timer_report`, `enable_instrumentation!`, `profile_device`, `BAM_RGPROF=1`.
"""
module BlockAMR

using KernelAbstractions
const KA = KernelAbstractions
using Printf: @printf
import ChemistryKernels

export backend, has_backend, device_zeros, to_device, to_host
export BlockMeta, Level, AMRHierarchy
export add_block!, remove_block!, init_base_level!, overlapping_blocks, check_nesting
export build_sibling_jobs, build_prolong_jobs, build_restrict_jobs, build_restrict_jobs_range, RectJobTable
export fill_ghosts!, restrict_level!, blockview
export stage_level!, max_signal, max_accel, hierarchy_rk2_step!, compute_dt, total_conserved
export ctu_level!
export build_level_tables!, build_cf_register!, capture_cf!, reflux_apply!
export BlockRefinementPolicy, regrid!, compact_level!
export set_nrefp_region!, clear_nrefp_region!, nrefp_region, set_jeans_region!, clear_jeans_region!, jeans_region, in_jeans_region, tier0_envelope, restore_checkpoint!, set_gas_jeans_confine!, update_jeans_region!, gas_jeans_envelope, set_gas_jeans_override!, clear_gas_jeans_override!, gas_jeans_override, JEANS_REGION_AT_REGRID, PSS_RELINK, PSS_STALE_LEVELS, reset_pss_relink!, gas_restart_state, restore_gas_restart_state!
export gaszoom_evolve_step!, root_step_limits, rootstep_select, rootstep_dtneed_level0, rootstep_cadence_dlna, rootstep_ff_coef, stream_plan_residency, wset_stats, evolve_root!, add_dm_level0!, dm_momentum, dm_parts_at, MGREC, max_rho, LIMITER_NAME, evolve_census, set_evolve!, clear_evolve!, evolve_rebuild!, reset_evolve_regrid_stats!, set_levelstep!, clear_levelstep!, advance_hierarchy_levelstep!, levelstep_census, levelstep_root_λ
export advance_hierarchy!, advance_level_w!, compute_lambda!, capture_fine!, capture_coarse!
export update_scales!, encode_from_host!
export grav_kick_level!, sync_block_geometry!, block_geometry, block_geometry_exact
export enable_timers!, reset_timers!, timer_report
export enable_instrumentation!, reset_instrumentation!, instrumentation, instrumentation_delta, instrumentation_report, profile_device
export chem_level!
export solve_gravity_level!, solve_gravity_level_mg!, solve_gravity_level_mg2!, set_mgsolver!, mgsolver, phi_from_global!, grav_kick_level_pool!
export deposit_particles_level!, dm_from_parent!, gather_accel_particles!, particles_kick!, particles_drift!, build_block_lookup!, particle_levels!
export set_particle_tile!, particle_tile, ptile_ranges
export global_from_level0!, compton_drag!, drag_snapshot!, drag_exponential!
export save_checkpoint, load_checkpoint
# opt-in hybrid zoom (ADR-0008 P3)
export zoom_spec, isolated_topgrid, isolated_solve!, IsolatedTopgrid, ExternalField, ZoomHole, ShellData, ZoomSpec, HybridZoom
export add_external_potential!, set_external_coefficients!, add_hole_potential!, add_hole_density!, deposit_shell!, deposit_shell_mom!, shell_pos_weights, deposit_topgrid!
export leaf_cells_in_box, leaf_cell_densest
export set_tiers!, clear_tiers!, get_tiers, tier_contamination, tier_refined_overlap, set_lattice_hole!, clear_lattice_hole!, set_tier_refinement!, tier_regrid!, set_conf_mark!, ext_footprint_check, refined_union_radius, tier_refine_violations
export set_periodic_dipole!, set_dynamic_frame!, dynamic_frame_state, set_baryon_frame!, baryon_frame_state, set_frame_accel!, set_frame_boost!, set_gas_taper!, gather_topgrid_fd4!, hybrid_compute_accel!, hybrid_step!, hybrid_run!, hybrid_positions, hybrid_momenta, hybrid_positions_rel, hybrid_momenta_rel
export GasCosmo, GasOutside, GasZoom, GasGravity, gas_units, gas_code_velocity, gas_kms, gas_drag_rate, gas_drag_over_H, gas_hubble_s, gas_dadtau,
       gas_e_of_T, gas_T_of_e, match_chem_cosmology, set_gas_bc!, clear_gas_bc!, set_level0_gas!, set_level_gas!, set_species_gas!, level0_field, outside_chem_step!, gas_xe,
       attach_gas!, detach_gas!, set_gas_reset!, set_gas_pinned!, gas_reset_outer!, gas_reset_field!, set_gas_outer_lpt!, gas_outer_lpt_fields!, hole_weight, gaszoom_step!, gaszoom_run!, gas_timestep, gas_uniform_kick!, gas_gravity_kick!, install_bc!
export ZoomMovie, zoommovie_tap!, zoommovie_refresh!, zoommovie_dm!, zoommovie_layers, zoommovie_composite, zoommovie_dump, set_zoommovie_units!
export zoommovie_hybrid_attach!, zoommovie_hybrid_detach!, zoommovie_hybrid_tap!, HYBRIDMOVIE
export compact_pack, compact_unpack!, compact_roundtrip!, compact_bytes_per_particle
export psort_particles!, enable_psort!, disable_psort!, psort!, psort_state
export zoommovie_async!, ZoomMovieWriter, zoommovie_mark!, zoommovie_keyframe!, zoommovie_sync!, zoommovie_regrid!, zoommovie_read_index, zoommovie_replay, zoommovie_stream_error
export memory_mode, set_memory_mode!, memory_report, stream_inventory, slim_pools!, shrink_pools!, set_gamma_eff!, clear_gamma_eff!, set_gamma_eff_units!
export stream_predict, stream_predict_counts, stream_set_measured!, stream_autotune, calibrate_stream!, STREAM_CAL
export stream_level!, stream_unconfigure!, stream_plan, stream_apply!, stream_sync!, stream_field, stream_debug!,
       stream_stats, stream_reset_stats!, stream_profile_report, is_streamed, stream_map!, defer_pools, defer_level!, set_stream_born!, clear_stream_born!, set_subcycle_lmin!, GROWSTATS, GROWSTATS_L, reset_growstats!, GROWDIAG, set_time_bins!, clear_time_bins!
export set_particle_bins!, clear_particle_bins!, particle_bins, particle_bins_report
export enable_particle_stream!, is_particle_streamed, particle_grid_stats, particle_stream_stats, particle_stream_tag_stats, particle_stream_reset_stats!, hz_nparticles
export live_memory_report
export set_overlap!, set_overlap_managed!, overlap_mode, hybrid_check!, invalidate_mass_cache!
export prefetch_level!, advise_level_host!, advise_all_host!, evict_level!, evict_gas_pools!,
       prefetch_grav!, evict_grav!, set_stream_grav!

# ── backend registry (house pattern — PoissonKernels/ChemistryKernels) ────────
const _BACKENDS = Dict{Symbol,Any}(:cpu => CPU())

# Backends on which the tiled single-pass CTU kernel (`_ctu_step_k!`, ~42 KB
# threadgroup memory at NS=2) is the validated default.  A GPU extension adds
# its symbol here ONLY after confirming the launch fits the device's shared-
# memory limit (CUDA: yes; Metal: pending threadgroup-size validation on the
# target Apple GPU — until then the per-cell CTU oracle runs, correct but
# slower, and `ctu_level!(...; tiled=true)` force-enables tiling for testing).
const _TILING = Set{Symbol}()

"Register a KernelAbstractions backend under `name` (used by the GPU extensions)."
register_backend!(name::Symbol, be) = (_BACKENDS[name] = be)

"Mark backend `name` as validated for the tiled CTU kernel (see `_TILING`)."
enable_tiling!(name::Symbol) = (push!(_TILING, name); name)

"True when backend `name` is available (`:cuda` needs `using CUDA` first)."
has_backend(name::Symbol) = haskey(_BACKENDS, name)

"""
    backend(name::Symbol = :cpu)

The KernelAbstractions backend registered under `name`. `:cpu` is always
available; `:cuda` requires `using CUDA` to have loaded `BlockAMRCUDAExt`.
"""
function backend(name::Symbol = :cpu)
    return get(_BACKENDS, name) do
        error("BlockAMR backend :$name is not available. " *
              (name === :cuda ? "Run `using CUDA` first (NVIDIA only)." :
               "Known backends: $(collect(keys(_BACKENDS)))."))
    end
end

# ── memory backing mode (out-of-core Phase 0) ─────────────────────────────────
# `:device`  — pools in ordinary GPU memory (default; the fully-resident path).
# `:managed` — pools in CUDA Unified memory: the driver pages block data over
#              PCIe on demand, so the host's RAM backs a working set far larger
#              than the GPU. Set before building a hierarchy; the CUDA extension
#              reads it in `device_zeros`. No effect on the CPU backend.
const _MEMMODE = Ref(:device)
memory_mode() = _MEMMODE[]
"CUDA ext adds the () method: kill CUDA.jl's per-launch UM prefetch (see the ext docstring)."
disable_kernel_prefetch!(args...) = nothing   # varargs fallback — ext () method specializes, no overwrite
set_memory_mode!(m::Symbol) =
    (m in (:device, :managed, :stream) || error("memory mode must be :device, :managed or :stream");
     _MEMMODE[] = m)

# Migration hints for unified pools — no-ops unless a GPU extension overrides
# them (CPU arrays and plain device arrays ignore them).  `advise_host!` marks a
# cold pool as host-preferred + device-accessible (paged in on touch);
# `prefetch_device!` pulls a hot pool to the GPU up front; `prefetch_host!`
# pushes a cold pool BACK to host RAM now (explicit eviction — the out-of-core
# "move level off the device" primitive, deterministic vs driver paging).
advise_host!(a) = a
prefetch_device!(a) = a
prefetch_host!(a) = a

# Per-level gravity streaming (prefetch/evict around each level's solve+gather).
# On drivers where cuMemPrefetchAsync-to-host is a no-op, the explicit eviction does
# nothing and the bulk per-level prefetch is pure overhead (~4× the gravity time) —
# `advise`-pressure paging under `gravity_only` keeps the device bounded anyway.  So
# this is OFF by default; turn on only where explicit prefetch measurably helps.
const _STREAM_GRAV = Ref(false)
set_stream_grav!(b::Bool) = (_STREAM_GRAV[] = b)
stream_grav() = _STREAM_GRAV[]

"A zero-filled array of element type `T` and shape `dims` on backend `be`."
device_zeros(::CPU, ::Type{T}, dims::Dims) where {T} = zeros(T, dims)

"Copy host array `a` onto backend `be`, converting to element type `T`."
function to_device(be, a::AbstractArray, ::Type{T} = eltype(a)) where {T}
    d = device_zeros(be, T, size(a))
    _h2d!(d, length(a) * sizeof(T))
    copyto!(d, convert(Array{T}, a))
    return d
end

"`to_host(a)` — a plain host `Array` copy of a device array; synchronizes first."
function to_host(a::AbstractArray)
    _hwa!(:to_host, a, length(a) * sizeof(eltype(a)))
    KA.synchronize(KA.get_backend(a))
    return Array(a)
end

include("instrument.jl")   # ADR-0009 S0: opt-in host-wait / transfer counters (+ profile_device, CUDA ext)
include("topology.jl")     # exact-integer origins, wrapped intervals, BlockMeta
include("pool.jl")         # Level block pool, slot alloc/free/grow, AMRHierarchy
include("tables.jl")       # RectJobTable + sibling/prolong/restrict builders
include("transfer.jl")     # batched copy/prolong/restrict kernels + fill_ghosts!
include("kernels.jl")      # fused batched SSP-RK2 PLM+HLLC dual-energy hydro
include("kernels_ctu.jl")  # tiled single-pass CTU (GPU) + per-cell oracle
include("reflux.jl")       # C/F face registry + recompute capture/apply
include("stepping.jl")     # hierarchy integrator + conservation diagnostics
include("scales.jl")       # per-block power-of-two f32 scale maintenance (f16)
include("overlap.jl")      # ADR-0009 S1: overlap switches, pinned lagged reads, device-resident reductions
include("regrid.jl")       # dynamic refinement: flag → cluster → rebuild
include("evolve_regrid.jl") # M21 S2: per-level subtree rebuild (evolve_rebuild!)
include("regrid_async.jl") # ADR-0009 S1: regrid host table builds on CPU threads
include("gravity.jl")      # KDK half-kicks from the topgrid potential
include("phi_offset.jl")   # M3a: per-level Float64 φ offset (Float32 force accuracy on deep nests)
include("evolve_grav.jl")   # M21 S3a: gas self-gravity on per-level steps (set_evolve!(; grav))
include("gravity_bsmg.jl") # ADR-0009 S5: block-sparse masked multigrid (the default level-MG solver)
include("chem.jl")         # fast analytic H+H2 chemistry over block batches
include("gamma_eff.jl")    # per-cell effective gamma(x_H2, T) for the RK2 hydro (opt-in)
include("particles.jl")    # DM particles: per-level deposit + finest-level accel gather
include("evolve_dm.jl")    # M21 S3b-1: DM particles on per-level steps (ownership, predicted deposit, exact factors)
include("checkpoint.jl")   # root-boundary save/restore (topology+fields+scales+phi)
include("isolated_topgrid.jl") # OPT-IN (ADR-0008 P3): isolated Hockney topgrid solve
include("zoom_external.jl")    # OPT-IN: Φ_ext, taper hole, zone-S shell, FD4 gather
include("zoom_hybrid.jl")      # OPT-IN: DM-only hybrid-zoom driver (frame + KDK)
include("zoom_tiers.jl")       # OPT-IN (ADR-0008 P9): particle tiers (refinement restriction, cube-averaged softening, contamination diagnostics)
include("particle_sort.jl")    # ADR-0009 S2: particles sorted by owner block (Morton pre-order), ranges per chunk
include("particle_compact.jl") # ADR-0009 S2: compact particle format (16-bit block offsets + f16 velocities), opt-in
include("zoommovie.jl")      # OPT-IN: space-time zoom-movie projection layers (per-level additive E/S images, gas moments + NGP DM)
include("zoommovie_writer.jl") # OPT-IN: zoom-movie stream (format v0) for the browser player
include("leaf_select.jl")      # device-side ordered leaf-cell selection (snapshot writers)
include("zoom_gas.jl")         # OPT-IN (ADR-0008 P7c): two-fluid gas driver (radiation-aware cosmology, target drag, inflow BCs)
include("evolve_zoom.jl")      # OPT-IN (M21 S3b-2a): EvolveLevel gas steps under a root step of the two-fluid zoom (gaszoom_evolve_step!)
include("evolve_wset.jl")      # OPT-IN (M21 S3b-2b): nested DM working set of a root step (gaszoom_evolve_step!(...; wset = true))
include("stream_layout.jl")    # layout (a) S1: segmented slot-stable host layout (BAM_STREAM_SEG=1)
include("stream.jl")           # ADR-0009 S3/S4: pinned staging executor (memory mode :stream) + residency policy
include("stream_incr.jl")       # layout (a) S2: incremental per-chunk tables of a segmented streamed level
include("stream_hostmeta.jl")  # W7: per-streamed-block metadata (chunk tables, face buffers) in pinned host memory
include("stream_model.jl")     # ADR-0009 S6: cost model, predicted-vs-measured line, auto-tuner
include("stream_parent.jl")    # ADR-0009 S7: streamed parent levels (parent windows, restriction/reflux into a streamed parent)
include("stream_regrid.jl")    # ADR-0009 S7: regrid with streamed levels (chunk-wise flags, re-stream with migrated pools)
include("stream_inventory.jl")  # M8: host/device byte inventory of the streamed machinery
include("particle_stream.jl")  # ADR-0009 S7: particles as a streamed class (pinned host SoA, O(tile) device residency)
include("particle_diag.jl")    # l29: in-pass exact reductions (envelope / core state) on the streamed passes
include("particle_lean.jl")    # l29-run: lean streamed store (virtual mass classes, predicate static selections)
include("particle_bins.jl")    # ADR-0009 S9: hierarchical (block) particle time steps
include("levelstep_census.jl") # ADR-0009 S10: per-level time-step census (measurement)
include("evolve_census.jl")   # M21 S0: per-level required dt from each limit separately (measurement)
include("particle_stream_grid.jl") # ADR-0009 S8: streamed particles + streamed grid levels (host bucket sort, chunk ranges, overflow)
include("memaudit.jl")         # opt-in device-memory inventory of a live object graph
include("memory_report.jl")    # per-root-step memory report from the live structures (GAS_MEMREPORT)
include("precompile_fixture.jl")   # B3: synthetic CPU HybridZoom fixture (also tools/snoop_cpu.jl)
include("precompile_workload.jl")  # B3: PrecompileTools workload (CPU: host-side driver stack into the pkgimage; no ENV read, no GPU)

# (P18: TOPDEP64 / TOPDEP64_CHUNK are re-read here — a `const Ref(get(ENV, …))` initializer runs at precompile time and ignored the run's env)
__init__() = (_PHI_OFFSET[] = -1; LEAN[] = get(ENV, "BAM_PLEAN", "1") != "0"; FUSE_STATIC[] = get(ENV, "P20_FUSE_STATIC", "1") != "0"; ASTORE_SKIP[] = get(ENV, "P20_ASTORE_SKIP", "1") != "0"; RGSKIP[] = get(ENV, "P20_REGRID_SKIP", "1") != "0"; _ST_SHARE[] = get(ENV, "BAM_STREAM_SHARE", "0") == "1"; _overlap_from_env!(); _mgsolver_from_env!(); TOPDEP64[] = get(ENV, "BAM_TOPDEP64", "1") == "1"; SLIM_POOLS[] = get(ENV, "BAM_SLIM", "0") == "1"; DEEP_GAS_TERM[] = get(ENV, "BAM_DEEP_GAS_TERM", "0") == "1"; SLIM_PARTS[] = parse(Int, get(ENV, "BAM_SLIM_PARTS", "31"));
              DEPRUN[] = parse(Int, get(ENV, "BAM_DEPRUN", "32")); TOPDEP64_CHUNK[] = parse(Int, get(ENV, "BAM_TOPDEP64_CHUNK", string(1 << 20))); nothing)

end # module BlockAMR
