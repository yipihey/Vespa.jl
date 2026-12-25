# regrid.jl — dynamic refinement: device flagging → tile cascade → rebuild.
#
# Flow (Enzo-style rebuild, coarse→fine, flags first) — ALL per-cell flag work
# stays on the device as dense per-block UInt8 arrays; the host only ever sees
# per-block quantities (counts, 8 octant bits, footprint tiles).  The previous
# Set{NTuple{3,Int128}}-of-cells pipeline hashed every flagged cell ×125 during
# dilation and stalled 256³ deep runs for minutes per regrid.
#
#   1. per-level criterion flags on device (one fused kernel, per-block counts);
#   2. tile CASCADE fine→coarse (host, O(#blocks)): T[lf] = forced level-lf
#      child footprints = footprints of level-lf blocks holding ≥1 criterion
#      flag ∪ tiles touched by the projection boxes of T[lf+1] — so surviving
#      deep structure stays nested (a box is footprint+rim, [t−R, t+Bh+R));
#   3. criterion flags ghost-exchanged (sibling tables wrap periodically) and
#      dilated ±nbuf on device, then reduced to 8 octant-any bits per block;
#   4. `want` per child level: octant bits name (parent, octant) directly —
#      parents revalidated by origin AFTER coarser rebuilds (persistence keeps
#      surviving slots; vanished parents drop their flags, exactly the old
#      owner-at-rebuild-time semantics) — plus the T[lc] tiles expanded through
#      their (nbuf-grown) boxes onto the parent lattice, again by origin, which
#      correctly reaches parents CREATED earlier in this same pass;
#   5. new blocks fill by conservative interior prolongation from the parent;
#      vanished blocks are simply freed (their information already lives in the
#      parent through the per-step restriction);
#   6. Morton slot compaction of churned levels; every affected level's
#      data-motion tables + C/F registers are rebuilt.
#
# Criterion: overdensity threshold on D (×lfac per level).  The policy carries
# plain numbers (device-evaluable), not closures.

# One-time warnings when the nesting-safe zoom margin has eaten the effective
# radius below a block (refinement geometrically impossible at that level — a
# SILENT collapse-killer otherwise; cost hours on the BB collapse).  Keyed by
# level so a long run warns once per depth, not every regrid.
const _ZOOM_WARNED = Set{Int}()
# level-birth registry (root step at which each level last became nonempty) —
# drives the newlev_delay cascade rate-limit; per-process (fresh each run)
const _LEV_BORN = Dict{Int,Int}()

"""
    BlockRefinementPolicy(; dthresh, nbuf = 2, every = 4, lmax = 1)

Refine level-l cells where `D > dthresh` (plus fine-structure projection), with
`nbuf` cells of dilation, regridding every `every` hierarchy steps, refining no
deeper than `lmax`.
"""
Base.@kwdef struct BlockRefinementPolicy
    dthresh :: Float64
    nbuf    :: Int = 2
    every   :: Int = 4
    lmax    :: Int = 1
    lfac    :: Float64 = 1.0   # threshold scales ×lfac per level (Enzo-style
                               # Lagrangian refinement: lfac=8 ⇒ ~constant
                               # cell mass triggers; 1.0 = flat threshold)
    # zoom: for levels ≥ zoom_lmin, keep only blocks whose center lies within
    # zoom_r (box units, periodic) of zoom_center — targeted deep refinement
    # of one object without paying box-wide breadth at every level.
    zoom_center :: NTuple{3,Float64} = (0.0, 0.0, 0.0)
    zoom_r      :: Float64 = 0.0     # 0 = zoom disabled
    zoom_lmin   :: Int = 3
    # SECOND, TIGHTER sphere (Enzo nested MustRefineRegion): for levels ≥ zoom_lmin2,
    # ALSO require the block center within zoom_r2 of zoom_center — confines DEEP
    # refinement strictly inside the IC high-res region while the (broader) primary
    # sphere handles the coarse levels whose block+ghost margin exceeds that region.
    zoom_r2     :: Float64 = 0.0     # 0 = second sphere disabled
    zoom_lmin2  :: Int = 999
    # dm_criterion: refine on the TOTAL matter density (gas + CIC-deposited DM)
    # instead of gas alone, so DM-dominated minihalos refine on their own
    # overdensity.  The DM path uses a QUASI-LAGRANGIAN per-level threshold
    # (×RefineBy^ndim=8 per level, NOT `lfac`): `dthresh` is the particle-per-
    # base-cell count that triggers (RAMSES m_refine, ~8), robust to CIC shot
    # noise at depth.  Needs `parts` + `mass_code` passed to regrid!.
    dm_criterion :: Bool = false
    # weight of the GAS density in the total-matter density that the DM criterion tests (1 = the historical gas + CIC-DM sum).  0 = DM/tier-only refinement: a two-fluid zoom
    # then refines its hierarchy exactly like the DM-only run (gas follows; the Jeans criterion adds levels where the gas needs them).
    dm_gas_weight :: Float64 = 1.0
    # ADDITIVE gas+DM mode (dm_thresh > 0 with dm_criterion=true): the GAS
    # criterion `D > dthresh·lfac^l` stays active AND the DM criterion flags on
    # total matter > dm_thresh·8^l (dm_thresh = particles per base cell, the
    # RAMSES m_refine / Enzo per-level-adjusted overdensity).  dm_thresh = 0
    # keeps the historical REPLACE semantics (dthresh is the DM threshold, gas
    # term off) for compatibility.
    dm_thresh :: Float64 = 0.0
    # ZOOM STATIC MESH (Enzo MustRefineParticles / RAMSES mass_cut_refine):
    # for levels l < must_refine_lmax, flag cells by PRESENCE of the (fine, zoom-
    # region) particles — density > must_refine_thr·(mean) — NOT by overdensity.
    # This keeps the whole IC/zoom region refined to must_refine_lmax (the IC
    # finest level), following the particles as they collapse and NEVER de-
    # refining where they are.  Adaptive `dthresh·8^l` refinement then applies
    # only at l ≥ must_refine_lmax (in the finest box).  0 = disabled (all-adaptive).
    must_refine_lmax :: Int = 0
    must_refine_thr  :: Float64 = 0.5     # fraction of mean fine-region density
    # JEANS REFINEMENT (Truelove): resolve the local Jeans length by ≥ jeans_ncells
    # cells — flag cell if λ_J < jeans_ncells·dx_l.  In the code's super-comoving
    # units (∇²φ = 1.5Ωm·a·δ ⇒ G_sc = 3Ωm·a/8π), c_s² = γ(γ-1)·Ge·Esc/ρ gives
    # λ_J² = [8π²γ(γ-1)/(3Ωm a)]·Ge·Esc/ρ².  The a-dependent coefficient is passed
    # to regrid! each step as `jeans_coef` (the driver knows a); this holds only the
    # cell target.  OR'd with the density/DM criterion, so halos still form on
    # overdensity while cooling cores go deep on Jeans.  0 = disabled.
    jeans_ncells :: Float64 = 0.0
    # COLD-T Jeans density floor (code gas density): the fixed-T insurance term
    # applies only above this (the live-T term uses jeans_rho_floor).  Keep it
    # at the runaway threshold (~1e4× gas mean) so the virialization era stays
    # on live-T + ladders (fs14 lesson).
    jeans_rho_floor2 :: Float64 = 0.0
    # Jeans DENSITY FLOOR (gas code density): apply the Jeans test ONLY where
    # ρ_gas > jeans_rho_floor.  In super-comoving units the smooth high-z IGM is
    # itself Jeans-"under-resolved" at 256 cells (cold gas, small c_s in these
    # units), so an ungated Jeans criterion refines the whole box.  Gating by
    # overdensity confines deep Jeans refinement to the COLLAPSING core (a cooling
    # halo), the physical target.  0 = no floor.
    jeans_rho_floor :: Float64 = 0.0
    # cascade rate-limit: a NEW level may only form once its parent has evolved
    # ≥ newlev_delay ROOT steps since the parent's own creation.  Prolonged
    # (formerly PC, now limited-linear) fill data must relax under the hydro
    # before being refined again — at high Jeans resolution the cascade
    # otherwise nests un-evolved prolongation of coarse data level after level
    # (the N_J=256 constant-patch pathology).  0 = off.
    newlev_delay :: Int = 0
    # SUPER-/SUB-LAGRANGIAN DM refinement (Enzo MinimumMassForRefinementLevelExponent): the DM / total-matter mass-per-cell threshold at level l > l0 = must_refine_lmax is
    # dthresh·RefineBy^(e·(l-l0)) = dthresh·2^(e (l-l0)) in cell MASS, i.e. dthresh·8^l · 2^(e (l-l0)) in the (level-mean-relative) density the kernel tests.  e < 0: less mass per cell at deeper
    # levels (super-Lagrangian, the halo refines further than the Lagrangian rule).  0 = the constant-cell-mass rule, bit-identical to the pre-exponent code.
    mass_exponent :: Float64 = 0.0
    # LAGRANGIAN CONFINEMENT of the DM / total-matter criterion (Enzo MustRefineParticles-style spatial REGION, not a physics gate): at levels l >= conf_lmin (and l >= must_refine_lmax) the DM deposit that
    # the criterion tests contains ONLY the marked particles (regrid! kwargs `conf_parts`, `conf_mass` = mass x 0/1 mark), so DM refinement can occur only in the Eulerian image of the marked
    # Lagrangian region (the flag dilation `nbuf` then adds the margin).  The gas Jeans / floor terms are untouched.  typemax = off: bit-identical to the unconfined code.
    conf_lmin :: Int = typemax(Int)
    # CAP of the DM / total-matter per-level threshold multiplier (`dm_mass_factor`): the threshold in tier-0 particle masses per cell is min(NREFCAP, NREF·2^(e (l-l0))) at l >= l0, i.e. the factor is capped at
    # NREFCAP/NREF.  Inf = no cap, bit-identical to the uncapped code (driver: GAS_NREFCAP).
    dm_factor_cap :: Float64 = Inf
    # GAS_NREFP: DM / total-matter threshold as a mass per cell in REAL tier-0 particles: cell MASS threshold = dm_pmass (level-0-cell mass units), i.e. density threshold dm_pmass·8^l at every level
    # where the DM term is evaluated (mass_exponent / cap not applied).  0 = off, bit-identical (the dthresh·8^l·dm_mass_factor rule).
    dm_pmass :: Float64 = 0.0
    # GAS_NREFP_REGION: HALO-LOCAL NREFP.  Same units as `dm_pmass` (cell mass in level-0-cell masses, density threshold dm_pmass_in·8^l), but applied only inside the sphere set by
    # `set_nrefp_region!(hier; center, radius, buffer)` (per block, smooth log-interpolated ramp over `buffer`); everywhere else the dthresh·8^l·dm_mass_factor rule is untouched.
    # Inside, the threshold is min(NREFP rule, outside rule), so the region never refines LESS than the baseline.  0 = off (bit-identical).
    dm_pmass_in :: Float64 = 0.0
end

"""
    dm_mass_factor(pol, l) -> Float64

Multiplier on the DM / total-matter per-level threshold `dthresh·8^l` (or `dm_thresh·8^l`): `2^(mass_exponent·(l - l0))` (Enzo: MinimumMass·RefineBy^(level·exponent), RefineBy = 2) for `l > l0 = must_refine_lmax`, else exactly 1.0; capped at `dm_factor_cap` for l >= l0.
"""
function dm_mass_factor(pol::BlockRefinementPolicy, l::Integer)
    f = (pol.mass_exponent == 0.0 || l <= pol.must_refine_lmax) ? 1.0 : exp2(pol.mass_exponent * (l - pol.must_refine_lmax))
    return l >= pol.must_refine_lmax ? min(f, pol.dm_factor_cap) : f      # cap (default Inf: no-op) at l >= l0, where the adaptive DM test starts
end

# Gas-density term of the criterion on a level where the DM term is NOT evaluated.  In DM-REPLACE mode (dm_criterion, dm_thresh = 0) the gas term is
# off by construction (`gthr = Inf` on every level l ≤ particle_lmax).  Deeper than `particle_lmax` (L18 and beyond at nbase = 112, B = 8) the DM term
# cannot be evaluated and the branch fell through to the GAS-ONLY threshold `dthresh·lfac^l`, where `dthresh` is the DM threshold in tier-0 particle
# masses per cell (7.8e-4 x mean density here): EVERY gas cell was flagged, so a level-19 cap turned all of L18 (and, through the nesting margin,
# one more ring per cascade round) into L19: 45.7 k transient blocks against the ~6 k the Jeans criterion needs, the cap-19 OOM of collapse_convergence.md §7.
# Keep the gas term off there too (Jeans / floor terms are unaffected).  BAM_DEEP_GAS_TERM=1 restores the old behaviour.
const DEEP_GAS_TERM = Ref(get(ENV, "BAM_DEEP_GAS_TERM", "0") == "1")
_gas_density_thr(pol, l, dparts) = (!DEEP_GAS_TERM[] && pol.dm_criterion && dparts !== nothing && pol.dm_thresh == 0) ? Inf32 : Float32(pol.dthresh * pol.lfac^l)

# ── W-TFIX: purely density-dependent Jeans criterion ───────────────────────────────────────────────────────────────────────────
# GAS_JEANS_TFIX = T_J [K] (unset / 0 = off: the live-T term + `jeans_efix` exactly as before).  With T_J set the live-T term is OFF and the
# cold-T term is the whole criterion: refine where  λ_J²(T_J, ρ) = jcoef·e_J/ρ  <  (N_J dx)²,  e_J = k_B T_J / ((γ-1) μ m_H) in code units
# (÷ u.v²), μ = GAS_JEANS_MU (default 1.22), applied above the live-T density floor `jeans_rho_floor` (the term's floor2 slot is replaced by it)
# and only inside the Jeans region (`jon`).  jcoef = 8π²γ(γ-1)/(3Ωm a) encodes λ_J² = π c_s²/(G ρ), c_s² = γ(γ-1) e: the density threshold at level l is
# ρ_l = (π γ k_B T_J/(G μ m_H)) / (N_J dx_l)²  (physical).  `JEANS_EFIX` (code units) is refreshed by the GasZoom step at its own `a`.
const JEANS_EFIX = Ref(0.0)
_jeans_tfix_K() = (v = tryparse(Float64, get(ENV, "GAS_JEANS_TFIX", "0")); v === nothing ? 0.0 : v)
_jeans_mu() = parse(Float64, get(ENV, "GAS_JEANS_MU", "1.22"))
"e_J in code units at scale factor `a` for GAS_JEANS_TFIX (0.0 when unset)."
function jeans_efix_code(gc, a, γ)
    T = _jeans_tfix_K(); T > 0 || return 0.0
    u = gas_units(gc, a)
    return ChemistryKernels.KBOLTZ * T / ((γ - 1) * _jeans_mu() * ChemistryKernels.MH) / u.v^2
end
set_jeans_efix!(gc, a, γ) = (JEANS_EFIX[] = jeans_efix_code(gc, a, γ); nothing)
"(live-T floor, efix, cold-T floor) of the flag kernel: TFIX ⇒ live term never fires, cold term at the live floor."
function _jeans_terms(pol, efix_arg)
    JEANS_EFIX[] > 0 && return (Inf32, Float32(JEANS_EFIX[]), Float32(pol.jeans_rho_floor))
    return (Float32(pol.jeans_rho_floor), Float32(efix_arg), Float32(pol.jeans_rho_floor2))
end

@kernel function _flag_k!(flags, count, @Const(D), @Const(dm), @Const(live_d), @Const(Dsc),
                          @Const(Ge), @Const(Gsc), thresh::Float32, gthresh::Float32,
                          dmmul::Float32, gmul::Float32,
                          jcoef::Float32, jdx2::Float32, jfloor::Float32, efix::Float32,
                          jfloor2::Float32, @Const(jon), @Const(tthr), usereg::Int32,
                          B::Int32, ng::Int32, nd::Int32, stride::Int32)
    t = @index(Global)
    t0 = Int32(t) - Int32(1)
    B3 = B * B * B
    bi = t0 ÷ B3; c = t0 % B3
    @inbounds begin
        slot = live_d[bi + Int32(1)]
        base = (slot - Int32(1)) * stride
        i = c % B + ng; j = (c ÷ B) % B + ng; k = c ÷ (B * B) + ng
        idx = base + _lidx(i, j, k, nd)
        # ADDITIVE criteria: gas density vs gthresh OR total matter (gas +
        # CIC-deposited DM, dmmul=1) vs thresh.  Either may be Inf32 (off):
        # gas-only runs disable the dm term, historical replace-mode DM runs
        # disable the gas term.
        ρg = Float32(D[idx]) * Dsc[slot]
        dens = gmul * ρg + dmmul * Float32(dm[idx])
        f = (ρg > gthresh) | (dens > (usereg != Int32(0) ? tthr[slot] : thresh))
        # THREE-TERM criterion (the fs14 lesson: replacing live-T Jeans with a
        # high-floor cold-T term removed ALL virial-era Jeans refinement — the
        # density ladders top out at L4-L5 on a minihalo, ~65k× overdensity
        # would be needed for L7):
        #   density ladders (above) ⊕ LIVE-T Jeans at jfloor (morphology/
        #   interior resolution — what carried fs9/fs13's approved virial era)
        #   ⊕ COLD-T Jeans (efix at T_J, Enzo JeansRefinementColdTemperature)
        #   at the HIGHER jfloor2 (wall insurance: monotone in density, so
        #   pileup heating can never relax it — the live-T feedback that
        #   rebuilt the walls in fs13).
        # Jeans (jcoef>0): refine if λ_J < N_J·dx, i.e. λ_J² < (N_J·dx)².
        # λ_J² = jcoef·(Ge·Esc)/ρ²  ⇒  jcoef·Ge·Esc < jdx2·ρ² (ρ = gas density).
        if jcoef > 0.0f0 && jon[slot] != 0x00      # jon: per-block enable (set_jeans_region!: gas Jeans refinement only inside the uncontaminated fine region)
            # live-T term (floor jfloor): interior resolution, tracks the physics
            f |= (ρg > jfloor) &&
                 ((jcoef * Float32(Ge[idx]) * Gsc[slot]) < (jdx2 * ρg * ρg))
            # cold-T term (floor jfloor2): heat-proof deep-collapse insurance
            (efix > 0.0f0 && ρg > jfloor2) &&
                (f |= (jcoef * efix * ρg) < (jdx2 * ρg * ρg))
        end
        flags[idx] = UInt8(f)
        f && (KA.@atomic count[slot] += Int32(1))
    end
end

# ±nbuf box dilation of the criterion flags; reads the ghost frame (filled by
# the sibling exchange, so spill crosses block boundaries and the periodic
# wrap), writes interior only.  Requires nbuf ≤ ng.
@kernel function _dilate_flags_k!(out, @Const(fin), @Const(live_d), nbuf::Int32,
                                  B::Int32, ng::Int32, nd::Int32, stride::Int32)
    t = @index(Global)
    t0 = Int32(t) - Int32(1)
    B3 = B * B * B
    bi = t0 ÷ B3; c = t0 % B3
    @inbounds begin
        slot = live_d[bi + Int32(1)]
        base = (slot - Int32(1)) * stride
        i = c % B + ng; j = (c ÷ B) % B + ng; k = c ÷ (B * B) + ng
        v = UInt8(0)
        for dk in -nbuf:nbuf, dj in -nbuf:nbuf, di in -nbuf:nbuf
            v |= fin[base + _lidx(i + di, j + dj, k + dk, nd)]
        end
        out[base + _lidx(i, j, k, nd)] = v
    end
end

# one thread per (block, octant): any-flag over the Bh³ interior cells of the
# octant — the entire per-cell → per-child-tile clustering reduction.
@kernel function _octant_any_k!(oct, @Const(flags), @Const(live_d),
                                B::Int32, ng::Int32, nd::Int32, stride::Int32)
    t = @index(Global)
    t0 = Int32(t) - Int32(1)
    bi = t0 ÷ Int32(8); o = t0 % Int32(8)
    Bh = B ÷ Int32(2)
    @inbounds begin
        slot = live_d[bi + Int32(1)]
        base = (slot - Int32(1)) * stride
        oi = (o & Int32(1)) * Bh + ng
        oj = ((o >> 0x01) & Int32(1)) * Bh + ng
        ok = ((o >> 0x02) & Int32(1)) * Bh + ng
        v = UInt8(0)
        for k in Int32(0):Bh-Int32(1), j in Int32(0):Bh-Int32(1), i in Int32(0):Bh-Int32(1)
            v |= flags[base + _lidx(oi + i, oj + j, ok + k, nd)]
        end
        oct[t0 + Int32(1)] = v
    end
end

# ── gas-Jeans refinement region (confinement to the uncontaminated fine region) ────────────────────────────────────────────────────────────────────
# Outside the tier-0 (fine-particle) region the DM is a few HEAVY coarse particles: gas there is shock/filament-compressed against them and Jeans-refining it chases a numerical
# artefact (c9d/c9e: the densest gas, n_H 1e6, sat 97 ckpc/h from the target halo).  `set_jeans_region!` limits the gas-Jeans term of the refinement criterion (the density/DM/tier terms
# are untouched) to blocks whose centre lies within `radius` (box units, periodic) of `center`.  Block-granular (the finest blocks are tiny vs the region).  Per hierarchy.
device_ones(be, ::Type{T}, dims) where {T} = (a = device_zeros(be, T, dims); fill!(a, one(T)); a)
const _JEANS_REGION = IdDict{Any,NamedTuple}()
set_jeans_region!(hier::AMRHierarchy; center, radius::Real) = (_JEANS_REGION[hier] = (; center = NTuple{3,Float64}(center), radius = Float64(radius)); hier)
clear_jeans_region!(hier::AMRHierarchy) = (delete!(_JEANS_REGION, hier); hier)
jeans_region(hier::AMRHierarchy) = get(_JEANS_REGION, hier, nothing)
"True if the box-unit point `x` lies in the Jeans region of `hier` (always true when no region is set)."
function in_jeans_region(hier::AMRHierarchy, x, y, z)
    rg = jeans_region(hier); rg === nothing && return true
    d2 = 0.0
    for (v, c) in zip((x, y, z), rg.center); δ = abs(v - c); δ = min(δ, 1 - δ); d2 += δ * δ; end
    return d2 <= rg.radius^2
end

# ── halo-local NREFP region (GAS_NREFP_REGION) ─────────────────────────────────────────────────────────────────────────────────────────────────────
# Per hierarchy: sphere (box units, periodic) around the target halo.  The DM threshold of a block is  thr_out^(1-w)·thr_in^w  with w = 1 inside `radius`, 0 beyond `radius + buffer`,
# w = (1 + cos(π (r-radius)/buffer))/2 between (r = distance from the centre to the NEAREST point of the block, so a block touching the sphere is fully inside; coarse blocks are conservative).
# The same sphere at every level => the finer thresholds are nested inside the coarser ones.
const _NREFP_REGION = IdDict{Any,NamedTuple}()
const _NREFP_STATS = Dict{Int,NTuple{3,Int}}()          # level => (blocks fully inside, in the buffer, outside) at the last evaluation
function set_nrefp_region!(hier::AMRHierarchy; center, radius::Real, buffer::Real = 0.5 * radius)
    _NREFP_REGION[hier] = (; center = NTuple{3,Float64}(center), radius = Float64(radius), buffer = max(Float64(buffer), 0.0)); return hier
end
clear_nrefp_region!(hier::AMRHierarchy) = (delete!(_NREFP_REGION, hier); hier)
nrefp_region(hier::AMRHierarchy) = get(_NREFP_REGION, hier, nothing)
"Block weight w in [0,1] of the halo-local NREFP ramp for a block at level-`l` cell origin `o` (box units, nearest-point distance)."
function _nrefp_weight(rg, o, B, P)
    d2 = 0.0
    for d in 1:3
        c = (o[d] + B / 2) / P[d]; δ = abs(c - rg.center[d]); δ = min(δ, 1 - δ); δ = max(δ - B / (2 * P[d]), 0.0); d2 += δ * δ
    end
    r = sqrt(d2)
    r <= rg.radius && return 1.0
    (rg.buffer <= 0 || r >= rg.radius + rg.buffer) && return 0.0
    return 0.5 * (1 + cos(pi * (r - rg.radius) / rg.buffer))
end
"Device Float32 per slot: absolute DM density threshold of each block of level `l` (nothing when no region / no inside rule). `thr_in`, `thr_out`: the two level thresholds."
function _nrefp_block_thr(hier::AMRHierarchy, l::Int, thr_in::Real, thr_out::Real)
    rg = nrefp_region(hier); (rg === nothing || !(thr_in > 0)) && return nothing
    lev = hier.levels[l + 1]; ti = min(Float64(thr_in), Float64(thr_out)); to = Float64(thr_out)
    h = fill(Float32(to), lev.cap); P = ntuple(d -> hier.nbase[d] * 2^l, 3); nin = 0; nbf = 0; nout = 0
    lti = log(ti); lto = log(to)
    for s in lev.live
        w = _nrefp_weight(rg, lev.meta[s].origin, lev.B, P)
        if w >= 1.0; h[s] = Float32(ti); nin += 1
        elseif w <= 0.0; nout += 1
        else h[s] = Float32(exp((1 - w) * lto + w * lti)); nbf += 1; end
    end
    _NREFP_STATS[l] = (nin, nbf, nout)
    return to_device(lev.be, h, Float32)
end
# M21 S2b item 3: the mid-step rebuilds of GAS_EVOLVE (regrid!(; evolve = true), 26-50 per root step) ran TWO full collections + CUDA.reclaim each (0.5 s each at the 250 GiB host heap: 25 s of the
# 40 s GC per root step, measured in out/S2B1).  The garbage of such a rebuild is small (device 0.1-1 GiB per changing call); the pinned host pools are freed explicitly; CUDA.jl collects and retries on a failed
# allocation, and the next ROOT regrid (evolve = false) still does both.  BAM_EVOLVE_FULLGC=1 restores the per-rebuild collections.
_evolve_fullgc() = get(ENV, "BAM_EVOLVE_FULLGC", "0") == "1"
# M21 S2b: [regrids with streamed levels, streamed-child/streamed-parent links checked, links found stale, stale links whose host pools differ from the live stream's]; the child levels of the stale links since the last reset
const PSS_RELINK = zeros(Int, 4); const PSS_STALE_LEVELS = Int[]
reset_pss_relink!() = (fill!(PSS_RELINK, 0); empty!(PSS_STALE_LEVELS); nothing)
# M21 S2b: a block is enabled when the NEAREST point of the block lies within the sphere (not its centre: cells inside the sphere can lie in a block whose centre is outside; same rule as `_nrefp_weight`)
function _block_touches_jeans_region(rg, o, B, P)
    d2 = 0.0
    for d in 1:3
        c = (o[d] + B / 2) / P[d]; δ = abs(c - rg.center[d]); δ = min(δ, 1 - δ); δ = max(δ - B / (2 * P[d]), 0.0); d2 += δ * δ
    end
    return d2 <= rg.radius^2
end
"Device UInt8 per slot (1 = gas Jeans refinement allowed) for level `l`."
function _jeans_block_mask(hier::AMRHierarchy, l::Int)
    lev = hier.levels[l + 1]; rg = jeans_region(hier)
    rg === nothing && return device_ones(lev.be, UInt8, (lev.cap,))
    h = zeros(UInt8, lev.cap); P = ntuple(d -> hier.nbase[d] * 2^l, 3)
    for s in lev.live
        o = lev.meta[s].origin
        h[s] = _block_touches_jeans_region(rg, o, lev.B, P) ? 0x01 : 0x00
    end
    return to_device(lev.be, h, UInt8)
end

"Criterion flags for level l: device UInt8 (interior of live blocks) + host counts."
function _criterion_flags(hier::AMRHierarchy, l::Int, pol::BlockRefinementPolicy;
                          parts = nothing, mass_code = 0.0, jeans_coef = 0.0,
                          jeans_efix = 0.0,
                          static_parts = nothing, static_mass_code = 0.0, predone::Bool = false,
                          conf_parts = nothing, conf_mass = 0.0, gas_off::Bool = false)
    lev = hier.levels[l + 1]
    flags = device_zeros(lev.be, UInt8, (lev.cap * lev.stride,))
    count = device_zeros(lev.be, Int32, (lev.cap,))
    # Static (must-refine) levels flag from a FROZEN reference particle set so the
    # zoom mesh reproduces the IC (MUSIC) grid structure and does NOT drift/grow
    # with the collapsing particles — L<must_refine_lmax rebuilds identically every
    # regrid.  Adaptive levels (l ≥ must_refine_lmax) use the LIVE positions so new
    # refinement follows the collapse inside the frozen zoom region.
    #
    # A MULTI-MASS zoom nests by particle mass: MUSIC level (base+l+1) is refined
    # wherever particles of that mass tier AND finer live, giving progressively
    # larger rectangles at coarser levels (L10 ⊃ L11 ⊃ L12).  `static_parts` may
    # therefore be a Function `l -> parts` (per-level mass tier) as well as a fixed
    # NamedTuple; likewise `static_mass_code`.  Using only the finest tier for every
    # level collapses L1/L2 toward the L12 footprint — the bug this fixes.
    is_mustref = pol.dm_criterion && pol.must_refine_lmax > 0 && l < pol.must_refine_lmax
    sp = static_parts isa Function ? static_parts(l) : static_parts
    sm = static_mass_code isa Function ? static_mass_code(l) : static_mass_code
    dparts = (is_mustref && sp !== nothing) ? sp : parts
    dmcode = (is_mustref && sp !== nothing) ? sm : mass_code
    if conf_parts !== nothing && !is_mustref && l >= pol.conf_lmin     # Lagrangian confinement: only the marked particles drive the DM criterion here
        dparts = conf_parts; dmcode = conf_mass
    end
    # DM-driven refinement: deposit DM onto THIS level and flag on the TOTAL
    # matter density (gas + CIC-DM), so DM-dominated minihalos refine on their
    # own overdensity, not only where gas has traced them.
    #
    # QUASI-LAGRANGIAN per-level threshold (RAMSES poisson_flag `nref ≥ m_refine`,
    # Enzo Grid_FlagCellsToBeRefinedByMass): `dm` is the CIC density over the
    # LOCAL level-l cell volume (deposit_particles_level! uses mass_code/dx_l³),
    # so the mean occupancy per cell drops ×RefineBy^ndim=8 each level and a
    # single stray particle already reads ≈8^l × mean.  A FLAT overdensity
    # threshold would therefore flag shot noise everywhere at depth (the z≈59,
    # 7191-L3-block pathology).  Scaling the threshold ×8 per level makes it a
    # CONSTANT-cell-mass / constant-particle-count test — `dthresh` is the
    # particle-per-(base-)cell count that triggers, unchanged across levels,
    # exactly RAMSES's mass criterion relative to the (level) mean density.  The
    # gas-only path keeps its own `lfac` (gas density is smooth, not shot-noisy).
    # DM criterion capped at the particle-machinery depth (21-bit lattice key,
    # l ≤ 16 at 512/B16): deep levels' total-matter flags are meaningless anyway
    # (the particle tier saturates its resolution far shallower; PSPREAD caps
    # the deposit) — and the deposit's block lookup hard-errors past the key
    # (the fs16/fs16r L17-era crash, the first runs to survive that deep).
    usedm = pol.dm_criterion && dparts !== nothing && l <= _plmax_default(hier)
    additive = usedm && pol.dm_thresh > 0
    if usedm
        predone || deposit_particles_level!(hier, l, dparts; mass_code = dmcode)  # fills lev.dm (predone: the fused static pass of regrid! already did)
        dmarr = lev.dm; dmmul = 1.0f0
        # Static zoom mesh: below the IC finest level, flag by PRESENCE (fine-
        # region density > must_refine_thr·mean) so the whole zoom region is
        # kept refined to must_refine_lmax and never de-refines (Enzo/RAMSES
        # must-refine).  At/above it, the adaptive overdensity threshold.
        thr = is_mustref ? Float32(pol.must_refine_thr) :
              (pol.dm_pmass > 0 && !additive) ? Float32(pol.dm_pmass * 8.0^l) : Float32((additive ? pol.dm_thresh : pol.dthresh) * 8.0^l * dm_mass_factor(pol, l))  # 8 = RefineBy^ndim
        # additive mode: the gas criterion runs alongside the DM one; replace
        # mode (dm_thresh=0, historical): gas term disabled.
        gthr = additive ? Float32(pol.dthresh * pol.lfac^l) : Inf32
        tthr = (is_mustref || additive || pol.dm_pmass_in <= 0) ? nothing : _nrefp_block_thr(hier, l, pol.dm_pmass_in * 8.0^l, thr)      # halo-local NREFP (off unless set_nrefp_region!)
    else
        tthr = nothing
        dmarr = lev.D; dmmul = 0.0f0                                 # gas-only (dummy)
        thr = Inf32
        gthr = gas_off ? Inf32 : _gas_density_thr(pol, l, dparts)      # (M20 gas_off: grow_level! has no particles but the root regrid has: same DM-replace-mode answer, no gas density term)
    end
    # Jeans: enabled only for a gas run (Ge allocated) with a positive coefficient
    # and cell target.  jdx2 = (N_J·dx_l)²; the a-dependent physics is in jeans_coef.
    usejeans = pol.jeans_ncells > 0 && jeans_coef > 0 && !isempty(lev.Ge)
    gearr  = usejeans ? lev.Ge  : lev.D
    escarr = usejeans ? lev.Gsc : lev.Dsc     # Ge decodes on its own scale Gsc
    jcoef  = usejeans ? Float32(jeans_coef) : 0.0f0
    jdx2   = usejeans ? Float32((pol.jeans_ncells * level_dx(hier, l))^2) : 0.0f0
    jfloor, jef, jfloor2 = _jeans_terms(pol, jeans_efix)
    _flag_k!(lev.be)(flags, count, lev.D, dmarr, lev.live_d, lev.Dsc, gearr, escarr,
                     thr, gthr, dmmul, Float32(pol.dm_gas_weight), jcoef, jdx2, jfloor, jef,
                     jfloor2, usejeans ? _jeans_block_mask(hier, l) : device_ones(lev.be, UInt8, (lev.cap,)),
                     tthr === nothing ? device_ones(lev.be, Float32, (1,)) : tthr, Int32(tthr === nothing ? 0 : 1),
                     Int32(lev.B), Int32(lev.ng), Int32(lev.nd), Int32(lev.stride);
                     ndrange = length(lev.live) * lev.B^3)
    _hwa!(:rg_flagcount, count, 4 * length(count))
    return flags, Array(count)
end

const _TEST_PHI_REFRESH_HOOK = Ref{Any}(nothing)      # TEST-ONLY (layout-a S0), see regrid!

"""
    compact_level!(hier, l) -> Bool

Physically re-pack level `l`'s live blocks into slots `1:nlive` in Morton order.
This is the form in which locality ordering pays: spatially adjacent blocks get
adjacent pool storage (reordering only the LAUNCH list regressed 10× — see the
note in `build_level_tables!`).  Gas + species permute through the O twins
(stale at a root-step boundary, which regridding already requires); `phi` and
the DM pool chain through `rhs` (rewritten at every solve).  Children's
`parent` references on level `l+1` are remapped; the caller must rebuild the
tables / C/F registers of `l` AND `l+1` afterwards.
"""
function compact_level!(hier::AMRHierarchy, l::Int)
    lev = hier.levels[l + 1]
    n = length(lev.live)
    n == 0 && return false
    haskey(lev.tabs, :seg) && return false             # layout (a) S1: a segmented level keeps its slots (the layout owns the order)
    _tc = _tic(lev.be)
    order = sort(lev.live; by = s -> _morton(lev.meta[s], lev.B))
    order == Int32.(1:n) && return false           # already dense + Morton
    _toc(lev.be, :rg_cp_sort, l, _tc); _tc = _tic(lev.be)
    perm_d = to_device(lev.be, order, Int32)
    dfr = (haskey(lev.tabs, :deferred) && isempty(lev.phi)) || haskey(lev.tabs, :st_regrid)   # ADR-0009 S3/S7: pool-less: topology only
    # gravity_only (no O-twins): skip the gas/species permute entirely — D is 0 in
    # every slot (no hydro), so its slot order is irrelevant; φ/dm/scales below still
    # compact.  Otherwise permute the gas + species R fields through their O-twins.
    if !dfr && !isempty(lev.Do)
        for (r, o) in zip(gasfields(lev), gasfields_o(lev))
            _permute_slots!(lev.be, o, r, perm_d, n, lev.stride)
        end
        for (r, o) in zip(lev.sp, lev.spo)
            _permute_slots!(lev.be, o, r, perm_d, n, lev.stride)
        end
        if _slim_is(lev)
            # slim pools: the O twins are the shared scratch (no per-level frames to keep consistent): copy the permuted
            # slots back into R; R is bit-identical to the swap path's result.
            nn = n * lev.stride
            for (r, o) in zip(gasfields(lev), gasfields_o(lev)); copyto!(r, 1, o, 1, nn); end
            for (r, o) in zip(lev.sp, lev.spo); copyto!(r, 1, o, 1, nn); end
        else
        swap_buffers!(lev)                         # permuted O twins become R
        # ADR-0009 S7 fix: the O twins now hold the UNPERMUTED old R — block frames of other blocks.  Children read
        # their parent's ghost frames (prolongation slope taps), and after the parent's next swap those come from O:
        # make O the permuted R, so every slot's frames belong to its own block (R itself is unchanged).
        for (r, o) in zip(gasfields(lev), gasfields_o(lev)); copyto!(o, r); end
        for (r, o) in zip(lev.sp, lev.spo); copyto!(o, r); end
        end
        # species σΔ residuals follow their cells (permute through the rhs
        # scratch; leaving them behind would inject wrong-cell remainders)
        for q in eachindex(lev.spr)
            isempty(lev.spr[q]) && continue
            _permute_slots!(lev.be, lev.rhs, lev.spr[q], perm_d, n, lev.stride)
            lev.spr[q], lev.rhs = lev.rhs, lev.spr[q]
        end
    end
    if !dfr
        _permute_slots!(lev.be, lev.rhs, lev.phi, perm_d, n, lev.stride)
        lev.phi, lev.rhs = lev.rhs, lev.phi
    end
    if !dfr && !isempty(lev.dm)                    # dm is lazy (deposit levels only)
        _permute_slots!(lev.be, lev.rhs, lev.dm, perm_d, n, lev.stride)
        lev.dm, lev.rhs = lev.rhs, lev.dm          # rhs ends as scratch garbage
    end
    _toc(lev.be, :rg_cp_dev, l, _tc); _tc = _tic(lev.be)
    # per-block scales (host-side; power-of-two, so the move is exact)
    for f in (:Dsc, :Ssc, :Esc, :Gsc)
        h = Array(getfield(lev, f))
        hn = ones(Float32, lev.cap); hn[1:n] .= h[order]
        copyto!(getfield(lev, f), hn)
    end
    _toc(lev.be, :rg_cp_scale, l, _tc); _tc = _tic(lev.be)
    # host topology: meta shuffle, dense live list, fresh registries
    old2new = zeros(Int32, lev.cap)
    for (i, s) in enumerate(order)
        old2new[s] = Int32(i)
    end
    lev.meta = vcat(lev.meta[order], [BlockMeta() for _ in 1:lev.cap - n])
    lev.live = Int32.(1:n); empty!(lev.freelist)
    # ADR-0009 S2: the registries are renumbered IN PLACE (origins do not move): the reference's clear-and-re-register of every block (two
    # UInt128-tuple Dict inserts per tile) was 80 % of the compaction, 0.25 s per regrid at 25 k blocks.  Each tile's vector stays sorted
    # ascending, as the reference's insertion in slot order leaves it.
    if overlap(:fastcompact)
        for v in values(lev.tilemap)
            for i in eachindex(v); v[i] = old2new[v[i]]; end
            length(v) > 1 && sort!(v)
        end
        map!(s -> old2new[s], values(lev.byorigin))
    else
        empty!(lev.tilemap); empty!(lev.byorigin)
        for s in Int32(1):Int32(n)
            _register!(lev, s)
        end
    end
    sync_live!(lev)
    if l + 2 <= length(hier.levels)
        clev = hier.levels[l + 2]
        for s in clev.live
            clev.meta[s].parent = old2new[clev.meta[s].parent]
        end
    end
    _toc(lev.be, :rg_cp_host, l, _tc)
    dfr && haskey(lev.tabs, :st_regrid) && (lev.tabs[:st_compacted] = true)   # S7: the re-stream applies O := R
    return true
end

"M14: wall-clock phase profile of the regrid (BAM_RGPROF=1): `[HH:MM:SS] RGPROF <what> <seconds>`; returns the new time origin."
# M14: [h2d call seconds, h2d bytes, d2h call seconds, d2h bytes, h2d calls, d2h calls] of the streamed transfers issued by the main thread (CUDA extension)
const XFER_STATS = zeros(Float64, 6)
# M18: transfer categories (1 own classes, 2 ghost frames, 3 host meta, 4 parent window, 5 face-buffer import / export, 6 other): [category, (calls, bytes, seconds)] per direction
const XCAT_NAMES = ("own", "gframes", "meta", "window", "fb", "other")
const XCAT_H = zeros(Float64, 6, 3)
const XCAT_D = zeros(Float64, 6, 3)
const XCAT_CUR = Ref(6)
# M18: main-thread seconds per section: 1 window stage-wait, 2 window host gather, 3 window device issue, 4 hm upload, 5 own loads, 6 gframe loads, 7 fb imports, 8 comp_begin/bind
# M19: 9 sync gather s (of 2), 10 prefetch-wait s (of 2), 11 #windows prefetched, 12 #windows gathered synchronously, 13 summed worker time of the async gathers [s], 14 window bytes gathered
const XPH = zeros(Float64, 14)
const _RGP_X = zeros(Float64, 6)
const _RGP_W = zeros(Float64, 3)
const _RGP_GC = Ref(UInt64(0))
function _rgp(what, t0)
    haskey(ENV, "BAM_RGPROF") || return time()
    g = Base.gc_num().total_time; dg = (g - _RGP_GC[]) / 1e9; _RGP_GC[] = g      # GC wall since the previous RGPROF line (all threads' stop-the-world time)
    println(Libc.strftime("[%H:%M:%S] ", time()), "RGPROF ", what, " ", round(time() - t0; digits = 2), dg >= 0.5 ? "  (gc " * string(round(dg; digits = 1)) * " s)" : "", let dx = XFER_STATS .- _RGP_X; copyto!(_RGP_X, XFER_STATS); dx[1] + dx[3] >= 0.5 ? "  (xfer h2d " * string(round(dx[1]; digits = 1)) * " s/" * string(round(dx[2] / 1e9; digits = 1)) * " GB, d2h " * string(round(dx[3]; digits = 1)) * " s/" * string(round(dx[4] / 1e9; digits = 1)) * " GB, calls " * string(Int(dx[5])) * "/" * string(Int(dx[6])) * ")" : "" end, let dw = WIN_STATS .- _RGP_W; copyto!(_RGP_W, WIN_STATS); dw[1] > 0 ? "  (windows " * string(Int(dw[1])) * " avg nw " * string(round(dw[2] / dw[1]; digits = 1)) * " avg runs " * string(round(dw[3] / dw[1]; digits = 1)) * ")" : "" end)
    flush(stdout)
    return time()
end
const FUSE_STATIC = Ref(get(ENV, "P20_FUSE_STATIC", "1") != "0")      # P20: one fused pass for the static-level selection deposits
const REGRID_DEFER = Dict{Int,Int}()                                        # M21 S2: level => new wants deferred because the parent level does not cover their footprint
const REGRID_CHG = Dict{Int,NTuple{2,Int}}()                              # M21 S2: level => (blocks added, blocks removed) of the last regrid! (levels that changed only)
const LAST_REGRID_CHANGED = Ref(true)                                   # P20: did the last regrid! change any block (a no-change regrid is a fixed point)
"""
    regrid!(hier, pol; compact = true) -> nothing

Rebuild every refinable level from fresh criterion flags (+ fine-structure
projection + dilation).  Persistent blocks keep their slots and data untouched
(until the Morton compaction pass, pure data movement); new blocks are
conservatively prolonged from their parents; vanished blocks are freed.  All
tables and C/F registers are rebuilt.
"""
function regrid!(hier::AMRHierarchy, pol::BlockRefinementPolicy; compact::Bool = true,
                 parts = nothing, mass_code = 0.0, jeans_coef = 0.0, jeans_efix = 0.0,
                 static_parts = nothing, static_mass_code = 0.0, defer_tables::Bool = false, grow_only::Bool = false,
                 conf_parts = nothing, conf_mass = 0.0, lmin::Int = 0, gas_off::Bool = false, evolve::Bool = false, th0::Float32 = 0.0f0)
    # M21 S2 `lmin > 0` (subtree rebuild, `evolve_rebuild!`): levels <= lmin are NOT touched; the criterion flags of levels lmin..ltop rebuild the levels lmin+1..Ltarget.
    # The caller guarantees that levels > lmin are synchronised with lmin (a step boundary: no partly filled flux register, restricted parents).
    empty!(REGRID_CHG); empty!(REGRID_DEFER)
    _FRESH_ST[] = (from = lmin, th = th0)      # M21 S2: BAM_FRESH_PGHOST refresh chain starts at level lmin, whose own parent is read at θ = th0 (the level-lmin step's start fraction); (0, 0) = the root regrid
    _INCR_EPOCH[] += 1                     # layout (a) S2: stamps the per-level changed-origin sets of this regrid
    _ensure_all_tables!(hier)              # ADR-0009 S1: a previous asynchronous build must be installed first
    if _slim_on(16)                            # regrid memory gentleness: the parent-first stash / φ ring are rewritten at every use, dead across a ROOT regrid
        evolve ? free_pf_cache!(hier, lmin) : free_pf_cache!()      # (a mid-step rebuild of M21 S2 runs inside the step of its parents: their stash and φ ring are live)
    end
    SLIM_POOLS[] && (!evolve || _evolve_fullgc()) && device_reclaim!(hier.be, "regrid!entry")   # slim pools: start the cascade with every dead array finalized and the cache returned
    # ADR-0009 S7: streamed levels regrid in place (stream_regrid.jl): chunk-wise flags, pool-less topology change, re-stream
    stold = Dict{Int,Any}()
    for l in lmin:length(hier.levels)-1
        lev = hier.levels[l + 1]
        _isstreamed(lev) || continue
        stold[l] = (_stream(lev), Dict{Origin,Int32}(lev.meta[s].origin => s for s in lev.live))
    end
    Ltarget = min(pol.lmax, hier.Lcap)
    nbuf = pol.nbuf
    @assert nbuf <= hier.ng "nbuf=$nbuf > ng=$(hier.ng): device dilation reads the ghost frame"
    R  = 2 + cld(nbuf, 2)                  # projection rim (nesting margin)
    Bh = hier.B ÷ 2
    ltop = min(Ltarget - 1, length(hier.levels) - 1)   # deepest level that clusters
    _t0 = time()
    _tt = _tic(hier.be)
    _tp = _rgp("start(prep)", _t0)
    # 1) criterion flags on device, levels 0..Ltarget−1 (the deepest level's
    #    flags have no children to force and are never consumed)
    Fd  = Dict{Int,Any}()
    cnt = Dict{Int,Vector{Int32}}()
    octS = Dict{Int,Any}()
    # P20: the frozen static selections of ALL static levels are deposited in ONE pass over the particle store (the lean selections
    # share their classes: one H2D of fx,fy,fz,mcls,rtier instead of one per level); `_criterion_flags` then skips its own deposit
    predone = Set{Int}(); pd_streamed = Set{Int}()
    # Phase B: the adaptive levels' live-position deposits in ONE pass (and the static sub-store deposits from the topology cache), exactly as the regrid trigger does,
    # instead of one full pass over the particle store per level inside `_criterion_flags` (rg_flag was ~12 s per regrid at L29: ~13 levels x ~1 s of PCIe)
    if parts isa PSel && conf_parts === nothing && pol.dm_criterion
        pd_ = _ps_trigger_deposits!(hier, pol, (; parts, static_parts), ltop)
        for l in pd_; haskey(stold, l) ? push!(pd_streamed, l) : push!(predone, l); end
    end
    _tp = _rgp("flag.deposits", _tp)
    if static_parts isa Function && FUSE_STATIC[] && pol.dm_criterion && pol.must_refine_lmax > 0
        fl = Int[]; fs = Any[]
        for l in lmin:ltop
            lev = hier.levels[l + 1]
            (isempty(lev.live) || haskey(stold, l) || l in predone || l >= pol.must_refine_lmax || l > _plmax_default(hier)) && continue
            sp = static_parts(l)
            (sp isa PSel && sp.pos == (:fx, :fy, :fz) && sp.st === sp.ps.main) || continue
            push!(fl, l); push!(fs, sp)
        end
        if length(fl) > 1 && all(x -> x.ps === fs[1].ps, fs)
            _ps_deposit_levels!(hier, fl, fs); union!(predone, fl)
        end
    end
    for l in lmin:ltop
        lev = hier.levels[l + 1]
        isempty(lev.live) && continue
        if haskey(stold, l)
            conf_parts !== nothing && l >= pol.conf_lmin && l >= pol.must_refine_lmax && error("Lagrangian confinement (conf_lmin) is not supported on streamed grid levels (level $l)")
            cnt[l], octS[l] = _stream_criterion!(hier, l, pol; parts, mass_code, jeans_coef, jeans_efix, static_parts,
                                                 static_mass_code, predone = l in pd_streamed, gas_off)
            _tp = _rgp("flag.stream_criterion L$l ($(length(lev.live)) blk)", _tp)
            continue
        end
        Fd[l], cnt[l] = _criterion_flags(hier, l, pol; parts, mass_code, jeans_coef,
                                         jeans_efix, static_parts, static_mass_code, predone = l in predone, conf_parts, conf_mass, gas_off)
    end
    _tp = _rgp("flag.criterion(all levels)", _tp)
    # 2) tile cascade fine→coarse: T[lf] = forced level-lf child footprints as
    #    level-(lf−1)-cell tile origins (multiples of Bh; every block spans
    #    exactly one parent tile).  Pure tile arithmetic — no per-cell state —
    #    so flags forced OUTSIDE currently-live blocks still cascade down.
    T = Dict{Int,Set{NTuple{3,Int128}}}()
    for lf in ltop:-1:lmin + 1
        tset = Set{NTuple{3,Int128}}()
        lev = hier.levels[lf + 1]
        if haskey(cnt, lf)
            for s in lev.live
                cnt[lf][s] == 0 && continue
                m = lev.meta[s]
                push!(tset, ntuple(d -> Int128(m.origin[d] >> 1), 3))
            end
        end
        if haskey(T, lf + 1)
            Pp = level_period(hier.nbase, lf - 1)
            for t in T[lf + 1]             # box [t−R, t+Bh+R) in level-lf cells
                rng = ntuple(d -> fld(fld(t[d] - R, 2), Bh):fld(fld(t[d] + Bh + R - 1, 2), Bh), 3)
                for tk in rng[3], tj in rng[2], ti in rng[1]
                    push!(tset, (Int128(wrapc(Int128(ti) * Bh, Pp[1])),
                                 Int128(wrapc(Int128(tj) * Bh, Pp[2])),
                                 Int128(wrapc(Int128(tk) * Bh, Pp[3]))))
                end
            end
        end
        isempty(tset) || (T[lf] = tset)
    end
    _tp = _rgp("flag.tile_cascade", _tp)
    # 3) ghost-exchange + dilate the criterion flags, reduce to octant bits
    #    (8 per block) — captured with block ORIGINS so step 4 can revalidate
    #    parents after coarser levels rebuild.
    oct = Dict{Int,Tuple{Vector{Origin},Vector{UInt8}}}()
    for l in lmin:ltop
        haskey(cnt, l) || continue
        sum(cnt[l]) == 0 && (delete!(Fd, l); continue)
        haskey(octS, l) && (oct[l] = octS[l]; continue)          # S7: a streamed level's octants, chunk-wise
        lev = hier.levels[l + 1]
        F = Fd[l]
        _run_copy!(lev.be, _tabt(lev, :sib), F, F, lev.nd, lev.stride)
        G = device_zeros(lev.be, UInt8, (lev.cap * lev.stride,))
        _dilate_flags_k!(lev.be)(G, F, lev.live_d, Int32(nbuf), Int32(lev.B),
                                 Int32(lev.ng), Int32(lev.nd), Int32(lev.stride);
                                 ndrange = length(lev.live) * lev.B^3)
        nb = length(lev.live)
        o = device_zeros(lev.be, UInt8, (8 * nb,))
        _octant_any_k!(lev.be)(o, G, lev.live_d, Int32(lev.B), Int32(lev.ng),
                               Int32(lev.nd), Int32(lev.stride); ndrange = 8 * nb)
        _hwa!(:rg_octants, o, length(o))
        ho = Array(o)
        bits = zeros(UInt8, nb)
        for bi in 1:nb, oo in 0:7
            ho[8 * (bi - 1) + oo + 1] != 0 && (bits[bi] |= UInt8(1) << oo)
        end
        oct[l] = (Origin[lev.meta[s].origin for s in lev.live], bits)
        delete!(Fd, l)                     # release the flag pools eagerly
    end
    # 4–6: rebuild children levels coarse→fine from `want` maps, then compact
    # churned levels, then rebuild tables ONLY where topology changed (a level's
    # :pro/:res/:cf also depend on its PARENT, so a change at l dirties l and
    # l+1; level 0 never changes here — its sibling table, the largest,
    # survives every regrid).
    _toc(hier.be, :rg_flag, 0, _tt); _tt = _tic(hier.be)
    tFLAG = time() - _t0; _t1 = time()
    _tp = _rgp("flag.octants", _tp)
    _rgstat = haskey(ENV, "BAM_RGSTAT") ? Dict{Int,Tuple{Int,Int}}() : nothing
    changed = falses(Ltarget + 2)          # sized by TARGET (ensure_level! grows hier.levels)
    for l in keys(stold); hier.levels[l + 1].tabs[:st_regrid] = true; end     # S7: pool-less during the topology change
    resnews = Dict{Int,Vector{Origin}}()                                       # S7: resident levels under a streamed parent
    # M11: a gas run with `defer_tables` (HybridZoom, :asyncregrid default) never had fresh news (the tables are NOT deferred for gas): the new blocks read the parent's STORED ghost
    # cells (the last fill).  A packed streamed parent keeps ghost frames only for the blocks its children read, so it needs fresh news (BAM_STREAM_PACKPARENT=1 implies
    # them); BAM_FRESH_NEWS=1 gives the resident / unpacked paths the same semantics (the reference for the bitwise gate).
    fnews = (fresh_pghost() && !isempty(hier.levels[1].Do) &&
             (!defer_tables || get(ENV, "BAM_FRESH_NEWS", "0") == "1" || _st_packparent_on())) ? Dict{Int,Vector{Origin}}() : nothing
    for lc in lmin + 1:Ltarget
        plev = hier.levels[lc]
        Pc = level_period(hier.nbase, lc)
        want = Dict{Origin,Tuple{Int32,NTuple{3,Int16}}}()
        if haskey(oct, lc - 1)             # criterion octants, parents by origin
            origins, bits = oct[lc - 1]
            for bi in eachindex(origins)
                b8 = bits[bi]; b8 == 0x00 && continue
                s = get(plev.byorigin, origins[bi], Int32(0))
                s == Int32(0) && continue  # parent vanished this pass → dropped
                for oo in 0:7
                    (b8 >> oo) & 0x01 == 0x01 || continue
                    off = ntuple(d -> Int16(((oo >> (d - 1)) & 1) * Bh), 3)
                    want[child_origin(origins[bi], off, Pc)] = (s, off)
                end
            end
        end
        _n_oct = length(want)
        if haskey(T, lc)                   # projection boxes → parent lattice tiles
            g = R + nbuf                   # painted boxes were dilated by nbuf too
            Pp = level_period(hier.nbase, lc - 1)
            for t in T[lc]
                rng = ntuple(d -> fld(t[d] - g, Bh):fld(t[d] + Bh + g - 1, Bh), 3)
                for tk in rng[3], tj in rng[2], ti in rng[1]
                    τ = (wrapc(Int128(ti) * Bh, Pp[1]), wrapc(Int128(tj) * Bh, Pp[2]),
                         wrapc(Int128(tk) * Bh, Pp[3]))
                    porg = ntuple(d -> (τ[d] ÷ UInt128(hier.B)) * UInt128(hier.B), 3)
                    s = get(plev.byorigin, porg, Int32(0))
                    s == Int32(0) && continue          # unowned space → dropped
                    off = ntuple(d -> Int16(Int(τ[d] - porg[d])), 3)
                    want[child_origin(porg, off, Pc)] = (s, off)
                end
            end
        end
        _n_T = length(want)
        if pol.zoom_r > 0 && lc >= pol.zoom_lmin
            # drop wants outside the zoom sphere; their descendants drop
            # automatically next level (parent vanished → byorigin miss).
            # NESTING-SAFE radius: shrink the sphere with DEPTH so each level's
            # blocks + their ghost shell stay strictly inside the parent's sphere.
            # Otherwise a child near the sphere edge needs a parent NEIGHBOR that
            # the filter dropped at lc-1 → "prolongation under-covered".  The margin
            # per level is the parent (B/2 + ng + nbuf) footprint in box units; it
            # is geometric in depth, so the total shrink is bounded (~2× the coarsest).
            # A child at the sphere edge needs a WHOLE parent-block neighbor for its
            # ghost prolongation.  The filter tests block CENTERS, so the worst case
            # is the 3D DIAGONAL: a kept child's ghost corner reaches
            # √3·(B/2+ng)·dx_l past its center, and the parent block containing that
            # cell has its center up to √3·(B/2)·dx_{l-1} farther — √3·(3B/4+ng/2)
            # parent cells total (= 22.5 for B=16, ng=2), NOT the linear B+ng.  The
            # linear margin under-covered exactly at a dense sphere-edge shell
            # (haloA run 4: ghost at r=0.1245 vs parent keep-radius 0.1207 →
            # "prolongation under-covered").  √3·(B+ng+nbuf) bounds it with room
            # for the nbuf flag dilation; still geometric in depth, total ≲ 3.5×
            # the coarsest term.
            margin = 0.0
            for k in (pol.zoom_lmin + 1):lc
                margin += sqrt(3.0) * (hier.B + hier.ng + pol.nbuf) /
                          (hier.nbase[1] * 2.0^(k - 1))
            end
            reff = max(pol.zoom_r - margin, 0.0)
            r2 = reff^2
            # guard: the depth-shrinking margin can drive reff below one block
            # half-width, so this level is dropped purely by geometry even where
            # the physics flags refinement — warn (once/level) with the zoom_r
            # that would keep this depth alive, so it never silently stalls.
            blk_hw = (hier.B / 2) / (hier.nbase[1] * 2.0^lc)   # box units at lc
            if !isempty(want) && reff < blk_hw && !(lc in _ZOOM_WARNED)
                push!(_ZOOM_WARNED, lc)
                @warn "BlockAMR zoom margin killed refinement at level $lc: " *
                      "effective radius reff=$(round(reff, sigdigits=3)) box < block " *
                      "half-width $(round(blk_hw, sigdigits=3)) (zoom_r=$(pol.zoom_r), " *
                      "margin=$(round(margin, sigdigits=3))). Increase zoom_r to " *
                      "≳ $(round(margin + blk_hw, sigdigits=3)) or set zoom_r=0 and " *
                      "confine by the Jeans/density criterion instead." maxlog = 1
            end
            filter!(want) do kv
                org = kv.first
                d2 = 0.0
                for d in 1:3
                    x = (Float64(org[d]) + hier.B / 2) / Float64(Pc[d])
                    δx = abs(x - pol.zoom_center[d])
                    δx = min(δx, 1.0 - δx)         # periodic
                    d2 += δx * δx
                end
                d2 <= r2
            end
        end
        # SECOND (tighter, deep) sphere — same depth-shrinking nesting margin,
        # measured from zoom_lmin2, so DEEP refinement stays inside the IC high-res
        # region.  Composes with the primary sphere (a want must pass BOTH).
        if pol.zoom_r2 > 0 && lc >= pol.zoom_lmin2
            margin2 = 0.0
            for k in (pol.zoom_lmin2 + 1):lc
                margin2 += sqrt(3.0) * (hier.B + hier.ng + pol.nbuf) /
                           (hier.nbase[1] * 2.0^(k - 1))
            end
            r2b = max(pol.zoom_r2 - margin2, 0.0)^2
            filter!(want) do kv
                org = kv.first
                d2 = 0.0
                for d in 1:3
                    x = (Float64(org[d]) + hier.B / 2) / Float64(Pc[d])
                    δx = abs(x - pol.zoom_center[d]); δx = min(δx, 1.0 - δx)
                    d2 += δx * δx
                end
                d2 <= r2b
            end
        end
        # M21 S2 (lmin >= 1): the first rebuilt level cannot ask its parent level for more blocks (the parent is not rebuilt).  A NEW want whose ghost-grown footprint
        # (±2 parent cells around the child, as in grow_level!) is not covered by the parent's lattice is deferred to the rebuild of a coarser level, which grows the parent
        # (the nbuf dilation of that rebuild guarantees the margin for any front that moves < nbuf/2 parent cells per parent step); the count is REGRID_DEFER[lc].
        # (EVERY rebuilt level lc >= lmin + 1, not only lmin + 1: a deferral at lmin + 1 removes the level-(lmin+1) blocks that the wants of the deeper levels were projected onto, and
        # the same footprint test against the level actually built below it keeps each deeper level properly nested in its parent: `lc == lmin + 1` alone left the real L28P1 state with
        # "prolongation under-covered (nesting violation)" in the first rebuilds under a streamed parent.)
        if lmin >= 1 && lc >= lmin + 1 && !isempty(want)
            Bh_ = hier.B ÷ 2; ndef_ = 0; cur_ = lc + 1 <= length(hier.levels) ? hier.levels[lc + 1] : nothing
            for (org, (ps_, off_)) in collect(want)
                (cur_ !== nothing && haskey(cur_.byorigin, org)) && continue
                po_ = plev.meta[ps_].origin; ok_ = true
                for ck in (-2, Bh_ + 1), cj in (-2, Bh_ + 1), ci in (-2, Bh_ + 1)
                    q_ = ntuple(d -> UInt128(wrapc(Int128(po_[d]) + Int128(off_[d]) + Int128((ci, cj, ck)[d]), plev.P[d])), 3)
                    if lattice_owner(plev, q_, hier.B) == Int32(0); ok_ = false; break; end
                end
                ok_ || (delete!(want, org); ndef_ += 1)
            end
            ndef_ > 0 && (REGRID_DEFER[lc] = ndef_)
        end
        # cascade rate-limit (policy newlev_delay): gate the CREATION of a new
        # level on its parent's age; existing levels are never touched.  At
        # restart the birth registry is empty → all pre-existing levels count
        # as old → the first new deeper level forms immediately, as intended.
        # a not-yet-created level (lc+1 > length) is trivially empty → the
        # newlev gate applies (it IS a brand-new level).  From ICs only level 0
        # exists at the first regrid; the from-restart path preloaded L1+ which
        # masked this out-of-bounds access.
        newlev = lc + 1 > length(hier.levels) || isempty(hier.levels[lc + 1].live)
        if pol.newlev_delay > 0 && !isempty(want) && newlev
            born = get(_LEV_BORN, lc - 1, typemin(Int) ÷ 2)
            Int(hier.nstep[1]) - born < pol.newlev_delay && empty!(want)
        end
        _rgstat !== nothing && (_n_oct > 0 || length(want) > 0) && println("RGWANT L", lc, " nlive_before ", (lc + 1 <= length(hier.levels) ? length(hier.levels[lc + 1].live) : 0), " want_oct ", _n_oct, " want_after_T ", _n_T, " want_final ", length(want),
            " flagged_cells_parent ", (haskey(cnt, lc - 1) ? sum(cnt[lc - 1]) : 0))
        if !isempty(want) && STREAM_BORN[] !== nothing && !haskey(stold, lc)       # M7: a level the policy puts on the host is built pool-less
            lvc = lc + 1 <= length(hier.levels) ? hier.levels[lc + 1] : nothing
            nnew_ = lvc === nothing ? length(want) : count(org -> !haskey(lvc.byorigin, org), keys(want))
            nwant_ = grow_only && lvc !== nothing ? length(union(keys(want), Set(lvc.meta[s].origin for s in lvc.live))) : length(want)
            if _born_wants_stream(hier, lc, nwant_, nnew_)
                sb_ = _born_prepare!(hier, lc)
                stold[lc] = (sb_, Dict{Origin,Int32}(hier.levels[lc + 1].meta[s].origin => s for s in hier.levels[lc + 1].live))
            end
        end
        _tp = _rgp("rebuild.want L$lc", _tp)
        nb_before_ = lc + 1 <= length(hier.levels) ? length(hier.levels[lc + 1].live) : 0
        nch_ = _rebuild_level!(hier, lc, want; resnews, keep = grow_only, fnews, morton = evolve)
        if nch_ > 0                                   # M21 S2 statistics: adds + removes = nch_, adds - removes = the change of the live count
            dlive_ = length(hier.levels[lc + 1].live) - nb_before_
            REGRID_CHG[lc] = ((nch_ + dlive_) ÷ 2, (nch_ - dlive_) ÷ 2)
        end
        _tp = _rgp("rebuild.rebuild_level L$lc (changed $nch_)", _tp)
        changed[lc + 1] = nch_ > 0; _rgstat !== nothing && (_rgstat[lc] = (nch_, length(hier.levels[lc + 1].live)))
        if !isempty(hier.levels[lc + 1].live)
            haskey(_LEV_BORN, lc) || (_LEV_BORN[lc] = Int(hier.nstep[1]))
        else
            delete!(_LEV_BORN, lc)
        end
    end
    _rgstat !== nothing && (println("RGSTAT changed(blocks changed/live) ", join(("L$(l):$(v[1])/$(v[2])" for (l, v) in sort!(collect(_rgstat)) if v[1] > 0), " ")); flush(stdout))
    _toc(hier.be, :rg_rebuild, 0, _tt); _tt = _tic(hier.be)
    tRB = time() - _t1
    _tp = time()
    # Morton slot compaction of the churned levels, coarse→fine (parent remaps
    # cascade), BEFORE the table rebuild — every table references slot ids, and
    # the changed-flag propagation below already re-dirties both l and l+1.
    _prof = haskey(ENV, "BAM_RGPROF")
    tCP = @elapsed if compact
        for lc in 1:Ltarget
            changed[lc + 1] && compact_level!(hier, lc)
        end
        _slim_on(2) && for lc in 1:Ltarget            # slim pools: return the churn slack of the compacted levels
            changed[lc + 1] && shrink_pools!(hier.levels[lc + 1])
        end
    else
        # The slot-stable rebuild (compact = false) leaves the blocks of a changed level in insertion order.  A level that is streamed for the first time in this regrid (born on the
        # host or migrated from the device), or one without the segment layout, is renumbered to Morton order by `stream_level!`; that moves the topology of a pool-less level only,
        # so the host pools have to be built for the final slots: renumber here, before the tables and `_st_restream!` (which places every block by its origin).
        for lc in 1:min(Ltarget, length(hier.levels) - 1)
            (haskey(stold, lc) && changed[lc + 1]) || continue
            compact_level!(hier, lc) && delete!(hier.levels[lc + 1].tabs, :st_compacted)      # (R and O move together: no O := R)
        end
    end
    # gravity_only (DMO): the base level's O-twins are zero-size and there is no
    # hydro flux, so the coarse–fine REFLUX register (build_cf_register! / build_cf_faces)
    # is never consumed — skip it.  It is an O(N_fine·B²) host build that otherwise
    # dominates the regrid (~90% of the tables phase at deep DM refinement: ~4 s of
    # a ~4.4 s tables phase at 100k blocks; regrid ~5-6× faster with it skipped).
    grav_only = isempty(hier.levels[1].Do)
    _toc(hier.be, :rg_compact, 0, _tt); _tt = _tic(hier.be)
    _tp = _rgp("compact", _tp)
    # ADR-0009 S1 (:asyncregrid, gravity-only callers that opt in): the dirty levels' host builds go to CPU threads
    # and are installed lazily (regrid_async.jl); the regrid-time φ ring refresh is then superseded by the caller's
    # per-evaluation refresh + :parent seed (HybridZoom), so it is skipped.
    defer = defer_tables && grav_only
    tTB = @elapsed for l in 0:length(hier.levels)-1
        if changed[l + 1] || (l >= 1 && changed[l])
            if haskey(stold, l)                    # S7: the re-stream builds its own (chunked) tables
                _bump_topo_epoch!(hier.levels[l + 1])
                for k in (:pkey, :pslot, :proint, :dminj, :bsmg, :bsmg_host, :sibphi, :covmask)
                    delete!(hier.levels[l + 1].tabs, k)
                end
            elseif defer
                _defer_level_tables!(hier, l)
            else
                build_level_tables!(hier, l)
                (l >= 1 && !grav_only) && build_cf_register!(hier, l)
            end
        end
    end
    _tp = _rgp("tables(build_level_tables)", _tp)
    fnews !== nothing && (isempty(stold) ? (!isempty(fnews) && _fresh_news!(hier, fnews; chain = true, θ = 0.0f0)) : _fresh_news_prefix!(hier, fnews, minimum(keys(stold)) + 1))
    # φ ring maintenance, coarse→fine (children prolong from refreshed parent
    # rings) — see refresh_phi_ghosts! for why this cannot wait for the solves.
    _tp = _rgp("fresh_news_prefix", _tp)
    _toc(hier.be, :rg_tables, 0, _tt); _tt = _tic(hier.be)
    # S7: re-stream coarse → fine the streamed levels whose topology or parent changed (their pinned pools migrate by
    # block origin, new blocks are prolonged from the parent); then the resident levels under a streamed parent get
    # their new blocks' data through the parent's window
    # M21 S4 (evolve): the resident recipe (`_fresh_news!`, chain) refreshes the R ghosts of EVERY level from `lmin` to the parent of the finest level with new blocks, each from
    # its already refreshed parent.  A streamed level that is not re-streamed itself still has to pass its refreshed parent on: `lnews_` = the finest level with new blocks.
    lnews_ = (evolve && fnews !== nothing) ? maximum((lc for (lc, (a, _)) in REGRID_CHG if a > 0); init = 0) : 0
    for l in sort!(collect(keys(stold)))
        delete!(hier.levels[l + 1].tabs, :st_regrid)
        flip = (fnews !== nothing || evolve) && !(stold[l][1] isa StBorn) && (stold[l][1].shared[:haskids]::Bool) != (l + 2 <= length(hier.levels) && !isempty(hier.levels[l + 2].live))
        kidchg = _st_packparent_on() && l + 2 <= length(changed) && changed[l + 2]      # M11: the packed parent's F set follows its child's topology
        redo_ = changed[l + 1] || (l >= 1 && changed[l]) || flip || kidchg
        chain_ = l <= lnews_ && l - 1 >= _FRESH_ST[].from
        (redo_ || chain_) || continue
        if evolve && l >= 3 && _isstreamed(hier.levels[l]) && _isstreamed(hier.levels[l - 1])      # the exchange of level l-1 reads its parent's stream: the live one (see the re-link below)
            sh_ = _stream(hier.levels[l]).shared; sh_[:pss] === _stream(hier.levels[l - 1]) || (sh_[:pss] = _stream(hier.levels[l - 1]))
        end
        # M10: news prolonged from a refreshed streamed parent.  (evolve: never the parent of `lmin`, re-streamed for its children's change: its R ghosts belong to its own running step,
        # filled at that step's θ, and the θ = 0 of this refresh would be another time)
        (fnews !== nothing && l >= 2 && _isstreamed(hier.levels[l]) && (!evolve || l - 1 >= _FRESH_ST[].from)) && _st_fresh_exchange!(_stream(hier.levels[l]), hier, l - 1, _fth(l - 1), :R)
        _tp = _rgp("restream.pre(fresh exchange) L$l", _tp)
        redo_ || continue
        _st_restream!(hier, l, stold[l][1], stold[l][2]; own = changed[l + 1] || flip, pchanged = l >= 1 && changed[l], keepreg = evolve && !changed[l + 1] && !(l >= 1 && changed[l]), evolve)
        _tp = _rgp("restream L$l", _tp)
    end
    # M21 S2: `_st_restream!` replaces the parent's StreamLevel object (new host pools / ghost-frame pool / engine; the old ones are freed).  A streamed child that is NOT
    # re-streamed in the same regrid (its own topology and its parent's topology are unchanged: only the parent's PARENT changed) keeps `shared[:pss]`, which would then
    # read the parent's old, dead host store: silently stale data on the CPU, a freed array on the GPU.  Re-link every streamed level to the live parent stream.
    PSS_RELINK[1] += 1
    for l in 2:length(hier.levels)-1
        (_isstreamed(hier.levels[l + 1]) && _isstreamed(hier.levels[l])) || continue
        sh_ = hier.levels[l + 1].tabs[:stream].shared; live_ = _stream(hier.levels[l])
        PSS_RELINK[2] += 1
        if sh_[:pss] !== live_
            PSS_RELINK[3] += 1; push!(PSS_STALE_LEVELS, l)
            old_ = sh_[:pss]; PSS_RELINK[4] += all(k -> get(old_.host, k, nothing) === get(live_.host, k, missing), union(keys(old_.host), keys(live_.host))) ? 0 : 1      # stale link whose host pools are NOT the live stream's arrays
        end
        #      # M21 S2b counter: the link found at this point points to a stream that is not the parent's live one
        get(ENV, "BAM_PSS_NORELINK", "0") == "1" && continue                          # DEBUG ONLY: the behaviour before 44c2c8d3 (to measure what the stale link would read)
        sh_[:pss] = live_
    end
    isempty(stold) || (evolve && !_evolve_fullgc()) || device_reclaim!(hier.be, "regrid!after-restream")
    _tp = _rgp("device_reclaim", _tp)          # ONCE per regrid (a full GC + allocator reclaim per re-streamed level cost 17 s of 425 s at C5)
    _exch = Set{Int}()
    for (lc, orgs) in resnews
        (fnews !== nothing && lc >= 2 && _isstreamed(hier.levels[lc])) && (_st_fresh_exchange!(_stream(hier.levels[lc]), hier, lc - 1, _fth(lc - 1), :R); push!(_exch, lc - 1))
        _st_resident_news!(hier, lc, orgs)
    end
    (fnews !== nothing && !isempty(stold)) && _fresh_news_tail!(hier, fnews, minimum(keys(stold)) + 1, _exch; lnews = lnews_)     # M20
    _tp = _rgp("resnews", _tp)
    for l in max(1, lmin + 1):length(hier.levels)-1; phi_off_rebase!(hier, l); end      # per-level φ offsets (phi_offset.jl): re-centre, coarse → fine
    tPH = @elapsed for l in 0:length(hier.levels)-1
        defer && break
        (changed[l + 1] || (l >= 1 && changed[l])) || continue
        if _isstreamed(hier.levels[l + 1])
            _stream_refresh_phi!(hier, l)          # S7: the children read this level's φ ghosts before its next solve
        else
            _st_with_parent!(() -> refresh_phi_ghosts!(hier, l), hier, l)
        end
        _TEST_PHI_REFRESH_HOOK[] === nothing || _TEST_PHI_REFRESH_HOOK[](hier, l)       # TEST-ONLY (layout-a S0): dead-store probe of the φ ghost refresh
    end
    _toc(hier.be, :rg_phi, 0, _tt)
    _tp = _rgp("phi_rebase+refresh", _tp)
    _rgp("TOTAL regrid!", _t0)
    LAST_REGRID_CHANGED[] = any(changed)
    _prof && (println("  regrid phases: flag=$(round(tFLAG,digits=2)) rebuild=$(round(tRB,digits=2)) compact=$(round(tCP,digits=2)) tables=$(round(tTB,digits=2)) phi=$(round(tPH,digits=2)) s"); flush(stdout))
    return nothing
end

"""
    grow_level!(hier, l, pol; jeans_coef = 0.0) -> nadded

Enzo/RAMSES-style PER-SUBSTEP refinement (`RebuildHierarchy` in every
`EvolveLevel` step / `refine_fine` in every `amr_step`): flag level `l` on the
gas + Jeans criteria and immediately add any missing level-`l+1` child blocks —
GROW-ONLY, so deeper levels stay nested by construction and no data is ever
destroyed mid-W-cycle.  This closes the refinement-latency gap that builds the
Truelove-wall: with root-cadence regridding the deepest level evolves up to
`REGRIDN` root steps (2^l substeps each) of pileup before the next level can
appear — a free-fall time of over-compression, grid-scale shocking to 10⁵-10⁶ K
and collisional-ionization relics (the super-ceiling xe zones).  Called at the
top of every `advance_level_w!` substep, the latency drops to ONE substep of
the flagging level, and a collapse can cascade several new levels within a
single root step (the recursion grows `l+2` at the child's own entry).

Deliberately NOT here (root-cadence `regrid!` keeps them): derefinement, the
DM criterion (walls are gas-driven; per-substep deposits are wasted work),
cross-parent flag projection, and compaction.  New children are accepted only
where the level-`l` lattice covers their ghost-grown footprint (always true at
the collapse interior where walls form); edge candidates wait for `regrid!`.
"""
function grow_level!(hier::AMRHierarchy, l::Int, pol::BlockRefinementPolicy;
                     jeans_coef::Real = 0.0, jeans_efix::Real = 0.0,
                     on_newlevel = nothing)
    _ensure_all_tables!(hier)
    Ltarget = min(pol.lmax, hier.Lcap)
    l + 1 <= Ltarget || return 0
    l >= pol.must_refine_lmax || return 0     # static IC mesh: root cadence only
    lev = hier.levels[l + 1]
    isempty(lev.live) && return 0
    # gas + Jeans flags (parts = nothing ⇒ the DM term is off in _criterion_flags)
    # M20: with a DM-driven policy (replace mode) the root regrid flags with `parts` present: levels beyond the particle depth have NO DM term and NO gas density term
    # (`_gas_density_thr` = Inf), only Jeans.  Without particles here the gas term would flag every dense cell -> same flags only there; above the particle depth the DM term is needed: root cadence.
    dmrep = pol.dm_criterion && pol.dm_thresh == 0 && !DEEP_GAS_TERM[]
    (dmrep && l <= _plmax_default(hier)) && return 0
    F, cnt = _criterion_flags(hier, l, pol; parts = nothing, mass_code = 0.0,
                              jeans_coef, jeans_efix, gas_off = dmrep)
    sum(cnt) == 0 && return 0
    nbuf = pol.nbuf
    _run_copy!(lev.be, _tabt(lev, :sib), F, F, lev.nd, lev.stride)
    G = device_zeros(lev.be, UInt8, (lev.cap * lev.stride,))
    _dilate_flags_k!(lev.be)(G, F, lev.live_d, Int32(nbuf), Int32(lev.B),
                             Int32(lev.ng), Int32(lev.nd), Int32(lev.stride);
                             ndrange = length(lev.live) * lev.B^3)
    nb = length(lev.live)
    o = device_zeros(lev.be, UInt8, (8 * nb,))
    _octant_any_k!(lev.be)(o, G, lev.live_d, Int32(lev.B), Int32(lev.ng),
                           Int32(lev.nd), Int32(lev.stride); ndrange = 8 * nb)
    ho = Array(o)
    Bh = hier.B ÷ 2
    Pc = level_period(hier.nbase, l + 1)
    clev = l + 2 <= length(hier.levels) ? hier.levels[l + 2] : nothing
    # zoom-sphere radii with the standard depth-shrinking nesting margins
    reff2 = Inf
    if pol.zoom_r > 0 && l + 1 >= pol.zoom_lmin
        margin = sum(sqrt(3.0) * (hier.B + hier.ng + nbuf) /
                     (hier.nbase[1] * 2.0^(k - 1)) for k in (pol.zoom_lmin + 1):(l + 1);
                     init = 0.0)
        reff2 = max(pol.zoom_r - margin, 0.0)^2
    end
    reff2b = Inf
    if pol.zoom_r2 > 0 && l + 1 >= pol.zoom_lmin2
        margin2 = sum(sqrt(3.0) * (hier.B + hier.ng + nbuf) /
                      (hier.nbase[1] * 2.0^(k - 1)) for k in (pol.zoom_lmin2 + 1):(l + 1);
                      init = 0.0)
        reff2b = max(pol.zoom_r2 - margin2, 0.0)^2
    end
    insphere(corg, r2) = begin
        r2 === Inf && return true
        d2 = 0.0
        for d in 1:3
            x = (Float64(corg[d]) + hier.B / 2) / Float64(Pc[d])
            δx = abs(x - pol.zoom_center[d]); δx = min(δx, 1.0 - δx)
            d2 += δx * δx
        end
        d2 <= r2
    end
    want = Dict{Origin,Tuple{Int32,NTuple{3,Int16}}}()
    nnew = 0
    for (bi, s) in enumerate(lev.live)
        bits = UInt8(0)
        for oo in 0:7
            ho[8 * (bi - 1) + oo + 1] != 0 && (bits |= UInt8(1) << oo)
        end
        bits == 0x00 && continue
        org = lev.meta[s].origin
        for oo in 0:7
            (bits >> oo) & 0x01 == 0x01 || continue
            off = ntuple(d -> Int16(((oo >> (d - 1)) & 1) * Bh), 3)
            corg = child_origin(org, off, Pc)
            clev !== nothing && haskey(clev.byorigin, corg) && continue
            (insphere(corg, reff2) && insphere(corg, reff2b)) || continue
            # margin: the child's ghost-grown footprint (±2 level-l cells around
            # [org+off, org+off+Bh)) must be lattice-covered at level l
            ok = true
            for ck in (-2, Bh + 1), cj in (-2, Bh + 1), ci in (-2, Bh + 1)
                q = ntuple(d -> UInt128(wrapc(Int128(org[d]) + Int128(off[d]) +
                                              Int128((ci, cj, ck)[d]), lev.P[d])), 3)
                if lattice_owner(lev, q, hier.B) == Int32(0)
                    ok = false; break
                end
            end
            ok || continue
            want[corg] = (s, off)
            nnew += 1
        end
    end
    nnew == 0 && return 0
    # Enzo-style INTERPOLATED OUTPUT hook: the deepest, most-informative state a
    # run ever holds is the instant just BEFORE a new level is born (the old
    # deepest level is fully evolved and NOT yet superseded by a wall-adjacent
    # newcomer).  The callback fires exactly once per level birth, before any
    # topology change; levels sit within one coarse substep of each other
    # (fine-first W-cycle), which is the same skew Enzo's interpolated outputs
    # carry.  Restart checkpoints stay at root cadence — this is for outputs.
    if on_newlevel !== nothing && (clev === nothing || isempty(clev.live))
        on_newlevel("preL$(l + 1)")
    end
    if clev !== nothing            # persistence: existing children must survive
        for cs in clev.live
            m = clev.meta[cs]
            want[m.origin] = (m.parent, m.offset)
        end
    end
    fnews = (fresh_pghost() && !_isstreamed(lev) && !_isstreamed(hier.levels[l + 1]) && !isempty(hier.levels[1].Do) && !any(_isstreamed, hier.levels)) ? Dict{Int,Vector{Origin}}() : nothing
    _rebuild_level!(hier, l + 1, want; fnews)
    haskey(_LEV_BORN, l + 1) || (_LEV_BORN[l + 1] = Int(hier.nstep[1]))
    build_level_tables!(hier, l + 1)
    build_cf_register!(hier, l + 1)
    if l + 3 <= length(hier.levels) && !isempty(hier.levels[l + 3].live)
        build_level_tables!(hier, l + 2)   # child tables reference the grown parent
        build_cf_register!(hier, l + 2)
    end
    fnews !== nothing && !isempty(fnews) && _fresh_news!(hier, fnews; chain = false, θ = GHOST_TH[])
    refresh_phi_ghosts!(hier, l + 1)
    return nnew
end

"Rebuild one level's block set from its `want` footprint map; returns adds+frees."
function _rebuild_level!(hier::AMRHierarchy, lc::Int,
                         want::Dict{Origin,Tuple{Int32,NTuple{3,Int16}}}; resnews = nothing, keep::Bool = false, fnews = nothing, morton::Bool = false)
    plev = hier.levels[lc]
    lev  = ensure_level!(hier, lc)
    isempty(want) || _st_revive_resident!(hier, lc, morton)      # M21: a level emptied while streamed and now born resident (`morton` = evolve)
    # ADR-0009 S7: a streamed level — metadata + scales only; S8: also a level born pool-less under `defer_pools` (memory
    # mode :stream) that is not streamed yet — its data is created by `stream_level!` (zero; HybridZoom's `init = :parent`
    # solves and the deposits rewrite everything they read)
    pl = haskey(lev.tabs, :st_regrid) || (haskey(lev.tabs, :deferred) && isempty(lev.phi) && !_isstreamed(lev))
    pstr = !pl && haskey(plev.tabs, :st_regrid)          # a resident level under a streamed parent: data after re-stream
    # persistence: free vanished, create missing (data via interior prolongation).
    # BATCHED: per-block sync_live! (device upload of `live`) and the remove-scan
    # (findall over `live`) are each O(nlive) — doing them per add/remove made a
    # bulk regrid O(blocks²) (the 15 s L13 build).  Instead defer both: unregister +
    # free vanished, rebuild `live` in ONE filter!, add with sync=false, sync ONCE.
    nchg = 0
    nremoved = 0
    for s in (keep ? Int32[] : lev.live)      # keep (grow-only regrid): never derefine
        if !haskey(want, lev.meta[s].origin)
            remove_block!(hier, lc, s; sync = false, defer_live = true); nremoved += 1
        end
    end
    if nremoved > 0
        filter!(s -> isalive(lev.meta[s]), lev.live)   # one O(nlive) pass drops the freed slots
        nchg += nremoved
    end
    if _slim_on(16) && !pl                    # pre-size: ONE exact pool allocation for all new blocks instead of ~log_1.25 incremental grows
        nnew = count(org -> !haskey(lev.byorigin, org), keys(want))
        need = length(lev.live) + max(nnew, length(lev.freelist))
        need > lev.cap && reserve!(lev, need)
    end
    news = Int32[]; norgs = Origin[]
    for (org, (p, off)) in want
        haskey(lev.byorigin, org) && continue
        push!(news, add_block!(hier, lc, p, Int.(off); sync = false)); push!(norgs, org)
        nchg += 1
    end
    if haskey(lev.tabs, :seg)          # layout (a) S1: rebalance / apply the block moves, live = the layout's rank order; news follow their moves
        L_ = lev.tabs[:seg]::SegLayout
        (nchg > 0 && get(ENV, "BAM_SEG_REBALANCE", "1") == "1") && seg_rebalance!(L_)
        mv_ = seg_flush!(hier, lc)
        for i in eachindex(news); news[i] = lev.byorigin[norgs[i]]; end      # a later split / merge may have moved a NEW block: `seg_flush!` returns only the net move of the ORIGINAL blocks, so re-read every new slot (M21 S2: was `isempty(mv_) ||`, which left stale slots when only fresh blocks moved)
        (nchg > 0 && haskey(lev.tabs, :st_regrid)) && (lev.tabs[:st_compacted] = true)      # the re-stream applies O := R (as after the Morton compaction)
    end
    if morton && (nremoved > 0 || !isempty(news)) && !haskey(lev.tabs, :seg)
        # M21 S2 (no compaction): keep the launch list and the tile registry in Morton RANK order, as the compacted and the segmented layouts do, so that every order-dependent
        # table build / summation sees the blocks in the same sequence whatever the slot numbering (streamed == resident bitwise)
        sort!(lev.live; by = s -> _morton(lev.meta[s], lev.B))
        empty!(lev.tilemap); empty!(lev.byorigin)
        for s in lev.live; _register!(lev, s); end
    end
    (nremoved > 0 || !isempty(news)) && sync_live!(lev)   # single device upload
    if !isempty(news)
        # recycled slots first: kill the dead block's data in EVERY pool —
        # readers before the next ghost fill (the news prolongation stencil
        # one cell into a NEW parent's ghost ring; the children's Dirichlet
        # φ refill) must never see it.
        pl || zero_slots!(lev, news)
        # new blocks inherit their parent's class scales (power-of-two, so the
        # prolongation ratio is exact); update_scales! re-windows them later.
        hDsc = Array(lev.Dsc); hSsc = Array(lev.Ssc); hEsc = Array(lev.Esc); hGsc = Array(lev.Gsc)
        pDsc = Array(plev.Dsc); pSsc = Array(plev.Ssc); pEsc = Array(plev.Esc); pGsc = Array(plev.Gsc)
        for s in news
            p = lev.meta[s].parent
            hDsc[s] = pDsc[p]; hSsc[s] = pSsc[p]; hEsc[s] = pEsc[p]; hGsc[s] = pGsc[p]
        end
        copyto!(lev.Dsc, hDsc); copyto!(lev.Ssc, hSsc); copyto!(lev.Esc, hEsc); copyto!(lev.Gsc, hGsc)
        if pl || pstr
            pstr && resnews !== nothing && append!(get!(Vector{Origin}, resnews, lc), [lev.meta[s].origin for s in news])
            for s in news; lev.meta[s].flags &= ~FLAG_NEW; end
            return nchg
        end
        if fnews !== nothing                      # BAM_FRESH_PGHOST: prolong AFTER the tables exist, from a ghost-refreshed parent (_fresh_news!)
            append!(get!(Vector{Origin}, fnews, lc), [lev.meta[s].origin for s in news])
            for s in news; lev.meta[s].flags &= ~FLAG_NEW; end
            return nchg
        end
        _prolong_news!(hier, lc, news)
        return nchg
    end
    return nchg
end

"""
BAM_FRESH_PGHOST=1 (default 0 = the historical behaviour, bit-identical): children read their PARENT's ghost cells (prolongation slope taps
across a parent-block face) only after a normal ghost exchange of the parent (sibling copy + C/F prolongation + boundary conditions) at the
current time level — instead of whatever stale values were carried through the R/O swap / stash.  An approved, deliberate change of the
discrete solution (M9).
"""
fresh_pghost() = get(ENV, "BAM_FRESH_PGHOST", "0") == "1"
const _FRESH_ST = Ref((from = 0, th = 0.0f0))
@inline _fth(j::Int) = j == _FRESH_ST[].from ? _FRESH_ST[].th : 0.0f0     # θ at which level j's ghost shell is refreshed for the news of level j+1
const GHOST_TH = Ref(0.0f0)     # time level (θ of the level's own parent interval) at which grow_level! refreshes the parent's R ghosts

# New blocks (by origin, per level) are prolonged coarse→fine AFTER the tables exist, each from a parent whose ghost shell was just refreshed.
# `chain` (root regrid): refresh levels 0..lmax-1 coarse→fine; else (mid-W-cycle grow) only the direct parent: its own parent chain was refreshed
# by the parent-first pre-children exchange.
# ghost refresh of level j through the window of its streamed parent when it has one (`_st_with_parent!` is the identity otherwise)
_fill_ghosts_pw!(hier::AMRHierarchy, j::Int, θ::Real) = j >= 1 ? _st_with_parent!(() -> fill_ghosts!(hier, j; θ, buf = :R), hier, j) : fill_ghosts!(hier, j; θ, buf = :R)
function _fresh_news!(hier::AMRHierarchy, fnews::Dict{Int,Vector{Origin}}; chain::Bool, θ::Float32)
    lmax = maximum(keys(fnews))
    for j in (chain ? _FRESH_ST[].from : lmax - 1):lmax - 1
        _isstreamed(hier.levels[j + 1]) && continue
        _fill_ghosts_pw!(hier, j, (chain ? _fth(j) : θ))      # (M21 S2: level j may sit under a streamed parent: its window)
        if haskey(fnews, j + 1)
            lev = hier.levels[j + 2]
            _prolong_news!(hier, j + 1, Int32[lev.byorigin[o] for o in fnews[j + 1]])
        end
    end
    return nothing
end

# M10: root regrid with streamed levels: refresh the ghosts of every RESIDENT level above the first streamed one (coarse→fine, news of a resident
# level prolonged right after its parent's exchange), so a streamed level's re-stream prolongs its news from a refreshed parent.
function _fresh_news_prefix!(hier::AMRHierarchy, fnews::Dict{Int,Vector{Origin}}, s::Int)     # s = Julia index of the first (re-)streamed level
    # M20: a resident level with a RESIDENT parent below the first streamed level (lc >= s: the subcycling levels kept on the device under a streamed
    # root-cadence prefix) gets its news after the re-streams, `_fresh_news_tail!`; here only the levels above the first streamed one
    for j in _FRESH_ST[].from:(s - 2)
        _fill_ghosts_pw!(hier, j, _fth(j))
        if haskey(fnews, j + 1)
            lev = hier.levels[j + 2]
            _prolong_news!(hier, j + 1, Int32[lev.byorigin[o] for o in fnews[j + 1]])
        end
    end
    return nothing
end

# M20: news of resident levels lc >= s whose parent is resident too (the parent itself may be a resident level under a streamed one: its ghosts then come
# through the streamed grandparent's window).  Ascending, after the re-streams and the news of the resident levels directly under a streamed parent
# (`resnews`): each parent's ghost shell is refreshed from its (now final) data, then the news are prolonged from it — the same recipe as `_fresh_news!`.
function _fresh_news_tail!(hier::AMRHierarchy, fnews::Dict{Int,Vector{Origin}}, s::Int, exchanged::Set{Int}; lnews::Int = 0)
    # `lnews` > 0 (M21 S4, evolve): the whole chain of resident parents down to the parent of level `lnews`, news or not, as `_fresh_news!` does
    for lc in sort!(collect(union(Set(k for k in keys(fnews) if k >= s), Set(k for k in max(s, _FRESH_ST[].from + 1):lnews if !_isstreamed(hier.levels[k])))))
        j = lc - 1
        _isstreamed(hier.levels[j + 1]) && error("BAM_FRESH_PGHOST: level $lc gets regrid news below the streamed level $j (unsupported)")
        if j >= 1 && _isstreamed(hier.levels[j]) && !((j - 1) in exchanged)      # `exchanged`: streamed levels whose ghosts were refreshed already
            _st_fresh_exchange!(_stream(hier.levels[j]), hier, j - 1, _fth(j - 1), :R); push!(exchanged, j - 1)
        end
        j >= 1 && _st_with_parent!(() -> fill_ghosts!(hier, j; θ = _fth(j), buf = :R), hier, j)
        j == 0 && fill_ghosts!(hier, 0; θ = _fth(0), buf = :R)
        haskey(fnews, lc) || continue
        lev = hier.levels[lc + 1]
        _prolong_news!(hier, lc, Int32[lev.byorigin[o] for o in fnews[lc]])
    end
    return nothing
end

# Interior prolongation of the NEW blocks `news` of level `lc` from level lc-1 (gas R limited-linear with scales, species, φ seed).
function _prolong_news!(hier::AMRHierarchy, lc::Int, news::Vector{Int32})
    plev = hier.levels[lc]; lev = hier.levels[lc + 1]
    if true
        tab = to_device_table(lev.be, build_prolong_jobs(lev, plev; interior = true,
                                                         only_slots = news))
        # BAM_EVAR=internal: new blocks get Tau REBUILT from prolonged Ge+KE
        # (RAMSES interpol_var=1), not interpolated as the KE-dominated total.
        evar_int = get(ENV, "BAM_EVAR", "total") == "internal" &&
                   !isempty(gasfields(lev)[5])
        for (fi, (fd, fR, scd, scs)) in enumerate(zip(gasfields(lev), gasfields(plev),
                                                      classes(lev), classes(plev)))
            isempty(fd) && continue     # gravity_only: unused hydro pool (zero-size) — skip
            (evar_int && fi == 5) && continue
            _run_prolong!(lev.be, tab, fd, fR, fR, 0.0f0, lev.nd, lev.stride, scd, scs)
        end
        if evar_int && tab.total > 0
            _reconstruct_tau_k!(lev.be)(gasfields(lev)..., lev.Dsc, lev.Ssc,
                                        lev.Esc, lev.Gsc, tab.jobs, tab.cellstart,
                                        Int32(tab.njobs), Int32(lev.nd),
                                        Int32(lev.stride); ndrange = tab.total)
        end
        for (sd, sR) in zip(lev.sp, plev.sp)
            _run_prolong!(lev.be, tab, sd, sR, sR, 0.0f0, lev.nd, lev.stride)
        end
        # φ seed: recycled slots carry a DEAD block's stale potential — a
        # garbage warm start the RB sweeps cannot recover from regionally
        # (the bamr256L10 Tau runaway ~10 steps after heavy de-refinement:
        # wrong φ → runaway kicks → f16 Tau rot, invisible to max_signal).
        # Prolong the parent's converged φ instead; Dirichlet+sweeps refine it.
        phi_off_ensure!(hier, lc)
        _phi_seed!(lev.be, tab, lev.phi, plev.phi, lev.nd, lev.stride, _phi_delta(lev, plev))
        for s in news
            lev.meta[s].flags &= ~FLAG_NEW
        end
    end
    return nothing
end
