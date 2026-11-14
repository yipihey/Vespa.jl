# blockamr_cicass.jl — CICASS high-z cosmology on the BlockAMR hierarchy.
#
# The whole gas problem runs in BlockAMR (level 0 fully tiles the box; dynamic
# refinement above it), in RAMSES super-comoving units where the hydro is PLAIN
# (patch_cosmo.jl): cosmology enters only through (a) the dτ↔a stepping, (b) the
# Poisson source 1.5·Ωm·a·δ, and (c) the per-a unit scalings fed to the
# chemistry.  MultiCode supplies the CICASS ICs, the cosmology, the DM particle
# SoA and the output conventions; gravity reuses the patchgrid topgrid model:
# a global FFT solve of the composite (gas + DM-CIC) δ seeds the level-1
# Dirichlet BCs (phi_from_global!), levels ≥ 1 solve natively (red-black on
# block unions) with per-level DM particle deposits (use_dm).
#
#   BACKEND=cuda BAM_NGRID=32 BAM_LMAX=2 CIC_ZSTART=1000 CIC_ZEND=600 \
#     julia --project=lib/MultiCode/test lib/MultiCode/examples/blockamr_cicass.jl
#
# v1 notes: particle KDK uses the root-step φ for both kicks; P(k) output is
# deferred — the phase dump feeds the H2(ρ) scatter pipeline.  Compton momentum
# DRAG (CIC_COMPTON_DRAG=1, default on): peculiar velocities damp toward the
# global mass-weighted bulk by exp(−Γ/H·Δln a), with the mean x_e refreshed from
# the level-0 species every 10 steps (Compton COOLING lives in the chemistry).

using MultiCode, BlockAMR, CICASSLib, Printf
import PoissonKernels, ChemistryKernels, EmissionKernels
try; @eval using CUDA; catch; end
include(joinpath(@__DIR__, "music_ic.jl"))   # BAM_IC=music: Planck18 grafic ICs
include(joinpath(@__DIR__, "camb_ic.jl"))     # BAM_IC=camb:  sub-percent CAMB-normalized ICs
include(joinpath(@__DIR__, "jeans_profile.jl"))   # radial profiles on each new level

# read a MULTI-MASS DM particle binary (read_music_zoom.py format): Int64 Np,
# Float64 box, zstart, then Float32[pos 3Np (xyz-interleaved) | vel 3Np | mass Np].
# Used by BAM_IC=zoom: the 5-level zoom's fine halo-region DM (from all grafic
# levels), so the target halo is resolved as a proper zoom, not a uniform base.
function read_multimass_dm(path)
    io = open(path, "r"); Np = Int(read(io, Int64))
    box = read(io, Float64); zstart = read(io, Float64)
    raw = read!(io, Vector{Float32}(undef, 7Np)); close(io)
    posv = @view raw[1:3Np]; velv = @view raw[3Np+1:6Np]
    px = mod.(@view(posv[1:3:end]), 1f0); py = mod.(@view(posv[2:3:end]), 1f0); pz = mod.(@view(posv[3:3:end]), 1f0)
    vx = collect(@view velv[1:3:end]); vy = collect(@view velv[2:3:end]); vz = collect(@view velv[3:3:end])
    pmass = collect(@view raw[6Np+1:7Np])
    return (; Np, box, zstart, px, py, pz, vx, vy, vz, pmass)
end

const BE      = Symbol(get(ENV, "BACKEND", "cpu"))
const NGRID   = parse(Int, get(ENV, "BAM_NGRID", "32"))
const BBLK    = parse(Int, get(ENV, "BAM_B", "16"))
const LMAX    = parse(Int, get(ENV, "BAM_LMAX", "2"))
const DTHRESH = parse(Float64, get(ENV, "BAM_DTHRESH", "1.5"))   # gas overdensity ρ/ρ̄_b
const REGRIDN = parse(Int, get(ENV, "BAM_REGRID", "4"))
const COMPACT = get(ENV, "BAM_COMPACT", "1") == "1"   # Morton slot compaction at regrid
const CKPTN   = parse(Int, get(ENV, "BAM_CKPT", "0"))     # checkpoint every N root steps (0=off)
const RESTART = get(ENV, "BAM_RESTART", "")               # checkpoint path to resume from
const PREC    = get(ENV, "BAM_PREC", "f16") == "f32" ? Float32 : Float16  # gas field storage precision
const STOPL   = parse(Int, get(ENV, "BAM_STOPLEVEL", "99"))  # stop once this level populates
const NSWEEP  = parse(Int, get(ENV, "BAM_NSWEEP", "30"))
const LFAC    = parse(Float64, get(ENV, "BAM_LFAC", "4.0"))   # threshold ×lfac per level
# Deepest level receiving DIRECT DM particle deposits.  Topgrid-mass particles
# CIC-deposited at level l are 8^l-amplified point sources (one particle per
# 2^3l fine cells) — beyond l≈1 the shot noise spikes the level Poisson solves
# until the kicks blow up (the z≈15 NaN of the first L4 run).  Deeper levels see
# DM through their Dirichlet boundaries, the correct treatment for particles far
# below their native resolution (gas dominates collapsed cores anyway).
const LDM     = parse(Int, get(ENV, "BAM_LDM", "1"))
const DTFF    = parse(Float64, get(ENV, "BAM_DTFF", "0.25"))   # free-fall dτ cap
const DTACC   = parse(Float64, get(ENV, "BAM_DTACC", "0.5"))   # acceleration dτ cap k·√(2dx/|g|) (Enzo dt_accel; 0=off)
const MEMMODE = Symbol(get(ENV, "BAM_MEM", "device"))          # device | managed (out-of-core)
const DMCRIT  = get(ENV, "BAM_DMCRIT", "0") == "1"             # refine on TOTAL matter (gas+DM)
const MREFINE = parse(Float64, get(ENV, "BAM_MREFINE", "8.0")) # DMCRIT: particles/base-cell
                                                              # to refine (quasi-Lagrangian,
                                                              # RAMSES m_refine; threshold ×8/level)
# JEANS REFINEMENT (Truelove): resolve the local Jeans length by ≥ BAM_JEANS cells
# — refine cell if λ_J < BAM_JEANS·dx.  256 = capture a cooling halo's collapse to
# many extra levels.  OR'd with the density/DM criterion; confine deep refinement to
# the high-res region with BAM_ZOOM (+ BAM_ZOOM_TRACK to retarget the sphere onto the
# baryon peak each regrid).  BAM_PROFILE_ON_LEVEL dumps a radial profile around the
# baryon density max each time a new deepest level is triggered (default on if Jeans).
const JEANS   = parse(Float64, get(ENV, "BAM_JEANS", "0.0"))
const JEANSRHO = parse(Float64, get(ENV, "BAM_JEANS_RHO", "100.0"))  # gas overdensity floor (×gas mean) for Jeans — confines it to collapsing cores
# deepest raw DM CIC deposit level (Enzo MaximumGravityRefinementLevel): deeper
# levels PC-inject the parent's SMOOTH dm.  DEFAULT = the IC finest level (MRLMAX,
# the deepest level where the fine tier is still ≳1 particle/cell) so raw CIC
# never spikes below the DM sampling scale — a coarse/fine particle in a deep
# gas-refined cell is a point-mass comb (ρ_spike = m_p/dx_l³ ×8 per level) whose
# ∇φ two-body kick bypasses every hydro guard → the deep-core garbage-T cells.
# 99 (or explicit BAM_LDMAX) restores the old deposit-everywhere behaviour.
const LDMAX    = parse(Int, get(ENV, "BAM_LDMAX",
                                let m = parse(Int, get(ENV, "BAM_MRLMAX", "0")); m > 0 ? string(m) : "99" end))
const VPCAP    = parse(Float64, get(ENV, "BAM_VPCAP", "0"))  # absolute particle |v| cap per component (code units; 0=off) — the particle twin of BAM_SMAXCAP
const ZTRACK  = get(ENV, "BAM_ZOOM_TRACK", "0") == "1"
const ZOOMDM  = get(ENV, "BAM_ZOOM_DM", "")   # multi-mass DM binary → 5-level zoom (fine halo DM); gas still from BAM_MUSIC_DIR base level
const MRLMAX  = parse(Int, get(ENV, "BAM_MRLMAX", "0"))  # keep the IC zoom mesh static-refined to L(MRLMAX) (must-refine; 0=adaptive)
const PROFLV  = get(ENV, "BAM_PROFILE_ON_LEVEL", JEANS > 0 ? "1" : "0") == "1"
const BOXMPCH = parse(Float64, get(ENV, "CIC_BOX", "0.128"))
const ZSTART  = parse(Float64, get(ENV, "CIC_ZSTART", "1000.0"))
const ZEND    = parse(Float64, get(ENV, "CIC_ZEND", "600.0"))
const VBC     = parse(Float64, get(ENV, "CIC_VBC", "0.0"))
const MAXEXP  = parse(Float64, get(ENV, "CIC_MAXEXP", "0.02"))
const OMEGAM  = parse(Float64, get(ENV, "CIC_OMEGAM", "0.27"))
const OMEGAB  = parse(Float64, get(ENV, "CIC_OMEGAB", "0.046"))
const HCONST  = parse(Float64, get(ENV, "CIC_H0", "71.0"))
const GAMMA   = 5.0 / 3.0
# Enzo JeansRefinementColdTemperature analog: evaluate λ_J at this FIXED T [K]
# instead of the cell temperature — the Jeans criterion becomes monotone in
# density, so shock/wall heating can never relax refinement (0 = live T).
const JEANSTFIX = parse(Float64, get(ENV, "BAM_JEANS_TFIX", "0"))
# code specific internal energy at T = JEANSTFIX (a-dependent: supercomoving units)
function jeans_efix_code(c, a)
    u = MultiCode.cosmo_units(c, a)
    T2K = (u.l / u.t)^2 * 1.21148e-8
    return JEANSTFIX / ((GAMMA - 1) * 1.22 * T2K)
end
const DODRAG  = get(ENV, "CIC_COMPTON_DRAG", "1") == "1"
const TAG     = get(ENV, "CIC_TAG", "_bamr$(NGRID)")
const REPORTS = MultiCode.run_dir("bamr")

function main()
    c = MultiCode.Cosmo(; Om = OMEGAM, OL = 1 - OMEGAM, h0 = HCONST, box = BOXMPCH,
                        Ob = OMEGAB, Or = 4.15e-5 / (HCONST/100)^2)
    a  = MultiCode.z_to_a(ZSTART); a_end = MultiCode.z_to_a(ZEND)
    u0 = MultiCode.cosmo_units(c, a)
    @printf("BlockAMR CICASS: %d³ (B=%d, lmax=%d) box=%.4f Mpc/h  z=%.0f→%.0f  [%s mem=%s]\n",
            NGRID, BBLK, LMAX, BOXMPCH, ZSTART, ZEND, BE, MEMMODE); flush(stdout)
    BlockAMR.set_memory_mode!(MEMMODE)   # before ANY pool allocation (out-of-core)

    # ── ICs: CICASS realization, or restart from a checkpoint ──
    μ = 1.22
    local hier, parts, mass_code, xHII0, Np
    if RESTART != ""
    hier, ex = BlockAMR.load_checkpoint(RESTART; backend = BE, Lcap = LMAX, T = PREC)
    devr = v -> BlockAMR.to_device(hier.be, v, Float32)
    parts = (px = devr(ex.px), py = devr(ex.py), pz = devr(ex.pz),
             vx = devr(ex.vx), vy = devr(ex.vy), vz = devr(ex.vz))
    # mass_code: multi-mass zoom saves a host Vector (backend-portable checkpoint,
    # no CUDA needed to deserialize) → move to device; uniform mass is a scalar.
    Np = length(ex.px)
    mass_code = ex.mass_code isa AbstractVector ? devr(ex.mass_code) : ex.mass_code
    a = ex.a; xHII0 = ex.xe_mean
    @printf("RESTART %s: z=%.3f  nstep=%d  blocks=%s\n", RESTART, 1/a - 1,
            Int(hier.nstep[1]),
            string([length(hier.levels[l+1].live) for l in 0:length(hier.levels)-1]))
    flush(stdout)
    else
    # ── ICs: CICASS streaming (default) OR MUSIC grafic (BAM_IC=music, Planck18
    #    z=1000 two-fluid: DM kicked, baryons Silk-damped + at rest) ──
    if get(ENV, "BAM_IC", "cicass") == "camb"
        snap = CambIC.read_camb_ic(ENV["BAM_CAMB_IC"])   # sub-percent CAMB-normalized
        getδb = s -> reshape(s.gas_delta, s.n, s.n, s.n)
        @printf("CAMB ICs from %s: box=%.3f Mpc/h z=%.0f Np=%d (sub-percent P(k))\n",
                ENV["BAM_CAMB_IC"], snap.box, snap.zinit, snap.Np); flush(stdout)
    elseif get(ENV, "BAM_IC", "cicass") == "music"
        mdir = ENV["BAM_MUSIC_DIR"]                 # a grafic level_XXX directory
        snap = MusicIC.read_music_grafic(mdir)
        getδb = s -> reshape(s.gas_delta, s.n, s.n, s.n)
        @printf("MUSIC ICs from %s: box=%.3f Mpc/h z=%.0f Np=%d\n",
                mdir, snap.box, snap.zinit, snap.Np); flush(stdout)
    else
        r = MultiCode.run_cicass_streaming(; vbc = VBC, boxlength = BOXMPCH,
                                           zstart = ZSTART, ngrid = NGRID)
        snap = CICASSLib.read_snapshot(r.output)
        getδb = s -> CICASSLib.grid3d(s, s.gas_delta)
    end
    ts = CICASSLib.thermal_state(ZSTART)
    xHII0 = ts.x_e; Tg0 = ts.T_gas
    eint0 = Tg0 / ((GAMMA - 1) * μ * u0.T2)
    vconv = 1.0e5 / u0.v

    hier = AMRHierarchy(; nbase = (NGRID, NGRID, NGRID), B = BBLK, backend = BE,
                        T = PREC, nsp = 2, gamma = GAMMA, cfl = 0.3,
                        Lcap = LMAX,
                        scheme = Symbol(get(ENV, "BAM_SCHEME", "rk2")))
    lev0 = init_base_level!(hier); build_level_tables!(hier, 0)

    # BAM_SHIFT="sx,sy,sz" (INTEGER topgrid cells): periodically roll the gas grids
    # and shift all particle positions by the same fraction — centers a near-edge
    # zoom target (validated config), exact for the gas because the shift is whole
    # cells.  Applied to δb/gas_vel here and to the DM positions below.
    SHIFTC = Int.(parse.(Float64, split(get(ENV, "BAM_SHIFT", "0,0,0"), ",")))
    shf = Float32.(SHIFTC ./ NGRID)
    # gas → level-0 pools (host stage in the pool layout, then encode)
    δb = getδb(snap); gv = snap.gas_vel
    if any(!=(0), SHIFTC)
        δb = circshift(δb, SHIFTC)
        gvs = similar(gv)
        for d in 1:3
            gvs[:, d] = vec(circshift(reshape(view(gv, :, d), NGRID, NGRID, NGRID), SHIFTC))
        end
        gv = gvs
        @printf("position shift: %s cells (%.4f,%.4f,%.4f box)\n", string(SHIFTC), shf...)
    end
    n = lev0.cap * lev0.stride
    hD = zeros(n); hS1 = zeros(n); hS2 = zeros(n); hS3 = zeros(n)
    hT = zeros(n); hG = zeros(n)
    for s in lev0.live
        m = lev0.meta[s]; base = (Int(s) - 1) * lev0.stride
        for k in 1:BBLK, j in 1:BBLK, i in 1:BBLK
            gi = Int(m.origin[1]) + i; gj = Int(m.origin[2]) + j; gk = Int(m.origin[3]) + k
            mm = gi + (gj - 1) * NGRID + (gk - 1) * NGRID^2
            ρ  = c.fb * (1 + δb[gi, gj, gk])
            v1 = gv[mm, 1] * vconv; v2 = gv[mm, 2] * vconv; v3 = gv[mm, 3] * vconv
            idx = base + ((lev0.ng+k-1) * lev0.nd + (lev0.ng+j-1)) * lev0.nd + (lev0.ng+i-1) + 1
            hD[idx] = ρ; hS1[idx] = ρ*v1; hS2[idx] = ρ*v2; hS3[idx] = ρ*v3
            hG[idx] = ρ * eint0
            hT[idx] = ρ * (eint0 + 0.5 * (v1^2 + v2^2 + v3^2))
        end
    end
    BlockAMR.encode_from_host!(lev0, hD, hS1, hS2, hS3, hT, hG)
    copyto!(lev0.sp[1], fill(ChemistryKernels.encode_log2sp(Float32(xHII0 * c.XH)), n))
    copyto!(lev0.sp[2], fill(ChemistryKernels.encode_log2sp(Float32(2e-6 * c.XH)), n))

    # DM particle SoA (device, f32).  BAM_ZOOM_DM: MULTI-MASS particles from the
    # 5-level zoom (fine halo DM); else uniform mass (1−fb)/Np from the base grid.
    dev(v) = BlockAMR.to_device(hier.be, v, Float32)
    if ZOOMDM != ""
        zdm = read_multimass_dm(ZOOMDM); Np = zdm.Np
        parts = (px = dev(mod.(zdm.px .+ shf[1], 1.0f0)), py = dev(mod.(zdm.py .+ shf[2], 1.0f0)),
                 pz = dev(mod.(zdm.pz .+ shf[3], 1.0f0)),
                 vx = dev(zdm.vx .* Float32(vconv)), vy = dev(zdm.vy .* Float32(vconv)),
                 vz = dev(zdm.vz .* Float32(vconv)))
        # DM mean density = (1−fb); per-particle code mass ⇒ Σ = (1−fb) over the box
        mcode = (1 - c.fb) .* Float64.(zdm.pmass) ./ sum(Float64.(zdm.pmass))
        mass_code = dev(Float32.(mcode))
        @printf("ZOOM DM: %d multi-mass particles (masses=%s Msun/h)\n", Np,
                string(sort(unique(round.(zdm.pmass, digits=0))))); flush(stdout)
    else
        pos = snap.dm_pos; vel = snap.dm_vel; Np = size(pos, 1)
        parts = (px = dev(Float32[mod(pos[p,1], 1.0) for p in 1:Np]),
                 py = dev(Float32[mod(pos[p,2], 1.0) for p in 1:Np]),
                 pz = dev(Float32[mod(pos[p,3], 1.0) for p in 1:Np]),
                 vx = dev(Float32[vel[p,1] * vconv for p in 1:Np]),
                 vy = dev(Float32[vel[p,2] * vconv for p in 1:Np]),
                 vz = dev(Float32[vel[p,3] * vconv for p in 1:Np]))
        mass_code = (1 - c.fb) / Np
    end
    @printf("gas IC: f_b=%.4f T=%.1fK x_HII=%.3e;  DM: %d particles\n",
            c.fb, Tg0, xHII0, Np); flush(stdout)
    end                                          # if RESTART
    # ── ZOOM refinement sets: fine-criterion subset + FROZEN static levels ──
    # Derived from the IC FILE (not the evolved particles), so a checkpoint
    # restart reproduces the identical frozen mesh — build them in BOTH paths.
    # (Restart bug: these lived only in the IC branch → UndefVarError at the
    # first regrid after BAM_RESTART.)
    local zoom_fine_idx, zoom_fine_mass, zoom_static_sf, zoom_static_sm
    if ZOOMDM != ""
        zic = @isdefined(zdm) ? zdm : read_multimass_dm(ZOOMDM)   # reuse the IC-branch read
        zshiftc = Int.(parse.(Float64, split(get(ENV, "BAM_SHIFT", "0,0,0"), ",")))
        zshf = Float32.(zshiftc ./ NGRID)
        zmcode = (1 - c.fb) .* Float64.(zic.pmass) ./ sum(Float64.(zic.pmass))
        zum = sort(unique(zic.pmass))
        zfh = findall(zic.pmass .< 1.5f0 * zum[1])
        zoom_fine_idx  = BlockAMR.to_device(hier.be, Int32.(zfh), Int32)
        zoom_fine_mass = BlockAMR.to_device(hier.be, Float32.(zmcode[zfh]), Float32)
        zoom_static_sf = Vector{Any}(); zoom_static_sm = Vector{Any}()
        for lz in 0:max(MRLMAX - 2, -1)
            thr = 1.5f0 * zum[clamp(MRLMAX - lz, 1, length(zum))]
            zid = findall(zic.pmass .< thr)
            push!(zoom_static_sf,
                  (px = BlockAMR.to_device(hier.be, mod.(zic.px[zid] .+ zshf[1], 1.0f0), Float32),
                   py = BlockAMR.to_device(hier.be, mod.(zic.py[zid] .+ zshf[2], 1.0f0), Float32),
                   pz = BlockAMR.to_device(hier.be, mod.(zic.pz[zid] .+ zshf[3], 1.0f0), Float32)))
            push!(zoom_static_sm, BlockAMR.to_device(hier.be, Float32.(zmcode[zid]), Float32))
            @printf("  static L%d ← %d particles (MUSIC tier ≤ %.0f Msun/h, FROZEN)\n",
                    lz + 1, length(zid), thr); flush(stdout)
        end
    end
    # topgrid CIC deposit weight: per-particle vector for multi-mass DM, else scalar
    marg = mass_code isa AbstractVector ? (mass_code .* Float32(NGRID^3)) : nothing

    # BAM_ZOOM="x,y,z,r[,lmin]" (box units): confine levels ≥ lmin (default 3)
    # to a sphere around one target — deep refinement without box-wide breadth.
    zoomspec = split(get(ENV, "BAM_ZOOM", ""), ",")
    zr = length(zoomspec) >= 4 ? parse(Float64, zoomspec[4]) : 0.0
    zc = zr > 0 ? ntuple(d -> parse(Float64, zoomspec[d]), 3) : (0.0, 0.0, 0.0)
    zl = length(zoomspec) >= 5 ? parse(Int, zoomspec[5]) : 3
    # ENZO MustRefineRegion: confine ADAPTIVE refinement (l ≥ MRLMAX) to STRICTLY
    # INSIDE the IC high-res (finest-tier) Lagrangian region, minus a buffer, so a
    # gas-Jeans-refined cell never reaches the coarse-particle boundary (a massive
    # particle CIC-deposited into a fine cell spikes ρ → over-accel → shock-heated
    # garbage).  This is the TIGHT/DEEP sphere (zr2/zl2); the primary BAM_ZOOM
    # sphere still confines the SHALLOW levels (whose block+ghost margin is larger
    # than the small IC region).  BAM_REFINE_IC=0 disables it.
    zr2 = 0.0; zl2 = 999
    if get(ENV, "BAM_REFINE_IC", "1") == "1" && ZOOMDM != "" && MRLMAX > 0 && @isdefined(zfh)
        fx = mod.(Float64.(zic.px[zfh]) .+ Float64(zshf[1]), 1.0)
        fy = mod.(Float64.(zic.py[zfh]) .+ Float64(zshf[2]), 1.0)
        fz = mod.(Float64.(zic.pz[zfh]) .+ Float64(zshf[3]), 1.0)
        # periodic-safe centroid: unwrap each dim around the first fine particle
        uw(v) = (r = v[1]; v .+ ifelse.(v .- r .> 0.5, -1.0, ifelse.(v .- r .< -0.5, 1.0, 0.0)))
        fx = uw(fx); fy = uw(fy); fz = uw(fz)
        ctr = (sum(fx)/length(fx), sum(fy)/length(fy), sum(fz)/length(fz))
        dist = sort(sqrt.((fx .- ctr[1]).^2 .+ (fy .- ctr[2]).^2 .+ (fz .- ctr[3]).^2))
        rmax = dist[clamp(ceil(Int, 0.995 * length(dist)), 1, length(dist))]  # fine-tier boundary
        buf  = parse(Float64, get(ENV, "BAM_REFINE_IC_BUF", "0.003"))         # box units inside the edge
        zc = mod.(ctr, 1.0); zr2 = max(rmax - buf, 0.0)
        # deep sphere applies only where its depth-shrinking nesting margin
        # (≈ 2√3(B+ng+nbuf)·dx_zl2 = MRG/2^zl2) fits inside zr2; shallower levels are
        # held near the core by the primary BAM_ZOOM sphere + density-gated Jeans.
        MRG = 2 * sqrt(3.0) * (hier.B + hier.ng + 2) / NGRID
        zl2 = clamp(max(MRLMAX, ceil(Int, log2(MRG / max(0.5 * zr2, 1e-6)))), MRLMAX, LMAX - 1)
        # a broad primary sphere is REQUIRED so shallow levels don't refine box-wide;
        # default one (generous, fits the L1 margin) if BAM_ZOOM was not given.
        if zr <= 0
            zr = max(rmax + MRG, 3 * rmax); zc = mod.(ctr, 1.0); zl = 1
        end
        @printf("REFINE REGION: broad r=%.4f (l>=%d) + IC-tight r=%.4f (l>=%d, margin=%.4f), center (%.4f,%.4f,%.4f), %d fine pts\n",
                zr, zl, zr2, zl2, MRG/2.0^zl2, zc[1], zc[2], zc[3], length(zfh)); flush(stdout)
    end
    # ADDITIVE criteria (BAM_DMCRIT=1): gas overdensity (dthresh = DTHRESH·fb,
    # ×lfac/level) OR total-matter quasi-Lagrangian (dm_thresh = MREFINE
    # particles-per-base-cell, ×8/level — RAMSES m_refine / Enzo per-level-
    # adjusted overdensity).  DMCRIT=0: gas-only, as before.
    mkpol(center) = BlockRefinementPolicy(; dthresh = DTHRESH * c.fb,
                                dm_thresh = DMCRIT ? MREFINE : 0.0,
                                nbuf = 2, every = REGRIDN, lmax = LMAX, lfac = LFAC,
                                zoom_center = center, zoom_r = zr, zoom_lmin = zl,
                                zoom_r2 = zr2, zoom_lmin2 = zl2,
                                dm_criterion = DMCRIT, jeans_ncells = JEANS,
                                jeans_rho_floor = JEANS > 0 ? JEANSRHO * c.fb : 0.0,
                                # cold-T insurance floor (BAM_JEANS_RHO2, ×gas-mean):
                                jeans_rho_floor2 = JEANS > 0 ?
                                    parse(Float64, get(ENV, "BAM_JEANS_RHO2", "10000")) * c.fb : 0.0,
                                newlev_delay = parse(Int, get(ENV, "BAM_NEWLEV_DELAY", "0")),
                                must_refine_lmax = MRLMAX)
    pol = mkpol(zc)
    # deepest populated level so far — a NEW level triggers a radial-profile dump
    curlevel() = maximum(l for l in 0:length(hier.levels)-1 if !isempty(hier.levels[l+1].live))
    maxlevel_seen = curlevel()
    JEANS > 0 && @printf("JEANS refinement ON: %.0f cells/λ_J, ρ_floor=%.1f×gas-mean, zoom_r=%.4f track=%s profiles=%s lmax=%d\n",
                         JEANS, JEANSRHO, zr, ZTRACK, PROFLV, LMAX)
    get(ENV, "BAM_GROWREGRID", "0") == "1" &&
        (println("FORCE-OUTPUT trigger armed: touch $(joinpath(REPORTS, "output"))"); flush(stdout))
    ρg = BlockAMR.device_zeros(hier.be, Float32, (NGRID^3,))
    φg = BlockAMR.device_zeros(hier.be, Float32, (NGRID^3,))
    pax = BlockAMR.device_zeros(hier.be, Float32, (Np,))
    pay = BlockAMR.device_zeros(hier.be, Float32, (Np,))
    paz = BlockAMR.device_zeros(hier.be, Float32, (Np,))

    nstep = Int(hier.nstep[1]); t0 = time(); xe_mean = xHII0
    # ZOOM MOVIE (BAM_ZOOMMOVIE=<dir>): per-level additive projection layers
    # (gas ρ/ρ²/ρ³ + ρⁿ-weighted T, NGP DM) examined at every level substep and
    # streamed to <dir> when they leave the error budget (BAM_ZOOMMOVIE_EPS, 1 %);
    # <dir>/index.html is the browser player.  Point <dir> at scratch.
    # BAM_ZOOMMOVIE_DUMP=N additionally writes the RAW layers every N root steps.
    zmdir = get(ENV, "BAM_ZOOMMOVIE", "")
    zmdump = parse(Int, get(ENV, "BAM_ZOOMMOVIE_DUMP", "0"))
    zmv = zmdir == "" ? nothing : BlockAMR.ZoomMovie(; fh = c.XH, mu = 1.22)
    zmw = nothing
    if zmv !== nothing
        BlockAMR.set_zoommovie_units!(zmv; temp_fac = (GAMMA - 1) * MultiCode.cosmo_units(c, a).T2)
        zmw = BlockAMR.ZoomMovieWriter(zmdir, zmv, hier;
                                       eps_gas = parse(Float64, get(ENV, "BAM_ZOOMMOVIE_EPS", "0.01")),
                                       eps_dm = parse(Float64, get(ENV, "BAM_ZOOMMOVIE_EPS_DM", "0.05")),
                                       mstep = parse(Int, get(ENV, "BAM_ZOOMMOVIE_MSTEP", "4")))
        BlockAMR.zoommovie_mark!(zmw; a = a)
        BlockAMR.zoommovie_keyframe!(zmw, hier)
        BlockAMR.ZOOMMOVIE[] = zmv
    end
    # out-of-core: block pools default to host RAM; the small hot topgrid/particle
    # arrays stay device-resident (touched every step by the FFT + CIC).
    if MEMMODE === :managed
        BlockAMR.advise_all_host!(hier)
        for a_ in (ρg, φg, parts.px, parts.py, parts.pz, parts.vx, parts.vy, parts.vz)
            BlockAMR.prefetch_device!(a_)
        end
    end
    # BAM_TIMERS=1: sync-accurate per-(phase,level) wall-time breakdown, printed
    # every max(CKPTN,10) steps (answers "where does the time go" exactly)
    get(ENV, "BAM_TIMERS", "0") == "1" && BlockAMR.enable_timers!()
    # managed mode: kill CUDA.jl's per-launch whole-array UM prefetch — our
    # W-cycle does deterministic per-level residency; the per-launch prefetch
    # becomes a PCIe eviction storm once pools exceed the device (>24 h/step)
    MEMMODE === :managed && get(ENV, "BAM_KERNEL_PREFETCH", "0") == "0" &&
        BlockAMR.disable_kernel_prefetch!()
    # BAM_CHEM_TABLES=1: log–log rate + cooling tables for the chem hot path.
    # The analytic mode was a WASH at few iterations/cell; deep in the H₂-core
    # collapse the solver runs ~100+ iterations × ~13 transcendental fits per
    # cell (SFU-bound, 80% of the step) — tables replace the fits with
    # branchless interpolation.  f32 tables: f64 table values would promote
    # the kernel math to f64 (1/32 device rate).
    rtab = get(ENV, "BAM_CHEM_TABLES", "0") == "1" ?
        ChemistryKernels.build_rate_tables(; precision = Float32, backend = BE) : nothing
    ctab = get(ENV, "BAM_COOL_TABLES", "0") == "1" ?
        EmissionKernels.build_cooling_tables(; precision = Float32, backend = BE) : nothing
    while a < a_end
        # ── timestep: hydro CFL (global λ), particle CFL, expansion cap,
        #    and the free-fall limiter — a collapsing peak's t_dyn ∝ 1/√(Gρ)
        #    undercuts the quiet-gas CFL; without this cap the gravity kicks
        #    overshoot at the peak (kicks bypass the hydro epilogue) ──
        λ = compute_lambda!(hier)
        vp = max(maximum(x -> abs(Float64(x)), parts.vx),
                 maximum(x -> abs(Float64(x)), parts.vy),
                 maximum(x -> abs(Float64(x)), parts.vz))
        dx0 = BlockAMR.level_dx(hier, 0)
        # per level: subcycling gives level l a 2^-l shorter kick dt, so the
        # root-step bound from a peak living at level l relaxes by 2^l
        dτ_ff = Inf
        dτ_acc = Inf     # acceleration criterion: kick Δv=g·dt must stay resolved
        for l in 0:length(hier.levels)-1
            lv = hier.levels[l + 1]
            isempty(lv.live) && continue
            hd = Array(lv.Dsc)
            ρl = 1.0
            for s in lv.live
                ρl = max(ρl, 2.0 * Float64(hd[s]))       # window top = 2·Dsc
            end
            # RAMSES-conform (mini-ramses courant_fine): the free-fall bound must
            # see the TOTAL density — the DM deposit (spikes included), not gas
            # alone.  A contaminated/deep-well cell then forces SMALL steps
            # instead of letting the ungated kicks ratchet v (last step's dm —
            # the same one-step lag as the dτ_acc criterion).
            ρdm = 0.0
            if length(lv.dm) >= lv.cap * lv.stride && l <= LDMAX
                ρdm = Float64(maximum(lv.dm))
                isfinite(ρdm) || (ρdm = 0.0)
            end
            dτ_ff = min(dτ_ff, exp2(l) * DTFF / sqrt(1.5 * c.Om * a * (ρl + ρdm)))
            # Enzo dt_accel analog: level-l kick dt = dτ/2^l ≤ k·√(2·dx_l/|g|_l)
            # (|g| from LAST step's φ pool — standard one-step lag).  Without it
            # the ungated kick ratchets v at deep φ wells (deposit spikes /
            # collapse) → the λ-ratchet crawl (old) or NaN (fixed, faster dτ).
            if DTACC > 0
                gmax = BlockAMR.max_accel(hier, l)
                gmax > 1e-30 && (dτ_acc = min(dτ_acc,
                    exp2(l) * DTACC * sqrt(2.0 * BlockAMR.level_dx(hier, l) / gmax)))
            end
        end
        dτ = min(Float64(λ) * dx0, 0.3 * dx0 / max(vp, 1e-30),
                 MultiCode.dtau_for_dlna(c, a, MAXEXP), dτ_ff, dτ_acc)
        # BAM_DTSCALE: uniform dτ shrink (diag: λ-threshold effects like the 3D
        # unsplit-CMA overshoot die superlinearly with λ; pure slowdowns don't)
        dτ *= parse(Float64, get(ENV, "BAM_DTSCALE", "1"))
        hier.λ = Float32(dτ / dx0)
        if get(ENV, "BAM_TRACE", "0") == "1"
            @printf("TRACE step %d PRE : dτ=%.3e ff=%.3e", nstep + 1, dτ, dτ_ff)
            for l in 0:length(hier.levels)-1
                lv = hier.levels[l + 1]
                isempty(lv.live) && continue
                @printf("  L%d=%.3e", l, Float64(BlockAMR.max_signal(lv, hier.gamma)))
            end
            println(); flush(stdout)
        end

        # ── gravity: composite topgrid FFT (gas from level 0 + DM CIC), then
        #    the native level solves via the selfgrav slot ──
        fill!(ρg, 0.0f0)
        global_from_level0!(hier, ρg)
        PoissonKernels.cic_deposit!(ρg, parts.px, parts.py, parts.pz,
                                    parts.vx, parts.vy, parts.vz,
                                    marg === nothing ? Float32(mass_code * NGRID^3) : marg;
                                    N = NGRID, disp = 0.0f0, shift = -0.5f0)
        ρg .-= 1.0f0                                     # δ (total mean = 1)
        if get(ENV, "BAM_CHECKNAN", "0") == "1"
            hρ = Array(ρg); nbad = count(!isfinite, hρ)
            vpx = maximum(abs, Array(parts.vx)); vpz = maximum(abs, Array(parts.vz))
            if nbad > 0 || !isfinite(vpx) || !isfinite(vpz)
                @printf("SRCHUNT step %d: rhog nonfinite=%d  max|vx|=%.3e max|vz|=%.3e  rhog max=%.3e min=%.3e\n",
                        nstep, nbad, vpx, vpz, maximum(hρ), minimum(hρ)); flush(stdout)
                nbad > 0 && error("nonfinite gravity source at step $nstep")
            end
        end
        ρ3 = reshape(ρg, NGRID, NGRID, NGRID)
        φ3 = reshape(φg, NGRID, NGRID, NGRID)
        PoissonKernels.fft_poisson_rfft!(φ3, ρ3; G = 1.5 * c.Om * a, a = 1.0,
                                         boxsize = 1.0)
        phi_from_global!(hier, φg)
        if get(ENV, "BAM_CHECKNAN", "0") == "1"
            # ordered probes: particle state → (deposits) → φ-live → (gather)
            mpx = maximum(Array(parts.px)); mvx = maximum(abs, Array(parts.vx))
            (isfinite(mpx) && isfinite(mvx)) ||
                (@printf("PHUNT step %d: PARTICLE STATE nonfinite pre-deposit (px=%.3e vx=%.3e)\n",
                         nstep, mpx, mvx); flush(stdout); error("particle state"))
            for l in 0:length(hier.levels)-1
                lv = hier.levels[l+1]; isempty(lv.live) && continue
                hph = Array(lv.phi); bad = 0
                for s_ in lv.live
                    b_ = (Int(s_) - 1) * lv.stride
                    for cix in 1:97:lv.nd^3
                        isfinite(hph[b_ + cix]) || (bad += 1)
                    end
                end
                bad > 0 && (@printf("PHUNT step %d: level %d LIVE phi nonfinite (strided hits=%d) PRE-advance\n",
                                    nstep, l, bad); flush(stdout); error("phi pre-advance"))
            end
        end
        # COMPLETE gravitating density: ALL levels get the full DM source
        # (RAMSES rho_fine).  The old ≤LDM cap left deeper levels source-free —
        # ∇²φ = coef·(gas−ρ̄_tot) with the DM missing pushes zoom regions apart.
        # But a raw CIC deposit is only meaningful while cells hold ≳1 particle:
        # deeper, it is a flickering point-mass comb (ρ_spike = m_p/dx³ grows
        # ×8/level) whose two-body ∇φ kicks bypass every hydro guard (the haloA
        # L8 velocity ratchet).  BAM_LDMAX (Enzo MaximumGravityRefinementLevel):
        # deposit to LDMAX, deeper levels PC-inject the parent's smooth field —
        # the DM source stays COMPLETE at every level, at its sampled scale.
        for l in 1:length(hier.levels) - 1
            isempty(hier.levels[l+1].live) && continue
            if l <= LDMAX
                deposit_particles_level!(hier, l, parts; mass_code)
            else
                BlockAMR.dm_from_parent!(hier, l)
            end
        end

        # ── one root step: hydro + native gravity + chem on every level ──
        u = MultiCode.cosmo_units(c, a)
        if zmv !== nothing                       # K per (code specific energy × μ), this root step
            BlockAMR.set_zoommovie_units!(zmv; temp_fac = (GAMMA - 1) * u.T2)
            zmv.root = nstep + 1
            BlockAMR.zoommovie_mark!(zmw; a = a)
        end
        if get(ENV, "BAM_DISSECT", "") == string(nstep + 1)
            # replicate advance_level_w!(0) stage by stage with finite probes
            λv = hier.λ
            sg = (coef = 1.5 * c.Om * a, nsweep = NSWEEP, nsweep0 = 0,
                  rho_mean = 1.0, use_dm = true)
            ch = (a_value = a, density_units = u.d, length_units = u.l,
                  time_units = u.t, hubble = c.h0, Om = c.Om, OL = c.OL,
                  fh = c.XH)
            lev0d = hier.levels[1]
            probe(tag) = begin
                for lp in 0:length(hier.levels)-1
                    lvp = hier.levels[lp + 1]
                    isempty(lvp.live) && continue
                    sm = BlockAMR.max_signal(lvp, hier.gamma)
                    nT = count(x -> !isfinite(Float32(x)), Array(lvp.Tau))
                    nD = count(x -> !isfinite(Float32(x)), Array(lvp.D))
                    @printf("DISSECT[%s]: L%d smax=%.4e Tau-bad=%d D-bad=%d\n",
                            tag, lp, Float64(sm), nT, nD)
                end
                @printf("DISSECT[%s]: done\n", tag); flush(stdout)
            end
            probe("start")
            # decompose level 1's FIRST pass: level-2 substeps inline with probes
            lev1d = hier.levels[2]; lev2d = hier.levels[3]
            dt1 = Float64(λv) * BlockAMR.level_dx(hier, 1)
            dt2 = Float64(λv) * BlockAMR.level_dx(hier, 2)
            for pass2 in 1:2
                BlockAMR.solve_gravity_level!(hier, 2; source_coef = sg.coef,
                    nsweep = NSWEEP, rho_mean = 1.0, use_dm = true, residual = false)
                probe("L2p$(pass2)-solve(phi-only)")
                BlockAMR.grav_kick_level_pool!(hier, 2, 0.5 * dt2)
                probe("L2p$(pass2)-K1")
                BlockAMR.fill_ghosts!(hier, 2; θ = 0.0f0, buf = :R)
                probe("L2p$(pass2)-ghosts")
                BlockAMR.ctu_level!(hier, 2, λv)
                BlockAMR.capture_fine!(hier, 2, :R, 0.5f0; λ = λv)
                BlockAMR.swap_buffers!(lev2d)
                probe("L2p$(pass2)-ctu")
                BlockAMR.grav_kick_level_pool!(hier, 2, 0.5 * dt2)
                probe("L2p$(pass2)-K2")
                BlockAMR.chem_level!(hier, 2, dt2; ch...)
                probe("L2p$(pass2)-chem")
                hier.nstep[3] += 1
            end
            BlockAMR.solve_gravity_level!(hier, 1; source_coef = sg.coef,
                nsweep = NSWEEP, rho_mean = 1.0, use_dm = true, residual = false)
            BlockAMR.grav_kick_level_pool!(hier, 1, 0.5 * dt1)
            probe("L1-K1")
            BlockAMR.fill_ghosts!(hier, 1; θ = 0.0f0, buf = :R)
            BlockAMR.ctu_level!(hier, 1, λv)
            BlockAMR.capture_fine!(hier, 1, :R, 0.5f0; λ = λv)
            BlockAMR.capture_coarse!(hier, 2, :R, 1.0f0; λ = λv)
            BlockAMR.swap_buffers!(lev1d)
            probe("L1-ctu")
            BlockAMR.grav_kick_level_pool!(hier, 1, 0.5 * dt1)
            BlockAMR.chem_level!(hier, 1, dt1; ch...)
            probe("L1-K2chem")
            BlockAMR.restrict_level!(hier, 2)
            probe("L2-restrict")
            reg2 = Array(BlockAMR._tabf(hier.levels[3], :cfreg))
            @printf("DISSECT[reg(1,2)]: n=%d nonfinite=%d max|reg|=%.3e\n",
                    length(reg2), count(!isfinite, reg2),
                    isempty(reg2) ? 0.0 : maximum(x -> isfinite(x) ? abs(x) : 0.0f0, reg2))
            flush(stdout)
            BlockAMR.reflux_apply!(hier, 2, λv)
            probe("L2-reflux")
            # locate the bad L1 cells: which live blocks, and are they C/F targets?
            let lv1 = hier.levels[2]
                hD1 = Array(lv1.D); hT1 = Array(lv1.Tau)
                badslots = Dict{Int,Int}()
                for s_ in lv1.live
                    b_ = (Int(s_) - 1) * lv1.stride
                    nb = 0
                    for cix in 1:lv1.nd^3
                        (isfinite(Float32(hD1[b_ + cix])) &&
                         isfinite(Float32(hT1[b_ + cix]))) || (nb += 1)
                    end
                    nb > 0 && (badslots[Int(s_)] = nb)
                end
                @printf("DISSECT[badmap]: %d live L1 blocks w/ nonfinite: %s\n",
                        length(badslots), string(sort(collect(badslots))))
                flush(stdout)
            end
            hier.nstep[2] += 1
            probe("child-pass-1")
            BlockAMR.advance_level_w!(hier, 1, λv; φ = nothing, chem = ch, selfgrav = sg)
            probe("child-pass-2")
            dt0 = Float64(λv) * BlockAMR.level_dx(hier, 0)
            BlockAMR.solve_gravity_level!(hier, 0; source_coef = sg.coef, nsweep = 0,
                                          rho_mean = 1.0, use_dm = true, residual = false)
            BlockAMR.grav_kick_level_pool!(hier, 0, 0.5 * dt0)
            probe("K1")
            BlockAMR.fill_ghosts!(hier, 0; θ = 0.0f0, buf = :R)
            probe("ghosts")
            BlockAMR.ctu_level!(hier, 0, λv)
            hDo = Array(lev0d.Do); hTo = Array(lev0d.Tauo)
            @printf("DISSECT[ctu-O]: Do-nonfinite=%d Tauo-nonfinite=%d\n",
                    count(x -> !isfinite(Float32(x)), hDo),
                    count(x -> !isfinite(Float32(x)), hTo)); flush(stdout)
            BlockAMR.capture_coarse!(hier, 1, :R, 1.0f0; λ = λv)
            BlockAMR.swap_buffers!(lev0d)
            probe("ctu+swap")
            BlockAMR.grav_kick_level_pool!(hier, 0, 0.5 * dt0)
            probe("K2")
            BlockAMR.chem_level!(hier, 0, dt0; ch...)
            probe("chem")
            BlockAMR.restrict_level!(hier, 1)
            probe("restrict")
            BlockAMR.reflux_apply!(hier, 1, λv)
            probe("reflux")
            hier.nstep[1] += 1
            error("DISSECT complete at step $(nstep + 1)")
        end
        # per-substep grow-only refinement (BAM_GROWREGRID=1): Enzo/RAMSES-style
        # refine-as-soon-as-wanted at every level's own substep cadence — the
        # Truelove-wall/ionization-relic fix.  jcoef is a-dependent → refresh
        # here each root step; ZTRACK peak recentering stays at regrid cadence.
        if get(ENV, "BAM_GROWREGRID", "0") == "1" && JEANS > 0
            # Enzo-style interpolated output: a viz dump fires just BEFORE each
            # new level's first block is added (grow_level! on_newlevel).  The
            # closure captures THIS root step's a/particle state; the z tag is
            # exact to within one root dτ.  Restart ckpts stay at BAM_CKPT
            # root cadence — these are output products (BAM_VIZDUMP=0 disables).
            a_now = a
            vizdump = get(ENV, "BAM_VIZDUMP", "1") == "1" ? (tag -> begin
                zt = round(1/a_now - 1, digits = 2)
                ckf = joinpath(REPORTS, "bamr_viz$(TAG)_$(tag)_z$(zt).jls")
                # extra inlined (NOT ckextra(): that closure is defined later in
                # the loop body — undefined on the iteration a level first births)
                BlockAMR.save_checkpoint(ckf, hier;
                    extra = (a = a_now, xe_mean = xe_mean,
                             mass_code = mass_code isa AbstractVector ?
                                         Array(mass_code) : mass_code,
                             px = Array(parts.px), py = Array(parts.py),
                             pz = Array(parts.pz), vx = Array(parts.vx),
                             vy = Array(parts.vy), vz = Array(parts.vz)))
                @printf("  ▸ VIZ dump (%s) z=%.2f → %s\n", tag, zt, ckf)
                flush(stdout)
            end) : nothing
            BlockAMR.GROWREGRID[] = (pol = pol,
                jc = 8π^2 * GAMMA * (GAMMA - 1) / (3 * c.Om * a),
                ef = JEANSTFIX > 0 ? jeans_efix_code(c, a) : 0.0,
                dump = vizdump,
                force = joinpath(REPORTS, "output"))   # Enzo outputNow: touch this file
        end
        BlockAMR.advance_level_w!(hier, 0, hier.λ;
            selfgrav = (coef = 1.5 * c.Om * a, nsweep = NSWEEP, nsweep0 = 0,
                        rho_mean = 1.0, use_dm = true,
                        mg = get(ENV, "BAM_MG", "1") == "1",     # masked-MG level solves
                        mg2 = get(ENV, "BAM_MG2", "0") == "1",   # block-topology MG (resident pools + small dense coarse)
                        mg2_lmin = parse(Int, get(ENV, "BAM_MG2LMIN", "3")),  # dense below (domain-spanning unions)
                        nsm = parse(Int, get(ENV, "BAM_MGSM", "4")),
                        cfac = parse(Int, get(ENV, "BAM_MGCF", "4")),
                        ncycle = parse(Int, get(ENV, "BAM_MGCYC", "20")),
                        nu1 = parse(Int, get(ENV, "BAM_MGNU1", "6")),
                        nu2 = parse(Int, get(ENV, "BAM_MGNU2", "6")),
                        nub = parse(Int, get(ENV, "BAM_MGNUB", "80")),
                        mgeps = parse(Float64, get(ENV, "BAM_MGEPS", "1e-6")),   # converge-to-tolerance (0 = legacy fixed cycles),
                        gravk = parse(Int, get(ENV, "BAM_GRAVK", "0")),
                        gravk_lmin = parse(Int, get(ENV, "BAM_GRAVKLMIN", "6")),
                        gravk_lmax = parse(Int, get(ENV, "BAM_GRAVKLMAX", "999")),
                        gravk_nsweep = parse(Int, get(ENV, "BAM_GRAVK_NSWEEP", "8"))),
            chem = get(ENV, "BAM_NOCHEM", "0") == "1" ? nothing :
                   (a_value = a, density_units = u.d, length_units = u.l,
                    time_units = u.t, hubble = c.h0, Om = c.Om, OL = c.OL,
                    fh = c.XH,
                    itcap = parse(Int, get(ENV, "BAM_CHEM_ITCAP", "5000")),
                    tmax = parse(Float64, get(ENV, "BAM_CHEM_TMAX", "0")),
                    chemk = parse(Int, get(ENV, "BAM_CHEMK", "1")),
                    # full_f32 default: same network, but species stage as f32 mass
                    # densities and the u16 encode runs through the σΔ residual in
                    # the scatter — sub-quantum chem changes accumulate instead of
                    # re-freezing to the same code every call.
                    mode = Symbol(get(ENV, "BAM_CHEM_MODE", "full_f32")),
                    rate_tables = rtab, cool_tables = ctab))
        # level 0 uses the FFT φ pool directly (nsweep0=0 keeps its Dirichlet-free
        # RB pass a no-op refinement of the FFT solution)
        if get(ENV, "BAM_TRACE", "0") == "1"
            @printf("TRACE step %d POST:", nstep + 1)
            for l in 0:length(hier.levels)-1
                lv = hier.levels[l + 1]
                isempty(lv.live) && continue
                @printf("  L%d=%.3e", l, Float64(BlockAMR.max_signal(lv, hier.gamma)))
            end
            println(); flush(stdout)
        end

        # ── particles: KDK from the finest covering level's φ ──
        if get(ENV, "BAM_CHECKNAN", "0") == "1"
            anybad = false
            for l in 0:length(hier.levels)-1
                isempty(hier.levels[l+1].live) && continue
                sm2 = BlockAMR.max_signal(hier.levels[l+1], hier.gamma)
                isfinite(sm2) || begin
                    anybad = true
                    lev_ = hier.levels[l+1]
                    hD = Array(lev_.D); hG = Array(lev_.Ge); hT = Array(lev_.Tau); hS = Array(lev_.S1)
                    @printf("PHUNT step %d: GAS nonfinite L%d POST-advance smax=%s  nonfinite D=%d Ge=%d Tau=%d S1=%d (blocks=%d)\n",
                            nstep, l, string(sm2),
                            count(x -> !isfinite(Float32(x)), hD), count(x -> !isfinite(Float32(x)), hG),
                            count(x -> !isfinite(Float32(x)), hT), count(x -> !isfinite(Float32(x)), hS),
                            length(lev_.live))
                    shown = 0
                    flev = l + 2 <= length(hier.levels) ? hier.levels[l + 2] : nothing
                    for s_ in lev_.live
                        shown >= 6 && break
                        m_ = lev_.meta[s_]; base_ = (Int(s_) - 1) * lev_.stride
                        for kk in 1:lev_.B, jj in 1:lev_.B, ii in 1:lev_.B
                            idx_ = base_ + ((lev_.ng+kk-1)*lev_.nd + (lev_.ng+jj-1))*lev_.nd + (lev_.ng+ii-1) + 1
                            if !isfinite(Float32(hG[idx_])) || !isfinite(Float32(hT[idx_])) ||
                               !isfinite(Float32(hS[idx_])) || !isfinite(Float32(hD[idx_]))
                                g_ = (Int(m_.origin[1]) + ii - 1, Int(m_.origin[2]) + jj - 1,
                                      Int(m_.origin[3]) + kk - 1)
                                cov = flev !== nothing && !isempty(flev.live) &&
                                      !isempty(overlapping_blocks(flev,
                                          (Int128(2g_[1]), Int128(2g_[2]), Int128(2g_[3])), (2,2,2)))
                                nbcf = flev !== nothing && !isempty(flev.live) &&
                                       !isempty(overlapping_blocks(flev,
                                          (Int128(2g_[1]-2), Int128(2g_[2]-2), Int128(2g_[3]-2)), (6,6,6)))
                                @printf("  L%d cell %s D=%s Ge=%s Tau=%s S1=%s cov=%s nearCF=%s\n",
                                        l, string(g_), string(Float32(hD[idx_])), string(Float32(hG[idx_])),
                                        string(Float32(hT[idx_])), string(Float32(hS[idx_])),
                                        string(cov), string(nbcf))
                                shown += 1; shown >= 6 && break
                            end
                        end
                    end
                    flush(stdout)
                end
            end
            anybad && error("gas post-advance")
        end
        gather_accel_particles!(hier, parts, pax, pay, paz)
        if get(ENV, "BAM_CHECKNAN", "0") == "1"
            ma = maximum(abs, Array(pax)); mb = maximum(abs, Array(pay))
            mc2 = maximum(abs, Array(paz))
            if !(isfinite(ma) && isfinite(mb) && isfinite(mc2))
                @printf("PHUNT step %d: gather accel nonfinite  |ax|=%.3e |ay|=%.3e |az|=%.3e\n",
                        nstep, ma, mb, mc2); flush(stdout)
                # locate: which level's phi is poisoned?
                for l in 0:length(hier.levels)-1
                    lv = hier.levels[l+1]; isempty(lv.live) && continue
                    nb2 = count(!isfinite, Array(lv.phi))
                    nb2 > 0 && @printf("PHUNT   level %d phi nonfinite=%d (of %d)\n",
                                       l, nb2, length(lv.phi))
                end
                error("nonfinite gather at step $nstep")
            end
        end
        particles_kick!(hier, parts, pax, pay, paz, 0.5 * dτ)
        particles_drift!(hier, parts, dτ)
        particles_kick!(hier, parts, pax, pay, paz, 0.5 * dτ)
        # BAM_VPCAP (code units, 0=off): particle kicks bypass every hydro
        # guard — a refinement-saturated knot (zoom-clipped or at LMAX) grows a
        # near-singular cell whose unsoftened ∇φ slingshots nearby particles
        # (haloA: vp ratcheted 0.005 → 7.6e4, strangling dτ via the particle
        # CFL).  Clamp |v| per component at the same absolute garbage bound as
        # the gas BAM_SMAXCAP; physical speeds here are ≲1e-2.
        if VPCAP > 0
            vc = Float32(VPCAP)
            for vcomp in (parts.vx, parts.vy, parts.vz)
                # clamp(NaN) = NaN — a nonfinite kick (NaN accel gather) must
                # not poison positions through the next drift; zero it.
                vcomp .= ifelse.(isfinite.(vcomp), clamp.(vcomp, -vc, vc), 0.0f0)
            end
        end
        if get(ENV, "BAM_CHECKNAN", "0") == "1"
            mv2 = maximum(abs, Array(parts.vx))
            isfinite(mv2) || (@printf("PHUNT step %d: vx nonfinite AFTER kicks\n", nstep);
                              flush(stdout); error("nonfinite vx at step $nstep"))
        end

        # ── Compton momentum drag (frame-agnostic, exp(−Γ/H·Δln a)) ──
        if DODRAG
            dlna = MultiCode.dadtau(c, a) * dτ / a
            gam = MultiCode.compton_drag_over_H(c, 1/a - 1, xe_mean)
            compton_drag!(hier, exp(-gam * dlna); scratch = ρg)
        end

        # ── a-advance (RK2 midpoint on da/dτ) + maintenance ──
        k1 = MultiCode.dadtau(c, a); amid = a + 0.5 * k1 * dτ
        a = min(a + MultiCode.dadtau(c, amid) * dτ, a_end)
        nstep += 1
        if zmv !== nothing                       # DM layers at particle (root) cadence
            BlockAMR.zoommovie_dm!(zmw, hier, parts; mass_code)
            nstep % 10 == 0 && flush(zmw)        # manifest + index readable by the player mid-run
            zmdump > 0 && nstep % zmdump == 0 &&
                BlockAMR.zoommovie_dump(joinpath(zmdir, @sprintf("layers%s_%06d.jls", TAG, nstep)),
                                        zmv, hier; extra = (a = a, nstep = nstep))
        end
        # BAM_SPPROBE=1: per-step per-level max species fractions (the u16 codec is
        # MONOTONIC in the code, so maxX = decode(maximum(codes)) — one device
        # reduction per level per species).  Growth of a max fraction between
        # probes localizes the transport pump: jumps at regrid steps → regrid
        # path; every step → stage/reflux path.
        if get(ENV, "BAM_SPPROBE", "0") == "1"
            @printf("SPPROBE step %d post-step ", nstep)
            for l in 0:length(hier.levels)-1
                lv = hier.levels[l + 1]
                isempty(lv.live) && continue
                m1 = ChemistryKernels.decode_log2sp(Float64, maximum(lv.sp[1]))
                m2 = ChemistryKernels.decode_log2sp(Float64, maximum(lv.sp[2]))
                @printf("L%d:%.3e/%.3e ", l, m1, m2)
            end
            println(); flush(stdout)
        end
        if nstep % 10 == 0                             # refresh the mean x_e estimate
            h1s = Array(hier.levels[1].sp[1])
            acc = 0.0; cnt = 0
            for s_ in hier.levels[1].live
                b_ = (Int(s_) - 1) * hier.levels[1].stride
                for cix in 1:64:hier.levels[1].nd^3    # strided subsample
                    acc += ChemistryKernels.decode_log2sp(Float64, h1s[b_ + cix]); cnt += 1
                end
            end
            xe_mean = max(acc / cnt / c.XH, 1e-6)
        end
        for l in 0:length(hier.levels)-1
            update_scales!(hier, l)
        end
        if nstep % REGRIDN == 0
            # Jeans coefficient (a-dependent): λ_J² = [8π²γ(γ-1)/(3Ωm a)]·Ge·Esc/ρ²
            jcoef = JEANS > 0 ? 8π^2 * GAMMA * (GAMMA - 1) / (3 * c.Om * a) : 0.0
            jefix = JEANSTFIX > 0 ? jeans_efix_code(c, a) : 0.0
            # retarget the high-res sphere onto the current baryon peak (track the halo)
            if ZTRACK && zr > 0
                pk, _, _ = JeansProfile.find_baryon_peak(hier); pol = mkpol(pk)
            end
            if ZOOMDM != ""
                gfz = (px = parts.px[zoom_fine_idx], py = parts.py[zoom_fine_idx],
                       pz = parts.pz[zoom_fine_idx])
                # static_parts(l) is consulted while flagging level l (children → l+1):
                # frozen set j = l+1 covers MUSIC tier (base+1+l); deeper → nothing (live)
                regrid!(hier, pol; compact = COMPACT, parts = gfz,
                        mass_code = zoom_fine_mass, jeans_coef = jcoef, jeans_efix = jefix,
                        static_parts = lz -> (0 <= lz < length(zoom_static_sf)) ?
                                             zoom_static_sf[lz + 1] : nothing,
                        static_mass_code = lz -> (0 <= lz < length(zoom_static_sm)) ?
                                                 zoom_static_sm[lz + 1] : 0.0f0)
            else
                regrid!(hier, pol; compact = COMPACT, parts, mass_code,
                        jeans_coef = jcoef, jeans_efix = jefix)
            end
            MEMMODE === :managed && BlockAMR.advise_all_host!(hier)  # new blocks → host home
            zmw !== nothing && BlockAMR.zoommovie_regrid!(zmw, hier)  # movie: one time stamp for the new topology
            # NEW LEVEL → radial profile around the baryon density maximum
            if PROFLV
                Lnow = curlevel()
                if Lnow > maxlevel_seen
                    maxlevel_seen = Lnow
                    pk, ρmax, _ = JeansProfile.find_baryon_peak(hier)
                    uu = MultiCode.cosmo_units(c, a); zz = 1/a - 1
                    # profile radius: focus on the collapsing core (a fraction of the
                    # zoom sphere), not the whole refined region — else deep levels
                    # bin 10⁸ cells.  BAM_PROFR overrides (box units).
                    rmax = parse(Float64, get(ENV, "BAM_PROFR", string(zr > 0 ? min(zr, 0.02) : 0.02)))
                    pth = joinpath(REPORTS, "profile$(TAG)_L$(Lnow)_z$(round(zz, digits=2)).txt")
                    npts, _ = JeansProfile.dump_radial_profile(pth, hier, c, uu; peak = pk,
                                  z = zz, level = Lnow, gamma = GAMMA, μ = μ, XH = c.XH, rmax = rmax)
                    @printf("  ▸ NEW LEVEL %d @ z=%.3f  ρ_b,max=%.3e  → radial profile (%d cells) %s\n",
                            Lnow, zz, ρmax, npts, basename(pth)); flush(stdout)
                end
            end
        end
        if get(ENV, "BAM_SPPROBE", "0") == "1" && nstep % REGRIDN == 0
            @printf("SPPROBE step %d post-regrid ", nstep)
            for l in 0:length(hier.levels)-1
                lv = hier.levels[l + 1]
                isempty(lv.live) && continue
                m1 = ChemistryKernels.decode_log2sp(Float64, maximum(lv.sp[1]))
                m2 = ChemistryKernels.decode_log2sp(Float64, maximum(lv.sp[2]))
                @printf("L%d:%.3e/%.3e ", l, m1, m2)
            end
            println(); flush(stdout)
        end
        # save mass_code host-side (portable: load needs no CUDA) — vector for
        # multi-mass zoom, scalar for uniform mass.
        ckextra() = (a = a, xe_mean = xe_mean,
                     mass_code = mass_code isa AbstractVector ? Array(mass_code) : mass_code,
                     px = Array(parts.px), py = Array(parts.py), pz = Array(parts.pz),
                     vx = Array(parts.vx), vy = Array(parts.vy), vz = Array(parts.vz))
        if get(ENV, "BAM_TIMERS", "0") == "1" &&
           nstep % parse(Int, get(ENV, "BAM_TIMERS_EVERY", string(max(CKPTN, 10)))) == 0
            BlockAMR.timer_report()
            BlockAMR.reset_timers!()
            flush(stdout)
        end
        if CKPTN > 0 && nstep % CKPTN == 0
            ckf = joinpath(REPORTS, "bamr_ckpt$(TAG)_" *
                           (isodd(nstep ÷ CKPTN) ? "A" : "B") * ".jls")
            BlockAMR.save_checkpoint(ckf, hier; extra = ckextra())
            @printf("ckpt @ step %d z=%.3f → %s\n", nstep, 1/a - 1, ckf); flush(stdout)
        end
        get(ENV, "BAM_MEMREPORT", "0") == "1" && nstep % REGRIDN == 0 &&
            BlockAMR.memory_report(hier)
        if STOPL < 99 && length(hier.levels) > STOPL &&
           !isempty(hier.levels[STOPL + 1].live)
            @printf("LEVEL %d POPULATED at z=%.4f (blocks=%s) — stopping\n", STOPL,
                    1/a - 1,
                    string([length(hier.levels[l+1].live) for l in 0:length(hier.levels)-1]))
            BlockAMR.save_checkpoint(joinpath(REPORTS, "bamr_ckpt$(TAG)_L$(STOPL).jls"),
                                     hier; extra = ckextra())
            break
        end
        if get(ENV, "BAM_CHECKNAN", "0") == "1"
            for l in 0:length(hier.levels)-1
                isempty(hier.levels[l+1].live) && continue
                sm = BlockAMR.max_signal(hier.levels[l+1], hier.gamma)
                if !isfinite(sm)
                    lev = hier.levels[l+1]
                    hDn = Array(lev.D); hGn = Array(lev.Ge); hTn = Array(lev.Tau); hSn = Array(lev.S1)
                    nb_ = count(!isfinite, Float32.(hDn)); ng_ = count(!isfinite, Float32.(hGn))
                    nt_ = count(!isfinite, Float32.(hTn)); ns_ = count(!isfinite, Float32.(hSn))
                    @printf("NANHUNT step %d z=%.3f level %d: smax=%s  nonfinite D=%d Ge=%d Tau=%d S1=%d  blocks=%d\n",
                            nstep, 1/a - 1, l, string(sm), nb_, ng_, nt_, ns_, length(lev.live))
                    # locate up to 8 offenders: block origin, local cell, C/F adjacency
                    shown = 0
                    flev = l + 2 <= length(hier.levels) ? hier.levels[l + 2] : nothing
                    for s_ in lev.live
                        shown >= 8 && break
                        m_ = lev.meta[s_]; base_ = (Int(s_) - 1) * lev.stride
                        for kk in 1:lev.B, jj in 1:lev.B, ii in 1:lev.B
                            idx_ = base_ + ((lev.ng+kk-1)*lev.nd + (lev.ng+jj-1))*lev.nd + (lev.ng+ii-1) + 1
                            if !isfinite(Float32(hGn[idx_])) || !isfinite(Float32(hTn[idx_]))
                                g_ = (Int(m_.origin[1]) + ii - 1, Int(m_.origin[2]) + jj - 1,
                                      Int(m_.origin[3]) + kk - 1)
                                cov = flev !== nothing && !isempty(flev.live) &&
                                      !isempty(overlapping_blocks(flev,
                                          (Int128(2g_[1]), Int128(2g_[2]), Int128(2g_[3])), (2,2,2)))
                                nbcf = flev !== nothing && !isempty(flev.live) &&
                                       !isempty(overlapping_blocks(flev,
                                          (Int128(2g_[1]-2), Int128(2g_[2]-2), Int128(2g_[3]-2)), (6,6,6)))
                                @printf("  cell %s D=%.4g Ge=%s Tau=%s covered=%s nearCF=%s\n",
                                        string(g_), Float32(hDn[idx_]) * Array(lev.Dsc)[s_],
                                        string(Float32(hGn[idx_])), string(Float32(hTn[idx_])),
                                        string(cov), string(nbcf))
                                shown += 1; shown >= 8 && break
                            end
                        end
                    end
                    flush(stdout)
                    error("NaN detected at level $l step $nstep")
                end
            end
        end
        if nstep % 10 == 0
            nb = [length(hier.levels[l+1].live) for l in 0:length(hier.levels)-1]
            @printf("step %4d  z=%8.2f  dτ=%.3e  blocks=%s  λ=%.3e\n",
                    nstep, 1/a - 1, dτ, string(nb), hier.λ); flush(stdout)
        end
    end
    if !isfinite(a)
        @printf("ABORTED: a went nonfinite at step %d — no dumps\n", nstep)
        return nothing
    end
    @printf("done: %d root steps to z=%.1f in %.1f s\n", nstep, 1/a - 1, time() - t0)

    zmw !== nothing && (BlockAMR.ZOOMMOVIE[] = nothing; BlockAMR.zoommovie_sync!(zmw, hier); close(zmw))   # finalize the zoom-movie manifest
    # ── phase dump (composite level-0 after restriction) for the H2(ρ) pipeline ──
    lev = hier.levels[1]
    hDf = Array(lev.D); hGf = Array(lev.Ge); hsc = Array(lev.Dsc); hesc = Array(lev.Gsc)
    h1 = Array(lev.sp[1]); h2 = Array(lev.sp[2])
    u = MultiCode.cosmo_units(c, a)
    NC = NGRID^3
    ρb = zeros(NC); xh = zeros(NC); fh2 = zeros(NC); Tc = zeros(NC)
    for s in lev.live
        m = lev.meta[s]; base = (Int(s) - 1) * lev.stride
        for k in 1:BBLK, j in 1:BBLK, i in 1:BBLK
            gi = Int(m.origin[1]) + i; gj = Int(m.origin[2]) + j; gk = Int(m.origin[3]) + k
            gidx = gi + (gj - 1) * NGRID + (gk - 1) * NGRID^2
            idx = base + ((lev.ng+k-1) * lev.nd + (lev.ng+j-1)) * lev.nd + (lev.ng+i-1) + 1
            ρ = Float64(hDf[idx]) * hsc[s]
            e = Float64(hGf[idx]) * hesc[s] / max(ρ, 1e-30)
            ρb[gidx] = ρ
            Tc[gidx] = e * (GAMMA - 1) * μ * u.T2
            xh[gidx]  = ChemistryKernels.decode_log2sp(Float64, h1[idx]) / c.XH
            fh2[gidx] = ChemistryKernels.decode_log2sp(Float64, h2[idx]) / c.XH
        end
    end
    zi = round(Int, 1/a - 1)
    MultiCode.write_grid(joinpath(REPORTS, "bamr_cellcmp$(TAG)_z$(zi).bin");
        kind = "bamr_cellcmp", n = NGRID, ndim = 3,
        columns = ["rho" => ρb, "xHII" => xh, "fH2" => fh2, "fHD" => zeros(NC),
                   "T" => Tc])
    @printf("z=%d: <x_HII>=%.3e <f_H2>=%.3e <T>=%.1fK  → %s\n",
            zi, sum(xh)/NC, sum(fh2)/NC, sum(Tc)/NC, REPORTS); flush(stdout)

    # ── leaf-cell dump around the density peak (ALL levels, finest covering) ──
    # Columns (Int64 n header + 8 × Float64[n]): x,y,z,dx in box units (exact
    # from the integer origins), rho (code, level-0 mean ≈ 1), x_HII, f_H2, T[K].
    # Coverage is per OCTANT (regrid children are always half-block octants).
    if get(ENV, "BAM_PROFDUMP", "1") == "1"
        Rp = parse(Float64, get(ENV, "BAM_PROFR", "0.1875"))      # box units
        pg = argmax(ρb) - 1
        pc = (((pg % NGRID) + 0.5) / NGRID, (((pg ÷ NGRID) % NGRID) + 0.5) / NGRID,
              ((pg ÷ NGRID^2) + 0.5) / NGRID)
        cols = ntuple(_ -> Float64[], 8)                # x,y,z,dx,rho,xHII,fH2,T
        for l in 0:length(hier.levels)-1
            lv = hier.levels[l + 1]
            isempty(lv.live) && continue
            Nl = NGRID * 2^l
            cov = Dict{Int32,UInt8}()                   # parent slot → covered octants
            if l + 2 <= length(hier.levels)
                for cs in hier.levels[l + 2].live
                    cm = hier.levels[l + 2].meta[cs]
                    ob = (cm.offset[1] > 0 ? 1 : 0) | ((cm.offset[2] > 0 ? 1 : 0) << 1) |
                         ((cm.offset[3] > 0 ? 1 : 0) << 2)
                    cov[cm.parent] = get(cov, cm.parent, 0x00) | (UInt8(1) << ob)
                end
            end
            hD = Array(lv.D); hG = Array(lv.Ge)
            hs1 = Array(lv.sp[1]); hs2 = Array(lv.sp[2])
            hdsc = Array(lv.Dsc); hesc = Array(lv.Gsc)
            Bh = BBLK ÷ 2
            for s in lv.live
                m = lv.meta[s]
                bc = ntuple(d -> (Float64(m.origin[d]) + BBLK / 2) / Nl, 3)
                bd = sqrt(sum(d -> (mod(bc[d] - pc[d] + 0.5, 1.0) - 0.5)^2, 1:3))
                bd > Rp + BBLK * 0.87 / Nl && continue
                cb = get(cov, s, 0x00)
                base = (Int(s) - 1) * lv.stride
                for k in 1:BBLK, j in 1:BBLK, i in 1:BBLK
                    ob = (i > Bh ? 1 : 0) | ((j > Bh ? 1 : 0) << 1) | ((k > Bh ? 1 : 0) << 2)
                    (cb >> ob) & 0x01 == 0x01 && continue        # covered by a child
                    x = (Float64(m.origin[1]) + i - 0.5) / Nl
                    y = (Float64(m.origin[2]) + j - 0.5) / Nl
                    zc = (Float64(m.origin[3]) + k - 0.5) / Nl
                    # cut by the CONTAINING level-0 cell center: the leaf set
                    # is then the exact complement of the level-0 dump's r>Rp
                    # exterior (no boundary double-count/gap in the profile)
                    r0 = sqrt(sum(q -> (mod((floor((x, y, zc)[q] * NGRID) + 0.5) / NGRID -
                                            pc[q] + 0.5, 1.0) - 0.5)^2, 1:3))
                    r0 > Rp && continue
                    idx = base + ((lv.ng+k-1) * lv.nd + (lv.ng+j-1)) * lv.nd + (lv.ng+i-1) + 1
                    ρ = Float64(hD[idx]) * hdsc[s]
                    e = Float64(hG[idx]) * hesc[s] / max(ρ, 1e-30)
                    push!(cols[1], x); push!(cols[2], y); push!(cols[3], zc)
                    push!(cols[4], 1.0 / Nl); push!(cols[5], ρ)
                    push!(cols[6], ChemistryKernels.decode_log2sp(Float64, hs1[idx]) / c.XH)
                    push!(cols[7], ChemistryKernels.decode_log2sp(Float64, hs2[idx]) / c.XH)
                    push!(cols[8], e * (GAMMA - 1) * μ * u.T2)
                end
            end
        end
        open(joinpath(REPORTS, "bamr_leafprof$(TAG)_z$(zi).bin"), "w") do io
            write(io, Int64(length(cols[1])))
            for col in cols
                write(io, col)
            end
        end
        @printf("leafprof: %d leaf cells within R=%.4f of peak (%.4f,%.4f,%.4f)\n",
                length(cols[1]), Rp, pc[1], pc[2], pc[3]); flush(stdout)
    end
end

import Profile
if get(ENV, "BAM_JLPROF", "0") == "1"
    Profile.init(n = 10^7, delay = 0.001)
    Profile.@profile main()
    open("/tmp/claude-1002/bamr_jlprof.txt", "w") do io
        Profile.print(IOContext(io, :displaysize => (2000, 240));
                      format = :flat, sortedby = :count, mincount = 30)
    end
else
    main()
end
