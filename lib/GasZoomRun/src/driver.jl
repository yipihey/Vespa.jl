# driver.jl — the two-fluid gas zoom driver (formerly lib/ZoomLPT/scripts/gas/run_gas.jl), now run by `GasZoomRun.main(cfg)`.
# Evaluated at the top level of a fresh sandbox module (the body is script-style: globals, closures over globals).  Differences from the script:
#   * every environment READ goes through `CFGENV` (the run's switch snapshot taken once at `main`, a Dict{String,String}); the two writes
#     (BAM_TCMB_FLOOR, BAM_PSPREAD) still hit the real ENV because the libraries read them at run time;
#   * `CFGRUN` (RunConfig) replaces ARGS; `SCRIPTDIR` replaces @__DIR__ for the helper includes (core_dev / diag_fast / jeans_limiter stay in ZoomLPT/scripts/gas).
# Gas smoke test: two-fluid (CDM particles x f_c + baryon gas on the AMR hierarchy) + H2/HD chemistry + Jeans refinement in the P16 level-25/26 HybridZoom
# (tiers, table Phi_ext, lattice hole, shell, frame force, static tier refinement), from z = 200.  See docs/zoomlpt/reports/gas_smoke.md.
#   julia -t 8 --project=lib/ZoomLPT/scripts/p10 run_gas.jl <prep dir with run.toml> <outdir> [MAXSTEPS=0] [TAG=run]
# env: GAS_NDYN(3) GAS_JEANS(16) GAS_JFLOOR(30: Jeans test only above this gas overdensity) GAS_T(Float32|Float16) GAS_ETA(0.05) GAS_DMAX(0.01) GAS_DMIN(2e-4) GAS_NREF(8: DM refinement threshold = NREF tier-0 particle masses per cell at EVERY level (dthresh*8^l, tier-0 = one particle per level-lstat cell); 4 tested, gas_smoke.md s11)
#      GAS_BARYONFRAME=1: run the gas in its own (baryon) bulk frame (docs/zoomlpt/reports/baryon_frame.md): window = dynamic frame with momentum p_f + p_bc (p_bc measured from the species fields over R_f), DM p_rel = -p_bc, gas v - v_bc
#      GAS_ZSTOP (stop at this z) GAS_NOCHEM, GAS_HD(1) GAS_NOJEANS, GAS_MAXWALL (s)
#      GAS_IC = species (DEFAULT: species-resolved ICs from CLASS, scripts/species/species_ics.jl: CDM from dc/Gc, gas db/vb on EVERY refined level, v_bc emerges from theta_b - theta_c;
#               GAS_SPEC = path of species.jls) | lpt (LEGACY: top-grid CLASS-ratio gas, + GAS_ICAMP=1 the constant CDM amplitude split) | uniform (legacy)
#      GAS_FOLLOW=1 with species: control (b): CDM = the matter ICs, gas follows the matter field on every level (delta_b = delta_m, v_b = v_m; GAS_BOOST scales it)
#      GAS_JCONF (default 1.0 = the tier-0 envelope, ~R_f) = confine gas Jeans refinement, the free-fall/Jeans time-step limiters and the n_H,max / clump / snapshot diagnostics to GAS_JCONF x the tier-0 particle envelope (99 % radius) about
#               the tier-0 centroid (uncontaminated fine region); 0 = off (old behaviour).  Dense gas OUTSIDE is reported separately as a CONTAMINATION line.
#      GAS_RESTART = path of a ckpt.jls written by this driver: full two-fluid resume (hierarchy + species + particles + counters; the setup is rebuilt normally, the gas IC is skipped).  GAS_CKPT_STEP = also write a ckpt at that step.
using Profile, BlockAMR, ZoomLPT, CUDA, HDF5, TOML, Printf, Statistics, LinearAlgebra, Dates, FFTW, Serialization
import ChemistryKernels
const BA = BlockAMR; const ZL = ZoomLPT; const CK = ChemistryKernels
wd = CFGRUN.wd; outdir = CFGRUN.outdir; maxsteps = CFGRUN.maxsteps; TAG = CFGRUN.tag      # GasZoomRun: the script arguments come from the RunConfig
out = joinpath(outdir, TAG); mkpath(out)
logio = open(joinpath(out, "run.log"), "a"); say(args...) = (s = string("[", Dates.format(Dates.now(), "HH:MM:SS"), "] ", args...); println(s); println(logio, s); flush(logio); flush(stdout))
const TSETUP0 = time(); tmark(s) = say("SETUPT ", s, " +", round(time() - TSETUP0, digits = 1), " s")
interp1(x, y, x0) = (j = clamp(searchsortedlast(x, x0), 1, length(x) - 1); t = (log(x0) - log(x[j])) / (log(x[j+1]) - log(x[j])); y[j] * (1 - t) + y[j+1] * t)
NDYN = parse(Int, get(CFGENV, "GAS_NDYN", "3")); NJ = parse(Float64, get(CFGENV, "GAS_JEANS", "16")); JFL = parse(Float64, get(CFGENV, "GAS_JFLOOR", "30"))
ETA = parse(Float64, get(CFGENV, "GAS_ETA", "0.05")); DMAX = parse(Float64, get(CFGENV, "GAS_DMAX", "0.01")); DMIN = parse(Float64, get(CFGENV, "GAS_DMIN", "2e-4")); NREF = parse(Float64, get(CFGENV, "GAS_NREF", "8"))
TT = get(CFGENV, "GAS_T", "Float32") == "Float16" ? Float16 : Float32; TT === Float16 && get(CFGENV, "GAS_F16_OK", "0") != "1" && error("GAS_T=Float16: the two-fluid gas is f32 by rule (f16 diverged at the first collapsing cell, report 'f16'); set GAS_F16_OK=1 to override")
 USEHD = get(CFGENV, "GAS_HD", "1") == "1"; NSP = USEHD ? 3 : 2
EVOLVE_MODE = get(CFGENV, "GAS_EVOLVE", "0"); EVOLVE_MODE in ("0", "1", "2") || error("GAS_EVOLVE must be 0, 1 or 2")
EVOLVE_STEP = EVOLVE_MODE == "2"      # 0 = gaszoom_step!; 1 = gaszoom_step! with per-level hydro steps and rebuilds, gravity and DM on the root step (S1/S2); 2 = gaszoom_evolve_step! (S3b): gravity and DM particles per level as well
step_root!(gs, an) = EVOLVE_STEP ? BA.gaszoom_evolve_step!(gs, an; wset = true) : BA.gaszoom_step!(gs, an)
ZSTOP = parse(Float64, get(CFGENV, "GAS_ZSTOP", "0")); MAXWALL = parse(Float64, get(CFGENV, "GAS_MAXWALL", "1e9")); BBLK = parse(Int, get(CFGENV, "GAS_B", "16")); NGG = parse(Int, get(CFGENV, "GAS_NG", "3")); NBUF = 2
JCONF = parse(Float64, get(CFGENV, "GAS_JCONF", "1.0")); RESTART = get(CFGENV, "GAS_RESTART", "")
ENV["BAM_TCMB_FLOOR"] = get(CFGENV, "GAS_TCMBFLOOR", "1")
tmark("driver start")
cfg = TOML.parsefile(joinpath(wd, "run.toml")); GBE = Symbol(get(CFGENV, "GAS_BACKEND", "cuda")); be = BA.backend(GBE)
gsync() = GBE === :cuda ? CUDA.synchronize() : nothing    # GAS_BACKEND=cpu: KernelAbstractions CPU backend (benchmark vs GPU)
"Peak of the CUDA pool since the last call (GiB used, GiB reserved), then reset; (0, 0) without CUDA."
function gpeak()
    GBE === :cuda || return (0.0, 0.0)
    p = CUDA.memory_pool(CUDA.device()); H = CUDA.MEMPOOL_ATTR_USED_MEM_HIGH; R = CUDA.MEMPOOL_ATTR_RESERVED_MEM_HIGH
    v = (Int(CUDA.attribute(UInt64, p, H)) / 2^30, Int(CUDA.attribute(UInt64, p, R)) / 2^30)
    CUDA.attribute!(p, H, UInt64(0)); CUDA.attribute!(p, R, UInt64(0))
    return v
end
gmem() = GBE === :cuda ? (CUDA.total_memory() - CUDA.available_memory()) / 2^30 : 0.0
get(CFGENV, "GAS_MEM", "device") == "managed" && BA.set_memory_mode!(:managed)      # unified-memory pools (host RAM backs what does not fit on the card)
tab = ZL.read_table(cfg["table"]); ic = ZL.read_deep_zoom_ics(cfg["ics"])
tier_h5 = h5open(cfg["tiers"], "r") do h; (; tier = Int.(read(h["tier"])), r_out = read(h["r_out"]), d = read(h["d"])); end
# ic-l29: mask-shaped finest tiers: the outer-rim trim of the tier-following refinement follows the mask regions (ZoomLPT.make_rim_trim); needs the non-lean particle store (BAM_PLEAN=0)
tmark("tab+ICs read")
const MASKM = h5open(h -> haskey(h, "tiermask") ? ZoomLPT.read_tier_mask(h) : nothing, cfg["tiers"], "r")
MASKM !== nothing && get(CFGENV, "BAM_PLEAN", "1") != "0" && get(CFGENV, "BAM_COMPACT", "0") != "1" && error("this IC set has mask-shaped tiers: run with BAM_PLEAN=0 (the lean particle store's device trim is spherical; BAM_COMPACT=1 uses the lean store with membership bits)")
tmark("tiers+mask read")
NB = cfg["NB"]; L = cfg["L"]; Ωm = cfg["Omega_m"]; RL = cfg["R_L"]; R_T = cfg["R_T"]; h_top = cfg["h_top"]
LT = ZL.LawTime(tab.growth); bgc = LT.bg; Ωb = bgc.Ωb; Ωc_ = bgc.Ωc; fc = Ωc_ / (Ωb + Ωc_); fb = 1 - fc
haskey(CFGENV, "GAS_FB") && (fb = parse(Float64, CFGENV["GAS_FB"]); fc = 1 - fb)      # control (c): ~0 gas mass, DM carries the matter (run-B-like)
a0 = cfg["a_start"]; a_end = cfg["a_end"]; hlittle = hasproperty(tab, :h) ? tab.h : 0.6766
mtier = Int8.(tier_h5.tier); tier0 = findall(==(0), tier_h5.tier); d_tier = tier_h5.d
LSTATCAP = parse(Int, get(CFGENV, "GAS_LSTATCAP", "99"))      # ic-l29: finest static (tier-following) level; the L28 tier-0 region (1.6e8 particles) refined to the particle spacing needs ~100 GB of grid
lstat = min(LSTATCAP, maximum(max(0, ceil(Int, log2(h_top / d) - 1e-9)) for d in d_tier)); lmax = lstat + NDYN
say("Ωb=$Ωb Ωc=$Ωc_ f_b=$(round(fb, digits=4)) h=$hlittle lstat=$lstat lmax=$lmax T=$TT nsp=$NSP Jeans=$NJ floor=$JFL")
spec = BA.zoom_spec(be, tab; N = NB, L, Ωm, lin = ZL.lin_option(bgc, :all))
tmark("zoom_spec")
hier = AMRHierarchy(; nbase = (NB, NB, NB), ng = NGG, B = BBLK, backend = GBE, T = TT, nsp = NSP, gamma = 5/3, cfl = 0.3, Lcap = lmax, scheme = :rk2)
init_base_level!(hier); build_level_tables!(hier, 0)
# gaszoom-stream G5: GAS_PSTREAM=tile,K keeps the CDM particles in pinned host memory (tiles streamed through the device; ADR-0009 S7); BAM_PLEAN=0 is required with streamed grid levels (G6)
PSOPT = (s_ = get(CFGENV, "GAS_PSTREAM", ""); isempty(s_) ? nothing : (v_ = parse.(Int, split(s_, ",")); (; tile = v_[1], K = length(v_) > 1 ? v_[2] : 3)))
say("particle store: LEAN=$(BA.LEAN[]) (BAM_PLEAN=$(get(CFGENV, "BAM_PLEAN", "unset"))), GAS_PSTREAM=$(PSOPT)")
get(CFGENV, "GAS_MEMTRACE", "0") == "1" && say(@sprintf("MEMTRACE before line 40: %.2f GiB used", (CUDA.total_memory() - CUDA.available_memory()) / 2^30))
tmark("hier base level")
it = BA.isolated_topgrid(be, NB, 1 / NB); ENV["BAM_PSPREAD"] = "1"; BA._RHODM[] = 1.0
NREFP = parse(Float64, get(CFGENV, "GAS_NREFP", "0"))      # GAS_NREFP=N: DM refinement threshold = N real tier-0 particles per cell (unset/0: the NREF/NREFCAP/MASSEXP rule, bit-identical)
# M16 HALO-LOCAL NREFP: GAS_NREFP_R200=<n> (radius in R200m) or GAS_NREFP_RPC=<pc proper> (or GAS_NREFP_REGION=1 with either) restricts the NREFP rule to a sphere about the target core (tgt_c, refreshed every regrid);
# outside it the GAS_NREF/NREFCAP/MASSEXP rule.  R200m = GAS_R200M_PC proper pc at z = GAS_R200M_Z (default 170 pc at z = 21; fixed comoving).  GAS_NREFP_BUF = ramp width as a fraction of the radius (default 0.5).  Unset: bit-identical.
NREFP_R200 = parse(Float64, get(CFGENV, "GAS_NREFP_R200", "0")); NREFP_RPC = parse(Float64, get(CFGENV, "GAS_NREFP_RPC", "0")); NREFP_BUF = parse(Float64, get(CFGENV, "GAS_NREFP_BUF", "0.5"))
NREFP_REGION = NREFP > 0 && (NREFP_R200 > 0 || NREFP_RPC > 0)
R200M_PC = parse(Float64, get(CFGENV, "GAS_R200M_PC", "170")); R200M_Z = parse(Float64, get(CFGENV, "GAS_R200M_Z", "21"))
pol = BlockRefinementPolicy(; dthresh = fc * NREF / 8.0^lstat, nbuf = NBUF, every = parse(Int, get(CFGENV, "GAS_REGRID", "4")), lmax, dm_criterion = true, must_refine_lmax = lstat, must_refine_thr = 0.5 * fc, dm_gas_weight = parse(Float64, get(CFGENV, "GAS_DMGAS", "0")), mass_exponent = parse(Float64, get(CFGENV, "GAS_MASSEXP", "0")), dm_factor_cap = parse(Float64, get(CFGENV, "GAS_NREFCAP", "Inf")) / NREF, dm_pmass = (NREFP > 0 && !NREFP_REGION) ? fc * NREFP * (d_tier[1] / h_top)^3 : 0.0, dm_pmass_in = NREFP_REGION ? fc * NREFP * (d_tier[1] / h_top)^3 : 0.0,      # GAS_NREFCAP: cap of the per-level DM threshold in tier-0 particles/cell (default Inf = off)
                            zoom_center = (0.5, 0.5, 0.5), zoom_lmin = 1,
                            zoom_r = parse(Float64, get(CFGENV, "GAS_ZOOMR", string(spec.hole.rl - sqrt(3) / 2 * BBLK / (2 * NB) - 1e-3))),   # level-1 block CORNERS must stay inside the Phi_ext validity radius hole.rl (ADR-0008 P9c); matters for B = 16
                            jeans_ncells = get(CFGENV, "GAS_NOJEANS", "0") == "1" ? 0.0 : NJ, jeans_rho_floor = JFL * fb,
                            conf_lmin = (get(CFGENV, "GAS_CONFMASK", "") != "" && get(CFGENV, "GAS_CONFL", "") != "") ? parse(Int, CFGENV["GAS_CONFL"]) : typemax(Int))   # GAS_CONFMASK=<h5 with 'idx' = 0-based particle indices> GAS_CONFL=<level>: DM refinement at l >= CONFL only in the Eulerian image of the marked Lagrangian region (default off)
say(@sprintf("n1: B = %d NB = %d hole.rl = %.4f zoom_r = %.4f (box units)", BBLK, NB, spec.hole.rl, pol.zoom_r))
# IC AMPLITUDE (finding of the gas_smoke DM-lag diagnosis): the MUSIC ICs (tf_inside = CLASS delta_m) are the TOTAL-matter field; the two-fluid start needs
#   delta_m = f_c delta_c + f_b delta_b = (f_c + f_b r) delta_c  =>  CDM displacement x 1/(f_c + f_b r_d), CDM velocity x 1/(f_c + f_b r_v)  (r = CLASS ratios, k = 100 h/Mpc).
# GAS_ICAMP=1 applies it to the particles (GAS_ICAMP=0: the old, 8 % low total-matter start).
ICMODE = get(CFGENV, "GAS_IC", "species"); OUTMODE = get(CFGENV, "GAS_OUTER", "lpt")
FOLLOW = get(CFGENV, "GAS_FOLLOW", "0") == "1"
REF = get(CFGENV, "GAS_REF", "0") == "1"      # reference: CDM from the species ICs (mass f_c), baryons a uniform, pinned (non-clustering) background; needs GAS_VBC=0
# restart: only npart / vbc / db_shift of the species file are needed (the CDM positions come from the checkpoint, the gas IC is skipped); a small sidecar <species.jls>.meta.jls (written on the first full read) saves the ~1 min deserialize of the 50 GB file at L29
function load_spec(path)
    meta = path * ".meta.jls"
    if RESTART != "" && isfile(meta) && mtime(meta) >= mtime(path); say("species ICs: sidecar ", meta); return deserialize(meta); end
    sp = deserialize(path)
    try; serialize(meta * ".tmp$(getpid())", (; npart = sp.npart, vbc = sp.vbc, db_shift = sp.db_shift)); mv(meta * ".tmp$(getpid())", meta; force = true); catch e; say("species sidecar not written: ", sprint(showerror, e)); end
    return sp
end
SPEC = ICMODE == "species" ? load_spec(get(CFGENV, "GAS_SPEC", "/zpool/nvme/data/tabel_scratch/deepzoom/gas/species/L25/species.jls")) : nothing
if SPEC !== nothing
    SPEC.npart == size(ic.q, 2) || error("species file has $(SPEC.npart) particles, the prep $(size(ic.q, 2))")
    (FOLLOW || RESTART != "") || (global ic = merge(ic, (; xrel = SPEC.xrel_new, prel = SPEC.prel_new)))     # restart: the matter-IC positions build the store, the checkpoint overwrites them         # CDM from dc (displacement) and Gc (velocity) in correction form; control: the matter ICs
    say(@sprintf("species ICs (%s): CDM %s; v_bc(species) = (%.4f %.4f %.4f) km/s |%.4f|; baryon displacement offset d_b = (%.3e %.3e %.3e) Mpc/h = %.3f R_L", get(CFGENV, "GAS_SPEC", "L25"), FOLLOW ? "= matter ICs (control)" : "from dc/Gc",
                 SPEC.vbc..., norm(SPEC.vbc), SPEC.db_shift..., norm(SPEC.db_shift) / RL))
end
ICAMP = ICMODE == "lpt" && get(CFGENV, "GAS_ICAMP", "0") == "1"           # LEGACY (constant-factor CDM amplitude split), only with the legacy top-grid gas IC
if ICAMP
    _cz = [1500, 1400, 1300, 1200, 1100, 1000, 900, 800, 700, 600, 500, 400, 300, 200, 150, 100, 70, 50, 30, 20]
    _ct = ZL.TwoFluid.read_class_tables("/zpool/nvme/data/tabel_scratch/deepzoom/p7b/class", _cz); _iz = argmin(abs.(_cz .- (1 / a0 - 1)))
    global ad, av = ZL.TwoFluid.cdm_split_amplitudes(_ct, _iz, fc, fb)
    ic = merge(ic, (; xrel = ic.q .+ ad .* (ic.xrel .- ic.q), prel = av .* ic.prel))
    say(@sprintf("GAS_ICAMP: CDM displacement x %.5f , velocity x %.5f", ad, av))
end
Vp = ic.V .* fc                                              # CDM particles carry the CDM fraction of the matter
get(CFGENV, "GAS_MEMTRACE", "0") == "1" && say(@sprintf("MEMTRACE before line 67: %.2f GiB used", (CUDA.total_memory() - CUDA.available_memory()) / 2^30))
tmark("policy/species file (before HybridZoom)")
hz = HybridZoom(hier, spec, it; x_rel = ic.xrel, p_rel = ic.prel, V = Vp, a0 = a0, mode = :frame, gradient = :fd4amr, amr_levels = lmax, policy = pol, regrid_every = parse(Int, get(CFGENV, "GAS_REGRID", "4")),
                mg = (ncycle = parse(Int, get(CFGENV, "GAS_MGNCYC", "12")), mgeps = parse(Float64, get(CFGENV, "GAS_MGEPS", "1e-5"))), fine_idx = BA.to_device(be, Int32.(tier0), Int32), compensated = true, pstream = PSOPT, ldm = min(lmax, BA.particle_lmax(hier), parse(Int, get(CFGENV, "GAS_LDM", "99"))))   # GAS_LDM: DM force smoothing = cap the raw particle deposit at this level (deeper levels inject the parent dm); default 99 = off (unchanged)   # levels deeper than the 21-bit particle-key bound (17 at 112/B8) inject the parent dm instead of a raw deposit (n1j: cap 18)
tmark("HybridZoom constructed")
BA.set_tiers!(hz, mtier; block = ic.V .^ (1 / 3), drive = mtier .== 0)
PSOPT !== nothing && BA.park_fine_idx!(hz)      # M15: the tier-0 index lives on the host with streamed particles (4.8 GiB of the device pool at L29)
tmark("set_tiers")
RIM = MASKM === nothing ? nothing : ZoomLPT.make_rim_trim(MASKM, ic.x_c0, L, tier_h5.r_out; Lbox = (hasproperty(ic, :origin) && ic.origin !== nothing ? ic.origin.boxlength : 16384.0))
tmark("rim trim")
BA.set_tier_refinement!(hz, d_tier; rtier = mtier, r_out = tier_h5.r_out, nbuf = NBUF, marg_fac = 3.0, rim = RIM, lcap = lstat, shell_slack = parse(Float64, get(CFGENV, "GAS_SHELL_SLACK", "0")))      # slack: with GAS_LSTATCAP the P10c shell rule (2B+1 finest cells) is measured in the capped cells; the L28 shells are 16 of 17
if pol.conf_lmin < typemax(Int)
    MASKM === nothing || error("GAS_CONFMASK indexes the level-24 particle set; mask-tier ICs are already confined (tier 0 = the mask): unset GAS_CONFMASK / GAS_CONFL")
    cidx = h5open(f -> Int.(read(f, "idx")), CFGENV["GAS_CONFMASK"], "r") .+ 1                # 0-based (numpy) -> 1-based indices into the particle arrays
    (minimum(cidx) >= 1 && maximum(cidx) <= length(hz.parts.px)) || error("GAS_CONFMASK idx out of range for $(length(hz.parts.px)) particles")
    BA.set_conf_mark!(hz, cidx); say(@sprintf("Lagrangian DM confinement: %d marked particles, DM refinement at l >= %d only in their Eulerian image", length(cidx), pol.conf_lmin))
end
get(CFGENV, "GAS_MEMTRACE", "0") == "1" && say(@sprintf("MEMTRACE before line 71: %.2f GiB used", (CUDA.total_memory() - CUDA.available_memory()) / 2^30))
tmark("set_tier_refinement")
BA.set_lattice_hole!(hz, ic.q)                               # hole removes the f_c lattice + the (full-weight) shell; the gas background is removed below with -f_b W
# ---- gas: taper weight W(r) (smooth, 1 inside R_T - 3 dx0) and its background ---------------------------------------------------------------------
tmark("lattice hole")
dx0 = 1 / NB; N = NB
Wh = zeros(Float32, N^3); r3 = Float64[]
for k in 0:N-1, j in 0:N-1, i in 0:N-1
    r = L * sqrt(((i + 0.5) / N - 0.5)^2 + ((j + 0.5) / N - 0.5)^2 + ((k + 0.5) / N - 0.5)^2)
    Wh[i + 1 + N * j + N^2 * k] = Float32(clamp((R_T - r) / (3 * L * dx0), 0, 1))
end
get(CFGENV, "GAS_MEMTRACE", "0") == "1" && say(@sprintf("MEMTRACE before line 79: %.2f GiB used", (CUDA.total_memory() - CUDA.available_memory()) / 2^30))
Wd = BA.to_device(be, Wh, Float32); bgd = BA.to_device(be, -fb .* Wh, Float32)
attach_gas!(hz, GasGravity(be, N; wmask = Wd, background = bgd)); get(CFGENV, "GAS_BARYONFRAME", "0") != "0" && BA.set_gas_taper!(BA._GASHOOK[hz]; R_T = R_T, L = L, fb = fb)      # baryon frame: W and -fb W follow the expansion centre
get(CFGENV, "GAS_MEMTRACE", "0") == "1" && say(@sprintf("MEMTRACE before line 81: %.2f GiB used", (CUDA.total_memory() - CUDA.available_memory()) / 2^30))
tmark("attach_gas")
RESTART == "" && (BA.hybrid_compute_accel!(hz, a0); gsync())          # also fills hz.rho (particle deposit on the topgrid); restart: restore_gas_restart_state! re-derives the force at the checkpoint time
# ---- cosmology, thermodynamics at z=200 ---------------------------------------------------------------------------------------------------------
tmark("first accel")
E = a -> ZL.lt_E(LT, a)
om, ol = BA.match_chem_cosmology(E, hlittle, collect(15.0:15.0:210.0))
gc = GasCosmo(; E, drift = spec.drift_factor, kick = spec.kick_factor, Ωb, Ωc = Ωc_, h = hlittle, box = L, Om_chem = om, OL_chem = ol)
th = let tab_ = [parse.(Float64, split(l)) for l in eachline("/zpool/nvme/data/tabel_scratch/deepzoom/p7b/class/thermo/th_thermodynamics.dat") if !startswith(l, "#") && !isempty(strip(l))]
    o = sortperm([r[1] for r in tab_]; rev = true); (z = [tab_[i][1] for i in o], xe = [tab_[i][3] for i in o], Tb = [tab_[i][7] for i in o]) end
interp_z(z, y) = (j = clamp(searchsortedlast(-th.z, -z), 1, length(th.z) - 1); t = (z - th.z[j]) / (th.z[j+1] - th.z[j]); y[j] * (1 - t) + y[j+1] * t)
T_cls(z) = interp_z(z, th.Tb); xe_cls(z) = interp_z(z, th.xe)
zs0 = 1 / a0 - 1; xe0 = xe_cls(zs0); T0 = haskey(CFGENV, "GAS_T0") ? parse(Float64, CFGENV["GAS_T0"]) : T_cls(zs0); fh = BA.gas_fh(gc)
VBC0 = parse(Float64, get(CFGENV, "GAS_VBC", "1")) .* (SPEC === nothing ? (4.665668, -0.853763, -7.884628) : Tuple(SPEC.vbc))                      # km/s at z = 200: members mean, docs/zoomlpt/reports/vbc_target.md (the P7b level-20 two-fluid field)
vbc_fun = a -> ntuple(d -> VBC0[d] * a0 / a, 3)               # linear decay v ∝ 1/a (Compton drag toward the photon frame OFF: Γ/H ≈ 0.1 -> 0.01 over z = 200 -> 100; no photon-velocity table for this target)
u0 = BA.gas_units(gc, a0)
e0 = BA.gas_e_of_T(gc, T0, xe0) / u0.v^2
XH2_0 = parse(Float64, get(CFGENV, "GAS_XH2_0", "5.0e-7")); XHD_0 = 1.0e-14   # x_H2 (mass) at z=200 from the full-network IGM integral (chem_check_igm.jl: 5.1e-7)
outs = GasOutside(fb, e0, fh * xe0, XH2_0, a0, XHD_0)
sp0 = USEHD ? (CK.encode_log2sp(Float32(fh * xe0)), CK.encode_log2sp(Float32(XH2_0)), CK.encode_log2sp(Float32(XHD_0))) : (CK.encode_log2sp(Float32(fh * xe0)), CK.encode_log2sp(Float32(XH2_0)))
vb0 = BA.gas_code_velocity(gc, a0, vbc_fun(a0))
# gas IC.  GAS_IC=lpt (default): delta_b and v_b on the top grid from the SAME element fields as the CDM (particles + zone-S shell) through the CLASS transfer ratios at z = 200:
#   delta_b = delta_c + F^-1[(d_b/d_cdm - 1) delta_c],  v_b = F^-1[(t_b/t_cdm) v_c]  (+ the uniform v_bc stream); beyond the buffer radius the LPT outer state (item 2).
# GAS_IC=uniform: the old start (delta_b = 0, v_pec = 0, v_bc stream only).
chemkw = get(CFGENV, "GAS_NOCHEM", "0") == "1" ? nothing : (;)
gs = GasZoom(; gc, hier, hz, outside = outs, vbc = vbc_fun, vtarget = a -> (0.0, 0.0, 0.0), a0, dlnamax = DMAX, drag = false, chem = chemkw)
println("LIMITER: hydro reconstruction = ", BA.LIMITER_NAME, " (BAM_LIMITER)")
get(CFGENV, "GAS_LEVELSTEP", "0") == "1" && (BA.set_levelstep!(hier; nmax = parse(Int, get(CFGENV, "GAS_LSNMAX", "64")), parent_first = get(CFGENV, "GAS_LSPF", "1") == "1"); println("LEVELSTEP: per-level adaptive gas steps ON (ADR-0009 S10)"))
set_gas_bc!(hier; rho = fb, v = vb0, e = e0, sp = sp0)
BA.set_gas_jeans_confine!(gs; fac = JCONF)
# GAS_GAMMAEFF=1|exact: per-cell effective gamma(x_H2, T) in the hydro (docs/zoomlpt/reports/highdens_chem.md); default off = constant 5/3 (bit-identical)
get(CFGENV, "GAS_GAMMAEFF", "0") != "0" && (BA.set_gamma_eff!(; fh, mode = CFGENV["GAS_GAMMAEFF"] == "exact" ? :exact : :onepass); println("GAMMAEFF: per-cell effective gamma ON (", CFGENV["GAS_GAMMAEFF"] == "exact" ? "exact" : "one-pass", " inversion)"))
JRAD = parse(Float64, get(CFGENV, "GAS_JRAD", "0"))
jreg = Ref((; center = (0.5, 0.5, 0.5), radius = Inf, r_env = Inf))      # tier-0 region for diagnostics / limiters (refreshed every step)
function refresh_region!()
    JCONF > 0 || return nothing
    BA.update_jeans_region!(gs); e = BA.gas_jeans_envelope(gs); jreg[] = (; center = e.center, radius = e.radius, r_env = e.r_env)
    # n1: GAS_JRAD (comoving kpc/h) > 0 and a target: the Jeans region is a sphere of that radius about the TARGET core (the tier-0 centroid is ~75 kpc/h from the neighbour halo)
    if JRAD > 0 && TGTR > 0 && isdefined(@__MODULE__, :tl) && step >= 4
        # M21 S2b: a PERSISTENT override: update_jeans_region! (called again by gaszoom_step! / _regrid_due! right before the flags) installs this sphere, not fac x the tier-0 envelope
        c = tgt_c[]; BA.set_gas_jeans_override!(gs; center = c, radius = JRAD / (L * 1000)); BA.update_jeans_region!(gs); jreg[] = (; center = c, radius = JRAD / (L * 1000), r_env = e.r_env)
    end
    nothing
end
inreg(x, y, z) = (c = jreg[].center; (x - c[1])^2 + (y - c[2])^2 + (z - c[3])^2 <= jreg[].radius^2)
# TARGET-halo selection (GAS_TGTR = radius in R_L about the DM tier-0 core centre st.c, 0 = off = old behaviour): diagnostics, Jeans limiter, snapshots use only gas inside it; every
# other dense object (inside the enlarged fine region or outside) is reported separately in the REGION/OTHER lines.
TGTR = parse(Float64, get(CFGENV, "GAS_TGTR", "0"))
tgt_c = Ref((0.5, 0.5, 0.5))
function intgt(x, y, z)
    TGTR > 0 || return inreg(x, y, z)
    c = tgt_c[]; (x - c[1])^2 + (y - c[2])^2 + (z - c[3])^2 <= (TGTR * RL / L)^2
end
# M16: the halo-local NREFP sphere follows the target core (tgt_c) at every regrid; `acur` = scale factor of the regrid that follows
function refresh_nrefp!(acur)
    NREFP_REGION || return nothing
    Rpc = NREFP_RPC > 0 ? NREFP_RPC : NREFP_R200 * R200M_PC * (1 + R200M_Z) * acur       # R200m is a fixed comoving length; proper pc at `acur`
    Rbox = (NREFP_RPC > 0 ? NREFP_RPC : NREFP_R200 * R200M_PC * (1 + R200M_Z) * acur) / acur * hlittle / (L * 1e6)
    c = tgt_c[]; BA.set_nrefp_region!(hier; center = c, radius = Rbox, buffer = NREFP_BUF * Rbox)
    return (; Rpc, Rbox, c)
end
Dg = fill(fb, N^3); VX = fill(vb0[1], N^3); VY = fill(vb0[2], N^3); VZ = fill(vb0[3], N^3)
icinfo = nothing
species_fs = nothing
if ICMODE == "species"
    # species-resolved gas: delta_b and v_b from the per-level CLASS fields (crops of the MUSIC level lattices = the AMR levels 0..lstat), cubic interpolation at the Lagrangian position
    # q = x_rel - d_b (x_rel: Eulerian, relative to the CDM frame; d_b the baryon-CDM displacement offset), falling back to the coarser level outside a crop.  No top-grid ratio filtering.
    cb0 = collect(BA._expansion_cb(hz)); vfac = BA.gas_code_velocity(gc, a0, (1.0, 0.0, 0.0))[1]
    sVBC = parse(Float64, get(CFGENV, "GAS_VBC", "1")); boost = parse(Float64, get(CFGENV, "GAS_BOOST", "1")); RESTART != "" || SPEC.lamr0 + lstat <= SPEC.lmax || error("species file lacks levels")
    rin_ = (R_T / L) - 3 * dx0
    function species_eval(l, X, Y, Z)
        n = length(X)
        xr = ((X .- cb0[1]) .* L, (Y .- cb0[2]) .* L, (Z .- cb0[3]) .* L)
        # Lagrangian -> Eulerian (Zel'dovich) mapping of the species crops: x = q + s(q), delta_E = 1/J - 1, v attached to q.  GAS_VBC < 1 removes (1 - GAS_VBC) of the baryon-CDM offset d_b.
        xq = FOLLOW ? xr : ntuple(a -> xr[a] .+ (1 - sVBC) * SPEC.db_shift[a], 3)
        D, V1, V2, V3 = ZL.Species.sample_levels_lag(SPEC.levels, SPEC.lamr0, min(l, lstat), xq; skey = FOLLOW ? :sm : :sb, dkey = FOLLOW ? :rm : :rb, vkey = FOLLOW ? :vm : :vb, q0 = FOLLOW ? (0.0, 0.0, 0.0) : Tuple(Float64.(SPEC.db_shift))); V = [V1, V2, V3]
        ok = isfinite.(D) .& (sqrt.((X .- 0.5) .^ 2 .+ (Y .- 0.5) .^ 2 .+ (Z .- 0.5) .^ 2) .< rin_)
        vbcu = FOLLOW ? (0.0, 0.0, 0.0) : ntuple(a -> (1 - sVBC) * SPEC.vbc[a], 3)          # GAS_VBC scales the uniform stream (the fluctuating part is physics)
        return (fb .* (1 .+ boost .* ifelse.(ok, D, 0.0)), [vfac .* boost .* ifelse.(ok, V[a], 0.0) .- vfac .* vbcu[a] .* (FOLLOW ? 0 : 1) .* ok for a in 1:3]..., ok)
    end
    species_fs = REF ? nothing : species_eval
    set_gas_outer_lpt!(gs, fb)
    if RESTART == ""      # restart: the gas comes from the checkpoint
    st0 = BA.gas_outer_lpt_fields!(gs, a0)
    xs = [(i - 0.5) / N for i in 1:N, j in 1:N, k in 1:N]; ys = [(j - 0.5) / N for i in 1:N, j in 1:N, k in 1:N]; zs = [(k - 0.5) / N for i in 1:N, j in 1:N, k in 1:N]
    D0_, vx0_, vy0_, vz0_, ok0 = species_eval(0, vec(xs), vec(ys), vec(zs))
    Dt0 = Float64.(BA.to_host(st0.Dt))
    Dg = ifelse.(ok0, D0_, Dt0)
    for (V_, d, v0) in ((VX, 1, vx0_), (VY, 2, vy0_), (VZ, 3, vz0_))
        stc = Float64.(BA.to_host((st0.S1, st0.S2, st0.S3)[d])); V_ .= ifelse.(ok0, v0, stc ./ Dt0)
    end
    if REF; Dg .= fb; for (V_, d) in ((VX, 1), (VY, 2), (VZ, 3)); V_ .= vb0[d]; end; set_gas_outer_lpt!(gs, nothing); end     # reference: uniform gas (velocity = stream)
    end
    OUTMODE == "lpt" || set_gas_outer_lpt!(gs, nothing)
    if RESTART == ""
    dd_ = D0_[ok0] ./ fb .- 1
    say(@sprintf("IC (GAS_IC=species%s): level 0, %d interior cells: rms delta_b = %.4e, mean %.2e; rms v_rel = %.4f km/s (code vfac %.4e)", FOLLOW ? ", FOLLOW (control)" : "", count(ok0), std(dd_), mean(dd_),
                 sqrt(mean(abs2, vx0_[ok0] ./ vfac)), vfac))
    end
end
if ICMODE == "lpt"
    TFm = ZL.TwoFluid; CLASSDIR = "/zpool/nvme/data/tabel_scratch/deepzoom/p7b/class"; CZ = [1500, 1400, 1300, 1200, 1100, 1000, 900, 800, 700, 600, 500, 400, 300, 200, 150, 100, 70, 50, 30, 20]
    ctab = TFm.read_class_tables(CLASSDIR, CZ); izc = argmin(abs.(CZ .- zs0)); abs(CZ[izc] - zs0) < 0.5 || error("GAS_IC=lpt: no CLASS table at z = $zs0")
    cb0 = collect(BA._expansion_cb(hz)); sh = hz.spec.shell; D0, _, _, _, dq0 = BA._frame(hz.spec, a0)
    qs = Float64.(Array(sh.qrel)); ps_ = Float64.(Array(sh.psi)); pwp = BA.shell_pos_weights(sh, D0); pwv = hz.spec.shell_pw(a0)
    ss = zeros(3, sh.nS); psh = zeros(3, sh.nS); for o in 1:sh.nord; ss .+= pwp[o] .* ps_[:, :, o]; psh .+= pwv[o] .* ps_[:, :, o]; end
    offs = [dq0[c] + cb0[c] * L for c in 1:3]
    u_all = hcat(ic.xrel ./ L .+ cb0, (qs .+ ss .+ offs) ./ L); s_all = hcat(ic.xrel .- ic.q, ss); p_all = hcat(ic.prel, psh); w_all = vcat(ic.V, Float64.(Array(sh.vw)))
    gf = TFm.gas_ics_fields(u_all, s_all, p_all, w_all, N, L, ctab, izc; deconv = get(CFGENV, "GAS_ICDECONV", "0") == "1")
    ICMODE == "lpt" && get(CFGENV, "GAS_FOLLOW", "0") == "1" && (gf = merge(gf, (; δb = parse(Float64, get(CFGENV, "GAS_BOOST", "1")) .* gf.δc, vb = parse(Float64, get(CFGENV, "GAS_BOOST", "1")) .* gf.vc)))      # control (b): baryons start on the CDM (delta_b = delta_c, v_b = v_c)
    # inside the buffer radius: IC grid; beyond it: the LPT outer target (same as the per-step buffer)
    set_gas_outer_lpt!(gs, fb); st0 = BA.gas_outer_lpt_fields!(gs, a0)
    rin = (R_T / L) - 3 * dx0                                   # box fractions
    inside = vec([sqrt(((i - 0.5) / N - 0.5)^2 + ((j - 0.5) / N - 0.5)^2 + ((k - 0.5) / N - 0.5)^2) < rin for i in 1:N, j in 1:N, k in 1:N])
    Dg = ifelse.(inside, fb .* (1 .+ vec(gf.δb)), Float64.(BA.to_host(st0.Dt)))
    for (V_, d) in ((VX, 1), (VY, 2), (VZ, 3))
        stc = Float64.(BA.to_host((st0.S1, st0.S2, st0.S3)[d]))
        V_ .= ifelse.(inside, vb0[d] .+ vec(gf.vb[d]), stc ./ Float64.(BA.to_host(st0.Dt)))
    end
    OUTMODE == "lpt" || set_gas_outer_lpt!(gs, nothing)
    # IC validation: delta_b/delta_c and v_b - v_c vs the CLASS ratios, in the covered interior
    cm = inside .& vec(gf.cover); dc_ = vec(gf.δc)[cm]; db_ = vec(gf.δb)[cm]
    dvk = ntuple(d -> BA.gas_kms(gc, a0, (vec(gf.vb[d] .- gf.vc[d])[cm] |> x -> sqrt(mean(abs2, x)), 0.0, 0.0))[1], 3)
    dvc = ntuple(d -> BA.gas_kms(gc, a0, (sqrt(mean(abs2, vec(gf.vc[d])[cm])), 0.0, 0.0))[1], 3)
    global icinfo = (; sdc = std(dc_), sdb = std(db_), cor = cor(dc_, db_), dvbc_rms = norm(dvk), vc_rms = norm(dvc), n = count(cm))
    say(@sprintf("IC (GAS_IC=lpt): interior cells %d: rms δ_c = %.4e, rms δ_b = %.4e (δ_b/δ_c = %.4f; CLASS d_b/d_cdm at k = 20/100/300 h/Mpc: %.4f %.4f %.4f), corr %.5f; rms v_c = %.4f km/s, rms (v_b - v_c) = %.4f km/s (CLASS t_b/t_cdm - 1 at the same k: %.4f %.4f %.4f)",
                 icinfo.n, icinfo.sdc, icinfo.sdb, icinfo.sdb / icinfo.sdc, (interp1(ctab.k, ctab.db[izc, :] ./ ctab.dc[izc, :], k_) for k_ in (20.0, 100.0, 300.0))..., icinfo.cor, icinfo.vc_rms, icinfo.dvbc_rms,
                 (interp1(ctab.k, ctab.tb[izc, :] ./ ctab.tc[izc, :], k_) - 1 for k_ in (20.0, 100.0, 300.0))...))
end
tmark("gas IC")
RESTART == "" && set_level0_gas!(hier; D = Dg, vx = VX, vy = VY, vz = VZ, e = fill(e0, N^3), sp1 = fill(sp0[1], N^3), sp2 = fill(sp0[2], N^3), sp3 = USEHD ? fill(sp0[3], N^3) : nothing)
tmark("set_level0_gas")
RESTART == "" && lmax > 0 && for k_ in 1:parse(Int, get(CFGENV, "GAS_INITREGRID", string(lmax + 1)))      # GAS_INITREGRID: rounds of the initial cascade (lstat + 2 suffice when only the static levels exist yet)
    BA.tier_regrid!(hz)
    GC.gc(); CUDA.reclaim()                    # ic-l29: the per-level particle deposit/sort buffers of a 2e8-particle static selection (3.4 GB per level at L28) stay in the CUDA pool otherwise
    get(CFGENV, "GAS_MEMTRACE", "0") == "1" && say(@sprintf("  initial regrid %d: %.2f GiB used; blocks/level %s", k_, (CUDA.total_memory() - CUDA.available_memory()) / 2^30, join((length(l.live) for l in hier.levels), "/")))
end
# ic-l29: type-stable leaf-cell index scan (the former top-level `for ... push!` loops ran at ~6 us/cell in global scope: 4.7 min at L28 level 5); same cells, same order, same arithmetic
function leaf_cell_idx(lev, cm_)
    B = lev.B; ng = lev.ng; nd = lev.nd; stride = lev.stride; live = Array(lev.live); out = Int[]; sizehint!(out, length(live) * B^3)
    @inbounds for sl in live, k in 0:B-1, j in 0:B-1, i in 0:B-1
        idx = (Int(sl) - 1) * stride + ((k + ng) * nd + (j + ng)) * nd + (i + ng) + 1
        cm_[idx] != 0x00 && continue
        push!(out, idx)
    end
    return out
end
leaf_gas_density(Dh, Dsc_, ids, stride) = Float64[Float64(Dh[i]) * Float64(Dsc_[(i - 1) ÷ stride + 1]) for i in ids]
if species_fs !== nothing && RESTART == ""
    nset = BA.set_species_gas!(hier, species_fs; e = e0, lmax = min(lstat, length(hier.levels) - 1))
    say("species gas set on levels 1..: cells ", join(nset, "/"), " (live blocks ", join((length(l.live) for l in hier.levels), "/"), ")")
    for l in 1:min(lstat, length(hier.levels) - 1)
        lev = hier.levels[l+1]; isempty(lev.live) && continue
        cm_ = Array(BA._cov_mask!(hier, l)); Dh = BA.hostpool(hier, lev, :D); Dsc_ = Array(lev.Dsc)
        xg = leaf_gas_density(Dh, Dsc_, leaf_cell_idx(lev, cm_), lev.stride) ./ fb .- 1
        length(xg) > 10 && say(@sprintf("   level %d leaf cells %d: gas delta_b mean %.3e rms %.4e min %.3e max %.3e", l, length(xg), mean(xg), std(xg), minimum(xg), maximum(xg)))
    end
end
tmark("species gas/initial regrid")
RESTART == "" && for l in 0:length(hier.levels)-1; BA.update_scales!(hier, l); end
BARYONMODE = get(CFGENV, "GAS_BARYONFRAME", "0"); BARYON = BARYONMODE != "0"         # "1": baryon frame; "2": control, the dynamic-frame machinery with ZERO offset (must reproduce the table frame)
const _TIER0_D = Dict{Symbol,Any}()
function _tsum64(a::AbstractVector, b)      # threaded Float64 sum of a (+ b)
    n = length(a); nt = Threads.nthreads(); ch = cld(max(n, 1), nt); part = zeros(Float64, nt)
    Threads.@threads :static for t in 1:nt
        lo = (t - 1) * ch + 1; hi = min(n, t * ch); s_ = 0.0
        if b === nothing; @inbounds for i in lo:hi; s_ += Float64(a[i]); end
        else; @inbounds for i in lo:hi; s_ += Float64(a[i]) + Float64(b[i]); end; end
        part[t] = s_
    end
    return sum(part)
end
function measure_vbc(; fast = false)      # fast = true (periodic LOG line only): Float64 device reductions of the tier-0 means (last-digit round-off vs the host pairwise sums; the start-up call that sets the frame stays exact)
    if PSOPT !== nothing      # gaszoom-stream: streamed particles live on the host
    # O(n_tier0) gather through the store's inverse permutation (same values, same order as hostpart(hz, k)[tier0], which copied all N particles per field and call)
    P = hz.parts; gt(k) = Float64.(BA.hz_gather_host_cur(hz, (k,), tier0)[1])      # the pending deferred ops are applied to the gathered subset (no full-store flush)
    if fast      # log line only: threaded Float64 partial sums over the Float32 gathers (last-digit round-off vs the pairwise means), no Float64 copies of the 1e9 tier-0 particles
        nt0 = length(tier0); g32(k) = BA.hz_gather_host_cur(hz, (k,), tier0)[1]
        c = ntuple(d -> (a_ = g32((:px, :py, :pz)[d]); b_ = hasproperty(P, :cx) ? g32((:cx, :cy, :cz)[d]) : nothing; _tsum64(a_, b_) / nt0), 3); vdm = ntuple(d -> _tsum64(g32((:vx, :vy, :vz)[d]), nothing) / nt0, 3)
    else
    ux = gt(:px) .+ (hasproperty(P, :cx) ? gt(:cx) : 0.0); uy = gt(:py) .+ (hasproperty(P, :cy) ? gt(:cy) : 0.0); uz = gt(:pz) .+ (hasproperty(P, :cz) ? gt(:cz) : 0.0)
    c = (mean(ux), mean(uy), mean(uz)); vdm = ntuple(d -> mean(gt((:vx, :vy, :vz)[d])), 3)
    end
    else
    P = hz.parts; t0d = get!(() -> BA.to_device(be, Int32.(tier0), Int32), _TIER0_D, :t0)      # gather the tier-0 particles on the device (the old code copied all 2e8 particles of each array to the host); same values, same order
    g(a) = Float64.(Array(a[t0d]))
    if fast
        nt = length(tier0); dsum(a) = Float64(sum(x -> Float64(x), a[t0d]))
        cm(a, cc) = (dsum(getproperty(P, a)) + (hasproperty(P, cc) ? dsum(getproperty(P, cc)) : 0.0)) / nt
        c = (cm(:px, :cx), cm(:py, :cy), cm(:pz, :cz)); vdm = ntuple(d -> dsum(getproperty(P, (:vx, :vy, :vz)[d])) / nt, 3)
    else
        ux = g(P.px) .+ (hasproperty(P, :cx) ? g(P.cx) : 0.0); uy = g(P.py) .+ (hasproperty(P, :cy) ? g(P.cy) : 0.0); uz = g(P.pz) .+ (hasproperty(P, :cz) ? g(P.cz) : 0.0)
        c = (mean(ux), mean(uy), mean(uz)); vdm = ntuple(d -> mean(g(getproperty(P, (:vx, :vy, :vz)[d]))), 3)
    end
    end
    D = level0_field(hier, :D); S = [level0_field(hier, f) for f in (:S1, :S2, :S3)]; m = falses(N^3)
    for k in 1:N, j in 1:N, i in 1:N; m[i + N * (j - 1) + N^2 * (k - 1)] = L^2 * (((i - 0.5) / N - c[1])^2 + ((j - 0.5) / N - c[2])^2 + ((k - 0.5) / N - c[3])^2) < cfg["R_f"]^2; end
    w = sum(D[m]); vg = ntuple(d -> sum(S[d][m]) / w, 3); return ntuple(d -> vg[d] - vdm[d], 3), count(m), vg, vdm
end
if BARYON && RESTART == ""
    vm, ncell, vg0, vd0 = measure_vbc(); pb = ntuple(d -> vg0[d] * L, 3)       # frame offset = the gas bulk velocity (R_f mean) relative to the table (LPT) frame: |v_gas| = 0 on average in the window
    say(@sprintf("BARYONFRAME: measured region-mean v_bc (gas - DM, %d level-0 cells in R_f) = (%.4f %.4f %.4f) km/s |%.4f| ; species full-set mean (%.4f %.4f %.4f) |%.4f| ; angle %.2f deg ; p_bc = a v/100 = (%.4e %.4e %.4e) h^-1 Mpc",
                 ncell, BA.gas_kms(gc, a0, (vm[1], 0.0, 0.0))[1], BA.gas_kms(gc, a0, (vm[2], 0.0, 0.0))[1], BA.gas_kms(gc, a0, (vm[3], 0.0, 0.0))[1], norm(BA.gas_kms(gc, a0, vm)), SPEC.vbc..., norm(SPEC.vbc),
                 acosd(clamp(dot(collect(BA.gas_kms(gc, a0, vm)), collect(SPEC.vbc)) / (norm(BA.gas_kms(gc, a0, vm)) * norm(SPEC.vbc)), -1, 1)), pb...))
    say(@sprintf("BARYONFRAME: R_f means in the table frame (km/s): gas (%.3f %.3f %.3f) |%.3f| , tier-0 DM (%.3f %.3f %.3f) |%.3f| ; frame offset p_bc = gas mean (the DM-frame + (gas - DM) choice would leave %.3f km/s of bulk gas advection)", BA.gas_kms(gc, a0, vg0)..., norm(BA.gas_kms(gc, a0, vg0)), BA.gas_kms(gc, a0, vd0)..., norm(BA.gas_kms(gc, a0, vd0)), norm(BA.gas_kms(gc, a0, vd0))))
    BA.set_baryon_frame!(gs, BARYONMODE == "2" ? (0.0, 0.0, 0.0) : vg0)
    vm2, _, vg2, vd2 = measure_vbc()
    say(@sprintf("BARYONFRAME: window = dynamic frame (p_d = p_f + p_bc); after the shift (R_f means, km/s): gas (%.3f %.3f %.3f) |%.3f| , DM (%.3f %.3f %.3f) |%.3f| ; gas - DM |%.4f| (code %.4e, before %.4e)",
                 BA.gas_kms(gc, a0, vg2)..., norm(BA.gas_kms(gc, a0, vg2)), BA.gas_kms(gc, a0, vd2)..., norm(BA.gas_kms(gc, a0, vd2)), norm(BA.gas_kms(gc, a0, vm2)), norm(vm2), norm(vm)))
    say(@sprintf("BARYONFRAME: expected DM drift through the grid z=%.0f -> 20: %.2f ckpc/h (v_bc a0/(H0 sqrt(Om)) * 2 (a0^-1/2 - a1^-1/2), EdS estimate)", zs0, 1000 * norm(pb) * 2 * (a0^-0.5 - (1 / 21)^-0.5) / (a0^0 * sqrt(Ωm)) ))
end
tmark("baryon frame")
RESTART == "" && (hz.acc_valid = false; BA.hybrid_compute_accel!(hz, a0); gsync())
# ---- step-0 bookkeeping (total matter on the top grid vs the DM-only deposit of run B) -------------------------------------------------------------
RESTART == "" && let N3 = N^3, rho_dm = Float64.(Array(hz.rho)), gasD = Float64.(level0_field(hier, :D)), rhoext = Float64.(Array(hz.rhoext))
    m = rin_mask_early = vec([sqrt(((i - 0.5) / N - 0.5)^2 + ((j - 0.5) / N - 0.5)^2 + ((k - 0.5) / N - 0.5)^2) < 0.5 * R_T / L for i in 1:N, j in 1:N, k in 1:N])
    dm = rho_dm[m]; gg_ = gasD[m]; tot = dm .+ gg_; dmB = dm ./ fc
    say(@sprintf("BOOKKEEPING step 0 (r < R_T/2, %d cells): mean rho_dm = %.5f (f_c = %.5f), mean gas = %.5f (f_b = %.5f), mean total = %.5f; run-B-equivalent DM deposit (rho_dm/f_c) mean %.5f", count(m), mean(dm), fc, mean(gg_), fb, mean(tot), mean(dmB)))
    say(@sprintf("   rms of cell-to-cell deposit: total %.4f, B-equivalent %.4f (noisy; 2LPT-free ICs); corr(total, B-equiv) = %.5f; whole-box sums: dm %.6e gas %.6e (expect %.6e = f_c*sum rho_dm_B ...)", std(tot), std(dmB), cor(tot, dmB), sum(rho_dm), sum(gasD), sum(rho_dm) + sum(gasD)))
    for l in 1:min(lstat, length(hier.levels) - 1)      # per-level gas vs DM density in the leaf cells (does the gas IC carry the sub-top-grid structure of the particles?)
        lev = hier.levels[l+1]; isempty(lev.live) && continue; isempty(lev.dm) && continue
        cm_ = Array(BA._cov_mask!(hier, l)); Dh = BA.hostpool(hier, lev, :D); Dsc_ = Array(lev.Dsc); dmh = BA.hostpool(hier, lev, :dm); B_ = lev.B; ng_ = lev.ng; nd_ = lev.nd
        ids_ = leaf_cell_idx(lev, cm_); xg = leaf_gas_density(Dh, Dsc_, ids_, lev.stride); xd = Float64[Float64(dmh[i]) for i in ids_]
        length(xg) > 10 && say(@sprintf("   LEVEL-%d leaf cells (%d): gas mean %.4f rms/mean %.4f | DM mean %.4f rms/mean %.4f | corr %.4f  (the DM structure the gas does NOT carry => sub-top-grid IC deficit)", l, length(xg), mean(xg), std(xg) / mean(xg), mean(xd), std(xd) / mean(xd), cor(xg, xd)))
    end
    say(@sprintf("   topgrid source rhoext after hole+gas bg (r < R_T/2): mean %.3e, rms %.4f ; Phi_ext table frame |g_f| = %.4e (table built from total matter, outside r > R_T: shell weight 1)", mean(rhoext[m]), std(rhoext[m]), norm(collect(BA._frame(hz.spec, a0)[4]))))
end
tmark("bookkeeping/accel")
REF && BA.set_gas_pinned!(gs, true)
BA.set_gas_reset!(gs, R_T / L)      # beyond the particle zone the gas is held at the outside state (no LPT-consistent outer gas; see zoom_gas.jl)
# ---- diagnostics ---------------------------------------------------------------------------------------------------------------------------------
STOPFILE = joinpath(out, "STOP"); WALLSTOP = false      # touch <out>/STOP: finish the current step, write ckpt_wall.jls, exit (SIGTERM cannot be caught from Julia: the runtime's own handler kills the process)
RCORE = 1.0RL; coreidx = findall((mtier .== 0) .& (vec(sqrt.(sum(abs2, ic.q; dims = 1))) .< RCORE)); coredev = BA.to_device(be, Int32.(coreidx), Int32)
Vic_core = ic.V[coreidx]      # M16: the only run-time use of the IC arrays (core DM masses); lets the setup release `ic` (GAS_FREE_LEFTOVERS)
tmark("coreidx")
include(joinpath(SCRIPTDIR, "core_dev.jl"))      # device-side, bit-identical versions of core_state / dm_core_vel / the core particle selections (test_core_dev.jl)
DEVCHECK = get(CFGENV, "GAS_DEVCHECK", "0") == "1"; const devchk = zeros(4)      # [core_state calls, mismatches, hf calls, mismatches]
# pool(hier, lev, k): the device pool of a resident level, the HOST store (hostpool) of a streamed one -- the diagnostics below never upload a whole streamed level
pool(hier, lev, k::Symbol) = (r = BA.poolref(hier, lev, k); r isa Symbol ? BA.hostpool(hier, lev, k) : r)
# particle accessors that work for resident and streamed (GAS_PSTREAM) particles: the streamed store is read back in the ORIGINAL order (one O(N) host copy per field and call)
hostpart(hz, k::Symbol) = BA._hz_host(hz, k)
hz_ps_host_() = haskey(BA._PSTREAM, hz) ? BA._PSTREAM[hz].main.host : Dict{Symbol,Any}()
const _CPC = Dict{Symbol,Any}(); const _CPS = Ref{Any}(nothing)      # streamed: the Float64 core coordinates are shared by core_conc / gas_profile within one diagnostic step
function core_part(hz, k::Symbol)
    haskey(BA._PSTREAM, hz) || return Float64.(Array(getproperty(hz.parts, k)[coredev]))
    stamp = (step isa Integer ? step : 0, hz.nstep, hz.a); _CPS[] == stamp || (empty!(_CPC); _CPS[] = stamp)
    return get!(() -> Float64.(BA.hz_gather_host_cur(hz, (k,), coreidx)[1]), _CPC, k)
end
core_part_old(hz, k::Symbol) = Float64.(BA.hz_gather_host_cur(hz, (k,), coreidx)[1])      # streamed: the pending deferred ops are applied to the gathered subset (no full-store flush pass)
function core_state(hz)
    PSOPT === nothing || return core_state_ps(hz)
    P = hz.parts; r = core_state_dev(P.px[coredev], P.py[coredev], P.pz[coredev], L, RCORE)
    if DEVCHECK
        ref = core_state_ref(Array(P.px[coredev]), Array(P.py[coredev]), Array(P.pz[coredev]), L, RCORE); devchk[1] += 1; r == ref || (devchk[2] += 1; say("DEVCHECK core_state MISMATCH: ", r, " vs ", ref))
    end
    return r
end
function core_state_host(px, py, pz, L, RCORE)      # == core_state_ref / core_state_dev for host Float32 arrays: exact order statistics by threaded radix select, the same elementwise Float64 expression
    med(x) = (n = length(x); k = (n + 1) ÷ 2; vals = isodd(n) ? Float64[BA.kth_smallest_host(x, k)] : Float64[BA.kth_smallest_host(x, k), BA.kth_smallest_host(x, k + 1)]; Statistics.median!(vals))
    cx = med(px); cy = med(py); cz = med(pz); n = length(px); r = Vector{Float64}(undef, n)
    Threads.@threads :static for i in 1:n; @inbounds r[i] = sqrt((Float64(px[i]) - cx)^2 + (Float64(py[i]) - cy)^2 + (Float64(pz[i]) - cz)^2) * L; end
    r10 = BA.kth_smallest_host(r, max(2, n ÷ 10)); return (; r10, ρ10 = 0.1 * (RCORE / r10)^3, c = (cx, cy, cz))
end
HOSTPROF = get(CFGENV, "GAS_HOSTPROF", "0") == "1"
function core_state_ps(hz)
    PASSDIAG = get(CFGENV, "BAM_PASSDIAG", "1") != "0"
    if PASSDIAG      # in-pass exact record (particle_diag.jl; the core is the whole store): no host gather / selection
        r0 = BA.pass_core_state(hz; L, RCORE, ncore = length(coreidx))
        if r0 !== nothing
            if get(CFGENV, "GAS_PDCHECK", "0") == "1"
                px_, py_, pz_ = BA.hz_gather_host_cur(hz, (:px, :py, :pz), coreidx); rr = core_state_host(px_, py_, pz_, L, RCORE)
                say(@sprintf("   PDCHECK step %d core_state: %s", step isa Integer ? step : 0, r0 == rr ? "IDENTICAL" : "DIFFER $r0 vs $rr"))
                if r0 != rr && BA._PDC_DBG !== nothing
                    dbg = BA._PDC_DBG; hb = ntuple(d -> count(<(dbg.lo[d]), (px_, py_, pz_)[d]), 3); hc = ntuple(d -> count(x -> dbg.lo[d] <= x <= dbg.hi[d], (px_, py_, pz_)[d]), 3)
                    d2h = (px_ .- dbg.est[1]) .^ 2 .+ (py_ .- dbg.est[2]) .^ 2 .+ (pz_ .- dbg.est[3]) .^ 2
                    let dv = sort(BA._pdc_bandvals(hz, 1)), hv = sort(filter(x -> dbg.lo[1] <= x <= dbg.hi[1], px_)); j_ = (dbg.n + 1) ÷ 2 - dbg.nbelow[1]
                        say("   PDDBG band1: dev==host multiset ", dv == hv, " | dev[j] ", dv[j_], " dev[j+1] ", dv[j_+1], " host[j] ", hv[j_], " | kth host ", BA.kth_smallest_host(px_, (dbg.n + 1) ÷ 2), " | j ", j_, " nb ", length(dv), " lo ", dbg.lo[1], " hi ", dbg.hi[1])
                    end
                    say("   PDDBG dev nbelow ", dbg.nbelow, " cnt ", dbg.cnt, " n ", dbg.n, " | host nbelow ", hb, count(<(dbg.lo2), d2h), " band ", hc, count(x -> dbg.lo2 <= x <= dbg.hi2, d2h), " n ", length(px_))
                end
            end
            return r0
        end
    end
    tg = @elapsed ((px, py, pz) = BA.hz_gather_host_cur(hz, (:px, :py, :pz), coreidx))
    tc = @elapsed (r = core_state_host(px, py, pz, L, RCORE))
    HOSTPROF && say(@sprintf("   HOSTPROF core_state: n=%d gather %.2f s, compute %.2f s", length(px), tg, tc))
    PASSDIAG && BA.pass_core_seed!(hz, r; L, idx = coreidx)
    if get(CFGENV, "GAS_PSCHECK", "0") == "1"
        ref = core_state_ref(px, py, pz, L, RCORE); say(@sprintf("   PSCHECK step %d core_state: %s", step isa Integer ? step : 0, r == ref ? "IDENTICAL" : "DIFFER $r vs $ref"))
    end
    return r
end
function core_conc_ref(hier, hz, st; fac = 1.0)   # gas vs DM mass inside fac*r10 of the DM core centre (fac*r10 < R_L), each normalised by its mean fraction: 1 = gas traces the DM
    rs = fac * st.r10 / L; c = st.c; P = hz.parts
    px = core_part(hz, :px); py = core_part(hz, :py); pz = core_part(hz, :pz)
    Mdm = sum(Vic_core[(px .- c[1]) .^ 2 .+ (py .- c[2]) .^ 2 .+ (pz .- c[3]) .^ 2 .< rs^2]) / L^3
    Mg = 0.0
    for l in 0:length(hier.levels)-1
        lev = hier.levels[l+1]; isempty(lev.live) && continue
        cm = Array(BA._cov_mask!(hier, l)); D = BA.hostpool(hier, lev, :D); Dsc = Array(lev.Dsc); (gi0, gfr) = BA.block_geometry_exact(lev)
        hl = 2.0^(-l); B = lev.B; ng = lev.ng; nd = lev.nd; vol = BA.level_dx(hier, l)^3
        for (n, sl) in enumerate(Array(lev.live)), k in 0:B-1, j in 0:B-1, i in 0:B-1
            idx = (Int(sl) - 1) * lev.stride + ((k + ng) * nd + (j + ng)) * nd + (i + ng) + 1; cm[idx] != 0x00 && continue
            x = ((Float64(gi0[3*(Int(sl)-1)+1]) + Float64(gfr[3*(Int(sl)-1)+1])) + (i + 0.5) * hl) / N; y = ((Float64(gi0[3*(Int(sl)-1)+2]) + Float64(gfr[3*(Int(sl)-1)+2])) + (j + 0.5) * hl) / N; z = ((Float64(gi0[3*(Int(sl)-1)+3]) + Float64(gfr[3*(Int(sl)-1)+3])) + (k + 0.5) * hl) / N
            (x - c[1])^2 + (y - c[2])^2 + (z - c[3])^2 < rs^2 && (Mg += Float64(D[idx]) * Float64(Dsc[sl]) * vol)
        end
    end
    return (; Mg_over_fb = Mg / fb, Mdm_over_fc = Mdm, conc = Mg / fb / Mdm)
end
function gas_profile_ref(hier, hz, st, facs)    # gas mass and DM mass inside fac*r10 of the DM core centre (each / mean fraction), and the gas centroid offset (gas-weighted, within the largest radius) from the DM core centre [r10 units, and R_L]
    P = hz.parts; px = core_part(hz, :px); py = core_part(hz, :py); pz = core_part(hz, :pz); c = st.c; rmax = maximum(facs) * st.r10 / L
    mdm = [sum(Vic_core[(px .- c[1]) .^ 2 .+ (py .- c[2]) .^ 2 .+ (pz .- c[3]) .^ 2 .< (f * st.r10 / L)^2]) / L^3 / fc for f in facs]; mg = zeros(length(facs)); cen = zeros(3); wsum = 0.0
    for l in 0:length(hier.levels)-1
        lev = hier.levels[l+1]; isempty(lev.live) && continue
        cm = Array(BA._cov_mask!(hier, l)); D = BA.hostpool(hier, lev, :D); Dsc = Array(lev.Dsc); (gi0, gfr) = BA.block_geometry_exact(lev)
        hl = 2.0^(-l); B = lev.B; ng = lev.ng; nd = lev.nd; vol = BA.level_dx(hier, l)^3
        for sl in Array(lev.live), k in 0:B-1, j in 0:B-1, i in 0:B-1
            idx = (Int(sl) - 1) * lev.stride + ((k + ng) * nd + (j + ng)) * nd + (i + ng) + 1; cm[idx] != 0x00 && continue
            x = ((Float64(gi0[3*(Int(sl)-1)+1]) + Float64(gfr[3*(Int(sl)-1)+1])) + (i + 0.5) * hl) / N; y = ((Float64(gi0[3*(Int(sl)-1)+2]) + Float64(gfr[3*(Int(sl)-1)+2])) + (j + 0.5) * hl) / N; z = ((Float64(gi0[3*(Int(sl)-1)+3]) + Float64(gfr[3*(Int(sl)-1)+3])) + (k + 0.5) * hl) / N
            r2 = (x - c[1])^2 + (y - c[2])^2 + (z - c[3])^2; r2 < rmax^2 || continue; m = Float64(D[idx]) * Float64(Dsc[sl]) * vol
            for (n_, f) in enumerate(facs); r2 < (f * st.r10 / L)^2 && (mg[n_] += m / fb); end
            wsum += m; cen .+= m .* (x - c[1], y - c[2], z - c[3])
        end
    end
    return (; facs, gas = mg, dm = mdm, off = wsum > 0 ? norm(cen ./ wsum) * L / st.r10 : NaN, offR = wsum > 0 ? norm(cen ./ wsum) * L / RL : NaN, offvec = wsum > 0 ? (cen ./ wsum) .* L ./ RL : zeros(3))
end
dlna_dm(a, st) = clamp(ETA * E(a) / sqrt(1.5 * Ωm * a^-3 * max(1.0, st.ρ10)), DMIN, DMAX)
cmax_out = Any[0.0, -1, 0.0, 0.0, 0.0]; cm_out = [0.0, 0.0]
# n1: device prefilter -- live block slots whose (ghost-inclusive) max density exceeds the Jeans floor (a superset of the slots with a dense leaf cell), so the host loop skips the other ~99 % of the blocks
function dense_slots(lev, Dsc)
    live = Array(lev.live); isempty(live) && return live
    mx = Array(vec(maximum(reshape(pool(hier, lev, :D), lev.stride, :); dims = 1))); dsc = Array(Dsc)
    return [s for s in live if Float64(mx[Int(s)]) * Float64(dsc[Int(s)]) > JFL * fb]
end
# n1: device-side leaf-cell count and mass of one level (interior cells of the live slots not covered by a finer level)
const _INTERIOR = IdDict{Any,Any}()
function leaf_sums(lev, cmd, Dsc, vol)
    pat = get!(_INTERIOR, (lev.B, lev.ng, lev.stride)) do
        v = zeros(Bool, lev.stride); B = lev.B; ng = lev.ng; nd = lev.nd
        for k in 0:B-1, j in 0:B-1, i in 0:B-1; v[((k + ng) * nd + (j + ng)) * nd + (i + ng) + 1] = true; end
        BA.to_device(be, v, Bool)
    end
    live = Array(lev.live); isempty(live) && return 0, 0.0
    Dm = reshape(pool(hier, lev, :D), lev.stride, :); cmr = reshape(cmd, lev.stride, :)
    size(cmr, 2) >= size(Dm, 2) || error("leaf_sums: level $(lev.l) (live $(length(live)), cap $(lev.cap), streamed $(BA._isstreamed(lev)), segments $(haskey(lev.tabs, :seg))): coverage mask of $(size(cmr, 2)) slots, density pool of $(size(Dm, 2)) slots")
    leaf = pat .& (cmr .== 0x00)
    ns = Array(vec(sum(leaf; dims = 1, init = 0)))
    # chunked over blocks: the full-pool Float64 temporary (8 B x stride x cap = 0.5-2 GiB on the finest levels) OOMed the J64 / cap-19 runs at the diagnostic steps
    sm = zeros(size(Dm, 2)); CH = 2048
    for c0 in 1:CH:size(Dm, 2)
        c1 = min(c0 + CH - 1, size(Dm, 2))
        Dc = Dm isa Array && !(leaf isa Array) ? BA.to_device(be, Array(view(Dm, :, c0:c1)), eltype(Dm)) : view(Dm, :, c0:c1)
        sm[c0:c1] .= Array(vec(sum(ifelse.(view(leaf, :, c0:c1), Float64.(Dc), 0.0); dims = 1)))
    end
    dsc = Array(Dsc)
    nleaf = 0; mass = 0.0
    for s in live; nleaf += Int(ns[Int(s)]); mass += sm[Int(s)] * Float64(dsc[Int(s)]) * vol; end
    return nleaf, mass
end
# GAS_CONTAM=1 (opt-in, log only): at every diagnostic step, distance from the densest gas cell (inside the Jeans-floor set of gas_diag) to the nearest tier >= 1 particle and the tier >= 1 mass within 300 pc proper.
CONTAM = get(CFGENV, "GAS_CONTAM", "0") == "1"; const CONTAM_PEAK = Ref((0.5, 0.5, 0.5))
const CONTAM_HI = findall(>(0), mtier)
const CONTAM_HI_D = Dict{Symbol,Any}()
function contam_monitor(hz, z)
    isempty(CONTAM_HI) && return say("   CONTAM: no tier >= 1 particles")
    # densest leaf cell inside the tier-0 region, found exactly as write_snapshot's pass 1 does (BA.leaf_cell_densest over all levels, first maximum); the gas_diag_ref
    # cell (CONTAM_PEAK) is only a fallback (it was the only source before and stayed at (0.5,0.5,0.5) on the default fast gas_diag path)
    let
        cs, r2s = _intgt_params(); bρ = 0.0
        for l in 0:length(hier.levels)-1
            lev = hier.levels[l+1]; isempty(lev.live) && continue
            r = BA.leaf_cell_densest(hier, l, N, cs, r2s, true); r === nothing && continue
            r.rho > bρ || continue; bρ = r.rho; (gi0, gfr) = BA.block_geometry_exact(lev); hl = 2.0^(-l); b0 = 3 * (r.slot - 1)
            CONTAM_PEAK[] = (((Float64(gi0[b0+1]) + Float64(gfr[b0+1])) + (r.i + 0.5) * hl) / N, ((Float64(gi0[b0+2]) + Float64(gfr[b0+2])) + (r.j + 0.5) * hl) / N, ((Float64(gi0[b0+3]) + Float64(gfr[b0+3])) + (r.k + 0.5) * hl) / N)
        end
    end
    c = CONTAM_PEAK[]; PCb = L * 1e6 / (hlittle * (1 + z)); mu = Ωm * 2.775366e11 / hlittle
    dd = if haskey(BA._PSTREAM, hz)           # gaszoom-stream: gather the tier >= 1 particles from the host store (O(n_hi), not the 2e8-particle Float64 copy of _upos)
        ux = Float64.(BA.hz_gather_host(hz, :px, CONTAM_HI)); uy = Float64.(BA.hz_gather_host(hz, :py, CONTAM_HI)); uz = Float64.(BA.hz_gather_host(hz, :pz, CONTAM_HI))
        if haskey(hz_ps_host_(), :cx); ux .+= Float64.(BA.hz_gather_host(hz, :cx, CONTAM_HI)); uy .+= Float64.(BA.hz_gather_host(hz, :cy, CONTAM_HI)); uz .+= Float64.(BA.hz_gather_host(hz, :cz, CONTAM_HI)); end
        d_ = zeros(length(CONTAM_HI))
        for n in eachindex(CONTAM_HI)
            dx_ = ux[n] - c[1]; dy_ = uy[n] - c[2]; dz_ = uz[n] - c[3]; dx_ -= round(dx_); dy_ -= round(dy_); dz_ -= round(dz_); d_[n] = sqrt(dx_^2 + dy_^2 + dz_^2) * PCb
        end; d_
    elseif haskey(BA._PSORT, hz)
        ux, uy, uz = BA._upos(hz); d_ = zeros(length(CONTAM_HI))
        for (n, i) in enumerate(CONTAM_HI)
            dx_ = ux[i] - c[1]; dy_ = uy[i] - c[2]; dz_ = uz[i] - c[3]; dx_ -= round(dx_); dy_ -= round(dy_); dz_ -= round(dz_); d_[n] = sqrt(dx_^2 + dy_^2 + dz_^2) * PCb
        end; d_
    else      # ic-l29: device gather of the tier >= 1 particles only (the host path copied all 2e8 positions to Float64: ~28 s per print at L28)
        hi_d = get!(() -> BA.to_device(be, Int32.(CONTAM_HI), Int32), CONTAM_HI_D, :hi); P_ = hz.parts; comp_ = hasproperty(P_, :cx)
        ud(a, cc) = Float64.(a[hi_d]) .+ (comp_ ? Float64.(getproperty(P_, cc)[hi_d]) : 0.0)
        dx_ = ud(P_.px, :cx) .- c[1]; dy_ = ud(P_.py, :cy) .- c[2]; dz_ = ud(P_.pz, :cz) .- c[3]
        dx_ = dx_ .- round.(dx_); dy_ = dy_ .- round.(dy_); dz_ = dz_ .- round.(dz_)
        Array(sqrt.(dx_ .^ 2 .+ dy_ .^ 2 .+ dz_ .^ 2) .* PCb)
    end
    m300 = sum(Vp[CONTAM_HI[dd .< 300.0]]) * mu; nn = argmin(dd)
    say(@sprintf("   CONTAM: densest gas cell at (%.6f %.6f %.6f); nearest tier>=1 particle (tier %d) %.1f pc proper; tier>=1 mass within 300 pc = %.4e Msun (%d particles)", c..., mtier[CONTAM_HI[nn]], dd[nn], m300, count(<(300.0), dd)))
end
# M21 S2b: cell centre inside the Jeans sphere the flags actually used (BA.jeans_region(hier), installed by update_jeans_region! before the last regrid; periodic); no region = everywhere
function in_jreg(x, y, z)
    rg = BA.jeans_region(hier); rg === nothing && return true
    d2 = 0.0; for (v, c) in zip((x, y, z), rg.center); d = abs(v - c); d = min(d, 1 - d); d2 += d * d; end
    return d2 <= rg.radius^2
end
function gas_diag_ref(hier, gc, a)      # leaf-cell stats per level: gas mass, densest cell, mass-weighted X_H2 / X_HD / T in cells > 30 x mean, Jeans cells
    cmax_out[1] = 0.0; cmax_out[2] = -1; cm_out .= 0.0
    u = BA.gas_units(gc, a); rows = NamedTuple[]; Mtot = 0.0; best = (ρ = 0.0,); cpk_ρ = 0.0; cpk_c = (0.5, 0.5, 0.5); jcoef_a = 8π^2 * hier.gamma * (hier.gamma - 1) / (3 * hz.spec.Ωm * a); efT = BA.jeans_efix_code(gc, a, hier.gamma)   # efT > 0: GAS_JEANS_TFIX (criterion = lamJ(T_J)/dx)
    for l in 0:length(hier.levels)-1
        lev = hier.levels[l+1]; isempty(lev.live) && continue
        B = lev.B; ng = lev.ng; nd = lev.nd; dx = BA.level_dx(hier, l); vol = dx^3
        cmd = BA._cov_mask!(hier, l); Dsc = Array(lev.Dsc)
        # n1: leaf-cell count and gas mass on the DEVICE (the host loop below visits only the blocks with a cell above the Jeans floor)
        nleaf, mass = leaf_sums(lev, cmd, Dsc, vol)
        slots = dense_slots(lev, Dsc)
        cm = isempty(slots) ? UInt8[] : Array(cmd); D = isempty(slots) ? Float32[] : BA.hostpool(hier, lev, :D); Ge = isempty(slots) ? Float32[] : BA.hostpool(hier, lev, :Ge); Gsc = Array(lev.Gsc)
        s2 = isempty(slots) ? Float32[] : BA.hostpool(hier, lev, :sp2); s1 = isempty(slots) ? Float32[] : BA.hostpool(hier, lev, :sp1); s3 = isempty(slots) ? Float32[] : (NSP >= 3 ? BA.hostpool(hier, lev, :sp3) : s2)
        (gi0, gfr) = BA.block_geometry_exact(lev); hl = 2.0^(-l)
        ljmin = Inf; ljlive = Inf; ljat = (ρ = 0.0, T = 0.0, x = 0.0, y = 0.0, z = 0.0); ljviol = 0; ljviol_in = 0; ljnv = 0; mx = 0.0; wsum = 0.0; h2w = 0.0; hdw = 0.0; Tw = 0.0; ρmax = 0.0; Tmax = 0.0; h2max = 0.0; xemax = 0.0; hdmax = 0.0
        for s in slots
            base = (Int(s) - 1) * lev.stride; ds = Float64(Dsc[s]); gs_ = Float64(Gsc[s]); b0 = 3 * (Int(s) - 1)
            for k in 0:B-1, j in 0:B-1, i in 0:B-1
                idx = base + ((k + ng) * nd + (j + ng)) * nd + (i + ng) + 1
                cm[idx] != 0x00 && continue
                ρ = Float64(D[idx]) * ds; ρ > JFL * fb || continue
                if ρ > JFL * fb && JCONF > 0 && !intgt(((Float64(gi0[b0+1]) + Float64(gfr[b0+1])) + (i + 0.5) * hl) / N, ((Float64(gi0[b0+2]) + Float64(gfr[b0+2])) + (j + 0.5) * hl) / N, ((Float64(gi0[b0+3]) + Float64(gfr[b0+3])) + (k + 0.5) * hl) / N)
                    # dense gas OUTSIDE the tier-0 region: not in any diagnostic/limiter, tracked separately (contamination warning)
                    if ρ / fb > cmax_out[1]; cmax_out[1] = ρ / fb; cmax_out[2] = l; cmax_out[3] = ((Float64(gi0[b0+1]) + Float64(gfr[b0+1])) + (i + 0.5) * hl) / N; cmax_out[4] = ((Float64(gi0[b0+2]) + Float64(gfr[b0+2])) + (j + 0.5) * hl) / N; cmax_out[5] = ((Float64(gi0[b0+3]) + Float64(gfr[b0+3])) + (k + 0.5) * hl) / N; end
                    ρ > JFL * fb && (cm_out[1] += ρ * vol; ρ / fb > 100 && (cm_out[2] += ρ * vol))
                elseif ρ > JFL * fb
                    e = Float64(Ge[idx]) * gs_ / ρ; xe = CK.decode_log2sp(Float64, s1[idx]) / fh
                    T = BA.gas_T_of_e(gc, e * u.v^2, xe); h2 = CK.decode_log2sp(Float64, s2[idx]); hd = CK.decode_log2sp(Float64, s3[idx])
                    wsum += ρ; h2w += ρ * h2; hdw += ρ * hd; Tw += ρ * T
                    ljlive = min(ljlive, sqrt(jcoef_a * e / ρ) / dx)        # live-T lambda_J / dx (lambda_J^2 = jcoef e / rho)
                    ljv_ = efT > 0 ? sqrt(jcoef_a * efT / ρ) / dx : sqrt(jcoef_a * e / ρ) / dx       # the criterion's own value: lamJ(T_J)/dx under GAS_JEANS_TFIX, else the live-T one
                    ljnv += 1
                    if ljv_ < NJ; ljviol += 1; in_jreg(((Float64(gi0[b0+1]) + Float64(gfr[b0+1])) + (i + 0.5) * hl) / N, ((Float64(gi0[b0+2]) + Float64(gfr[b0+2])) + (j + 0.5) * hl) / N, ((Float64(gi0[b0+3]) + Float64(gfr[b0+3])) + (k + 0.5) * hl) / N) && (ljviol_in += 1); end
                    ljv_ < ljmin && (ljat = (ρ = ρ / fb, T = T, x = ((Float64(gi0[b0+1]) + Float64(gfr[b0+1])) + (i + 0.5) * hl) / N, y = ((Float64(gi0[b0+2]) + Float64(gfr[b0+2])) + (j + 0.5) * hl) / N, z = ((Float64(gi0[b0+3]) + Float64(gfr[b0+3])) + (k + 0.5) * hl) / N))     # M21 S2 (f): where the minimum sits
                    ljmin = min(ljmin, ljv_)
                    ρ > ρmax && (ρmax = ρ; Tmax = T; h2max = h2; xemax = xe; hdmax = hd)
                    CONTAM && ρ > cpk_ρ && (cpk_ρ = ρ; cpk_c = (((Float64(gi0[b0+1]) + Float64(gfr[b0+1])) + (i + 0.5) * hl) / N, ((Float64(gi0[b0+2]) + Float64(gfr[b0+2])) + (j + 0.5) * hl) / N, ((Float64(gi0[b0+3]) + Float64(gfr[b0+3])) + (k + 0.5) * hl) / N))   # GAS_CONTAM monitor only
                end
            end
        end
        Mtot += mass
        push!(rows, (l = l, dx = dx, nblk = length(lev.live), nleaf = nleaf, ρmax = ρmax / fb, T_ρmax = Tmax, h2_ρmax = h2max, hd_ρmax = hdmax, xe_ρmax = xemax,
                     h2_w = wsum > 0 ? h2w / wsum : 0.0, hd_w = wsum > 0 ? hdw / wsum : 0.0, T_w = wsum > 0 ? Tw / wsum : 0.0, jeans_cells = wsum, lj_min = ljmin, lj_live = ljlive, lj_at = ljat, lj_viol = ljviol, lj_viol_in = ljviol_in, lj_n = ljnv))
    end
    CONTAM && (CONTAM_PEAK[] = cpk_c)
    return Mtot, rows
end
rmap_box = [sqrt(((i - 0.5) / N - 0.5)^2 + ((j - 0.5) / N - 0.5)^2 + ((k - 0.5) / N - 0.5)^2) for i in 1:N, j in 1:N, k in 1:N]
rin_mask = vec(rmap_box .< 0.5 * R_T / L)
function gas_dstd(hier)          # rms of delta_b = D/f_b - 1 on the level-0 composite inside R_T/2 (the linear-growth check)
    D = level0_field(hier, :D); x = D[rin_mask] ./ fb .- 1; return (std(x), mean(x))
end
function gas_budget(hier)
    D = level0_field(hier, :D); S1 = level0_field(hier, :S1); S2 = level0_field(hier, :S2); S3 = level0_field(hier, :S3); Tau = level0_field(hier, :Tau)
    ke = 0.5 .* (S1 .^ 2 .+ S2 .^ 2 .+ S3 .^ 2) ./ max.(D, 1e-30)
    return (M = sum(D), P = (sum(S1), sum(S2), sum(S3)), Eth = sum(Tau .- ke), Ek = sum(ke))
end
RB = [0.0, cfg["R_f"], 0.5 * R_T, R_T, 0.6 * L, 10.0]; rmap = [L * sqrt(((i + 0.5) / N - 0.5)^2 + ((j + 0.5) / N - 0.5)^2 + ((k + 0.5) / N - 0.5)^2) for i in 1:N, j in 1:N, k in 1:N]   # (shell index i fastest)
function vprof_ref(hier, gc, a)      # mean gas velocity relative to the injected stream [km/s] per radial shell (level-0 composite): the force-balance diagnostic
    D = level0_field(hier, :D); S = [level0_field(hier, f) for f in (:S1, :S2, :S3)]; vb = BA._stream_code(gs, a); res = NTuple{3,Float64}[]
    for b in 1:length(RB)-1
        m = vec((rmap .>= RB[b]) .& (rmap .< RB[b+1])); w = sum(D[m])
        push!(res, ntuple(d -> w > 0 ? BA.gas_kms(gc, a, (sum(S[d][m]) / w - vb[d],  0.0, 0.0))[1] : 0.0, 3))
    end
    return res
end
include(joinpath(SCRIPTDIR, "diag_fast.jl"))
if get(CFGENV, "GAS_DIAGOLD", "0") == "1"      # baseline timing: the original host implementations
    gas_diag(h, g, a) = gas_diag_ref(h, g, a); dense_cells(h, g, a) = dense_cells_ref(h, g, a); core_conc(h, z, s; fac = 1.0) = core_conc_ref(h, z, s; fac = fac); gas_profile(h, z, s, f) = gas_profile_ref(h, z, s, f); vprof(h, g, a) = vprof_ref(h, g, a)
end
# ---- minihalo-following frame (GAS_HF=1; docs/zoomlpt/reports/collapse_convergence.md) --------------------------------------------------------------------------------------
# Opt-in, on top of the baryon frame (GAS_BARYONFRAME=1).  Once n_H,max > GAS_HF_NH the frame momentum is relaxed toward the velocity of the DM core of the target minihalo (mean velocity of the tier-0
# DM particles within GAS_HF_R comoving kpc/h of its shrinking-sphere centre, in the frame): per step dv = w(a) min(1, dlna/tau) v_core, w = smoothstep((ln a - ln a_switch)/GAS_HF_RAMP) (the switch is
# smooth), applied as a constant extra frame acceleration over the step (BA.set_frame_boost!) = the same fictitious force on gas and DM.  GAS_HFMON=1: measure and log only (no boost).
HF = get(CFGENV, "GAS_HF", "0") == "1"; HFMON = HF || get(CFGENV, "GAS_HFMON", "0") == "1"; HF && !BARYON && error("GAS_HF=1 needs GAS_BARYONFRAME=1")
HFEVERY = parse(Int, get(CFGENV, "GAS_HFEVERY", "10")); HF_NH = parse(Float64, get(CFGENV, "GAS_HF_NH", "30")); HF_RAMP = parse(Float64, get(CFGENV, "GAS_HF_RAMP", "0.004")); HF_TAU = parse(Float64, get(CFGENV, "GAS_HF_TAU", "0.002")); HF_R = parse(Float64, get(CFGENV, "GAS_HF_R", "3.0")) / (1000 * L)
hf_on = Ref(false); hf_lna0 = Ref(0.0); hf_cum = Ref((0.0, 0.0, 0.0)); hf_io = Ref{Any}(nothing)
function dm_core_vel()
    PSOPT === nothing || return dm_core_vel_ps()
    P = hz.parts; getv = d -> getproperty(P, (:vx, :vy, :vz)[d])[coredev]
    r = dm_core_vel_dev(P.px[coredev], P.py[coredev], P.pz[coredev], getv, st.c, 0.3 * RL / L, HF_R)
    if DEVCHECK
        vel = ntuple(d -> Array(getv(d)), 3); ref = dm_core_vel_ref(Array(P.px[coredev]), Array(P.py[coredev]), Array(P.pz[coredev]), vel, st.c, 0.3 * RL / L, HF_R); devchk[3] += 1; r == ref || (devchk[4] += 1; say("DEVCHECK dm_core_vel MISMATCH: ", r, " vs ", ref))
    end
    return r
end
function _hf_sel(sx, sy, sz, c1::Float64, c2::Float64, c3::Float64, r2::Float64; maxfrac = 0.5)      # order-preserving threaded selection of the elements with Float64 distance^2 < r2 (count pass, then fill pass); nothing when it would keep more than maxfrac of them (no gain)
    n = length(sx); nt = Threads.nthreads(); ch = cld(max(n, 1), nt); cnt = zeros(Int, nt)
    Threads.@threads :static for t in 1:nt
        lo = (t - 1) * ch + 1; hi = min(n, t * ch); c = 0
        @inbounds for i in lo:hi; c += ((Float64(sx[i]) - c1)^2 + (Float64(sy[i]) - c2)^2 + (Float64(sz[i]) - c3)^2) < r2; end
        cnt[t] = c
    end
    sum(cnt) > maxfrac * n && return nothing
    off = cumsum(cnt) .- cnt; out = Vector{Int}(undef, sum(cnt))
    Threads.@threads :static for t in 1:nt
        lo = (t - 1) * ch + 1; hi = min(n, t * ch); w = off[t]
        @inbounds for i in lo:hi; ((Float64(sx[i]) - c1)^2 + (Float64(sy[i]) - c2)^2 + (Float64(sz[i]) - c3)^2) < r2 && (w += 1; out[w] = i); end
    end
    return out
end
_tgat(x::AbstractVector, idx::Vector{Int}) = (o = similar(x, length(idx)); Threads.@threads :static for a in eachindex(idx); @inbounds o[a] = x[idx[a]]; end; o)
"""
== dm_core_vel_ref (the original host algorithm, on the particles' own Float32 element type) with the working set SHRUNK between the shrinking-sphere iterations: every later mask lies inside
ball(c_k, sum of the remaining radii + the next one) (|c_j - c_(j-1)| <= rad_j: the mean of points inside rad_j of c_(j-1)), so the elements are the same, in the same order, and every mask, count and
mean is evaluated on exactly the elements the original evaluated them on (bit-identical result; ~2 passes over the 1e8-particle core instead of ~16).  `vel_of(idx)` returns the Float32 velocity vectors of core elements `idx`.
"""
function dm_core_vel_host(px, py, pz, vel_of, c0, rad0, HF_R)
    radii = Float64[]; r_ = rad0
    for _ in 1:40; r_ = max(HF_R, r_ * 0.75); push!(radii, r_); r_ <= HF_R && break; end
    push!(radii, HF_R); suf = reverse(cumsum(reverse(radii)))
    c = collect(c0); rad = rad0; sx = px; sy = py; sz = pz; sidx = nothing
    sel0 = _hf_sel(px, py, pz, Float64(c0[1]), Float64(c0[2]), Float64(c0[3]), (suf[1] * 1.01 + 1e-6)^2; maxfrac = 0.7)      # every mask of the loop lies inside ball(c0, sum of all radii)
    sel0 === nothing || (sidx = sel0; sx = _tgat(px, sel0); sy = _tgat(py, sel0); sz = _tgat(pz, sel0))
    for k in 1:40
        rad = max(HF_R, rad * 0.75)
        if eltype(c) === Float64      # first iteration (c0 in Float64): the identical predicate (Float32 coordinate promoted to Float64), evaluated by the threaded selection
            sl1 = _hf_sel(sx, sy, sz, c[1], c[2], c[3], rad^2; maxfrac = 2.0); length(sl1) < 50 && return nothing
            c = [mean(_tgat(sx, sl1)), mean(_tgat(sy, sl1)), mean(_tgat(sz, sl1))]
        else
            m = ((sx .- c[1]) .^ 2 .+ (sy .- c[2]) .^ 2 .+ (sz .- c[3]) .^ 2) .< rad^2
            count(m) < 50 && return nothing
            c = [mean(sx[m]), mean(sy[m]), mean(sz[m])]
        end
        rad <= HF_R && break
        T = (suf[k+1] + radii[k+1]) * 1.01 + 1e-6
        sel = _hf_sel(sx, sy, sz, Float64(c[1]), Float64(c[2]), Float64(c[3]), T^2)
        sel === nothing && continue
        sidx = sidx === nothing ? sel : _tgat(sidx, sel); sx = _tgat(sx, sel); sy = _tgat(sy, sel); sz = _tgat(sz, sel)
    end
    m = ((sx .- c[1]) .^ 2 .+ (sy .- c[2]) .^ 2 .+ (sz .- c[3]) .^ 2) .< HF_R^2
    idx = sidx === nothing ? findall(m) : sidx[m]; vel = vel_of(idx)
    return (; c, n = count(m), v = ntuple(d -> mean(vel[d]), 3))
end
function dm_core_vel_ps()      # streamed particles: positions / velocities with every pending deferred op applied to the gathered subset (hz_gather_host_cur: no full-store pass)
    if get(CFGENV, "BAM_PASSDIAG", "1") != "0" && get(CFGENV, "GAS_HFDEV", "1") != "0"      # read-only tile passes (particle_diag.jl) when the core is the whole store
        td = @elapsed (rd = BA.pass_core_vel(hz; c0 = st.c, rad0 = 0.3 * RL / L, HF_R, idx = coreidx))
        if rd !== nothing
            HOSTPROF && say(@sprintf("   HOSTPROF dm_core_vel (device passes): %.2f s", td))
            if get(CFGENV, "GAS_PDCHECK", "0") == "1"
                px_, py_, pz_ = BA.hz_gather_host_cur(hz, (:px, :py, :pz), coreidx); rh = dm_core_vel_host(px_, py_, pz_, idx -> BA.hz_gather_host_cur(hz, (:vx, :vy, :vz), coreidx[idx]), st.c, 0.3 * RL / L, HF_R)
                rh === nothing || say(@sprintf("   PDCHECK step %d dm_core_vel: n %d vs %d | |dc| %.3e box (R=%.3e) | |dv| %.3e (|v| %.3e)", step, rd.n, rh.n, norm(rd.c .- rh.c), HF_R, norm(collect(rd.v) .- collect(rh.v)), norm(collect(rh.v))))
            end
            return rd
        end
    end
    tg = @elapsed ((px, py, pz) = BA.hz_gather_host_cur(hz, (:px, :py, :pz), coreidx))
    vel_of = idx -> BA.hz_gather_host_cur(hz, (:vx, :vy, :vz), coreidx[idx])
    tc = @elapsed (r = dm_core_vel_host(px, py, pz, vel_of, st.c, 0.3 * RL / L, HF_R))
    HOSTPROF && say(@sprintf("   HOSTPROF dm_core_vel: n=%d gather %.2f s, compute (incl. velocity gather) %.2f s", length(px), tg, tc))
    if get(CFGENV, "GAS_PSCHECK", "0") == "1"
        vfull = BA.hz_gather_host_cur(hz, (:vx, :vy, :vz), coreidx); ref = dm_core_vel_ref(px, py, pz, vfull, st.c, 0.3 * RL / L, HF_R)
        say(@sprintf("   PSCHECK step %d dm_core_vel: %s", step, r == ref ? "IDENTICAL" : "DIFFER $r vs $ref"))
    end
    if get(CFGENV, "GAS_HFCHECK", "0") == "1" && r !== nothing      # gate: the same velocities after a FULL flush of the pending ops (what the resident path holds) must be bit-identical
        idx = findall(((px .- r.c[1]) .^ 2 .+ (py .- r.c[2]) .^ 2 .+ (pz .- r.c[3]) .^ 2) .< HF_R^2); vc = BA.hz_gather_host_cur(hz, (:vx, :vy, :vz), coreidx[idx])
        BA._ps_ready!(hz); vf = ntuple(d -> BA.hz_gather_host(hz, (:vx, :vy, :vz)[d], coreidx[idx]), 3)
        say(@sprintf("   HFCHECK step %d: pending-op subset velocities vs full flush: %s", step, all(d -> vc[d] == vf[d], 1:3) ? "IDENTICAL" : "DIFFER"))
    end
    return r
end
function hf_step!(an)       # called before every root step a -> an
    HFMON || return nothing
    # the core velocity feeds the solution only once the frame follows the core (hf_on) or can switch on this step (HF and n_H,max > HF_NH); otherwise it is logged only,
    # at the cadence GAS_HFEVERY (default 10; 1 = every step as before): no state is touched, so the trajectory is unchanged
    (hf_on[] || (HF && nH_now > HF_NH) || step % HFEVERY == 0) || return nothing
    cv = dm_core_vel(); cv === nothing && return nothing
    nH_now > HF_NH && !hf_on[] && HF && (hf_on[] = true; hf_lna0[] = log(a); say(@sprintf("HF: switch at step %d z=%.4f n_H,max %.2e > %.1e: frame starts following the DM core (ramp %.4f, tau %.4f in ln a, R %.1f ckpc/h)", step, 1 / a - 1, nH_now, HF_NH, HF_RAMP, HF_TAU, 1000 * L * HF_R)))
    dv = (0.0, 0.0, 0.0)
    if hf_on[]
        w = let s_ = clamp((log(a) - hf_lna0[]) / HF_RAMP, 0.0, 1.0); 3s_^2 - 2s_^3 end
        γ = w * min(1.0, log(an / a) / HF_TAU); dv = ntuple(d -> γ * cv.v[d], 3)
        BA.set_frame_boost!(gs, dv, a, an); hf_cum[] = ntuple(d -> hf_cum[][d] + dv[d], 3)
    end
    if hf_io[] === nothing; hf_io[] = open(joinpath(out, "hf.csv"), "a"); println(hf_io[], "step,a,z,nH_max,n_part,vcore_kms,vx,vy,vz,dv_kms,cum_boost_kms,on"); end
    kv = BA.gas_kms(gc, a, cv.v); kd = BA.gas_kms(gc, a, dv); kc = BA.gas_kms(gc, a, hf_cum[])
    @printf(hf_io[], "%d,%.8f,%.5f,%.4e,%d,%.4f,%.4f,%.4f,%.4f,%.5f,%.4f,%d\n", step, a, 1 / a - 1, nH_now, cv.n, norm(kv), kv..., norm(kd), norm(kc), hf_on[]); flush(hf_io[])
    step % 10 == 0 && say(@sprintf("   HF step %d z=%.4f: DM core (n=%d, R<%.1f ckpc/h) v_frame = %.3f km/s (%.3f %.3f %.3f) ; dv this step %.4f km/s ; cumulative boost %.3f km/s ; on=%s", step, 1 / a - 1, cv.n, 1000 * L * HF_R, norm(kv), kv..., norm(kd), norm(kc), hf_on[]))
    nothing
end
NSYSW = (s_ = get(CFGENV, "GAS_NSYS", ""); isempty(s_) ? nothing : Tuple(parse.(Int, split(s_, ":"))))
TIMERS = get(CFGENV, "GAS_TIMERS", "0") == "1"; TIMERS && BA.enable_timers!(); TBENCH0 = 0.0; TDIAG0 = nothing; TCK = 0.0
# M17 streaming cost profile: GAS_STREAMPROF=1 prints, after EVERY step, the per-level / per-pass-tag table (time, bytes, copies) and the phase timers (needs GAS_TIMERS=1), then resets them;
# GAS_PROFDEV=<step> runs that step under the CUPTI device timeline (BA.profile_device): kernel busy time, H2D/D2H active seconds and bytes, overlap, host syncs, top kernels / API calls.
SPROF = get(CFGENV, "GAS_STREAMPROF", "0") == "1"; PROFDEV = parse(Int, get(CFGENV, "GAS_PROFDEV", "0"))
function profdev_step!(an)
    BA.stream_reset_stats!(hier); BA.reset_timers!(); was = BA._TON[]; BA.enable_timers!(false)      # (the sync-accurate timers would serialize the timeline)
    r = BA.profile_device(() -> step_root!(gs, an)); BA.enable_timers!(was)
    say(@sprintf("PROFDEV step %d: wall %.2f s | kernel busy %.2f s (%.1f %%, %d kernels) | memcpy union %.2f s | H2D %.1f GB in %d copies (%.2f s active, %.1f GB/s) | D2H %.1f GB in %d copies (%.2f s active, %.1f GB/s) | transfers hidden behind kernels %.1f %% | bidirectional overlap %.2f s | host syncs %d (%.2f s) | launches %d",
                 step + 1, r.wall, r.kernel_s, 100 * r.busy, r.nkernels, r.memcpy_s, r.h2d / 1e9, r.nh2d, r.h2d_s, r.h2d / 1e9 / max(r.h2d_s, 1e-9), r.d2h / 1e9, r.nd2h, r.d2h_s, r.d2h / 1e9 / max(r.d2h_s, 1e-9), 100 * r.overlap, r.bidir_s, r.nsync, r.sync_s, r.nlaunch))
    for k in r.by_kernel[1:min(12, end)]; say(@sprintf("PROFDEV   kernel %-70s %7d x %9.3f s", first(k.name, 70), k.n, k.s)); end
    for k in r.by_api[1:min(12, end)]; say(@sprintf("PROFDEV   api    %-40s %9d x %9.3f s", first(k.name, 40), k.n, k.s)); end
    BA.stream_profile_report(hier)
    return nothing
end
RS = nothing
# gaszoom-stream: GAS_STREAM=l1,l2,... runs those grid levels through the ADR-0009 :stream executor (pinned host pools, chunks over PCIe).  Needs RK2 (done), per-level steps FINE-FIRST
# (parent-first GAS_LSPF=1 and BAM_SLIM=1 are supported), the block-sparse MG.  GAS_STREAM_CHUNK = blocks per chunk (default 4096), GAS_STREAM_K = slot sets (3),
# GAS_STREAM_NRES = chunks kept resident per level (0).  Levels are streamed ascending (parents first); a level born later by a regrid is streamed right after the step that creates it.
# GAS_STREAM=auto:<budget GiB>: the multi-level residency plan (`BA.stream_plan_levels`, evaluated on the restart checkpoint's level census; lowest touches per byte go to the host first)
GSTR = get(CFGENV, "GAS_STREAM", ""); SUFFIX = startswith(GSTR, "suffix"); AUTOSTREAM = startswith(GSTR, "auto") || SUFFIX      # S4 R1: GAS_STREAM=suffix:<budget GiB>: levels 1..lr-1 streamed, lr..finest resident (BA.stream_plan_residency)
SUFHEAD = parse(Float64, get(CFGENV, "GAS_STREAM_HEADROOM", "2")) * 2.0^30
SUFFIX && get(CFGENV, "GAS_STREAM_BORN", "1") != "1" && error("GAS_STREAM=suffix needs GAS_STREAM_BORN=1")
SUFFIX && RESTART == "" && error("GAS_STREAM=suffix is chosen at a restart: set GAS_RESTART")
SUFFIX && get(CFGENV, "GAS_EVOLVE", "0") != "2" && error("GAS_STREAM=suffix needs GAS_EVOLVE=2")
SUFFIX_FIXED = 0.0
# M20: GAS_SUBREGRID=1: Enzo-style per-substep refinement (BA.GROWREGRID: grow-only `grow_level!` at every substep of every SUBCYCLING level, the root regrid's gas Jeans criterion at T_J / GAS_JEANS_TFIX
# with the build margin GAS_RGBUILD; derefinement and the DM criterion stay at the root regrid -- the DM criterion does not exist above the particle depth (BA._plmax_default, 17 at 112/B8) where the
# subcycling levels live).  GAS_SUBCYC_LMIN = first subcycling level (REQUIRED with GAS_SUBREGRID=1; the SUBSTEPS print shows it: first level with more substeps than L0): the planner never streams a
# level >= it, a level the regrid builds at >= it is born resident.  GAS_SUBDIAG=0 switches off the per-substep leaf lamJ(T_J)/dx >= GAS_JEANS assertion counter.  Unset: bit-identical.
SUBREGRID = get(CFGENV, "GAS_SUBREGRID", "0") == "1"; SUBCYC_LMIN = parse(Int, get(CFGENV, "GAS_SUBCYC_LMIN", "0"))
SUBREGRID && SUBCYC_LMIN <= 0 && error("GAS_SUBREGRID=1 needs GAS_SUBCYC_LMIN=<first subcycling level> (see the SUBSTEPS print of the previous run)")
SUBCYC_LMIN > 0 && (BA.set_subcycle_lmin!(SUBCYC_LMIN); say("M20: subcycling levels >= L$(SUBCYC_LMIN) stay resident (planner + stream-born rule), GAS_SUBREGRID=$(SUBREGRID)"))
SLEV = (AUTOSTREAM || isempty(GSTR)) ? Int[] : sort(parse.(Int, split(GSTR, ",")))
AUTOSTREAM && (SLEV = [-1])       # placeholder: replaced by the planner's levels inside the restore
if !isempty(SLEV)
    BA.set_memory_mode!(:stream); BA.set_mgsolver!(:sparse)
    PSOPT !== nothing && BA.LEAN[] && error("GAS_STREAM + GAS_PSTREAM: streamed grid levels with streamed particles need the legacy particle store (BAM_PLEAN=0; 160-177 B/particle) -- the lean store (G6) is not available there yet")
end
let pm_ = fc * (d_tier[1] / h_top)^3      # DM-criterion threshold per level in REAL tier-0 particles per cell (cell mass / (fc x tier-0 IC cell mass))
    say(@sprintf("DM REFINE thresholds (%s): tier-0 IC cell = level %.2f, 1 real particle = %.3e level-0 cell masses (x fc)", NREFP_REGION ? "GAS_NREFP=$NREFP INSIDE sphere R200m x $NREFP_R200 / $(NREFP_RPC) pc (R200m = $(R200M_PC) pc at z=$(R200M_Z)), outside NREF=$NREF cap=$(get(CFGENV, "GAS_NREFCAP", "Inf")) massexp=$(get(CFGENV, "GAS_MASSEXP", "0"))" : NREFP > 0 ? "GAS_NREFP=$NREFP" : "NREF=$NREF cap=$(get(CFGENV, "GAS_NREFCAP", "Inf")) massexp=$(get(CFGENV, "GAS_MASSEXP", "0"))", log2(h_top / d_tier[1]), pm_ / fc))
    for l_ in lstat:lmax; thr_ = NREFP_REGION ? pol.dm_pmass_in * 8.0^l_ : NREFP > 0 ? pol.dm_pmass * 8.0^l_ : pol.dthresh * 8.0^l_ * BA.dm_mass_factor(pol, l_); say(@sprintf("   level %2d: density thr %.4e = %.4g real particles per cell", l_, thr_, thr_ * 8.0^(-l_) / pm_)); end
end
tmark("diagnostic setup (core_dev..jeans)")
get(CFGENV, "GAS_STREAM_DEBUG", "0") == "1" && (BA.stream_debug!(true); say("stream_debug! ON"))
(!AUTOSTREAM && !isempty(SLEV) && get(CFGENV, "GAS_STREAM_BORN", "1") == "1") && (BA.set_stream_born!(; budget = Inf, chunk_blocks = parse(Int, get(CFGENV, "GAS_STREAM_CHUNK", "4096")), K = parse(Int, get(CFGENV, "GAS_STREAM_K", "3")), forced = SLEV); say("STREAM BORN: on, forced levels ", string(SLEV)))
SUFCHUNK = let c = get(CFGENV, "GAS_STREAM_CHUNK", "4096"); c == "auto" ? 4096 : parse(Int, c); end; SUFK = parse(Int, get(CFGENV, "GAS_STREAM_K", "3"))
"Residency by suffix for the block census `bl` (index l + 1): the plan of BA.stream_plan_residency, printed."
function suffix_plan(bl::Vector{Int})
    pl = BA.stream_plan_residency(bl; B = BBLK, ng = NGG, nsp = NSP, budget = parse(Float64, split(GSTR, ":")[2]) * 2.0^30, fixed = SUFFIX_FIXED, chunk_blocks = SUFCHUNK, ldm = BA._plmax_default(hier), K = SUFK, headroom = SUFHEAD, slim = BA.SLIM_POOLS[])
    g(x) = round(x / 2.0^30; digits = 2)
    say("RESIDENCY: first resident level ", pl.ok ? pl.lr : "none", " (", pl.why, ", smallest that fits ", pl.lr_fit, ", particle depth ", BA._plmax_default(hier), "), total ", g(pl.total), " of ", g(pl.budget), " GiB: ", join((string(k, " ", g(v)) for (k, v) in pairs(pl.parts)), ", "))
    return pl
end
"Resident-pool budget of the rebuilds inside a step (level 0 and the suffix): the total budget minus everything that is not a resident pool."
function suffix_arm!(pl, lr)
    p = pl.parts; bres = pl.budget - p.fixed - p.stepwork - p.oset - p.overhead - p.pool - p.headroom
    BA.set_stream_born!(; budget = bres, chunk_blocks = SUFCHUNK, K = SUFK, forced = SLEV, lr)
end
"S4 R2, at the start of a root step: the plan of the current census; levels are only ever moved to the host (host -> device only at a restart)."
function suffix_step!()
    SUFFIX || return nothing
    cfg = BA.STREAM_BORN[]; pl = suffix_plan([length(l.live) for l in hier.levels]); lr = pl.ok ? pl.lr : typemax(Int) ÷ 2
    lr <= cfg.lr && !cfg.pending && return nothing
    lr = max(lr, cfg.lr + (cfg.pending ? 1 : 0)); lr > BA._plmax_default(hier) && (lr = typemax(Int) ÷ 2)
    lr == cfg.lr && return nothing
    mv_ = lr > length(hier.levels) ? BA.stream_suffix_demote!(hier, max(cfg.lr, length(hier.levels))) : BA.stream_suffix_demote!(hier, lr)
    global SLEV = collect(1:min(lr - 1, lmax)); suffix_arm!(pl, lr)
    say("RESIDENCY: levels moved to the host: ", isempty(mv_) ? "none" : join(mv_, ","), "; first resident level now ", lr > lmax ? "none" : lr)
    return nothing
end
if RESTART != ""
    ex = BA.restore_checkpoint!(hier, RESTART; stream = SUFFIX ? ((bl_, ns_) -> begin
            global SUFFIX_FIXED = gmem() * 2.0^30 + 2.0^31
            pl_ = suffix_plan(collect(Int, bl_)); fin_ = something(findlast(>(0), bl_), 1) - 1
            lr_ = pl_.ok ? pl_.lr : typemax(Int) ÷ 2
            global SLEV = collect(1:min(lr_ - 1, max(fin_, lmax)))
            suffix_arm!(pl_, lr_)
            Dict(l => (chunk_blocks = SUFCHUNK, K = SUFK, nresident = 0) for l in SLEV if l <= fin_)
        end) : AUTOSTREAM ? ((bl_, ns_) -> begin
            bud_ = parse(Float64, split(GSTR, ":")[2]) * 2.0^30; fx_ = gmem() * 2.0^30 + 2.0^31
            pl_ = BA.stream_plan_levels(bl_, ns_; B = BBLK, ng = NGG, nsp = NSP, budget = bud_, fixed = fx_, K = parse(Int, get(CFGENV, "GAS_STREAM_K", "3")), chunk_blocks = (get(CFGENV, "GAS_STREAM_CHUNK", "auto") == "auto" ? :auto : parse(Int, get(CFGENV, "GAS_STREAM_CHUNK", "4096"))), slim = BA.SLIM_POOLS[], resident_from = SUBCYC_LMIN > 0 ? SUBCYC_LMIN : typemax(Int))
            say(@sprintf("STREAM PLAN (budget %.1f GiB, fixed %.1f GiB): stream levels %s, resident after %.1f GiB (fits %s), host ~%.1f GiB", bud_ / 2^30, fx_ / 2^30, string(pl_.levels), pl_.resident_bytes / 2^30, string(pl_.fits), pl_.host_bytes / 2^30))
            global SLEV = pl_.levels; say("STREAM PLAN chunk = ", pl_.chunk_blocks, " blocks")
            # M7 stream-born levels: a level the regrid creates / grows is built pool-less on the host when the planner streams it (or when it would push the resident pools past the planner's residual budget)
            get(CFGENV, "GAS_STREAM_BORN", "1") == "1" && (BA.set_stream_born!(; budget = max(bud_ - fx_, 0.0), chunk_blocks = pl_.chunk_blocks, K = parse(Int, get(CFGENV, "GAS_STREAM_K", "3")), forced = pl_.levels); say("STREAM BORN: on, resident budget ", round(max(bud_ - fx_, 0.0) / 2^30; digits = 2), " GiB, forced levels ", string(pl_.levels)))
            Dict(l => (chunk_blocks = pl_.chunk_blocks, K = parse(Int, get(CFGENV, "GAS_STREAM_K", "3")), nresident = 0) for l in pl_.levels)
        end) : isempty(SLEV) ? nothing :
        Dict(l => (chunk_blocks = parse(Int, get(CFGENV, "GAS_STREAM_CHUNK", "4096")), K = parse(Int, get(CFGENV, "GAS_STREAM_K", "3")), nresident = parse(Int, get(CFGENV, "GAS_STREAM_NRES", "0"))) for l in SLEV))
    haskey(ex, :rs) || error("GAS_RESTART: checkpoint $RESTART has no two-fluid restart state (written by an older driver)")
    BA.restore_gas_restart_state!(gs, ex.rs); gsync(); global RS = ex
    if get(CFGENV, "GAS_FREE_LEFTOVERS", "1") == "1"      # M16 item 3: the deserialized checkpoint extras (upos / vel / V copies, restart state) are dead once the state is restored; keep the small fields only
        global RS = NamedTuple{Tuple(k for k in keys(ex) if !(k in (:upos, :vel, :V, :rs)))}(Tuple(getfield(ex, k) for k in keys(ex) if !(k in (:upos, :vel, :V, :rs)))); global ex = nothing
    end
    say(@sprintf("RESTART from %s: step %d a=%.8f (z %.4f), levels %d, blocks %s", RESTART, RS.step, RS.a, 1 / RS.a - 1, length(hier.levels), join((length(l.live) for l in hier.levels), "/")))
end
# GAS_STEPHASH=3 (M5 bisect): per-level, per-field bit hashes of the ACTIVE cells of every live block (resident or streamed: `hostpool`), plus the pinned particle store.
_bm_u(x::Float32) = UInt64(reinterpret(UInt32, x)); _bm_u(x::Float64) = reinterpret(UInt64, x); _bm_u(x::Float16) = UInt64(reinterpret(UInt16, x)); _bm_u(x::UInt16) = UInt64(x); _bm_u(x::Int64) = reinterpret(UInt64, x); _bm_u(x::UInt32) = UInt64(x); _bm_u(x::Int32) = UInt64(reinterpret(UInt32, x))
@inline _bm_mix(z::UInt64) = (z = (z ⊻ (z >> 30)) * 0xbf58476d1ce4e5b9; z = (z ⊻ (z >> 27)) * 0x94d049bb133111eb; z ⊻ (z >> 31))
function _bm_hash_active(a, live, lev)
    B = lev.B; ng = lev.ng; nd = lev.nd; st = lev.stride; nl = length(live)
    acc = zeros(UInt64, nl)
    Threads.@threads :static for i in 1:nl
        base = (Int(live[i]) - 1) * st; h = UInt64(0)
        @inbounds for k in 0:B-1, j in 0:B-1, ii in 0:B-1
            c = ii + B * (j + B * k); h += _bm_mix(_bm_u(a[base + ((k + ng) * nd + (j + ng)) * nd + (ii + ng) + 1]) + UInt64(c + 1) * 0x9e3779b97f4a7c15)
        end
        acc[i] = h
    end
    return acc
end
function _bm_hash_vec(a, n)
    nt = Threads.nthreads(); part = zeros(UInt64, nt); chunk = cld(n, nt)
    Threads.@threads :static for t in 1:nt
        h = UInt64(0); @inbounds for i in ((t - 1) * chunk + 1):min(n, t * chunk); h += _bm_mix(_bm_u(a[i]) + UInt64(i) * 0x9e3779b97f4a7c15); end
        part[t] = h
    end
    return sum(part)
end
function stephash3(tag; light::Bool = false)
    io = open(joinpath(out, "stephash3.txt"), "a")
    fl = light ? (:D, :S1, :S2, :S3, :Tau, :Ge, :phi, :dm) : (:D, :S1, :S2, :S3, :Tau, :Ge, :phi, :dm, :Do, :S1o, :S2o, :S3o, :Tauo, :Geo)
    for lev in hier.levels
        isempty(lev.live) && continue
        live = Array(lev.live); keys_ = vcat(collect(fl), [Symbol("sp$q") for q in 1:lev.nsp], light ? Symbol[] : [Symbol("spo$q") for q in 1:lev.nsp], [Symbol("spr$q") for q in 1:lev.nsp])
        dt_ = get(CFGENV, "GAS_STEPHASH3_DUMPTAG", "")
        if !isempty(dt_) && occursin(dt_, tag) && lev.l <= 2
            for k in (:D, :S1, :Ge, :Tau, :sp1, :sp2, :sp3, :spr1, :spr2, :spr3)
                try; write(joinpath(out, "dump_$(tag)_L$(lev.l)_$(k).bin"), BA.hostpool(hier, lev, k)); catch e_; end
            end
            write(joinpath(out, "dump_$(tag)_L$(lev.l)_live.bin"), live)
        end
        bt_ = get(CFGENV, "GAS_STEPHASH3_BLKTAG", "")      # M11 diagnostic: per-block gas hashes + block origins (+ the F set of a packed parent) of the listed levels at the matching tags
        if !isempty(bt_) && occursin(bt_, tag) && lev.l in parse.(Int, split(get(CFGENV, "GAS_STEPHASH3_BLKL", "9,10"), ","))
            try
                write(joinpath(out, "blk_$(tag)_L$(lev.l)_origins.bin"), UInt128[o for s_ in live for o in lev.meta[s_].origin])
                if BA._isstreamed(lev) && haskey(BA._stream(lev).shared, :fidx); write(joinpath(out, "blk_$(tag)_L$(lev.l)_fidx.bin"), BA._stream(lev).shared[:fidx]); end
                for k in (:D, :S1, :Tau, :Ge)
                    write(joinpath(out, "blk_$(tag)_L$(lev.l)_$(k).bin"), _bm_hash_active(BA.hostpool(hier, lev, k), live, lev))
                end
                get(CFGENV, "GAS_STEPHASH3_BLKFULL", "0") == "1" && for k in (:D, :Ge)
                    write(joinpath(out, "blkfull_$(tag)_L$(lev.l)_$(k).bin"), BA.hostpool(hier, lev, k))
                end
            catch e_; println(io, tag, " L", lev.l, " BLKDUMP ERR ", sprint(showerror, e_)[1:min(end, 80)]); end
        end
        println(io, tag, " L", lev.l, " nlive ", length(live), " live ", string(hash(live), base = 16))
        println(io, tag, " L", lev.l, " olive ", string(hash(sort!([UInt128(x) for s_ in live for x in lev.meta[s_].origin])), base = 16))     # layout-a: slot-independent live set (block origins)
        println(io, tag, " L", lev.l, " cl ", string(reinterpret(UInt64, BA.phi_offset(lev)), base = 16), " ", BA.phi_off_state(lev)[2])
        for k in keys_
            try
                a = BA.hostpool(hier, lev, k); isempty(a) && continue
                ha = _bm_hash_active(a, live, lev)
                println(io, tag, " L", lev.l, " ", k, " ", string(sum(ha), base = 16), " ", join((string(x % UInt32, base = 16) for x in ha[1:min(end, 0)]), ","))
                if k === :phi
                    st_ = lev.stride; B_ = lev.B; ng_ = lev.ng; nd_ = lev.nd; s1 = live[1]
                    v0 = [Float64(a[(Int(s1) - 1) * st_ + ((ng_ + kk) * nd_ + (ng_ + jj)) * nd_ + (ng_ + ii) + 1]) for ii in 0:3, jj in 0:0, kk in 0:0]
                    sm_ = sum(Float64(a[(Int(live[i]) - 1) * st_ + ((ng_ + kk) * nd_ + (ng_ + jj)) * nd_ + (ng_ + ii) + 1]) for i in 1:min(length(live), 64), ii in 0:B_-1, jj in 0:B_-1, kk in 0:B_-1)
                    println(io, tag, " L", lev.l, " phiinfo block1 ", join(string.(v0), ","), " sum64blk ", sm_, " origin1 ", lev.meta[s1].origin, " slot1 ", s1)
                end
                get(CFGENV, "GAS_STEPHASH3_BLK", "0") == "1" && k === :phi && write(joinpath(out, "stephash3_$(tag)_L$(lev.l)_$(k).bin"), ha)
            catch e_; println(io, tag, " L", lev.l, " ", k, " ERR ", sprint(showerror, e_)[1:min(end, 80)]); end
        end
    end
    light && (close(io); return nothing)
    ps = BA._PSTREAM[hz]; n = ps.main.n
    println(io, tag, " PEND ", length(ps.pend))
    for (k, v) in sort(collect(ps.main.host); by = x -> string(x[1]))
        v isa AbstractVector && length(v) >= n && eltype(v) <: Union{Float32,Float64,Int32,Int64,UInt16,UInt32} && k !== :gst && (vo = BA._ps_host_orig(ps, k); println(io, tag, " P ", k, " ", string(_bm_hash_vec(vo, n), base = 16)))
    end
    println(io, tag, " ", join(("smax$(l.l)=$(BA.max_signal(l, hier.gamma))" for l in hier.levels if !isempty(l.live) && !BA._isstreamed(l)), " "))
    close(io)
end
# GAS_FIELDCMP=<write|cmp>:<dir>:<step1,step2,..> (M9): at the listed steps write (or compare against a previous write) the ACTIVE cells of every live block, sorted by
# block origin, PHYSICAL (stored x class scale) gas fields + phi + species; prints per-level / per-field relative L1 and Linf (normalised by the level's max |ref|) of cmp - ref.
function fieldcmp(stp)
    spec = split(get(CFGENV, "GAS_FIELDCMP", ""), ":"); length(spec) == 3 || return nothing
    string(stp) in split(spec[3], ",") || return nothing
    mode, dir = spec[1], spec[2]; mkpath(dir)
    for lev in hier.levels
        isempty(lev.live) && continue
        live = Array(lev.live); ord = sortperm([lev.meta[s].origin for s in live]); live = live[ord]
        B = lev.B; ng = lev.ng; nd = lev.nd; st = lev.stride; nl = length(live)
        sc = Dict(:D => :Dsc, :S1 => :Ssc, :S2 => :Ssc, :S3 => :Ssc, :Tau => :Esc, :Ge => :Gsc)
        for k in (:D, :S1, :S2, :S3, :Tau, :Ge, :phi, [Symbol("sp$q") for q in 1:lev.nsp]...)
            a = BA.hostpool(hier, lev, k); isempty(a) && continue
            scl = haskey(sc, k) ? Float32.(Array(getfield(lev, sc[k]))) : nothing
            v = Vector{Float32}(undef, nl * B^3)
            Threads.@threads :static for i in 1:nl
                base = (Int(live[i]) - 1) * st; f = scl === nothing ? 1.0f0 : scl[live[i]]
                @inbounds for kk in 0:B-1, jj in 0:B-1, ii in 0:B-1
                    v[(i - 1) * B^3 + (kk * B + jj) * B + ii + 1] = Float32(a[base + ((kk + ng) * nd + (jj + ng)) * nd + (ii + ng) + 1]) * f
                end
            end
            fn = joinpath(dir, "fc_s$(stp)_L$(lev.l)_$(k).bin")
            if mode == "write"
                write(fn, v)
            else
                r = Vector{Float32}(undef, length(v)); read!(fn, r)
                mx = maximum(abs, r); d1 = 0.0; dm = 0.0; s1 = 0.0
                for i in eachindex(v); d = abs(Float64(v[i]) - Float64(r[i])); d1 += d; s1 += abs(Float64(r[i])); dm = max(dm, d); end
                dmax_loc = 0.0; if k === :D; for i in eachindex(v); dmax_loc = max(dmax_loc, abs(Float64(v[i]) - Float64(r[i])) / max(abs(Float64(r[i])), 1e-30)); end; end
                say(@sprintf("FIELDCMP step %d L%d %s nblk %d relL1 %.3e relLinf %.3e (max|ref| %.4e) locLinf %.3e", stp, lev.l, k, nl, d1 / max(s1, 1e-300), dm / max(mx, 1e-300), mx, dmax_loc))
            end
        end
        say("FIELDCMP step ", stp, " L", lev.l, " ", mode, " done")
    end
    return nothing
end
tmark("restore_checkpoint+restart_state")
function rss_gib(); for l in eachline("/proc/self/status"); startswith(l, "VmRSS:") && return parse(Float64, split(l)[2]) / 2^20; end; return NaN; end
if get(CFGENV, "GAS_FREE_LEFTOVERS", "1") == "1"      # M16 item 3: release the IC arrays (xrel, prel, q, V, ...: ~109 GB host) after setup / restore, then a full GC (no numerical effect; RSS before/after reported)
    rss0_ = rss_gib(); t0_ = time(); global ic = nothing; GC.gc(true); GC.gc(true); ccall(:malloc_trim, Cint, (Cint,), 0)
    say(@sprintf("FREE_LEFTOVERS: RSS %.1f -> %.1f GiB (ic arrays, checkpoint extras; %.1f s)", rss0_, rss_gib(), time() - t0_))
end
RESTART != "" && get(CFGENV, "GAS_STEPHASH", "0") == "3" && stephash3("restore"; light = true)
RESTART != "" && BA.jeans_efix_code(gc, RS.a, hier.gamma) > 0 && try      # M3b: TFIX analytic nH threshold per level (printed for verification against the flagged cells)
    a_ = RS.a; efT_ = BA.jeans_efix_code(gc, a_, hier.gamma); jc_ = 8π^2 * hier.gamma * (hier.gamma - 1) / (3 * hz.spec.Ωm * a_); nHm_ = fh * Ωb * hlittle^2 * 1.87847e-29 / 1.6735e-24 * (1 / a_)^3
    say(@sprintf("TFIX table: T_J = %s K, mu = %s, NJ = %g, a = %.6f (z = %.4f): nH_thr(l) = refine where nH > this", get(CFGENV, "GAS_JEANS_TFIX", "?"), get(CFGENV, "GAS_JEANS_MU", "1.22"), NJ, a_, 1 / a_ - 1))
    for l_ in 0:NDYN; say(@sprintf("TFIX table: level %2d dx = %.6e  nH_thr = %.4e cm^-3  (ref 46*4^(l-12)/(NJ/64)^2 = %.4e at z = 20.5)", l_, BA.level_dx(hier, l_), nHm_ * jc_ * efT_ / (NJ * BA.level_dx(hier, l_))^2 / fb, 46 * 4.0^(l_ - 12) / (NJ / 64)^2)); end
catch e_; say("TFIX table failed: ", e_); end
GBE === :cuda && get(CFGENV, "GAS_MEMREP", "0") == "1" && try
    say(@sprintf("MEMTRACE after restore, BEFORE reclaim: driver %.2f GiB in use; pool used %.2f cached %.2f GiB", gmem(), CUDA.used_memory() / 2^30, CUDA.cached_memory() / 2^30))
    BA.device_reclaim!(be); CUDA.reclaim()
    say(@sprintf("MEMTRACE after restore, AFTER reclaim:  driver %.2f GiB in use; pool used %.2f cached %.2f GiB", gmem(), CUDA.used_memory() / 2^30, CUDA.cached_memory() / 2^30))
catch e_; say("MEMTRACE reclaim probe failed: ", e_); end
get(CFGENV, "GAS_INV", "0") == "1" && try; io_ = IOBuffer(); BA.stream_inventory(hier; io = io_); for l_ in split(String(take!(io_)), "\n"); isempty(l_) || say("INV ", l_); end; catch e_; say("INV failed: ", sprint(showerror, e_)); end
GBE === :cuda && try; pk_ = gpeak(); say(@sprintf("MEMPEAK setup/restore: pool used at most %.2f GiB, reserved at most %.2f GiB", pk_[1], pk_[2])); catch e_; say("MEMPEAK failed: ", sprint(showerror, e_)); end
GBE === :cuda && say(@sprintf("MEMTRACE after setup/restore: %.2f GiB in use (CUDA.jl pool %s)", gmem(), isempty(SLEV) ? "device-resident" : "streamed levels " * join(SLEV, ",")))
get(CFGENV, "GAS_MEMREP", "0") == "1" && try
    ex_ = Tuple{String,Any}[("hz (HybridZoom fields: particles, grids, masses)", hz), ("tier refinement closure", get(BA._TIERREF, hz, nothing)), ("hz particle stream", get(BA._PSTREAM, hz, nothing)),
                            ("gs (GasZoom)", gs), ("hz tier/dm scratch dicts", (get(BA._DYNFRAME, hz, nothing), get(BA._TIERS, hz, nothing)))]
    rows_ = BA.stream_mem_audit(hier, ex_); tot_ = sum(r[2] for r in rows_)
    for (n_, b_) in sort(rows_; by = r -> -r[2]); b_ > 2^26 && say(@sprintf("MEMAUDIT %-52s %8.3f GiB", n_, b_ / 2^30)); end
    for l_ in SLEV; (l_ >= 1 && l_ < length(hier.levels)) || continue; for (n_, b_) in BA.stream_level_audit(hier.levels[l_ + 1])[1:min(6, end)]; b_ > 2^24 && say(@sprintf("MEMAUDIT   L%d %-34s %8.3f GiB", l_, n_, b_ / 2^30)); end; end
    say(@sprintf("MEMAUDIT total reachable %.3f GiB (driver %.2f GiB, pool used %.2f GiB)", tot_ / 2^30, gmem(), CUDA.used_memory() / 2^30))
catch e_; say("MEMAUDIT failed: ", sprint(showerror, e_)); end
get(CFGENV, "GAS_MEMREP", "0") == "1" && try; io_ = IOBuffer(); BA.memory_report(hier; io = io_); for l_ in split(String(take!(io_)), "\n"); isempty(l_) || say("MEMREP ", l_); end; catch e_; say("MEMREP failed: ", e_); end
refresh_region!()
bud0 = gas_budget(hier); M0, rows0 = gas_diag(hier, gc, a0)
RS !== nothing && hasproperty(RS, :hf) && (hf_on[] = RS.hf.on; hf_lna0[] = RS.hf.lna0; hf_cum[] = RS.hf.cum; say(@sprintf("RESTART: HF frame-following state restored (on=%s, ln a0 %.6f, cumulative boost %.3e)", hf_on[], hf_lna0[], norm(collect(hf_cum[])))))
RS !== nothing && (bud0 = RS.bud0; M0 = RS.M0; isdefined(@__MODULE__, :dstd0) || (global dstd0 = RS.dstd0))
say(@sprintf("level-0 budget at a0: M=%.6e P=(%.4e,%.4e,%.4e) Eth=%.5e Ek=%.4e ; leaf-cell gas mass %.6e", bud0.M, bud0.P..., bud0.Eth, bud0.Ek, M0))
say(@sprintf("outside: T0=%.2f K (CLASS), xe0=%.4e, v_bc0=%.3f km/s, Γ/H=%.3f, hier levels %d", T0, xe0, norm(VBC0), BA.gas_drag_over_H(gc, a0, xe0), length(hier.levels)))
ioc = open(joinpath(out, "steps.csv"), "a"); println(ioc, "step,a,z,dlna,wall_step,wall_total,nblocks,dM,T_out,T_class,xe_out,xe_class,vbc_kms,vbc_expect,rhomax_over_mean,T_at_rhomax,xH2_at_rhomax,Lfinest,ncells_jeans_flagged,nan")
iod = open(joinpath(out, "levels.csv"), "a"); println(iod, "step,z,l,dx_kpch,nblk,nleaf,rhomax_over_mean,T_rhomax,xH2_rhomax,xe_rhomax,xH2_w,xHD_w,T_w,lamJ_over_dx_min,lamJlive_over_dx_min")
zdiag = sort(unique(vcat(collect(200.0:-20.0:100.0), collect(90.0:-10.0:40.0), collect(38.0:-2.0:14.0))); rev = true); nzd = 1
while nzd <= length(zdiag) && 1 / (1 + zdiag[nzd]) <= (RS === nothing ? a0 : RS.a) * (1 + 1e-9); global nzd += 1; end
tmark("RESTORE done; first-step state setup")
st = RS === nothing ? core_state(hz) : RS.st; tgt_c[] = st.c; step = RS === nothing ? 0 : RS.step; a = RS === nothing ? a0 : RS.a; T00 = time(); tl = Float64[]
amax = ZSTOP > 0 ? 1 / (1 + ZSTOP) : a_end
say(@sprintf("run: a %.6f -> %.6f (z %.1f -> %.2f)", a0, amax, 1 / a0 - 1, 1 / amax - 1))
# GAS_STEPHASH=1 (diagnostic): hashes of the grid/particle state before the first step and after each step (cross-process nondeterminism bisection)
function stephash(tag)
    h_(a, n) = string(hash(Array(a)[1:n]), base = 16)[1:4]
    flds = (:D, :S1, :S2, :S3, :Tau, :Ge, :phi, :dm)
    per = join((join((h_(getfield(l, f), length(l.live) * l.stride) for f in flds if length(l.live) > 0 && length(getfield(l, f)) >= length(l.live) * l.stride), "/") for l in hier.levels[1:min(end, 8)]), "  ")
    ix_ = collect(1:997:BA.hz_nparticles(hz)); g_ = BA.hz_gather_host_cur(hz, (:px, :py, :pz, :vx, :vy, :vz, :ax, :ay, :az), ix_)
    if get(CFGENV, "GAS_STEPHASH", "0") == "2"     # full dump of the first levels (cell-level diff of two processes)
        d_ = Dict{String,Any}("meta" => [(l.ng, l.nd, l.stride, length(l.live)) for l in hier.levels[1:min(end, 8)]], "live" => [copy(l.live) for l in hier.levels[1:min(end, 8)]])
        for (li, l) in enumerate(hier.levels[1:min(end, 8)]), f in (:D, :S1, :Tau, :Ge, :phi, :rhs, :dm)
            length(l.live) > 0 && length(getfield(l, f)) >= length(l.live) * l.stride && (d_["$(f)_$(li)"] = Array(getfield(l, f))[1:length(l.live)*l.stride])
        end
        d_["top_rho"] = Array(hz.rho); d_["top_rhos"] = Array(hz.rhos); d_["top_phi"] = Array(hz.φ); d_["top_rhoext"] = Array(hz.rhoext)
        d_["acc"] = BA.hz_gather_host_cur(hz, (:ax, :ay, :az), collect(1:997:BA.hz_nparticles(hz)))
        Serialization.serialize(joinpath(out, "stephash_$(tag).jls"), d_)
    end
    smx = join((string(BA.max_signal(l, hier.gamma)) for l in hier.levels[1:min(end, 8)] if length(l.live) > 0), "/")      # the per-level CFL signal speeds (they set the substep counts)
    say("STEPHASH ", tag, " smax=", smx, " rho=", string(hash(Array(hz.rho)), base = 16)[1:5], " parts=", join((string(hash(Float32.(v)), base = 16)[1:4] for v in g_), "/"), " | levels D/S1/S2/S3/Tau/Ge/phi/dm: ", per)
end
# GAS_ACCREP=n (diagnostic, nondeterminism bisection): recompute the acceleration n times from the SAME state and compare the dumped particles' accelerations bit-wise
let nrep_ = parse(Int, get(CFGENV, "GAS_ACCREP", "0"))
    if nrep_ > 0
        ix_ = collect(1:997:BA.hz_nparticles(hz)); gacc_() = Tuple(Float64.(v) for v in BA.hz_gather_host_cur(hz, (:ax, :ay, :az), ix_))
        g0_ = gacc_()
        hsh_() = (string(hash(Array(hz.rho)), base = 16)[1:6], string(hash(Array(hz.rhoext)), base = 16)[1:6], join((string(hash(Array(l.dm)[1:length(l.live)*l.stride]), base = 16)[1:4] * "/" * string(hash(Array(l.rhs)[1:length(l.live)*l.stride]), base = 16)[1:4] * "/" * string(hash(Array(l.phi)[1:length(l.live)*l.stride]), base = 16)[1:4] for l in hier.levels[1:min(end, 7)]), " "))
        say("ACCREP hashes(rho rhoext | per level dm/rhs/phi): ", hsh_())
        for k_ in 1:nrep_
            BA.hybrid_compute_accel!(hz, a0); gsync(); g1_ = gacc_(); say("ACCREP hashes: ", hsh_())
            say(@sprintf("ACCREP %d: identical ax %d ay %d az %d of %d ; rel rms diff %.3e %.3e %.3e", k_, count(g0_[1] .== g1_[1]), count(g0_[2] .== g1_[2]), count(g0_[3] .== g1_[3]), length(ix_), (sqrt(sum(abs2, g0_[d] .- g1_[d]) / sum(abs2, g0_[d])) for d in 1:3)...))
        end
    end
end
let nmax_ = parse(Int, get(CFGENV, "GAS_AWHASH", "0")); cnt_ = Ref(0)
    if nmax_ > 0 && get(CFGENV, "GAS_STEPHASH", "0") == "3"
        BA.AW_HOOK[] = (h_, l_, tag_) -> begin
            cnt_[] += 1; cnt_[] <= nmax_ && (l_ <= 0 || l_ <= 2 || cnt_[] <= 12) && stephash3("s$(step + 1).c$(cnt_[]).L$(l_).$(tag_)"; light = true)
        end
    end
end
# GAS_EVHASH = "<nmax>:<lmin>[:<nmin>]" (M21 S3b-2b diagnostic, default off): at every level step of the EvolveLevel recursion with l >= lmin, before and after the rebuild at its entry, write one
# line (step data as bits + per level >= l: block count and one hash per field) to evhash.txt, and the per-block hashes, sorted by block origin, to evh/<event>.jls; exit after nmax events; the first nmin events are counted, not written.
let s_ = split(get(CFGENV, "GAS_EVHASH", ""), ":"; keepempty = false)
    if !isempty(s_)
        nmax_ = parse(Int, s_[1]); lm_ = length(s_) > 1 ? parse(Int, s_[2]) : 0; nmin_ = length(s_) > 2 ? parse(Int, s_[3]) : 0; cnt_ = Ref(0); mkpath(joinpath(out, "evh"))
        BA.EV_HOOK[] = (h_, l_, tag_, inf_) -> begin
            l_ >= lm_ || return nothing
            cnt_[] += 1; c_ = cnt_[]; c_ > nmin_ || return nothing; gsync(); rec_ = Dict{Tuple{Int,Symbol},Any}()
            open(joinpath(out, "evhash.txt"), "a") do io
                println(io, "E", c_, " L", l_, " ", tag_, " STEP lam ", string(_bm_u(inf_.λ), base = 16), " nsub ", inf_.nsub, " th ", join((string(_bm_u(x), base = 16) for x in inf_.th), ","), " t ", string(_bm_u(Float64(inf_.t)), base = 16))
                for lv_ in h_.levels[l_+1:end]
                    isempty(lv_.live) && continue
                    live_ = Array(lv_.live); og_ = [Tuple(Int64.(lv_.meta[q].origin)) for q in live_]; pm_ = sortperm(og_); rec_[(Int(lv_.l), :origin)] = og_[pm_]
                    print(io, "E", c_, " L", l_, " ", tag_, " lev", lv_.l, " n ", length(live_), " org ", string(hash(og_[pm_]), base = 16), " cl ", string(_bm_u(Float64(BA.phi_offset(lv_))), base = 16))
                    for k in vcat([:D, :S1, :S2, :S3, :Tau, :Ge, :phi, :dm], [Symbol("sp$q") for q in 1:lv_.nsp], [Symbol("spr$q") for q in 1:lv_.nsp])
                        a = try; BA.hostpool(h_, lv_, k); catch; nothing; end
                        (a === nothing || isempty(a)) && continue
                        ha = _bm_hash_active(a, live_, lv_)[pm_]; rec_[(Int(lv_.l), k)] = ha
                        print(io, " ", k, " ", string(sum(ha), base = 16))
                    end
                    println(io)
                end
            end
            Serialization.serialize(joinpath(out, "evh", "$(c_).jls"), rec_)
            if c_ >= nmax_; say("GAS_EVHASH: $c_ events written, exit"); flush(stdout); exit(0); end
            nothing
        end
    end
end
function stream_new_levels!()
    isempty(SLEV) && return nothing
    BA._ensure_all_tables!(hier)
    for l in SLEV
        (l >= 1 && l < length(hier.levels) && !isempty(hier.levels[l+1].live) && !BA.is_streamed(hier, l)) || continue
        BA.stream_level!(hier, l; chunk_blocks = parse(Int, get(CFGENV, "GAS_STREAM_CHUNK", "4096")), K = parse(Int, get(CFGENV, "GAS_STREAM_K", "3")), nresident = parse(Int, get(CFGENV, "GAS_STREAM_NRES", "0")))
        say("stream_level!($l): ", length(hier.levels[l+1].live), " blocks")
    end
    return nothing
end
stream_new_levels!()
CADENCE = parse(Float64, get(CFGENV, "GAS_CADENCE", "0.3"))      # S4 R3 (GAS_EVOLVE=2): output / stop-check interval = CADENCE x the TRUE t_ff of the densest gas cell (not a stability limit)
TFF = parse(Float64, get(CFGENV, "GAS_TFF", "0")); rhomax_now = RS === nothing ? 0.0 : RS.rhomax_now
# GAS_TFFMODE = peak (default, the c9c/c9d rule: t_ff of the densest cell) | jeans (t_ff of the highest-density Jeans-UNSTABLE contour, jeans_limiter.jl; GAS_JMFAC scales M(>rho) in the test)
include(joinpath(SCRIPTDIR, "jeans_limiter.jl"))
TFFMODE = get(CFGENV, "GAS_TFFMODE", "peak"); TFFS = parse(Float64, get(CFGENV, "GAS_TFFSTABLE", "0.6")); JMFAC = parse(Float64, get(CFGENV, "GAS_JMFAC", "1")); rho_ff_now = Ref(RS === nothing ? 0.0 : RS.rho_ff); jinfo = Ref((0.0, 0.0, 0.0, 0.0)); jdiag = Ref((0.0, 0.0, 0.0))
const global_nsprev = Ref{Any}(nothing)
function dense_cells_ref(hier, gc, a)      # leaf cells above the Jeans floor: nH [cm^-3], T [K], gas mass [Msun]   (n1: only the candidate blocks are gathered on the device and copied)
    u = BA.gas_units(gc, a); z = 1 / a - 1; nHm = fh * Ωb * hlittle^2 * 1.87847e-29 / 1.6735e-24 * (1 + z)^3; Mu = Ωm * 2.775366e11 * L^3 / hlittle
    nHv = Float64[]; Tv = Float64[]; mv = Float64[]
    for l in 0:length(hier.levels)-1
        lev = hier.levels[l+1]; isempty(lev.live) && continue
        Dsc = Array(lev.Dsc); slots = dense_slots(lev, Dsc); isempty(slots) && continue
        csd = BA.to_device(be, Int32.(slots), Int32); gat(x) = x isa Array && !(csd isa Array) ? reshape(x, lev.stride, :)[:, Array(csd)] : Array(reshape(x, lev.stride, :)[:, csd])
        cm = gat(BA._cov_mask!(hier, l)); D = gat(pool(hier, lev, :D)); Ge = gat(pool(hier, lev, :Ge)); s1 = gat(pool(hier, lev, :sp1)); Gsc = Array(lev.Gsc)
        B = lev.B; ng = lev.ng; nd = lev.nd; vol = BA.level_dx(hier, l)^3; (gi0, gfr) = BA.block_geometry_exact(lev); hl = 2.0^(-l)
        for (n, s) in enumerate(slots)
            ds = Float64(Dsc[s]); gs_ = Float64(Gsc[s]); b0 = 3 * (Int(s) - 1)
            for k in 0:B-1, j in 0:B-1, i in 0:B-1
                idx = ((k + ng) * nd + (j + ng)) * nd + (i + ng) + 1; cm[idx, n] != 0x00 && continue
                ρ = Float64(D[idx, n]) * ds; ρ > JFL * fb || continue
                JCONF > 0 && !intgt(((Float64(gi0[b0+1]) + Float64(gfr[b0+1])) + (i + 0.5) * hl) / N, ((Float64(gi0[b0+2]) + Float64(gfr[b0+2])) + (j + 0.5) * hl) / N, ((Float64(gi0[b0+3]) + Float64(gfr[b0+3])) + (k + 0.5) * hl) / N) && continue      # only the uncontaminated fine region feeds the Jeans limiter
                e = Float64(Ge[idx, n]) * gs_ / ρ; xe = CK.decode_log2sp(Float64, s1[idx, n]) / fh
                push!(nHv, nHm * ρ / fb); push!(Tv, BA.gas_T_of_e(gc, e * u.v^2, xe)); push!(mv, ρ * vol * Mu)
            end
        end
    end
    return nHv, Tv, mv, nHm
end
nH_now_lim(a) = rhomax_now * fh * Ωb * hlittle^2 * 1.87847e-29 / 1.6735e-24 * (1 / a)^3
function jeans_update!(hier, gc, a)
    nHv, Tv, mv, nHm = dense_cells(hier, gc, a)
    nff, Mab, MJ, Tw = jeans_unstable_contour(nHv, Tv, mv; mfac = JMFAC)
    sel = nHv .> 1e3; M3 = sum(mv[sel]); T3 = M3 > 0 ? sum(mv[sel] .* Tv[sel]) / M3 : 0.0
    isempty(nHv) || (global rhomax_now = maximum(nHv) / nHm)
    rho_ff_now[] = nff / nHm; jinfo[] = (nff, Mab, MJ, Tw); jdiag[] = (M3, T3, T3 > 0 ? be_mass_msun(1e3, T3) : 0.0)
    return nothing
end
const limstep = Ref(-1); const tdiag = zeros(7); const tsec = zeros(6)     # tsec: periodic-diag sections [budget, gas_diag, core_conc, gas_profile, dstd+vprof, other]
#     # n1: host-side diagnostic wall [limiter, periodic diag, probe, core_state]
DIAGX = parse(Int, get(CFGENV, "GAS_DIAGX", "4")); ndiagp = Ref(0)
LIMNH = parse(Float64, get(CFGENV, "GAS_LIMNH", "0")); LIMEV = parse(Int, get(CFGENV, "GAS_LIMEV", "1")); DIAGN = parse(Int, get(CFGENV, "GAS_DIAGN", "10")); PROBEN = parse(Int, get(CFGENV, "GAS_PROBEN", "5"))
NHSTOP = parse(Float64, get(CFGENV, "GAS_NHSTOP", "1e6")); LJSTOP = parse(Float64, get(CFGENV, "GAS_LJSTOP", "0")); stopnow = false; nH_now = 0.0
JCAPSTOP = get(CFGENV, "GAS_JCAPSTOP", "1") == "1"; JCAPHIT = false      # GAS_JCAPSTOP (default 1): stop + checkpoint (ckpt_jcap.jls; GAS_JCAPCKPT=0 skips the file) when the cap level violates the Jeans criterion
"Device memory at a failure: pool before / after a full GC (live data), peak, blocks per level, and the memory report by level."
function fail_memory()
    GBE === :cuda || return nothing
    try
        u0 = CUDA.used_memory(); pk = gpeak(); GC.gc(true); GC.gc(true); CUDA.synchronize()
        say(@sprintf("MEMFAIL: pool used %.2f GiB, after GC %.2f GiB; at most used %.2f, reserved %.2f GiB; blocks per level %s", u0 / 2^30, CUDA.used_memory() / 2^30, pk[1], pk[2], join((length(l.live) for l in hier.levels), "/")))
        BA.live_memory_report(hier, hz; step, z = 1 / a - 1, pool = (CUDA.used_memory(), CUDA.cached_memory())); flush(stdout)
        let g = BA.PFCACHE, n = 0; seen = IdDict{Any,Bool}(); for v in values(g); n += BA._mr_bytes(v, seen)[2]; end; say(@sprintf("MEMFAIL: parent-first cache PFCACHE %.2f GiB (phi0 + rings of the resident levels; may overlap the level pools)", n / 2^30)); end
    catch e_; say("MEMFAIL failed: ", sprint(showerror, e_)); end
    return nothing
end
function fail_save(err); (@isdefined(snap_flush)) && snap_flush(); say("FAILED at step $step a=$a: ", sprint(showerror, err)); fail_memory(); get(CFGENV, "GAS_MEMAUDIT", "0") != "0" && try; let io = IOBuffer(); BA.memory_report(hier; io); for l in split(String(take!(io)), '\n'); isempty(l) || say("   MEM(fail) ", l); end; end; let io = IOBuffer(); BA.memaudit_all("hz" => hz, "gs" => gs; io, top = 70, mods = (BA, CK)); for l in split(String(take!(io)), '\n'); isempty(l) || say("   AUDIT(fail) ", l); end; end; catch e2; say("audit failed: ", e2); end; end
# ---- snapshots / checkpoints (GAS_SNAPNH = comma list of n_H,max thresholds [cm^-3]; GAS_CKPT_MIN = wall minutes between checkpoints, 0 = off; GAS_SNAPR = half-width [box] of the leaf-cell dump) ----
SNAPNH = [parse(Float64, s) for s in split(get(CFGENV, "GAS_SNAPNH", ""), ","; keepempty = false)]; snapdone = falses(length(SNAPNH)); RS !== nothing && length(RS.snapdone) == length(SNAPNH) && (snapdone .= RS.snapdone)
CKPT_MIN = parse(Float64, get(CFGENV, "GAS_CKPT_MIN", "0")); SNAPR = parse(Float64, get(CFGENV, "GAS_SNAPR", "0.01")); tlastck = Ref(time()); CKPT_STEP = parse(Int, get(CFGENV, "GAS_CKPT_STEP", "-1"))
function write_snapshot_ref(tag; fn_override = nothing)
    # compact per-level dump: all LEAF cells within SNAPR (box units) of the densest cell: cell centre (box), dx (box), n_H, T, x_H2, x_HD, v (code, peculiar+stream), + DM particles + core_state
    z = 1 / a - 1; u = BA.gas_units(gc, a); nHm = fh * Ωb * hlittle^2 * 1.87847e-29 / 1.6735e-24 * (1 + z)^3; best = (ρ = 0.0, c = (0.5, 0.5, 0.5)); bestout = (ρ = 0.0, c = (0.5, 0.5, 0.5))
    cells = Any[]
    for pass in 1:2
        c0 = best.c
        for l in 0:length(hier.levels)-1
            lev = hier.levels[l+1]; isempty(lev.live) && continue
            cm = Array(BA._cov_mask!(hier, l)); D = BA.hostpool(hier, lev, :D); S = (BA.hostpool(hier, lev, :S1), BA.hostpool(hier, lev, :S2), BA.hostpool(hier, lev, :S3)); Ge = BA.hostpool(hier, lev, :Ge); Dsc = Array(lev.Dsc); Gsc = Array(lev.Gsc); Ssc = Array(lev.Ssc)
            s1 = BA.hostpool(hier, lev, :sp1); s2 = BA.hostpool(hier, lev, :sp2); s3 = NSP >= 3 ? BA.hostpool(hier, lev, :sp3) : s2; (gi0, gfr) = BA.block_geometry_exact(lev)
            hl = 2.0^(-l); B = lev.B; ng = lev.ng; nd = lev.nd; dx = BA.level_dx(hier, l)
            X = Float64[]; Y = Float64[]; Z = Float64[]; R = Float32[]; Tv = Float32[]; H2 = Float32[]; HD = Float32[]; V1 = Float32[]; V2 = Float32[]; V3 = Float32[]
            for sl in Array(lev.live)
                b0 = (3 * (Int(sl) - 1)); xb = (Float64(gi0[b0+1]) + Float64(gfr[b0+1])); yb = (Float64(gi0[b0+2]) + Float64(gfr[b0+2])); zb = (Float64(gi0[b0+3]) + Float64(gfr[b0+3]))
                pass == 2 && (abs((xb + B * hl / 2) / N - c0[1]) > SNAPR + B * hl / N || abs((yb + B * hl / 2) / N - c0[2]) > SNAPR + B * hl / N || abs((zb + B * hl / 2) / N - c0[3]) > SNAPR + B * hl / N) && continue
                base = (Int(sl) - 1) * lev.stride; ds = Float64(Dsc[sl]); gs_ = Float64(Gsc[sl]); ss_ = Float64(Ssc[sl])
                for k in 0:B-1, j in 0:B-1, i in 0:B-1
                    idx = base + ((k + ng) * nd + (j + ng)) * nd + (i + ng) + 1; cm[idx] != 0x00 && continue
                    x = (xb + (i + 0.5) * hl) / N; y = (yb + (j + 0.5) * hl) / N; zc = (zb + (k + 0.5) * hl) / N
                    ρ = Float64(D[idx]) * ds
                    pass == 2 && (abs(x - c0[1]) > SNAPR || abs(y - c0[2]) > SNAPR || abs(zc - c0[3]) > SNAPR) && continue
                    if pass == 1
                        ρ / fb > best.ρ && intgt(x, y, zc) && (best = (ρ = ρ / fb, c = (x, y, zc)))      # densest cell INSIDE the tier-0 region
                        ρ / fb > bestout.ρ && !intgt(x, y, zc) && (bestout = (ρ = ρ / fb, c = (x, y, zc)))
                        continue
                    end
                    e = Float64(Ge[idx]) * gs_ / ρ; xe = CK.decode_log2sp(Float64, s1[idx]) / fh
                    push!(X, x); push!(Y, y); push!(Z, zc); push!(R, Float32(ρ / fb)); push!(Tv, Float32(BA.gas_T_of_e(gc, e * u.v^2, xe)))
                    push!(H2, Float32(CK.decode_log2sp(Float64, s2[idx]))); push!(HD, Float32(CK.decode_log2sp(Float64, s3[idx])))
                    push!(V1, Float32(S[1][idx] / D[idx] * ss_ / ds)); push!(V2, Float32(S[2][idx] / D[idx] * ss_ / ds)); push!(V3, Float32(S[3][idx] / D[idx] * ss_ / ds))
                end
            end
            pass == 2 && !isempty(X) && push!(cells, (; l, dx, X, Y, Z, rho = R, T = Tv, xH2 = H2, xHD = HD, vx = V1, vy = V2, vz = V3))
        end
        pass == 1 && say(@sprintf("SNAPSHOT %s: densest cell IN tier-0 region at (%.8f %.8f %.8f) rho/mean %.4e; densest OUTSIDE: (%.5f %.5f %.5f) rho/mean %.3e", tag, best.c..., best.ρ, bestout.c..., bestout.ρ))
    end
    P = hz.parts; stc = core_state(hz); up = BA._upos(hz)
    d = (; tag, step, a, z, nHm, nHmax = nHm * best.ρ, cpeak = best.c, rhomax = best.ρ, contam = (; nH = nHm * bestout.ρ, c = bestout.c), region = jreg[], fb, fc, L, N, RL, Omega_m = Ωm, h = hlittle, vbc_kms = Tuple(SPEC.vbc), vbc_now = norm(BA.gas_kms(gc, a, BA.gas_code_velocity(gc, a, vbc_fun(a)))), core = stc, cells,
          px = Float32.(up[1]), py = Float32.(up[2]), pz = Float32.(up[3]), cx0 = Float64.(up[1][1:1]), V = Float32.(Vp), gas_units = (v = u.v,), SNAPR)
    fn = fn_override === nothing ? joinpath(out, "snap_$(tag).jls") : fn_override; Serialization.serialize(fn * ".tmp", d); mv(fn * ".tmp", fn; force = true)
    say(@sprintf("SNAPSHOT %s written %s: %d levels, %d leaf cells, %.1f MB", tag, fn, length(cells), sum(length(c.X) for c in cells; init = 0), filesize(fn) / 1e6))
end
# ---- device-compacted snapshot + background file write (GAS_SNAPOLD=1: the old host loops; GAS_SNAPCHECK=1: write both, compare the files byte for byte) ----
# Same cells in the same order and the same host formulas on the selected cells => the file is byte-identical to write_snapshot_ref's.  Pass 1 (densest cell inside / outside the target region) is a
# device first-maximum per level (BA.leaf_cell_densest); pass 2 selects the leaf cells in the SNAPR box on the device (BA.leaf_cells_in_box, widened bound) and gathers only those; the exact host
# box test + per-cell arithmetic run on the gathered cells.  The data tuple is self-contained (copies), so Serialization runs on a background task while the run continues.
const SNAP_TASKS = Task[]
function snap_flush(); for t in SNAP_TASKS; try; wait(t); catch err; say("SNAPSHOT writer failed: ", sprint(showerror, err)); end; end; empty!(SNAP_TASKS); nothing; end
function _gather(f, idx_d); length(idx_d) == 0 ? eltype(f)[] : (f isa Array && !(idx_d isa Array) ? vec(f)[Array(idx_d)] : Array(vec(f)[idx_d])); end
# per-cell host arithmetic of the snapshot, threaded (cells independent => the same values as the sequential loop; the formulas are the old loop's)
function _snap_cells_k!(R, Tv, H2, HD, V1, V2, V3, keep, slot, Dv, S1v, S2v, S3v, Gev, s1, s2, s3, Dsc, Gsc, Ssc, fhh, fbb, uv, gc)
    Threads.@threads :static for n in eachindex(keep)
        @inbounds begin
            q = keep[n]; sl = slot[q]; ds = Float64(Dsc[sl]); gs_ = Float64(Gsc[sl]); ss_ = Float64(Ssc[sl]); ρ = Float64(Dv[q]) * ds
            e = Float64(Gev[q]) * gs_ / ρ; xe = CK.decode_log2sp(Float64, s1[q]) / fhh
            R[n] = Float32(ρ / fbb); Tv[n] = Float32(BA.gas_T_of_e(gc, e * uv^2, xe))
            H2[n] = Float32(CK.decode_log2sp(Float64, s2[q])); HD[n] = Float32(CK.decode_log2sp(Float64, s3[q]))
            V1[n] = Float32(S1v[q] / Dv[q] * ss_ / ds); V2[n] = Float32(S2v[q] / Dv[q] * ss_ / ds); V3[n] = Float32(S3v[q] / Dv[q] * ss_ / ds)
        end
    end
end
function write_snapshot(tag)
    get(CFGENV, "GAS_SNAPOLD", "0") == "1" && return write_snapshot_ref(tag)
    t0 = time(); z = 1 / a - 1; u = BA.gas_units(gc, a); nHm = fh * Ωb * hlittle^2 * 1.87847e-29 / 1.6735e-24 * (1 + z)^3; best = (ρ = 0.0, c = (0.5, 0.5, 0.5)); bestout = (ρ = 0.0, c = (0.5, 0.5, 0.5))
    cs, r2s = _intgt_params()
    for l in 0:length(hier.levels)-1
        lev = hier.levels[l+1]; isempty(lev.live) && continue
        (gi0, gfr) = BA.block_geometry_exact(lev); Dsc = Array(lev.Dsc); hl = 2.0^(-l)
        for ins in (true, false)
            r = BA.leaf_cell_densest(hier, l, N, cs, r2s, ins); r === nothing && continue
            ρ = r.rho; ρ / fb > (ins ? best.ρ : bestout.ρ) || continue
            b0 = 3 * (r.slot - 1)
            c = (((Float64(gi0[b0+1]) + Float64(gfr[b0+1])) + (r.i + 0.5) * hl) / N, ((Float64(gi0[b0+2]) + Float64(gfr[b0+2])) + (r.j + 0.5) * hl) / N, ((Float64(gi0[b0+3]) + Float64(gfr[b0+3])) + (r.k + 0.5) * hl) / N)
            ins ? (best = (ρ = ρ / fb, c = c)) : (bestout = (ρ = ρ / fb, c = c))
        end
    end
    say(@sprintf("SNAPSHOT %s: densest cell IN tier-0 region at (%.8f %.8f %.8f) rho/mean %.4e; densest OUTSIDE: (%.5f %.5f %.5f) rho/mean %.3e", tag, best.c..., best.ρ, bestout.c..., bestout.ρ))
    t1 = time(); c0 = best.c; cells = Any[]; tpass1 = t1 - t0
    for l in 0:length(hier.levels)-1
        lev = hier.levels[l+1]; isempty(lev.live) && continue
        sel = BA.leaf_cells_in_box(hier, l, c0, SNAPR, N); isempty(sel.idx) && continue
        id = BA.to_device(lev.be, Int32.(sel.idx), Int32)
        Dv = _gather(pool(hier, lev, :D), id); S1v = _gather(pool(hier, lev, :S1), id); S2v = _gather(pool(hier, lev, :S2), id); S3v = _gather(pool(hier, lev, :S3), id); Gev = _gather(pool(hier, lev, :Ge), id)
        s1 = _gather(pool(hier, lev, :sp1), id); s2 = _gather(pool(hier, lev, :sp2), id); s3 = NSP >= 3 ? _gather(pool(hier, lev, :sp3), id) : s2
        Dsc = Array(lev.Dsc); Gsc = Array(lev.Gsc); Ssc = Array(lev.Ssc); (gi0, gfr) = BA.block_geometry_exact(lev); hl = 2.0^(-l); dx = BA.level_dx(hier, l)
        keep = Int[]; X = Float64[]; Y = Float64[]; Z = Float64[]
        for q in eachindex(sel.idx)               # exact host box test (cheap, sequential: same order)
            sl = sel.slot[q]; i = sel.i[q]; j = sel.j[q]; k = sel.k[q]; b0 = 3 * (sl - 1)
            xb = (Float64(gi0[b0+1]) + Float64(gfr[b0+1])); yb = (Float64(gi0[b0+2]) + Float64(gfr[b0+2])); zb = (Float64(gi0[b0+3]) + Float64(gfr[b0+3]))
            x = (xb + (i + 0.5) * hl) / N; y = (yb + (j + 0.5) * hl) / N; zc = (zb + (k + 0.5) * hl) / N
            (abs(x - c0[1]) > SNAPR || abs(y - c0[2]) > SNAPR || abs(zc - c0[3]) > SNAPR) && continue
            push!(keep, q); push!(X, x); push!(Y, y); push!(Z, zc)
        end
        nk = length(keep); R = Vector{Float32}(undef, nk); Tv = similar(R); H2 = similar(R); HD = similar(R); V1 = similar(R); V2 = similar(R); V3 = similar(R)
        _snap_cells_k!(R, Tv, H2, HD, V1, V2, V3, keep, sel.slot, Dv, S1v, S2v, S3v, Gev, s1, s2, s3, Dsc, Gsc, Ssc, fh, fb, u.v, gc)
        isempty(X) || push!(cells, (; l, dx, X, Y, Z, rho = R, T = Tv, xH2 = H2, xHD = HD, vx = V1, vy = V2, vz = V3))
    end
    P = hz.parts; stc = core_state(hz); up = BA._upos(hz)
    d = (; tag, step, a, z, nHm, nHmax = nHm * best.ρ, cpeak = best.c, rhomax = best.ρ, contam = (; nH = nHm * bestout.ρ, c = bestout.c), region = jreg[], fb, fc, L, N, RL, Omega_m = Ωm, h = hlittle, vbc_kms = Tuple(SPEC.vbc), vbc_now = norm(BA.gas_kms(gc, a, BA.gas_code_velocity(gc, a, vbc_fun(a)))), core = stc, cells,
          px = Float32.(up[1]), py = Float32.(up[2]), pz = Float32.(up[3]), cx0 = Float64.(up[1][1:1]), V = Float32.(Vp), gas_units = (v = u.v,), SNAPR)
    fn = joinpath(out, "snap_$(tag).jls"); tgather = time() - t0
    check = get(CFGENV, "GAS_SNAPCHECK", "0") == "1"
    ncell = sum(length(c.X) for c in cells; init = 0); nlev = length(cells)
    function writer()
        tw = time(); Serialization.serialize(fn * ".tmp", d); mv(fn * ".tmp", fn; force = true)
        say(@sprintf("SNAPSHOT %s written %s: %d levels, %d leaf cells, %.1f MB (gather %.2f s on the critical path [pass 1 %.2f s], write %.1f s in background)", tag, fn, nlev, ncell, filesize(fn) / 1e6, tgather, tpass1, time() - tw))
    end
    if check
        writer(); fr = joinpath(out, "snapref_$(tag).jls"); tref = @elapsed write_snapshot_ref(tag; fn_override = fr)
        same = success(`cmp -s $fn $fr`)
        say(@sprintf("SNAPCHECK %s: old writer %.1f s (all on the critical path) vs new gather %.2f s; ", tag, tref, tgather), "new == old byte for byte: ", same, " (", filesize(fn), " vs ", filesize(fr), " bytes)"); same && rm(fr; force = true)
    else
        filter!(!istaskdone, SNAP_TASKS); push!(SNAP_TASKS, Threads.@spawn(writer()))
    end
    return nothing
end
const SNAP_ZS = parse.(Float64, filter(!isempty, split(get(CFGENV, "GAS_SNAPZ", ""), ","))); const SNAP_ZDONE = Float64[]
const CKPT_ZS = parse.(Float64, filter(!isempty, split(get(CFGENV, "GAS_CKPT_Z", ""), ","))); const CKPT_ZDONE = Float64[]
function write_ckpt(name = "ckpt.jls")
    fn = joinpath(out, name); up = BA._upos(hz); vv = BA._hz_vel_host(hz)
    isfile(fn) && mv(fn, fn * ".prev"; force = true)      # keep the previous checkpoint until the new one is complete (save_checkpoint writes tmp + rename)
    BA.save_checkpoint(fn, hier; extra = (; a, step, z = 1 / a - 1, upos = up, vel = vv, V = Vp, gas_a = gs.a, rs = BA.gas_restart_state(gs), rgtrig = BA.regrid_trigger_snapshot(gs), rgmisc = BA.regrid_misc_snapshot(gs), hf = (on = hf_on[], lna0 = hf_lna0[], cum = hf_cum[]), st, rhomax_now, rho_ff = rho_ff_now[], bud0, M0, dstd0 = isdefined(@__MODULE__, :dstd0) ? dstd0 : NaN, snapdone = copy(snapdone), region = jreg[]))
    say(@sprintf("CHECKPOINT step %d z=%.4f -> %s (%.1f MB)", step, 1 / a - 1, fn, filesize(fn) / 1e6)); tlastck[] = time()
end
PSOPT !== nothing && BA.park_fine_idx!(hz)      # (idempotent: also after a restart)
# M15: GAS_CKPT_AFTER_REGRID=N: write ckpt_postregrid<k>_s<step>.jls right after each of the first N regrids (complete cascade, before the step's kicks).  The 3.4 M-block NREFP=8 state costs ~2 h to build: later tests restart from it.
let nck = parse(Int, get(CFGENV, "GAS_CKPT_AFTER_REGRID", "0")), done = Ref(0)
    nck > 0 && (BA.RG_DONE_HOOK[] = () -> if done[] < nck
        done[] += 1; tg1 = time(); GC.gc(true); say(@sprintf("POSTREGRID pre-checkpoint full GC %.1f s", time() - tg1)); tck0 = time(); write_ckpt(@sprintf("ckpt_postregrid%d_s%d.jls", done[], step)); global TCK += time() - tck0
        say(@sprintf("POSTREGRID checkpoint %d written in %.0f s", done[], time() - tck0)); tg0 = time(); GC.gc(true); say(@sprintf("POSTREGRID full GC %.1f s", time() - tg0))
    end)
end
# M21 S1+S2: GAS_EVOLVE=1: variable per-level hydro steps (dt_need from CFL) and the per-level-step rebuild of the finer levels (BA.evolve_rebuild!).  Gravity and the DM particles stay on the root step
# (S3), so the DM-driven levels (<= particle depth + 1) keep their root-regrid topology; the root level's own rebuild is the driver's root regrid (gaszoom_step!).  The streamed levels need BAM_STREAM_SEG=1.
const EV_NSTEP0 = Ref(Int64[])
const EV_POL = Ref{Any}(nothing)
const EV_ALLOC = Dict{Int,Vector{Float64}}()
EVOLVE_MODE != "0" && get(CFGENV, "GAS_SUBREGRID", "0") == "1" && error("GAS_EVOLVE=$EVOLVE_MODE and GAS_SUBREGRID=1 are mutually exclusive")
EVOLVE_STEP && (BA.reset_evolve_regrid_stats!(); EV_NSTEP0[] = copy(hier.nstep); println("EVOLVE: EvolveLevel root step ON (S3b: per-level steps, rebuilds, gravity and DM working set)"))      # (the step installs its own EVOLVE state and rebuild)
if EVOLVE_MODE == "1"
    BA.reset_evolve_regrid_stats!(); EV_NSTEP0[] = copy(hier.nstep)
    BA.set_evolve!(hier; regrid = (h_, l_, th_) -> begin
        l_ == 0 && return false
        a_ = gs.a; BA.set_jeans_efix!(gs.gc, a_, h_.gamma)
        jc_ = hz.policy.jeans_ncells > 0 ? 8π^2 * h_.gamma * (h_.gamma - 1) / (3 * hz.spec.Ωm * a_) : 0.0
        # M21 S2b: the rebuild uses the SAME build margin policy as the root regrid (`_do_regrid!`: _scaled_policy(hz.policy, trig.build_margin)); built once per change of the margin or of hz.policy, because
        # the memo key of evolve_rebuild! contains objectid(pol)
        tr_ = BA.regrid_trigger(gs); mg_ = tr_ === nothing ? 0.0 : Float64(tr_.build_margin); ep_ = EV_POL[]
        (ep_ !== nothing && ep_.base === hz.policy && ep_.m == mg_) || (EV_POL[] = ep_ = (; base = hz.policy, m = mg_, pol = mg_ == 0 ? hz.policy : BA._scaled_policy(hz.policy, mg_)))
        g0_ = Base.gc_num(); c0_ = copy(CUDA.alloc_stats); t0_ = time()
        ch_ = BA.evolve_rebuild!(h_, l_, ep_.pol; jeans_coef = jc_, th = th_)
        gd_ = Base.GC_Diff(Base.gc_num(), g0_); c1_ = copy(CUDA.alloc_stats); v_ = get!(() -> zeros(8), EV_ALLOC, l_)      # M21 S2b: [calls, host bytes, device bytes, device allocs, GC s, collections, full collections, wall s]
        v_[1] += 1; v_[2] += gd_.allocd; v_[3] += c1_.alloc_bytes - c0_.alloc_bytes; v_[4] += c1_.alloc_count - c0_.alloc_count; v_[5] += gd_.total_time / 1e9; v_[6] += gd_.pause; v_[7] += gd_.full_sweep; v_[8] += time() - t0_
        ch_
    end)
    println("EVOLVE: variable per-level steps + per-level-step rebuild ON (M21 S1/S2)")
end
function evolve_report(step_, dt_)
    st = BA.EVOLVE_RGSTAT; ns = copy(hier.nstep); d = ns .- (isempty(EV_NSTEP0[]) ? zeros(Int64, length(ns)) : [i <= length(EV_NSTEP0[]) ? EV_NSTEP0[][i] : 0 for i in eachindex(ns)])
    EV_NSTEP0[] = ns
    tot = sum((v[5] for v in values(st)); init = 0.0)
    say(@sprintf("EVOLVE step %d: wall %.2f s, rebuild total %.2f s (%.1f %%), level steps %s", step_, dt_, tot, 100 * tot / max(dt_, 1e-9), join(d, ",")))
    for l in sort!(collect(keys(st))); v = st[l]
        say(@sprintf("EVOLVE   rebuild at level-%d steps: calls %d (skipped by the memo %d, changed blocks in %d) +%d -%d blocks, %.2f s, deferred wants %d", l, v[1], v[7], v[2], v[3], v[4], v[5], v[6]))
    end
    for lc in sort!(collect(keys(BA.EVOLVE_CHG_LEVEL))); v = BA.EVOLVE_CHG_LEVEL[lc]
        (v[1] > 0 || v[2] > 0 || v[3] > 0) && say(@sprintf("EVOLVE   blocks of level %d (all rebuilds of the step): +%d -%d, wants deferred %d", lc, v[1], v[2], v[3]))
    end
    for l in sort!(collect(keys(EV_ALLOC))); v = EV_ALLOC[l]
        say(@sprintf("EVOLVE   alloc in evolve_rebuild! of level-%d steps: %d calls, host %.2f GiB, device %.2f GiB (%d allocations), Julia GC %.2f s (%d collections, %d full), wall %.2f s", l, v[1], v[2] / 2^30, v[3] / 2^30, v[4], v[5], v[6], v[7], v[8]))
    end
    isempty(BA.GCSITES) || say("EVOLVE   explicit collections by call site (all regrids of the step): " * join(("$k: $(Int(v[1])) x, $(round(v[2]; digits = 2)) s" for (k, v) in sort!(collect(BA.GCSITES); by = first)), " | "))
    if EVOLVE_STEP      # D7: the MG solves of this root step (the step clears the record at its start)
        R = BA.MGREC; ks = sort!(collect(keys(R)))
        say(@sprintf("EVOLVE   MG: %d solves, %d stopped at the cycle cap above the tolerance; per level solves/capped/worst relative residual: ", Int(sum((R[l][1] for l in ks); init = 0.0)), Int(sum((R[l][2] for l in ks); init = 0.0))),
            join((@sprintf("L%d:%d/%d/%.1e", l, Int(R[l][1]), Int(R[l][2]), R[l][5]) for l in ks), " "))
    end
    empty!(EV_ALLOC); BA.reset_gc_sites!()
    BA.reset_evolve_regrid_stats!()
end
get(CFGENV, "GAS_RGMODE", "every") == "adaptive" && (BA.set_adaptive_regrid!(gs; margin = parse(Float64, get(CFGENV, "GAS_RGMARGIN", "0.05")), build_margin = parse(Float64, get(CFGENV, "GAS_RGBUILD", "0.25")), growth = parse(Float64, get(CFGENV, "GAS_RGGROWTH", "2.0")), maxint = parse(Int, get(CFGENV, "GAS_RGMAXINT", "16")), verify = get(CFGENV, "GAS_RGVERIFY", "0") == "1", fullevery = parse(Int, get(CFGENV, "GAS_RGFULL", "1")), backoff = get(CFGENV, "GAS_RGBACKOFF", "1") == "1"); say("adaptive regrid trigger ON: ", BA.regrid_trigger(gs)))
RS !== nothing && hasproperty(RS, :rgtrig) && BA.regrid_trigger_apply!(gs, RS.rgtrig) && say("RESTART: regrid trigger state restored")
RS !== nothing && hasproperty(RS, :rgmisc) && BA.regrid_misc_apply!(gs, RS.rgmisc) && say("RESTART: level birth registry and regrid streak restored")
function rg_report(); tr = BA.regrid_trigger(gs); tr === nothing ? "regrid: fixed cadence" : @sprintf("regrid trigger: %d checks (%.1f s), %d regrids, reasons %s", tr.nchk, tr.tchk, tr.nreg, tr.reasons); end
# ── M20 per-substep refinement (GAS_SUBREGRID=1) ─────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────
const SUBDIAG = SUBREGRID && get(CFGENV, "GAS_SUBDIAG", "1") == "1"
const SUBNS = Ref{Any}(nothing); const SUBFRONT = Ref(SUBCYC_LMIN); const SUBDT = Ref(0.0); const SUBVIOL = Ref(0); const SUBEVAL = Ref(0); const SUBWARN = Ref(false)
const SUBD = Dict{Int,Vector{Float64}}()            # per level, this root step: [evaluations, evaluations with a violation, violating cells, min lamJ(T_J)/dx]
const SUBPOL = Ref{Any}(nothing); const SUBJC = Ref(0.0)
SUBREGRID && (iosub = open(joinpath(out, "subregrid.csv"), "a"); println(iosub, "step,z,wall_step,wall_nodiag,grow_calls,grow_s,grow_s_per_call,grow_hits,grow_blocks,diag_s,diag_evals,viol_evals,viol_cells,min_lamJ_dx,min_lamJ_L,front,lmin_grow,Lfinest,nblocks,gpu_used_GiB,pool_used_GiB"))
function subregrid_pre!(a_)
    tr = BA.regrid_trigger(gs); mg = tr === nothing ? 0.0 : tr.build_margin
    BA.set_jeans_efix!(gs.gc, a_, hier.gamma)
    jc = hz.policy.jeans_ncells > 0 ? 8π^2 * hier.gamma * (hier.gamma - 1) / (3 * hz.spec.Ωm * a_) : 0.0
    SUBPOL[] = hz.policy; SUBJC[] = jc
    pol_g = mg == 0 ? hz.policy : BA._scaled_policy(hz.policy, mg)
    if SUBNS[] !== nothing                                 # measured front: first level with more substeps than the root level in the previous root step
        ns = hier.nstep; pv = SUBNS[]; d = [ns[i] - (i <= length(pv) ? pv[i] : 0) for i in eachindex(ns)]
        fr = findfirst(l -> l >= 2 && d[l] > d[1], eachindex(d))
        fr !== nothing && (SUBFRONT[] = fr - 1)
    end
    BA.set_subcycle_lmin!(min(SUBCYC_LMIN, SUBFRONT[]))
    lstr = findlast(l -> BA._isstreamed(hier.levels[l + 1]), 0:length(hier.levels) - 1)          # growth starts above the deepest streamed level (a streamed level cannot grow its child)
    lmin = max(SUBFRONT[], lstr === nothing ? 0 : lstr)                                           # (lstr is a Julia index = level + 1: the first level above the streamed one)
    (lmin > SUBFRONT[] && !SUBWARN[]) && (SUBWARN[] = true; say("SUBREGRID WARNING: streamed level L$(lstr - 1) is at or above the subcycling front L$(SUBFRONT[]); per-substep growth starts at L$lmin"))
    BA.GROWREGRID[] = (pol = pol_g, jc = jc, ef = 0.0, lmin = lmin)
    SUBDIAG && (BA.GROWDIAG[] = (h, l) -> begin
        t0 = time()
        nv, lam, ne = BA.jeans_leaf_stats(h, l, SUBPOL[]; jeans_coef = SUBJC[])
        if ne > 0
            r = get!(() -> [0.0, 0.0, 0.0, Inf], SUBD, l); r[1] += 1; nv > 0 && (r[2] += 1; r[3] += nv); r[4] = min(r[4], lam)
        end
        SUBDT[] += time() - t0
        return nothing
    end)
    return lmin
end
function subregrid_post!(step_, z_, dt_, Lf_, nbl_)
    gst = BA.GROWSTATS; nc = gst[:calls]; gsec = gst[:sec]
    ev = sum((r[1] for r in values(SUBD)); init = 0.0); ve = sum((r[2] for r in values(SUBD)); init = 0.0); vc = sum((r[3] for r in values(SUBD)); init = 0.0)
    ml, mlL = Inf, -1; for (l, r) in SUBD; r[4] < ml && (ml = r[4]; mlL = l); end
    SUBVIOL[] += Int(vc); SUBEVAL[] += Int(ev)
    println(iosub, join((step_, @sprintf("%.5f", z_), @sprintf("%.3f", dt_), @sprintf("%.3f", dt_ - SUBDT[]), Int(nc), @sprintf("%.3f", gsec), @sprintf("%.4f", nc > 0 ? gsec / nc : 0.0), Int(gst[:hits]), Int(gst[:blocks]), @sprintf("%.3f", SUBDT[]), Int(ev), Int(ve), Int(vc), @sprintf("%.3f", ml), mlL, SUBFRONT[], (BA.GROWREGRID[] === nothing ? -1 : BA.GROWREGRID[].lmin), Lf_, nbl_, @sprintf("%.2f", gmem()), @sprintf("%.2f", CUDA.used_memory() / 2^30)), ",")); flush(iosub)
    say(@sprintf("   SUBREGRID step %d: grow calls %d (%d with new blocks, +%d blocks) %.2f s = %.3f s/call = %.1f %% of the %.1f s step | diag %.2f s: %d substep evals, %d with lamJ/dx < %g (%d cells), min lamJ/dx %.2f (L%d) | per-level +blocks %s | front L%d, device %.2f GiB",
        step_, nc, gst[:hits], gst[:blocks], gsec, nc > 0 ? gsec / nc : 0.0, 100 * gsec / max(dt_, 1e-9), dt_, SUBDT[], ev, ve, NJ, vc, ml, mlL, join(("L$(l):+$(Int(v[3]))" for (l, v) in sort!(collect(BA.GROWSTATS_L)) if v[3] > 0), " "), SUBFRONT[], gmem()))
    BA.reset_growstats!(); empty!(SUBD); SUBDT[] = 0.0; SUBNS[] = copy(hier.nstep)
    return nothing
end
get(CFGENV, "GAS_DIAGCHECK", "0") == "1" && (diag_check(hier, hz, gc, a, st); say("DIAGCHECK done"); exit(0))
get(CFGENV, "GAS_STEPHASH", "0") in ("1", "2") && stephash("step0")
get(CFGENV, "GAS_STEPHASH", "0") == "3" && stephash3("step0"; light = true)
try
    while a < amax * (1 - 1e-12) && (maxsteps == 0 || step < maxsteps) && time() - T00 < MAXWALL && !stopnow && !(isfile(STOPFILE) && (say("STOPFILE ", STOPFILE, " found: stopping with a checkpoint"); global WALLSTOP = true; true))
        tpre0 = time(); tlim0 = tdiag[1]; refresh_region!(); (rr_ = refresh_nrefp!(a)) !== nothing && (step <= 2 || step % 20 == 0) && say(@sprintf("   NREFP region: centre (%.6f %.6f %.6f) R = %.1f pc proper (%.4e box), ramp %.0f %%", rr_.c..., rr_.Rpc, rr_.Rbox, 100 * NREFP_BUF));  HOSTPROF && say(@sprintf("   HOSTPROF refresh_region! %.2f s", time() - tpre0))
        dl = dlna_dm(a, st)
        RS2 = nothing
        if EVOLVE_STEP      # S4 R3 (GAS_EVOLVE=2): dt_root = min(level-0 CFL, 0.3 dx0/vmax, level-0 dt_need, DMAX, cadence); no DMIN, no 1e-6 floor, the old 0.44 limiters are not used
            hz.acc_valid || BA.hybrid_compute_accel!(hz, a)                                    # root phi at a: the final solve of the previous step when valid, else one force evaluation
            global rhomax_now = maximum(r.ρmax for r in gas_diag(hier, gc, a)[2])             # refreshed EVERY step; relative to the BARYON mean
            RS2 = BA.root_step_limits(gs; dlna_max = DMAX, cadence = CADENCE, ff_coef = BA.rootstep_ff_coef(Ωm, Ωb), rhomax_b = rhomax_now)
            dl = DMAX
        elseif TFF > 0 && TFFMODE == "jeans" && rhomax_now > 1e3 && (nH_now > LIMNH || step % LIMEV == 0)      # GAS_LIMNH/GAS_LIMEV: below n_H = LIMNH the (host-side, ~20 s) limiter diagnostics run only every LIMEV steps
            (tm0 = time(); jeans_update!(hier, gc, a); limstep[] = step + 1; tdiag[1] += time() - tm0)     # every step: the collapse outruns a 2-step cadence
            rho_ff_now[] > 0 && (dl = min(dl, max(TFF * 0.44 / sqrt(rho_ff_now[]), 1e-6)))      # NOTE (25 Dec 2026): 0.44 is 9 times too small for a density relative to the BARYON mean (the coefficient is (pi/2) sqrt(Om/Ob) = 3.958); kept for GAS_EVOLVE 0/1 (bitwise)
            # resolution safeguard (c9e v1: with no limit at all the refinement, one level per regrid, could not follow: lamJ/dx fell to 2.5): densest cell, relaxed fraction GAS_TFFSTABLE (0 = off)
            TFFS > 0 && (dl = min(dl, max(TFFS * 0.44 / sqrt(rhomax_now), 1e-6)))      # (0.44: 9 times too small for rho / baryon mean, see above)
        elseif TFF > 0 && rhomax_now > 1e3          # free-fall limiter (GAS_TFF = fraction of t_ff; H t_ff = 0.44 / sqrt(rho_max/mean) at Omega_m(a) ~ 1 -- 0.44 is 9 times too small for a density relative to the BARYON mean: (pi/2) sqrt(Om/Ob) = 3.958): the refinement adds one level per regrid, so the collapse must be resolved in time
            step % 2 == 0 && (global rhomax_now = maximum(r.ρmax for r in gas_diag(hier, gc, a)[2]))
            dl = min(dl, max(TFF * 0.44 / sqrt(rhomax_now), 1e-6))
        end
        gs.dlnamax = dl
        tgt0 = time(); an, _ = EVOLVE_STEP ? (RS2.a_next, RS2.dtau) : BA.gas_timestep(gs); tdiag[7] += time() - tgt0; an = min(an, amax); nzd <= length(zdiag) && (an = min(an, 1 / (1 + zdiag[nzd])))
        EVOLVE_STEP && say(@sprintf("ROOTSTEP %d a=%.8f z=%.4f: dlna %.4e dtau %.4e active %s | limits (drift): cfl %.4e part %.4e acc %.4e ff %.4e dmax %.4e cadence %.4e | rhomax/rho_b %.4e nu %.4e max|gradphi|0 %.4e rho0max %.4e", step + 1, a, 1 / a - 1, log(RS2.a_next / a), RS2.dtau, RS2.active, RS2.limits.cfl, RS2.limits.part, RS2.limits.acc, RS2.limits.ff, RS2.limits.dmax, RS2.limits.cadence, rhomax_now, RS2.nu, RS2.ga, RS2.rho0))
        if get(CFGENV, "GAS_TSMEAS", "0") == "1"
            let cz = BA.levelstep_census(gs; dt_dm = gs.gc.drift(a, a * exp(dlna_dm(a, st))), dt_cur = gs.gc.drift(a, an), dt_root_cap = gs.gc.drift(a, a * exp(DMAX)))
                say(@sprintf("TSMEAS step %d z=%.3f dt2 %.4e dt_root(Enzo) %.4e | cells/dt: 2:1 %.4e Enzo %.4e (lit %.4e) -> x%.2f ; GAS-ONLY var-ratio @root dt2: %.4e -> x%.2f n_g=%s ; particles/dt 2:1(global) %.4e Enzo %.4e -> x%.2f", step, 1 / a - 1, cz.dt2, cz.root, cz.work2, cz.worke, cz.worke_lit, cz.work2 / cz.worke, cz.work_gv, cz.work2 / cz.work_gv, join(cz.n_g, "/"), cz.pw2g, cz.pwe, cz.pw2g / cz.pwe))
                say("TSMEAS   L: nblk | smax | dt_gas/dt2 | np | dt_dm/dt2 | n_enzo | n_lit : ", join((@sprintf("L%d %d %.3g %.3g %d %.3g %d %d", l - 1, cz.nblk[l], cz.smax[l], cz.dt_g[l] / cz.dt2, cz.npl[l], cz.dt_p[l] / cz.dt2, cz.n_eq[l], cz.n_lit[l]) for l in eachindex(cz.nblk)), " ; "))
            end
        end
        if get(CFGENV, "GAS_CENSUS", "0") == "1"      # M21 S0: per-level required dt from each limit separately, then stop BEFORE the step (read-only)
            let t0c = time()
                hz.acc_valid || BA.hybrid_compute_accel!(hz, a)
                say(@sprintf("CENSUS step %d a=%.8f z=%.4f accel/phi prepared in %.1f s", step, a, 1 / a - 1, time() - t0c))
                cz = BA.evolve_census(gs; rho_mean = fb)
                droot = gs.gc.drift(a, an); dt0 = droot
                say(@sprintf("CENSUS root step: an/a-1 = %.4e (dlna %.4e), dt_root = %.6e drift units; limiter dlna: dm %.4e (DMIN %.1e DMAX %.1e) ff-limiter %.4e (rho_ff_now %.4e rhomax_now %.4e TFF %.2f TFFS %.2f) final dl %.4e", an / a - 1, log(an / a), droot, dlna_dm(a, st), DMIN, DMAX, rho_ff_now[] > 0 ? TFF * 0.44 / sqrt(rho_ff_now[]) : Inf, rho_ff_now[], rhomax_now, TFF, TFFS, dl))
                say(@sprintf("CENSUS units: nu(code accel per drift) %.4e ; vmax(particles, global) %.4e ; eta_acc %.2f eta_ff %s cfl_part %.2f ; per-level particle accel criterion NOT MEASURED", cz.ν, cz.vmax, cz.eta_acc, string(cz.eta_ff), cz.cfl_part))
                say("CENSUS L blocks strm | smax gmax rhomax | dt/dt_root: cfl acc ff(eta1) ff(eta2) cross(globalvmax) ; dlna_ff(eta1) dlna_ff(eta2)")
                for l in 0:cz.lmax
                    say(@sprintf("CENSUS L%d %d %d | %.4e %.4e %.4e | %.4e %.4e %.4e %.4e %.4e ; %.4e %.4e", l, cz.nblk[l+1], cz.strm[l+1], cz.smax[l+1], cz.gmax[l+1], cz.rmax[l+1], cz.dt_cfl[l+1] / dt0, cz.dt_acc[l+1] / dt0, cz.dt_ff[1][l+1] / dt0, cz.dt_ff[2][l+1] / dt0, cz.dt_cross[l+1] / dt0, cz.dlna_ff[1][l+1], cz.dlna_ff[2][l+1]))
                end
                say("CENSUS dt_root(drift) = ", dt0, " ; dlna floor 1e-6 -> drift ", gs.gc.drift(a, a * exp(1e-6)))
                say("CENSUS done"); flush(stdout); exit(0)
            end
        end
        tdiag[6] += time() - tpre0 - (tdiag[1] - tlim0)
        HFMON && (tm0 = time(); hf_step!(an); tdiag[5] += time() - tm0)
        (step + 1) % 4 == 0 && PSOPT !== nothing && BA.arm_core_state!(hz)      # in-pass core_state record for the core_state call after this step
        get(CFGENV, "GAS_STEPHASH", "0") != "0" && open(io_ -> println(io_, step + 1, " an ", string(reinterpret(UInt64, Float64(an)), base = 16), " a ", string(reinterpret(UInt64, Float64(a)), base = 16)), joinpath(out, "adump.txt"), "a")      # M16: exact time-step record for bitwise bisection
        SUBREGRID && subregrid_pre!(a)
        step > (RS === nothing ? 0 : RS.step) && suffix_step!()      # S4 R2: levels are moved to the host at the start of a root step (the first step after a restart uses the plan of the restore)
        ts = time(); gcn0 = Base.gc_num(); (get(CFGENV, "GAS_PROFSTEP1", "0") == "1" && length(tl) == 0 ? (Profile.init(n = 10^7, delay = 0.1); Profile.@profile step_root!(gs, an)) : step + 1 == PROFDEV ? profdev_step!(an) : step_root!(gs, an)); stream_new_levels!(); gsync(); dt = time() - ts; push!(tl, dt); SUBREGRID && subregrid_post!(step + 1, 1 / gs.a - 1, dt, maximum((l.l for l in hier.levels if !isempty(l.live)); init = 0), sum(length(l.live) for l in hier.levels)); TIMERS && let gcd = Base.GC_Diff(Base.gc_num(), gcn0); say(@sprintf("STEPTIME step %d %.3f s (gaszoom_step!) | Julia GC in step: %.2f s, %d collections (%d full), device pool used %.2f GiB cached %.2f GiB", step + 1, dt, gcd.total_time / 1e9, gcd.pause, gcd.full_sweep, CUDA.used_memory() / 2^30, CUDA.cached_memory() / 2^30)); end
        EVOLVE_MODE != "0" && evolve_report(step + 1, dt)
        GBE === :cuda && try; pk_ = gpeak(); say(@sprintf("MEMPEAK step %d: pool used at most %.2f GiB, reserved at most %.2f GiB", step + 1, pk_[1], pk_[2])); catch e_; say("MEMPEAK failed: ", sprint(showerror, e_)); end
        say(@sprintf("PSSLINK step %d: regrids with streamed levels %d, streamed child/parent links checked %d, links to a stream that was NOT the parent's live one %d (of which with host pools differing from the live stream's: %d; child levels %s)%s", step + 1, BA.PSS_RELINK[1], BA.PSS_RELINK[2], BA.PSS_RELINK[3], BA.PSS_RELINK[4], isempty(BA.PSS_STALE_LEVELS) ? "-" : join(BA.PSS_STALE_LEVELS, ","), get(CFGENV, "BAM_PSS_NORELINK", "0") == "1" ? " [BAM_PSS_NORELINK=1: stale links kept]" : "")); BA.reset_pss_relink!()
        get(CFGENV, "GAS_PROFSTEP1", "0") == "1" && length(tl) == 1 && (io_ = IOBuffer(); Profile.print(io_; format = :tree, C = false, mincount = 40, maxdepth = 60, noisefloor = 2.0, recur = :flat); open(joinpath(out, "profstep1_tree.txt"), "w") do f_; write(f_, take!(io_)); end; io_ = IOBuffer(); Profile.print(io_; format = :flat, C = false, sortedby = :count, mincount = 40); open(joinpath(out, "profstep1_flat.txt"), "w") do f_; write(f_, take!(io_)); end; say("PROFSTEP1 written (profstep1_tree.txt, profstep1_flat.txt)"))
        global a = gs.a; global step += 1
        if SPROF
            say("STREAMPROF step $step (phase timers need GAS_TIMERS=1):"); BA.stream_profile_report(hier); BA.timer_report(); BA.stream_reset_stats!(hier); BA.reset_timers!()
        end
        (m_ = parse(Int, get(CFGENV, "GAS_MEMREPORT", "1"))) > 0 && try; BA.live_memory_report_step!(hier, hz; mode = m_, step, z = 1 / a - 1, csv = joinpath(out, "memreport.csv"), pool = (CUDA.used_memory(), CUDA.cached_memory())); catch e_; say("MEMREPORT failed: ", sprint(showerror, e_)); end      # M15: live memory report once per root step (GAS_MEMREPORT=0 off, 1 summary + table every 10 steps / regrid, 2 table every step)
        get(CFGENV, "GAS_STEPHASH", "0") in ("1", "2") && stephash("step$(step)")
        get(CFGENV, "GAS_STEPHASH", "0") == "3" && stephash3("step$(step)")
        get(CFGENV, "GAS_FIELDCMP", "") != "" && try; fieldcmp(step); catch e_; say("FIELDCMP failed: ", sprint(showerror, e_, catch_backtrace())[1:min(end, 600)]); end
        if NSYSW !== nothing      # GAS_NSYS=a:b: cudaProfilerApi capture window (run under `nsys profile --capture-range=cudaProfilerApi`); diagnostics only
            step == NSYSW[1] - 1 && CUDA.Profile.start()
            step == NSYSW[2] && CUDA.Profile.stop()
        end
        if JCAPSTOP && !stopnow      # GAS_JCAPSTOP=1: the Jeans criterion (GAS_JEANS cells per lambda_J) must hold on the CAP level too; the regrid cannot refine past lmax, so stop with a restartable checkpoint
            let (nv_, lc_) = BA.cap_jeans_violations(gs, a)
                if nv_ > 0
                    say(@sprintf("STOP: JCAPSTOP: %d cap-level (L%d = lmax) cells have lamJ/dx < %.1f (Jeans criterion would refine past lmax) at step %d z=%.4f nH_max %.3e: raise GAS_NDYN and restart from the checkpoint", nv_, lc_, NJ, step, 1 / a - 1, nH_now))
                    global stopnow = true; global JCAPHIT = true
                end
            end
        end
        (tr_ = BA.regrid_trigger(gs)) !== nothing && tr_.verify && say("   RGVERIFY step $step: ", join(string.(tr_.vlog[max(1, end-1):end]), " "), " | last decision ", get(tr_.reasons, :criteria, 0), " criteria regrids so far")
        if TIMERS && length(tl) == 1; BA.reset_timers!(); global TBENCH0 = time(); global TDIAG0 = copy(tdiag); end      # GAS_TIMERS=1: phase timers (sync-accurate) from step 2 on (step 1 = JIT warm-up)
        step % 4 == 0 && (tm0 = time(); global st = core_state(hz); tgt_c[] = st.c; tdiag[4] += time() - tm0)
        if step % DIAGN == 0 || step <= 3 || step == maxsteps || (nzd <= length(zdiag) && abs(a - 1 / (1 + zdiag[nzd])) < 1e-9 * a)
            BA.free_pf_cache!(); BA.device_reclaim!(be)     # the parent-first stash is dead between steps: the diagnostics' temporaries get the memory
            get(CFGENV, "GAS_PHILOG", "0") == "1" && try      # M3b: stored-φ magnitude + frame offset per level
                for lev_ in hier.levels
                    isempty(lev_.live) && continue; arr_ = BA._isstreamed(lev_) ? get(BA._stream(lev_).host, :phi, nothing) : lev_.phi
                    (arr_ === nothing || isempty(arr_)) && continue
                    say(@sprintf("PHILOG step %d L%d: c_l = %.9g  max|phi_stored| = %.4e  (set=%s)", step, lev_.l, BA.phi_offset(lev_), Float64(maximum(abs, Array(arr_))), string(BA.phi_off_state(lev_)[2])))
                end
            catch e_; say("PHILOG failed: ", e_); end
            get(CFGENV, "GAS_STREAMLOG", "0") == "1" && !isempty(SLEV) && try      # M3b: transfer counters, host RSS, device pool
                ss_ = BA.stream_stats(hier); rss_ = parse(Int, split(only(filter(l -> startswith(l, "VmRSS"), readlines("/proc/self/status"))))[2]) / 2^20
                say(@sprintf("STREAMLOG step %d: H2D %.2f GB D2H %.2f GB passes %d | host RSS %.1f GiB | device in use %.2f GiB pool used %.2f cached %.2f GiB", step, ss_.h2d / 1e9, ss_.d2h / 1e9, ss_.passes, rss_, gmem(), CUDA.used_memory() / 2^30, CUDA.cached_memory() / 2^30))
            catch e_; say("STREAMLOG failed: ", e_); end
            tmd = time(); ndiagp[] += 1; xdiag = (ndiagp[] % DIAGX == 1 || step <= 3 || step == maxsteps)
            ts0 = time(); bud = gas_budget(hier); z = 1 / a - 1; tsec[1] += time() - ts0
            ts0 = time(); Mg, rows = gas_diag(hier, gc, a); tsec[2] += time() - ts0; rm = argmax([r.ρmax for r in rows]); Lf = maximum(r.l for r in rows)
            Tout = BA.gas_T_of_e(gc, outs.e * BA.gas_units(gc, a).v^2, BA.gas_xe(gc, outs)); vcur = BA.gas_kms(gc, a, BA.gas_code_velocity(gc, a, vbc_fun(a)))
            nanflag = !all(isfinite, (bud.M, bud.Eth, bud.Ek))
            @printf(ioc, "%d,%.8f,%.4f,%.5f,%.3f,%.1f,%d,%.4e,%.3f,%.3f,%.4e,%.4e,%.4f,%.4f,%.4e,%.3f,%.4e,%d,%.4e,%d\n", step, a, z, dl, dt, time() - T00, sum(r.nblk for r in rows), Mg / M0 - 1, Tout, T_cls(z), BA.gas_xe(gc, outs), xe_cls(z),
                    norm(vcur), norm(VBC0) * a0 / a, rows[rm].ρmax, rows[rm].T_ρmax, rows[rm].h2_ρmax, Lf, sum(r.jeans_cells for r in rows), nanflag); flush(ioc)
            for r in rows; @printf(iod, "%d,%.3f,%d,%.4f,%d,%d,%.4e,%.2f,%.4e,%.4e,%.4e,%.4e,%.2f,%.2f,%.2f\n", step, z, r.l, r.dx * L * 1000, r.nblk, r.nleaf, r.ρmax, r.T_ρmax, r.h2_ρmax, r.xe_ρmax, r.h2_w, r.hd_w, r.T_w, r.lj_min, r.lj_live); end; flush(iod)
            say(@sprintf("step %d z=%.3f dlna=%.4f %.2fs/step | dM=%.2e dP/P0=(%.2e,%.2e,%.2e) vs expect | Eth %.4e Ek %.4e | T_out %.2f (CLASS %.2f) xe %.3e (%.3e) | vbc %.3f (%.3f) | blocks %d Lmax %d ρmax/ρ̄ %.3e xH2(ρmax) %.2e",
                         step, z, dl, dt, bud.M / bud0.M - 1, ((bud.P[d] - bud0.P[d]) / abs(bud0.P[d]) for d in 1:3)..., bud.Eth, bud.Ek, Tout, T_cls(z), BA.gas_xe(gc, outs), xe_cls(z), norm(vcur), norm(VBC0) * a0 / a, sum(r.nblk for r in rows), Lf, rows[rm].ρmax, rows[rm].h2_ρmax))
            ts0 = time()
            xdiag && let cc = core_conc(hier, hz, st); say(@sprintf("   CORE CONC (r < 1 r10): gas mass/f_b = %.4e, DM mass/f_c = %.4e, ratio gas/DM = %.4f (1 = gas traces the DM)", cc.Mg_over_fb, cc.Mdm_over_fc, cc.conc)); end
            tsec[3] += time() - ts0; ts0 = time()
            xdiag && let gp = gas_profile(hier, hz, st, (1.0, 2.0, 4.0, 8.0)); say(@sprintf("   PROFILE gas/DM(<f r10) f=1,2,4,8: %s | gas centroid (within 8 r10, gas-weighted) offset from DM centre = %.2f r10 = %.3f R_L, vec[R_L] (%.3f %.3f %.3f)", join((@sprintf("%.3f", gp.gas[i] / gp.dm[i]) for i in 1:4), " "), gp.off, gp.offR, gp.offvec...)); end
            let jt = get(CFGENV, "GAS_JEANS_TFIX", "0") != "0" ? "T_J = fixed $(get(CFGENV, "GAS_JEANS_TFIX", "?")) K" : "live T"
                say(@sprintf("   LJMIN (leaf cells = not covered by the next level, rho > %g x mean; lamJ from %s; criterion NJ = %g): per level [cells counted, cells below NJ, min lamJ/dx, its rho/mean, live T K, position (box fractions)]:", JFL, jt, NJ))
                (rg_ = BA.jeans_region(hier)) !== nothing && (ov_ = get(BA.JEANS_REGION_AT_REGRID, gs, (; nstep = -1, center = rg_.center, radius = rg_.radius, override = false)); say(@sprintf("   LJREG: Jeans sphere used by the flags at the last regrid check (step-count %d): centre (%.5f %.5f %.5f) radius %.5f box = %.2f kpc/h, override %s; now installed: centre (%.5f %.5f %.5f) radius %.5f", ov_.nstep, ov_.center..., ov_.radius, ov_.radius * L * 1000, ov_.override, rg_.center..., rg_.radius)))
                say(@sprintf("   LJVIOL inside the Jeans sphere: %d cells below NJ (per level %s); outside: %d", sum(r.lj_viol_in for r in rows), join(["L$(r.l):$(r.lj_viol_in)" for r in rows if r.lj_viol_in > 0], " "), sum(r.lj_viol - r.lj_viol_in for r in rows)))
                for r in rows; isfinite(r.lj_min) && say(@sprintf("   LJMIN L%d: %d cells, %d below NJ (%d inside the Jeans sphere, %d outside), min %.2f at rho/mean %.4e, T %.1f K, (%.5f %.5f %.5f)", r.l, r.lj_n, r.lj_viol, r.lj_viol_in, r.lj_viol - r.lj_viol_in, r.lj_min, r.lj_at.ρ, r.lj_at.T, r.lj_at.x, r.lj_at.y, r.lj_at.z)); end
            end
            say(@sprintf("   DM core: rho10 = %.4e r10 = %.4e (P16 run B: rho10 1.64e2 z=22.5, 3.38e2 z=21.05, 3.757e2 z=20.0); min lambda_J/dx per level (cells > floor): %s", st.ρ10, st.r10, join((@sprintf("L%d:%.1f", r.l, r.lj_min) for r in rows if isfinite(r.lj_min)), " ")))
            haskey(BA._GASLPT, gs) && !isempty(BA._GASLPT[gs].hist) && (hh = BA._GASLPT[gs].hist[end]; say(@sprintf("   buffer mismatch before reset (evolved gas vs LPT target): outside band dv_rms %.4f km/s drho %.3e | inside band dv_rms %.4f km/s drho %.3e", hh.dv_out_kms, hh.drho_out, hh.dv_in_kms, hh.drho_in)))
            tsec[4] += time() - ts0; ts0 = time()
            xdiag && let (sd, mn) = gas_dstd(hier); isdefined(@__MODULE__, :dstd0) || (global dstd0 = sd); say(@sprintf("   gas delta_b (r < R_T/2, level 0): rms %.4e (x%.3f since a0; linear D(a)/D(a0) = %.3f; CDM-like), mean %.2e", sd, sd / dstd0, ZL.lt_D(LT, a) / ZL.lt_D(LT, a0), mn)); end
            BARYON && let bs = BA.baryon_frame_state(gs, a); vm_, _, vg_, vd_ = measure_vbc(; fast = true); say(@sprintf("   BARYONFRAME: p_d - p_f = (%.4e %.4e %.4e) ; window drift x_d - x_c,table = (%.3f %.3f %.3f) ckpc/h = %.3f ; <v_gas> = %.3f km/s, <v_DM> = %.3f km/s (R_f means in the window); VEC window gas (%.3f %.3f %.3f) DM (%.3f %.3f %.3f) offset p_d-p_f (%.3f %.3f %.3f) km/s; v_gas - v_DM = %.4f km/s (a/a0 x v = %.4f; expect v_bc a0/a = %.4f)", bs.dp..., (1000 .* bs.drift)..., 1000 * norm(bs.drift), norm(BA.gas_kms(gc, a, vg_)), norm(BA.gas_kms(gc, a, vd_)), BA.gas_kms(gc, a, vg_)..., BA.gas_kms(gc, a, vd_)..., (100 .* bs.dp ./ a)..., norm(BA.gas_kms(gc, a, vm_)), norm(BA.gas_kms(gc, a, vm_)) * a / a0, norm(VBC0) * a0 / a)) end
            xdiag && say("   v_gas - stream [km/s] by shell (R_f, R_T/2, R_T, 0.6L, out): ", join((@sprintf("(%.3f %.3f %.3f)", v...) for v in vprof(hier, gc, a)), " "))
            tsec[5] += time() - ts0
            let ns = copy(hier.nstep); d = global_nsprev[] === nothing ? ns : ns .- global_nsprev[]; global_nsprev[] = ns
                say("   SUBSTEPS per level since last print (L0..): ", join(d[1:min(length(d), Lf + 1)], ","))
                EVOLVE_STEP && let w = BA.wset_stats(gs); say("   EVOLVE: l_w = ", w.lw, ", |P_l| (steps of the last root step per level) = ", join(("L$l:" * join(v, "/") for (l, v) in sort(collect(w.sizes); by = first)), " "))
                end
            end
            CONTAM && contam_monitor(hz, z)
            GBE === :cuda && say(@sprintf("   GPU: %.2f GiB in use (pool %.2f GiB cached)", (CUDA.total_memory() - CUDA.free_memory()) / 2^30, (CUDA.total_memory() - CUDA.available_memory()) / 2^30))
            if get(CFGENV, "GAS_MEMAUDIT", "0") != "0" && step % parse(Int, CFGENV["GAS_MEMAUDIT"]) == 0       # device-memory inventory of the whole object graph (memaudit.jl) + the CUDA pool
                let io = IOBuffer(); BA.memory_report(hier; io); for l in split(String(take!(io)), '\n'); isempty(l) || say("   MEM ", l); end; end
                let io = IOBuffer(); BA.memaudit_all("hz" => hz, "gs" => gs; io, top = 70, mods = (BA, CK)); for l in split(String(take!(io)), '\n'); isempty(l) || say("   AUDIT ", l); end; end
                GBE === :cuda && (GC.gc(); CUDA.reclaim(); say(@sprintf("   AUDIT after GC+reclaim: pool in use %.2f GiB, total used %.2f GiB", (CUDA.total_memory() - CUDA.available_memory()) / 2^30, (CUDA.total_memory() - CUDA.free_memory()) / 2^30)))
            end
            if get(CFGENV, "GAS_MEMREP", "0") == "1" && step % 40 == 0
                let io = IOBuffer(); BA.memory_report(hier; io); for l in split(String(take!(io)), '\n'); isempty(l) || say("   MEM ", l); end; end
            end
            let nHm = fh * Ωb * hlittle^2 * 1.87847e-29 / 1.6735e-24 * (1 + z)^3, rc = rows[rm], ljc = minimum((r.lj_min for r in rows if r.l == Lf && isfinite(r.lj_min)); init = Inf), ljall = minimum((r.lj_min for r in rows if isfinite(r.lj_min)); init = Inf)
                say(@sprintf("   COLLAPSE nH_max %.3e cm^-3 (rho/mean %.3e) T %.1f K xH2 %.3e xHD %.3e | min lamJ/dx: cap level %.2f, any level %.2f | levels %d (Lcap %d) blocks %d", nHm * rc.ρmax, rc.ρmax, rc.T_ρmax, rc.h2_ρmax, rc.hd_ρmax, ljc, ljall, Lf + 1, lmax, sum(r.nblk for r in rows)))
                JCONF > 0 && let rg = jreg[], cn = nHm * cmax_out[1], dd = L * 1000 * sqrt((cmax_out[3] - (TGTR > 0 ? tgt_c[][1] : rg.center[1]))^2 + (cmax_out[4] - (TGTR > 0 ? tgt_c[][2] : rg.center[2]))^2 + (cmax_out[5] - (TGTR > 0 ? tgt_c[][3] : rg.center[3]))^2)
                    say(@sprintf("   REGION tier-0 centre (%.5f %.5f %.5f) r_env %.2f region R %.2f kpc/h | TARGET (R<%.1f RL of DM core) nH_max %.3e | OTHER dense object: nH_max %.3e (L%d, %.1f kpc/h from DM core), gas M(>30x) %.3e Msun-code", rg.center..., rg.r_env * L * 1000, rg.radius * L * 1000, TGTR, nHm * rc.ρmax, cn, cmax_out[2], dd, cm_out[1]))
                    cn > 1e3 && cn > 0.1 * nHm * rc.ρmax && say(@sprintf("   WARNING CONTAMINATION: dense gas n_H = %.3e cm^-3 OUTSIDE the tier-0 region (%.1f kpc/h from its centre, region R = %.1f kpc/h); excluded from n_H,max / limiters / snapshots", cn, dd, rg.radius * L * 1000))
                end
                TFFMODE == "jeans" && rhomax_now > 1e3 && say(@sprintf("   JEANS contour: nH_ff %.3e (M(>) %.3e Msun vs M_J %.3e, T %.0f K; 0 = no unstable contour) | M_gas(nH>1e3) %.3e Msun, T_w %.0f K, M_BE(1e3) %.3e Msun | limiter dlna %.2e", jinfo[]..., jdiag[]..., rho_ff_now[] > 0 ? TFF * 0.44 / sqrt(rho_ff_now[]) : Inf))
                global nH_now = nHm * rc.ρmax; global rhomax_now = rc.ρmax
                if nH_now >= NHSTOP || (nH_now > 300 && ljall < LJSTOP); say(@sprintf("STOP: nH_max %.3e (limit %.1e) / cap-level lamJ/dx %.2f (limit %.1f)", nH_now, NHSTOP, ljc, LJSTOP)); global stopnow = true; end
            end
            nanflag && error("NaN in gas budget")
            tdiag[2] += time() - tmd
            say("   RGSTATS ", rg_report())
            say(@sprintf("   HOSTDIAG cumulative s: limiter %.0f, periodic %.0f, probe %.0f, core_state %.0f, hf %.0f, pre-step %.0f (of which gas_timestep %.0f) | hydro %.0f | wall %.0f | unaccounted %.0f | periodic sections budget %.0f gas_diag %.0f core_conc %.0f profile %.0f dstd+vprof %.0f", tdiag..., sum(tl), time() - T00, time() - T00 - sum(tl) - sum(tdiag[1:6]) - TCK, tsec[1], tsec[2], tsec[3], tsec[4], tsec[5]))
        end
        if nzd <= length(zdiag) && abs(a - 1 / (1 + zdiag[nzd])) < 1e-9 * a; global nzd += 1; end
        if !isempty(SNAPNH) && a > 1 / 24.5 && !all(snapdone) && (nH_now > 10 || step % PROBEN == 0)       # every step near the collapse: separate probe (does not feed the limiter, so the trajectory stays c9c's)
            let tmp = time(), nHm = fh * Ωb * hlittle^2 * 1.87847e-29 / 1.6735e-24 * (1 + 1 / a - 1)^3, nhx = (limstep[] == step ? nH_now_lim(a) : (let v = dense_cells(hier, gc, a)[1]; isempty(v) ? 0.0 : maximum(v) end)); global nH_now = nhx; tdiag[3] += time() - tmp
                for (q, th) in enumerate(SNAPNH); !snapdone[q] && nhx >= th && (snapdone[q] = true; write_snapshot(@sprintf("nH%.0e_z%.4f", th, 1 / a - 1))); end
                nhx >= NHSTOP && (say(@sprintf("STOP: nH_max %.3e >= %.1e (per-step probe)", nhx, NHSTOP)); global stopnow = true)
            end
        end
        for zc in SNAP_ZS; (1 / a - 1) <= zc && !(zc in SNAP_ZDONE) && (push!(SNAP_ZDONE, zc); write_snapshot(@sprintf("z%g_%.4f", zc, 1 / a - 1))); end     # GAS_SNAPZ = comma list: leaf-cell snapshot when z first drops below each value
        for zc in CKPT_ZS; (1 / a - 1) <= zc && !(zc in CKPT_ZDONE) && (push!(CKPT_ZDONE, zc); write_ckpt(@sprintf("ckpt_z%g.jls", zc))); end     # GAS_CKPT_Z = comma list: one extra checkpoint when z first drops below each value
        (CKPT_MIN > 0 && time() - tlastck[] > 60 * CKPT_MIN || step == CKPT_STEP) && (tck0 = time(); write_ckpt(step == CKPT_STEP ? @sprintf("ckpt_s%d.jls", step) : "ckpt.jls"); global TCK += time() - tck0)
    end
catch err
    fail_save(err); rethrow()
end
# wall-limit / STOP-file exit: always leave a restartable checkpoint (L28k exited at GAS_MAXWALL with none and lost 28 min); GAS_WALLCKPT=0 disables
if get(CFGENV, "GAS_WALLCKPT", "1") == "1" && (WALLSTOP || (time() - T00 >= MAXWALL && a < amax * (1 - 1e-12) && !stopnow && (maxsteps == 0 || step < maxsteps)))
    say(@sprintf("WALL EXIT at step %d (%.0f s of %.0f s): writing ckpt_wall.jls", step, time() - T00, MAXWALL)); tck0 = time(); snap_flush(); write_ckpt("ckpt_wall.jls"); global TCK += time() - tck0
end
if JCAPHIT && get(CFGENV, "GAS_JCAPCKPT", "1") == "1"
    say(@sprintf("JCAPSTOP at step %d: writing ckpt_jcap.jls", step)); tck0 = time(); snap_flush(); write_ckpt("ckpt_jcap.jls"); global TCK += time() - tck0
end
DEVCHECK && say(@sprintf("DEVCHECK summary: core_state %d calls %d mismatches; dm_core_vel %d calls %d mismatches", devchk...))
get(CFGENV, "GAS_FINALSNAP", "0") == "1" && (write_snapshot(@sprintf("final_z%.4f", 1 / a - 1)); write_ckpt())
# GAS_PDUMP=stride: gate hook (BAM_COMPACT): positions (F32 + compensation), velocities of every stride-th particle in the original order, pending ops applied, as raw Float32 (header: n, a)
if get(CFGENV, "GAS_PDUMP", "") != ""
    nn_ = BA.hz_nparticles(hz); idx_ = collect(1:parse(Int, CFGENV["GAS_PDUMP"]):nn_)
    cl_ = hz.parts isa NamedTuple && haskey(hz.parts, :cx) || BA.is_particle_streamed(hz) ? (:px, :py, :pz, :cx, :cy, :cz, :vx, :vy, :vz) : (:px, :py, :pz, :vx, :vy, :vz)
    cl_ = BA.is_particle_streamed(hz) && !haskey(BA._PSTREAM[hz].main.host, :cx) ? (:px, :py, :pz, :vx, :vy, :vz) : cl_
    get(CFGENV, "GAS_PDUMPX", "0") == "1" && (cl_ = (cl_..., :ax, :ay, :az))      # GAS_PDUMPX=1: + accelerations and the store slot's tile index (nondeterminism bisection)
    g_ = BA.hz_gather_host_cur(hz, cl_, idx_)
    get(CFGENV, "GAS_PDUMPX", "0") == "1" && BA.is_particle_streamed(hz) && (g_ = (g_..., Float32.((BA._psg_slots_t(BA._PSTREAM[hz], idx_) .- 1) .÷ BA._PSTREAM[hz].tile)))
    open(joinpath(out, "pdump.bin"), "w") do io_; write(io_, Int64(length(idx_)), Int64(length(g_)), Float64(a)); for v_ in g_; write(io_, Float32.(v_)); end; end
    say("PDUMP ", length(idx_), " particles x ", length(cl_), " classes -> pdump.bin")
end
snap_flush()
say("RGSTATS ", rg_report())
isempty(SLEV) || try; io_ = IOBuffer(); BA._stream_report(io_, hier); for l_ in split(String(take!(io_)), "\n"); isempty(l_) || say("STREAMREPORT", l_); end; ss_ = BA.stream_stats(hier); say("STREAMREPORT re-streams: host stores reused ", BA._ST_RESTREAM[:reuse], ", migrated ", BA._ST_RESTREAM[:migrate]); for l_ in hier.levels; BA._isstreamed(l_) || continue; w_ = BA.stream_w7_inventory(l_); bb_ = BA.stream_block_bytes(l_); say(@sprintf("STREAMREPORT W7 L%d: %s | block_bytes tabs %.3f chunks %.3f fb %.3f total %.3f GiB (%.1f B/block)", l_.l, string(w_), bb_.tabs / 2^30, bb_.chunks / 2^30, bb_.fb / 2^30, bb_.total / 2^30, bb_.per_block)); end; say(@sprintf("STREAMSTATS since start: H2D %.1f GB, D2H %.1f GB, %d passes", ss_.h2d / 1e9, ss_.d2h / 1e9, ss_.passes)); catch e_; say("STREAMREPORT failed: ", e_); end
say(@sprintf("DONE: %d steps, a=%.6f z=%.3f, wall %.1f s, mean s/step %.3f (last 20: %.3f)", step, a, 1 / a - 1, time() - T00, mean(tl), mean(tl[max(1, end-19):end])))
if TIMERS && length(tl) > 1
    nb = length(tl) - 1; tw = time() - TBENCH0 - TCK
    say(@sprintf("BENCH backend=%s steps_timed=%d wall_per_step=%.3f gaszoom_step_mean=%.3f host_outside_step=%.3f (diag/limiter/probe: %s s total)", GBE, nb, tw / nb, mean(tl[2:end]), tw / nb - mean(tl[2:end]), join((@sprintf("%.1f", x) for x in tdiag .- TDIAG0), "/")))
    BA.timer_report()
    try; for (k_, v_) in BA.particle_stream_tag_stats(hz); say(@sprintf("PSBYTES %-22s %8.1f GB total  %7.2f GB/step", k_, v_ / 1e9, v_ / 1e9 / max(length(tl), 1))); end; catch; end
end
GBE === :cuda && say(@sprintf("GPU mem: %.2f GiB used by CUDA.jl pool (free %.1f / %.1f GiB); hier blocks/level: %s", (CUDA.total_memory() - CUDA.available_memory()) / 2^30, CUDA.available_memory() / 2^30, CUDA.total_memory() / 2^30,
             join((length(l.live) for l in hier.levels), ",")))
