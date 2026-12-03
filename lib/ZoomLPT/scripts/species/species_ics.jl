# Species-resolved ICs for the deep-zoom gas runs (docs/zoomlpt/reports/gas_smoke.md, "Species-resolved ICs").
#   julia -t 16 --project=../p10 species_ics.jl <prep dir (run.toml, ics.h5)> <noise dir (meta.txt, tf1.bin)> <outdir>
# ONE PANPHASIA noise field (GPU, lib/Panphasia) is convolved with the six CLASS species kernels (ZoomLPT.Species: dc db dm Gc Gb Gm, A_s normalisation) level by level
# (DeepDisp.music_conv, tabs = ...), the nested DeepDisp solve runs for every species field, and the output is
#   * the CDM particles (xrel, prel) of the prep (same set / order as ics.h5) with the displacement from dc and the velocity from Gc, in correction form
#       x = x_old + (psi[dc] - psi[dm]),   p = p_old + K (psi[Gc] - psi[Gm])      (K, and unit weight of the displacement, are CALIBRATED against the old chains: slope of p_old on psi[Gm])
#   * per MUSIC level 21..25 (= AMR levels 0..4) crops of dc, db, dm and of the velocities v_c, v_b, v_m [km/s, relative to the CDM frame / matter frame] on the level lattice
#   * the frame quantities: v_bc = <v_b> - <v_c> and the baryon-CDM displacement offset d_b over the particle set
#   * validation at z = 200: measured db/dc(k) and Gb/Gc(k) (= theta_b/theta_c) per level vs CLASS, and the delta_m of the new hierarchy vs the P16 MUSIC run.
using ZoomLPT, CUDA, HDF5, TOML, Printf, Statistics, LinearAlgebra, Serialization, Dates
using Panphasia
const ZL = ZoomLPT; const DD = ZL.DeepDisp; const SP = ZL.Species
DSTORE() = (d = get(ENV, "DELTA_STORE", ""); isempty(d) ? nothing : ZL.DeepDisp.ConvStore(d))      # ic-l29: DELTA_STORE=<scratch dir>: mmap-backed delta hierarchy (bit-identical to in memory)
include(joinpath(@__DIR__, "..", "p12", "tiered.jl")); include(joinpath(@__DIR__, "..", "icfast", "fastsrc.jl"))
include(joinpath(@__DIR__, "..", "p13b", "lin13.jl"))
prep = ARGS[1]; dn = ARGS[2]; outdir = ARGS[3]; mkpath(outdir)
logf = open(joinpath(outdir, "species_ics.log"), "a"); lg(args...) = (s = string(args...); println(s); println(logf, s); flush(logf); flush(stdout))
T0 = time(); lg("== species_ics ", prep, " ", dn)
# ic-l29 instrumentation: one line per phase (wall, host RSS / high-water mark from /proc/self/status, page-locked StreamFFT pools, device memory in use, GC time, bytes allocated since the last line)
const _PH = Ref((time(), Base.gc_num().allocd, Base.gc_time_ns()))
_proc(key) = (for l in eachline("/proc/self/status"); startswith(l, key) && return parse(Int, split(l)[2]) / 1e6; end; NaN)
_pinned() = sum((sum((sizeof(a) for a in values(e.pool)); init=0) for e in (DD.CONV_ENGINE[], DD.OOC_ENGINE[], DD.ENGINE[]) if e !== nothing); init=0) / 1e9
function phase(tag)
    t, al, gc = _PH[]; n = (time(), Base.gc_num().allocd, Base.gc_time_ns())
    dev = try; (CUDA.total_memory() - CUDA.available_memory()) / 1e9; catch; NaN; end
    lg(@sprintf("[phase] %-38s +%7.1f s (t %7.1f) rss %6.1f hwm %6.1f GB pinned %6.1f dev %5.1f GB gc +%5.1f s alloc +%7.1f GB", tag, n[1] - t, n[1] - T0, _proc("VmRSS:"), _proc("VmHWM:"), _pinned(), dev, (n[3] - gc) / 1e9, (n[2] - al) / 1e9))
    _PH[] = n
end
cfg = TOML.parsefile(joinpath(prep, "run.toml")); ic = ZL.read_deep_zoom_ics(cfg["ics"])
tier_h5 = h5open(cfg["tiers"], "r") do h; (; tier=Int.(read(h["tier"])), r_out=read(h["r_out"]), d=read(h["d"])); end
Lbox = 16384.0; h = 0.67742; cf = ZL.TwoFluid.CLIGHT_KMS / h; a0 = cfg["a_start"]
q_ref = Float64.(ic.q_c); origin = ic.origin; RT = cfg["R_T"]; RL = cfg["R_L"]; L1 = cfg["L"]
lmax = maximum(ic.level); lamr0 = lmax - (length(tier_h5.d) - 1)                       # AMR level l = MUSIC level lamr0 + l
lg("particles ", size(ic.q, 2), " levels ", extrema(ic.level), " R_T ", RT, " tier d ", tier_h5.d, " r_out ", tier_h5.r_out)
# ---- species kernels from CLASS A_s -----------------------------------------------------------------------------------------------------------------------
bg, lt = load_lin13()
# ic-l29: levels >= 26 reach k beyond the species table (ln k <= 9.33): span the table of the run's own tf1.bin (the prep's matter kernel) and extend beyond CLASS' kmax with its shape
tf1 = ZL.DeepDisp.read_tf_table(joinpath(dn, "tf1.bin")); tfu1 = tf1.u0 + tf1.du * (tf1.n - 1)
# ic-l29: dm = f_c dc + f_b db and Gm = f_c Gc + f_b Gb exactly (CLASS delta_m, theta_m are the density-weighted means), and the Poisson solve is linear: only dc, db, Gc, Gb are convolved and solved;
# dm / Gm are formed from them (particle values, frame vectors, and the crops when requested)
RUN = (:dc, :db, :Gc, :Gb); fbar = lt.bg.Ωb / (lt.bg.Ωb + lt.bg.Ωc)
TABS = Dict(s => SP.kernel_table(lt, s, a0; u1=max(SP.KERNEL_U1, tfu1), ref=tf1) for s in RUN); tabs = [TABS[s] for s in RUN]; idx = Dict(s => i for (i, s) in enumerate(RUN))
lg(@sprintf("kernels: %d independent species %s (dm, Gm by linearity), a0 = %.6f", length(RUN), string(RUN), a0))
# ---- device convolution of one PANPHASIA noise with all of them -------------------------------------------------------------------------------------------
function panphasia_noise(dn)
    meta = Panphasia.music_meta(dn); eng = Panphasia.Engine(CUDABackend()); devgib = parse(Float64, get(ENV, "P17_PAN_DEV_GIB", "30"))
    return function (l, np)
        g = Panphasia.level_geom(meta, l); g.n == Tuple(np) || error("Panphasia: level $l patch $(g.n) != music_conv's $np")
        lp = l - 1; npp = l == meta.levelmin ? 0.0 : prod(Float64.(lp == meta.levelmin ? meta.lev[lp].tf_n : meta.lev[lp].tf_n .+ 2 * meta.margin))
        room = devgib * 2^30 - 2 * 8 * npp - 6e9
        st, ns = Panphasia._hostbytes(g.n[1], 3) <= room ? (:device, 3) : Panphasia._hostbytes(g.n[1], 2) <= room ? (:device, 2) : (:host, 3)
        R = Panphasia.level_noise(eng, g; storage=st, nspec=ns, timer=Dict{String,Float64}())
        lg(@sprintf("  Panphasia L%02d %d^3 (%s, %d spectra)", l, g.n[1], st, ns)); return R
    end
end
# ic-l29: the species are convolved one at a time (host memory = ONE species hierarchy, not six); the PANPHASIA noise of every level is generated once and cached on NVMe as Float32
# (the prep uses Float32 spectra, P17_PAN_TS = 32) so that the later passes read it (SPEC_NOISE_CACHE = dir, default <outdir>/noise)
function cached_noise(dn, cdir)
    gen = panphasia_noise(dn); mkpath(cdir)
    return function (l, np)
        f = joinpath(cdir, @sprintf("noise_L%02d.f32", l)); sz = (np[1], np[2], np[3])
        if isfile(f) && filesize(f) == 4 * prod(sz)
            return open(io -> read!(io, Array{Float32}(undef, sz...)), f)
        end
        R = gen(l, np); A = R isa Array ? Float32.(R) : Float32.(Array(R)); open(io -> write(io, A), f, "w"); lg(@sprintf("  noise L%02d cached (%.1f GB)", l, sizeof(A) / 1e9))
        return R
    end
end
sh = ZL.music_domain_shift(joinpath(prep, "music_inside", "music.conf_log.txt"))
CT = (get(ENV, "SPEC_CONV_T", h5open(h -> haskey(h, "tiermask"), cfg["tiers"], "r") ? "64" : "32") == "64" ? Float64 : Float32)
NOISE = cached_noise(dn, get(ENV, "SPEC_NOISE_CACHE", joinpath(outdir, "noise")))
valc = Dict{Symbol,Dict{Int,Array{Float32,3}}}()          # central 192^3 crops of every species' delta per level (for the CLASS ratio validation), 28 MB each
# ---- nested DeepDisp of every species field, crops on levels lamr0 .. lmax and lookups at the particles ----------------------------------------------------------
tiers_d = tier_h5.d; rout = tier_h5.r_out
# ic-l29: mask-shaped finest tiers (ics_tiers.h5 carries /tiermask): the crop of a mask level is the bounding box of the tier's outer region R_j (CDM) united with the same box
# shifted by -d_b (the baryon pattern is sampled at q = x - d_b; d_b estimated from the species run of SPEC_DB_FROM = a species.jls of the same target, default: the level-24 run (db_est_L24n1.jls = its logged d_b)),
# + 48 cells of the level.  Crops of the coarser levels are the spherical ones as before.
maskm = h5open(h -> haskey(h, "tiermask") ? ZL.read_tier_mask(h) : nothing, cfg["tiers"], "r")
db_est = if maskm === nothing; zeros(3); else
    f = get(ENV, "SPEC_DB_FROM", "/zpool/nvme/data/tabel_scratch/deepzoom/gas/mask/db_est_L24n1.jls"); isfile(f) ? Float64.(deserialize(f).db_shift) : error("SPEC_DB_FROM=$f missing")
end
maskm === nothing || lg("mask tiers: K = ", ZL.ntiers(maskm), " lvl ", maskm.lvl, " ; d_b estimate (from the L24 species) = ", db_est)
function level_range(l, a, hw)          # (lo, hi) of the crop window on axis a, relative to q_ref (the stored blocks follow the mask inside it)
    if maskm !== nothing && l > maskm.lvl
        R = maskm.regions[lmax-l+1]; blo, bhi = ZL.region_bbox(R); dm = Lbox / 2.0^maskm.lvl; dxl = Lbox / 2.0^l
        lo = blo[a] * dm - q_ref[a] - db_est[a]; hi = (bhi[a] + 1) * dm - q_ref[a] - db_est[a]      # the baryon pattern is read at q = x - d_b: the mask image shifted by -d_b only (sample_levels_lag starts there)
        pad = 32dxl + 2dm
        return (lo - pad, hi + pad)
    end
    return (-hw, hw)
end
function level_halfwidth(l)           # crop half-width [h^-1 Mpc] of MUSIC level l: its tier's outer radius + 48 cells (blocks, ghost, regrid margin); level lamr0 (AMR 0): the whole R_T disc
    dxl = Lbox / 2.0^l; it = findfirst(d -> abs(d / dxl - 1) < 1e-6, tiers_d)
    ro = it === nothing ? RT : min(RT, rout[it]); return min(RT, ro) + 48dxl + (l == lamr0 ? 4 * dxl : 0.0) + 0.12          # + 0.12 h^-1 Mpc: the baryon pattern is sampled at q = x - d_b (d_b ~ 0.056 at this target)
end
const SPARSE = get(ENV, "SPEC_SPARSE", "1") == "1"; const BMASK = Dict{Int,Any}()
blockB(l) = clamp(2^(l - maskm.lvl), 8, 16)          # block edge: one coarse cell at L28 (exact union of the region cells), 8 cells on the coarser mask levels
"block mask of the level-l crop: blocks overlapping R_j united with R_j shifted by -d_b (rounded to coarse cells, +1 cell), dilated by 48 fine cells + the pad of the estimate"
function level_block_mask(l, st, rg, n)
    R = maskm.regions[lmax-l+1]; dm = Lbox / 2.0^maskm.lvl; ratio = 2^(l - maskm.lvl); sh = ntuple(a -> round(Int, -db_est[a] / dm), 3); Bl = blockB(l)
    lo = ntuple(a -> R.lo[a] + sh[a] - 2, 3); hi = ntuple(a -> R.lo[a] + size(R.inside, a) - 1 + sh[a] + 2, 3)
    U = falses((hi .- lo .+ 1)...)
    for I in findall(R.inside), d in CartesianIndices((-1:1, -1:1, -1:1))                  # the shifted region dilated by one coarse cell (the d_b estimate)
        g = ntuple(a -> R.lo[a] + I[a] - 1 + sh[a] + d[a] - lo[a] + 1, 3); U[g...] = true
    end
    first_cell = ntuple(a -> Int(mod(st[a] + first(rg[a]) - 1, 2^l)), 3)
    return ZL.Species.block_mask_from_region(U, lo, first_cell, n, Bl, ratio, 32)           # + 32 cells: the 4-point stencil, the tile and one buffer block of the static refinement
end
function crop_rg(axa, l, a, hw)
    lo_, hi_ = level_range(l, a, hw); ii = findall(x -> lo_ <= x <= hi_, axa); isempty(ii) && error("empty crop"); return first(ii):last(ii)
end
# ic-l29 memory/time fixes: (1) the particle lookup happens INSIDE the chain on the level's full psi array (no crops for particles, threaded), (2) crops (sparse on mask levels) are
# kept only for the species the gas run reads (SPEC_STORE = "b": db, Gb [+ the CDM-frame references come from the particle means]; "bm": + dm, Gm; "all": all six),
# (3) each level's delta of the species' hierarchy is freed as soon as its chain level is done.
get(ENV, "SPEC_STORE", "b") == "b" || error("SPEC_STORE: only \"b\" (db, Gb) is supported by the one-species-at-a-time pipeline")
const STORE = Set((:db, :Gb))
const PIDS = Dict(l => findall(==(l), ic.level) for l in unique(ic.level))
function run_chain(m, name)
    store = Symbol(name) in STORE
    lays = music_layouts(m); w = DD.KAWork(CUDABackend(), Float32)
    prov = DD.deepdisp_provider_ka(lays; order=1, filter=nothing, backend=CUDABackend(), T=Float32, work=w)
    crops = Dict{Int,Any}(); Vs = Dict{Int,Vector{Float64}}(); plev = Dict{Int,Matrix{Float64}}(); t0 = time()
    for (il, lev) in enumerate(m.levels)
        l = lev.level; dx = Lbox / 2.0^l
        ld = (; level=l, dx, n=lev.n, start=Int64.(ZL.music_true_start(m, l)), shift=m.shift, boxlength=Lbox, delta=ZL.music_delta(lev, 1.0), q_ref, D=1.0, order=1, first=il == 1)
        phase("$name L$l delta copy"); res = prov(ld); ld = nothing; Vs[l] = Float64.(res[3]); phase("$name L$l DeepDisp provider")
        if l >= lamr0
            st = Int64.(ZL.music_true_start(m, l)); ax = [_axis_rel(origin, a, q_ref[a], l, dx, st[a] .+ (0:lev.n[a]-1)) for a in 1:3]
            ids = get(PIDS, l, Int[])
            if !isempty(ids)                                  # raw psi (finest-frame shift added after the chain) at the cells of this level's particles, threaded
                out = zeros(3, length(ids)); psi_full = res[1]
                Threads.@threads for k in eachindex(ids)
                    p = ids[k]; ii = ntuple(a -> round(Int, (ic.q[a, p] - ax[a][1]) / dx) + 1, 3)
                    (all(1 .<= ii) && ii[1] <= size(psi_full, 1) && ii[2] <= size(psi_full, 2) && ii[3] <= size(psi_full, 3)) || error("particle outside the patch of level $l")
                    for a in 1:3; out[a, k] = psi_full[ii..., a]; end
                end
                plev[l] = out
            end
            if store
                hw = level_halfwidth(l); rg = ntuple(a -> crop_rg(ax[a], l, a, hw), 3)
                if SPARSE && maskm !== nothing && l > maskm.lvl          # block-sparse crop straight from the full arrays (no dense crop copy)
                    keep = get!(() -> level_block_mask(l, st, rg, (length(rg[1]), length(rg[2]), length(rg[3]))), BMASK, l)
                    psi = ZL.Species.to_blockarr(view(res[1], rg..., :), blockB(l), keep); dlt = ZL.Species.to_blockarr(view(lev.fields[:delta], rg...), blockB(l), keep)
                    phase("$name L$l sparse blocks ($(ZL.Species.nstored(dlt)) cells)")
                else
                    psi = Array{Float32,4}(res[1][rg..., :]); dlt = Array{Float32,3}(lev.fields[:delta][rg...]); phase("$name L$l dense crop $(size(dlt))")
                end
                crops[l] = (; rg, first=ntuple(a -> ax[a][first(rg[a])], 3), dx, psi, delta=dlt, V=Vs[l])
            end
        end
        res = nothing; delete!(lev.fields, :delta)            # this species' delta of this level is not needed again
        GC.gc(false); lg(@sprintf("  chain %s level %d done (%.0f s)", name, l, time() - t0))
    end
    Vf = Vs[m.levelmax]
    for (l, c) in crops                                                                              # frame of the finest level (as tiered_sources)
        if c.psi isa ZL.Species.BlockArr
            sh = Float32.(c.V .- Vf); for b in c.psi.grid; b === nothing && continue; for a in 1:3; view(b, :, :, :, a) .+= sh[a]; end; end
        else
            for a in 1:3; c.psi[:, :, :, a] .+= Float32(c.V[a] - Vf[a]); end
        end
    end
    pl = zeros(3, size(ic.q, 2))                                                                     # (particle psi in the finest-level frame, as the crops' lookup gave)
    for (l, o) in plev; ids = PIDS[l]; for k in eachindex(ids), a in 1:3; pl[a, ids[k]] = o[a, k] + Float32(Vs[l][a] - Vf[a]); end; end
    DD._ka_release!(w); GC.gc(true); phase("$name chain end (KAWork released)")
    return (; crops, Vfin=Vf, part=pl)
end
chains = Dict{Symbol,Any}(); part = Dict{Symbol,Matrix{Float64}}(); mean_abs = Dict{Symbol,Vector{Float64}}()
Vw = ic.V ./ sum(ic.V)
for s in RUN
    length(chains) >= parse(Int, get(ENV, "SPEC_STOP_AFTER", "4")) && (phase("STOP (SPEC_STOP_AFTER chains done: profiling run)"); exit(0))
    r_ = ZL.music_conv_fields(dn; backend=CUDABackend(), T=CT, wait=false, shift=sh, noise=NOISE, tabs=[TABS[s]], store=DSTORE()); m_ = r_.fields[1]; rt_ = r_.times; r_ = nothing
    phase("conv $s (one species hierarchy; $(join([@sprintf("%s %.0f", k, v) for (k, v) in sort(collect(rt_); by=first) if v > 5], ", ")))")
    valc[s] = Dict{Int,Array{Float32,3}}()
    for lev in m_.levels; n = lev.n; c = min.(n, 192); i0 = (n .- c) .÷ 2; valc[s][lev.level] = Float32.(lev.fields[:delta][ntuple(a -> i0[a]+1:i0[a]+c[a], 3)...]); end
    chains[s] = run_chain(m_, string(s)); m_ = nothing; part[s] = chains[s].part; GC.gc(false); phase("$s chain + lookup done")
    mean_abs[s] = chains[s].Vfin .+ [sum(Vw .* part[s][a, :]) for a in 1:3]
    lg(@sprintf("  %s: <psi> over the %d particles (absolute, finest frame) = (%.6e, %.6e, %.6e) ; rms local psi' = %.4e", s, length(Vw), mean_abs[s]..., sqrt(mean(abs2, part[s] .- mean(part[s]; dims=2)))))
end
# dm, Gm by linearity (f_c x + f_b y): particle values, frame vectors, means
for (sm_, sc_, sb_) in ((:dm, :dc, :db), (:Gm, :Gc, :Gb))
    part[sm_] = (1 - fbar) .* part[sc_] .+ fbar .* part[sb_]; mean_abs[sm_] = (1 - fbar) .* mean_abs[sc_] .+ fbar .* mean_abs[sb_]
    chains[sm_] = (; crops=Dict{Int,Any}(), Vfin=(1 - fbar) .* chains[sc_].Vfin .+ fbar .* chains[sb_].Vfin, part=part[sm_])
end
# ---- validation: species ratios per level vs CLASS (at z = 200), from the stored central crops -------------------------------------------------------------------
valrows = NamedTuple[]
for l in sort(collect(keys(valc[:dc])))
    c = size(valc[:dc][l]); dx = Lbox / 2.0^l
    dcF = valc[:dc][l]; dbF = valc[:db][l]; GcF = valc[:Gc][l]; GbF = valc[:Gb][l]
    rd = SP.ratio_spectrum(dcF, dbF; dx, nbins=10, kmin_cells=6, kmax_frac=0.5, expect=k -> SP.class_ratio(lt, :db, :dc, k, a0))
    rg_ = SP.ratio_spectrum(GcF, GbF; dx, nbins=10, kmin_cells=6, kmax_frac=0.5, expect=k -> SP.class_ratio(lt, :Gb, :Gc, k, a0))
    for j in eachindex(rd.k)
        isfinite(rd.ratio[j]) || continue
        push!(valrows, (; l, k=rd.k[j], rd=rd.ratio[j], cd=rd.expected[j], rg=rg_.ratio[j], cg=rg_.expected[j], cd_pt=SP.class_ratio(lt, :db, :dc, rd.k[j], a0), cg_pt=SP.class_ratio(lt, :Gb, :Gc, rd.k[j], a0)))
    end
end
open(joinpath(outdir, "ratio_validation.csv"), "w") do io
    println(io, "level,k_h_per_Mpc,db_dc_measured,db_dc_CLASS_weighted,db_dc_CLASS_at_k,Gb_Gc_measured,Gb_Gc_CLASS_weighted,Gb_Gc_CLASS_at_k")
    for v in valrows; @printf(io, "%d,%.5e,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f\n", v.l, v.k, v.rd, v.cd, v.cd_pt, v.rg, v.cg, v.cg_pt); end
end
for l in sort(unique(v.l for v in valrows))
    vv = filter(v -> v.l == l, valrows)
    lg(@sprintf("  ratios level %2d: %2d k-bins %.2e..%.2e h/Mpc: max |meas/CLASS(|dc|^2-weighted) - 1|: db/dc %.2e, Gb/Gc (= theta_b/theta_c) %.2e", l, length(vv), minimum(v.k for v in vv), maximum(v.k for v in vv),
                maximum(abs(v.rd / v.cd - 1) for v in vv), maximum(abs(v.rg / v.cg - 1) for v in vv)))
end
# ---- calibration against the old chains --------------------------------------------------------------------------------------------------------------------
dpm(s) = part[s] .- reshape([sum(Vw .* part[s][a, :]) for a in 1:3], 3, 1)            # frame-relative (particle-set mean removed)
slope(y, x) = sum(y .* x) / sum(x .* x)
dx_old = ic.xrel .- ic.q
kx = slope(vec(dx_old), vec(dpm(:dm))); kp = slope(vec(ic.prel), vec(dpm(:Gm)))
lg(@sprintf("calibration: x_old - q  vs psi[dm]: slope %.6f (corr %.6f; 2LPT/rank-2 residual rms %.3e of the displacement rms %.3e);  p_old vs psi[Gm]: slope K = %.6e (a0/100 / h-scale expectation: a0*cf/100 = %.6e... see report), corr %.6f",
            kx, cor(vec(dx_old), vec(dpm(:dm))), sqrt(mean(abs2, dx_old .- kx .* dpm(:dm))), sqrt(mean(abs2, dx_old)), kp, a0 / cf / 100 * cf, cor(vec(ic.prel), vec(dpm(:Gm)))))
# p = a v_pec / 100 with v_pec = cf psi[G] [km/s]  => K should be a0*cf/100 * (1/ sqrt?) : print the ratio K / (a0 cf / 100)
lg(@sprintf("   K / (a0 cf / 100) = %.6f", kp / (a0 * cf / 100)))
# the regression slopes above include the 2LPT part of the old chains (the order-2 displacement is correlated with psi1 at a 2.9 sigma peak: 0.6 % in x, 2 x that in p), which stays in the old ICs;
# the CORRECTION is the exact linear-theory difference of the species chains: weight 1 in x, p = a0 (c/h)/100 in the code momentum (p = a v_pec / 100, v_pec = (c/h) psi[G])
kx_lin = 1.0; kp_lin = a0 * cf / 100
xrel_new = ic.xrel .+ kx_lin .* (dpm(:dc) .- dpm(:dm)); prel_new = ic.prel .+ kp_lin .* (dpm(:Gc) .- dpm(:Gm))
dmean(a, b) = [sum(Vw .* (part[a][c, :] .- part[b][c, :])) for c in 1:3]
vbc = cf .* (mean_abs[:Gb] .- mean_abs[:Gc]); db_shift = mean_abs[:db] .- mean_abs[:dc]; vcm = cf .* (mean_abs[:Gc] .- mean_abs[:Gm])
lg(@sprintf("v_bc = <v_b> - <v_c> over the particle set = (%.6f, %.6f, %.6f) km/s, |v_bc| = %.4f km/s  [target docs/zoomlpt/reports/vbc_target.md: (4.665668, -0.853763, -7.884628), 9.201]", vbc..., norm(vbc)))
rq = vec(sqrt.(sum(abs2, ic.q; dims=1)))
for (nm, R) in (("R_L", RL), ("R_f", cfg["R_f"]), ("R_T", RT))
    sel = rq .< R; w_ = ic.V[sel] ./ sum(ic.V[sel])
    vv = cf .* [sum(w_ .* (part[:Gb][a, sel] .- part[:Gc][a, sel])) for a in 1:3] .+ vbc .- vbc      # (local part; both chains share the finest-frame offset)
    vv = cf .* [sum(w_ .* (part[:Gb][a, sel] .- part[:Gc][a, sel])) + (chains[:Gb].Vfin[a] - chains[:Gc].Vfin[a]) for a in 1:3]
    lg(@sprintf("   v_bc over |q| < %s (%d particles) = (%.4f, %.4f, %.4f), |v_bc| = %.4f km/s", nm, count(sel), vv..., norm(vv)))
end
lg(@sprintf("v_c - v_m (CDM frame vs matter frame) = (%.4f, %.4f, %.4f) km/s (= -f_b v_bc = (%.4f, %.4f, %.4f) expected); baryon displacement offset d_b = <psi[db]> - <psi[dc]> = (%.4e, %.4e, %.4e) h^-1 Mpc = %.3f R_L",
            vcm..., (-0.1583 .* vbc)..., db_shift..., norm(db_shift) / RL))
lg(@sprintf("CDM change: rms(x_new - x_old) = %.4e (rms displacement %.4e) ; rms(p_new - p_old)/rms(p_old) = %.4f",
            sqrt(mean(abs2, xrel_new .- ic.xrel)), sqrt(mean(abs2, dx_old)), sqrt(mean(abs2, prel_new .- ic.prel)) / sqrt(mean(abs2, ic.prel))))
# ---- gas level crops: delta and velocities (km/s, relative to the CDM frame / the matter frame) ---------------------------------------------------------------
levels = Dict{Int,Any}(); rms_(x) = x isa ZL.Species.BlockArr ? ZL.Species.brms(x) : sqrt(mean(abs2, x))
has(s) = haskey(chains[s].crops, lamr0)
c1 = first(s for s in (:db, :dm, :dc, :Gb, :Gm, :Gc) if has(s))                 # a stored species (for the geometry)
for l in lamr0:lmax
    cc = chains[c1].crops[l]; phase("derived L$l start")
    sparse_ = cc.psi isa ZL.Species.BlockArr
    bshift(s, ref, k) = ZL.Species.bmap(b -> (v = similar(b); for a in 1:3; v[:, :, :, a] = Float32.(k .* (Float64.(b[:, :, :, a]) .+ (chains[s].Vfin[a] - mean_abs[ref][a]))); end; v), chains[s].crops[l].psi)
    vel(s, ref) = !has(s) ? nothing : sparse_ ? bshift(s, ref, cf) : (c = chains[s].crops[l]; v = Array{Float32,4}(undef, size(c.psi)...);
                   for a in 1:3; v[:, :, :, a] = Float32.(cf .* (Float64.(c.psi[:, :, :, a]) .+ (chains[s].Vfin[a] - mean_abs[ref][a]))); end; v)
    disp(s, ref) = !has(s) ? nothing : sparse_ ? bshift(s, ref, 1.0) : (c = chains[s].crops[l]; v = Array{Float32,4}(undef, size(c.psi)...);
                    for a in 1:3; v[:, :, :, a] = Float32.(Float64.(c.psi[:, :, :, a]) .+ (chains[s].Vfin[a] - mean_abs[ref][a])); end; v)
    rho(s) = !has(s) ? nothing : sparse_ ? ZL.Species.inv_jacobian_delta_blocks(chains[s].crops[l].psi, cc.dx) : ZL.Species.inv_jacobian_delta(chains[s].crops[l].psi, cc.dx)      # Zel'dovich Eulerian delta = 1/J - 1 on the Lagrangian lattice
    # the gas run reads the baryon triple (rb, sb, vb) or, with GAS_FOLLOW, the matter triple; the CDM triple is stored only with SPEC_STORE=all (`nothing` otherwise)
    levels[l] = (; l_amr=l - lamr0, level=l, dx=cc.dx, first=cc.first, n=size(cc.delta),
                 rc=rho(:dc), rb=rho(:db), rm=rho(:dm),                             # (the linear deltas are not stored: -div psi = delta_L to first order)
                 sc=disp(:dc, :dc), sb=disp(:db, :dc), sm=disp(:dm, :dm),            # displacements [h^-1 Mpc] relative to the CDM mean (db includes d_b) / the matter mean
                 vc=vel(:Gc, :Gc), vb=vel(:Gb, :Gc), vm=vel(:Gm, :Gm))              # velocities [km/s]: v_c, v_b rel. to the CDM mean; v_m rel. to the matter mean (control)
    phase("derived L$l (stored species only)")
    lg(@sprintf("  level %d crop %s: %s", l, string(size(cc.delta)), join(["rms(1/J-1) $(k) $(@sprintf("%.4e", rms_(getfield(levels[l], k))))" for k in (:rc, :rb, :rm) if getfield(levels[l], k) !== nothing], " ; ") * " ; rms(delta_L) " *
                join(["$(s) $(@sprintf("%.4e", rms_(chains[s].crops[l].delta)))" for s in (:dc, :db, :dm) if has(s)], " ")))
end
sp = (; a0, cf, vbc, db_shift, vcm, kx, kp, kx_lin, kp_lin, fb=lt.bg.Ωb / (lt.bg.Ωb + lt.bg.Ωc), levels, xrel_new, prel_new, q_ref, RT, lamr0, lmax, npart=size(ic.q, 2),
      validation=valrows, provenance="species_ics.jl, A_s kernels, ONE PANPHASIA noise, $(now())")
phase("levels assembled"); serialize(joinpath(outdir, "species.jls"), sp); phase("serialize")
lg(@sprintf("wrote %s (levels %s: %s cells); total %.1f s", joinpath(outdir, "species.jls"), string(collect(lamr0:lmax)), join([levels[l].rb isa ZL.Species.BlockArr ? "$(prod(levels[l].n)) (sparse $(ZL.Species.nstored(levels[l].rb)))" : string(prod(levels[l].n)) for l in lamr0:lmax], "/"), time() - T0))
