# Block-local species ICs (R7 block-local machinery; same outputs as species_ics.jl): the four independent species fields dc, db, Gc, Gb are evaluated ONLY at the cells that are read
#   (particle cells of every level; block crops of the stored baryon species) by the block-local recursion (lib/ZoomLPT/scripts/mask/blocklocal*.jl, ctx.tf = the species kernel table), the dense DeepDisp solve runs only up to the base level 22.
#   julia -t 48 --project=../p10 species_bl.jl <prep dir> <noise dir> <outdir>      env: BL_B / BL_BR (block edges), SPEC_BL_BASE (22), SPEC_ONLY=db,Gb,.. (debug)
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
    meta = Panphasia.music_meta(dn); eng = Panphasia.Engine(CUDABackend(); bm32=get(ENV, "P17_PAN_BM32", "0") == "1"); devgib = parse(Float64, get(ENV, "P17_PAN_DEV_GIB", "30"))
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

get(ENV, "SPEC_STORE", "b") == "b" || error("SPEC_STORE: only \"b\" (db, Gb) is supported")
const STORE = Set((:db, :Gb))
const PIDS = Dict(l => findall(==(l), ic.level) for l in unique(ic.level))
include(joinpath(@__DIR__, "..", "mask", "blocklocal.jl")); using .BlockLocal; const BL = BlockLocal
const BL_BASE = parse(Int, get(ENV, "SPEC_BL_BASE", "22"))
const BL_PANENG = Ref{Any}(nothing)
function bl_hooks!()                     # the driver hooks of prepare17.jl mkprov_bl (device FFT plans, spin sync, memory guards)
    BL_PANENG[] === nothing && (BL_PANENG[] = Panphasia.Engine(CUDABackend()))
    BL.DEV_SYNC[] = be -> (s = CUDA.stream(); while !CUDA.isdone(s); GC.safepoint(); end)
    BL.NOISE_PIN[] = R -> CUDA.pin(R)
    BL.NOISE_COPY3D[] = (B, R, ix, nb) -> CUDA.unsafe_copy3d!(pointer(B), CUDA.DeviceMemory, pointer(R), CUDA.HostMemory, nb, nb, nb; srcPos=(ix[3], ix[2], ix[1]), srcPitch=size(R, 1) * 4, srcHeight=size(R, 2), dstPitch=nb * 4, dstHeight=nb, async=true)
    CF = CUDA.CUFFT
    BL.PLAN_RFFT[] = X -> (T = eltype(X); h = CF.cufftGetPlan(complex(T), T, size(X), (1, 2, 3)); yd = (size(X, 1) ÷ 2 + 1, size(X, 2), size(X, 3)); CF.CuFFTPlan{complex(T),T,CF.CUFFT_FORWARD,false,3,3,Nothing}(h, size(X), yd, (1, 2, 3), nothing))
    BL.PLAN_BRFFT[] = (X, d) -> (T = eltype(X); yd = (d, size(X, 2), size(X, 3)); h = CF.cufftGetPlan(real(T), T, yd, (1, 2, 3)); CF.CuFFTPlan{real(T),T,CF.CUFFT_INVERSE,false,3,3,Nothing}(h, size(X), yd, (1, 2, 3), nothing))
    BL.PLAN_EXEC[] = (p, X) -> (p isa CF.CuFFTPlan && p.buffer === nothing && typeof(p).parameters[1] <: Real ? (Y = CuArray{typeof(p).parameters[1]}(undef, p.output_size...); CF.unsafe_execute_trailing!(p, X, Y); Y) : p * X)
    BL.PLAN_EXECM[] = (Y, p, X) -> (p isa CF.CuFFTPlan && p.buffer === nothing && typeof(p).parameters[1] <: Real ? (CF.unsafe_execute_trailing!(p, X, Y); Y) : mul!(Y, p, X))
    BL.BL_RECLAIM[] = () -> (GC.gc(); CUDA.reclaim())
    BL.BL_FREEMEM[] = () -> (hard = CUDA.memory_limits()[2]; fr = Int(CUDA.available_memory()) + Int(CUDA.cached_memory()); hard == 0 ? fr : min(fr, Int(hard) - Int(CUDA.used_memory())))
    BL.BL_FREEMEM_HOOK[] = BL.BL_FREEMEM[]; BL.BL_USED_HOOK[] = () -> Int(CUDA.used_memory())
    BL.BL_MEMLOG[] = tag -> println("[BL mem] ", tag, ": free ", round(CUDA.available_memory() / 2^30; digits=2), " GiB, pool used ", round(CUDA.used_memory() / 2^30; digits=2), " GiB")
    BL.BL_MEMLOG_HOOK[] = BL.BL_MEMLOG[]
    get!(ENV, "BL_BLOCKTHREADS", "3")
end
# ---- the cells that are read: per level, the (sorted, 1-based linear) patch indices of the particles of that level and of the crop(s) of the stored species -------------------------------
lin_of(ii, n) = ii[1] + n[1] * ((ii[2] - 1) + n[2] * (ii[3] - 1))
function particle_cells(l, ax, n, dx)          # patch linear index of every particle of level l (in PIDS order)
    ids = get(PIDS, l, Int[]); out = Vector{Int}(undef, length(ids))
    Threads.@threads for k in eachindex(ids)
        p = ids[k]; ii = ntuple(a -> round(Int, (ic.q[a, p] - ax[a][1]) / dx) + 1, 3)
        all(1 .<= ii) && all(ii .<= n) || error("particle outside the patch of level $l")
        out[k] = lin_of(ii, n)
    end
    out
end
"crop description of the stored species at level l: (rg, B, keep, cells) with cells = sorted patch linear indices of the stored crop cells"
function crop_cells(l, st, ax, n, dx)
    hw = level_halfwidth(l); rg = ntuple(a -> crop_rg(ax[a], l, a, hw), 3); cn = ntuple(a -> length(rg[a]), 3)
    if SPARSE && maskm !== nothing && l > maskm.lvl
        keep = level_block_mask(l, st, rg, cn); B = blockB(l); todo = findall(keep); per = Vector{Vector{Int}}(undef, length(todo))
        Threads.@threads for t in eachindex(todo)             # threaded over the blocks (the serial push! loop took > 8 min at L28)
            I = todo[t]; v = Int[]; sizehint!(v, B^3)
            for kk in 1:B, jj in 1:B, ii in 1:B
                c = ((I[1] - 1) * B + ii, (I[2] - 1) * B + jj, (I[3] - 1) * B + kk); all(c .<= cn) || continue
                push!(v, lin_of(ntuple(a -> first(rg[a]) + c[a] - 1, 3), n))
            end
            per[t] = v
        end
        off = cumsum(vcat(0, length.(per))); cells = Vector{Int}(undef, off[end]); Threads.@threads for t in eachindex(per); copyto!(cells, off[t] + 1, per[t], 1, length(per[t])); end; per = nothing
        return (; rg, cn, B, keep, cells=sort!(cells))
    end
    cells = Vector{Int}(undef, prod(cn)); Threads.@threads for kk in 1:cn[3]
        o = (kk - 1) * cn[1] * cn[2]; for jj in 1:cn[2], ii in 1:cn[1]; cells[o + (jj - 1) * cn[1] + ii] = lin_of((first(rg[1]) + ii - 1, first(rg[2]) + jj - 1, first(rg[3]) + kk - 1), n); end
    end
    return (; rg, cn, B=0, keep=nothing, cells=sort!(cells))
end
# fold-in (BL_FOLD, default): the dense part (levels <= BL_BASE) runs per species (own kernel table); the block-local levels of ALL species are ONE pass (one noise cube + forward FFT per block, one kernel multiply per
# species table, BL.gather(...; multi=ctxs)).  The cell lists are the union (stored cells where a crop exists).
function process_level!(st, il, lev, res, sel)
    s = st.s; store = st.store; Vs = st.Vs; plev = st.plev; crops = st.crops; name = st.name; l = lev.level; dx = Lbox / 2.0^l; gi = geoinfo[l]; n = Tuple(lev.n)
    Vs[l] = Float64.(res[3]); G = res[1]
    size(G) == (3, length(sel)) || error("provider returned $(size(G)) for $(length(sel)) cells at level $l")
        if !isempty(gi.part_pos)
            pos = Vector{Int}(undef, length(gi.part_lin)); Threads.@threads for k in eachindex(pos); pos[k] = searchsortedfirst(sel, gi.part_lin[k]); end
            out = zeros(3, length(pos)); Threads.@threads for k in eachindex(pos); for a in 1:3; out[a, k] = G[a, pos[k]]; end; end; plev[l] = out
        end
        if store && haskey(gi, :crop)
            cr = gi.crop; rg = cr.rg; cn = cr.cn; lpos(c) = searchsortedfirst(sel, c)
            if cr.B > 0
                B = cr.B; nb = size(cr.keep); grid = Array{Union{Nothing,Array{Float32,4}},3}(nothing, nb...); todo = findall(cr.keep)
                Threads.@threads for t in eachindex(todo)
                    I = todo[t]; blk = fill(Float32(NaN), B, B, B, 3)
                    for kk in 1:B, jj in 1:B, ii in 1:B
                        c = ((I[1] - 1) * B + ii, (I[2] - 1) * B + jj, (I[3] - 1) * B + kk); all(c .<= cn) || continue
                        q_ = lpos(lin_of(ntuple(a -> first(rg[a]) + c[a] - 1, 3), n)); for a in 1:3; blk[ii, jj, kk, a] = Float32(G[a, q_]); end
                    end
                    grid[I] = blk
                end
                psi = ZL.Species.BlockArr{Float32,4}((cn..., 3), B, grid)
            else
                psi = Array{Float32,4}(undef, cn..., 3)
                Threads.@threads for kk in 1:cn[3]; for jj in 1:cn[2], ii in 1:cn[1]
                    q_ = lpos(lin_of(ntuple(a -> first(rg[a]) + (a == 1 ? ii : a == 2 ? jj : kk) - 1, 3), n)); for a in 1:3; psi[ii, jj, kk, a] = Float32(G[a, q_]); end
                end; end
            end
            crops[l] = (; rg, n=cn, first=ntuple(a -> gi.ax[a][first(rg[a])], 3), dx, psi, delta=nothing, V=Vs[l])
        end
        G = nothing; res = nothing; delete!(lev.fields, :delta); GC.gc(false); lg(@sprintf("  chain %s level %d done (%.0f s)", name, l, time() - st.t0))
        phase("$name L$l")
end
function level_sel(s, gi)           # cells of the species chain at this level (dense part: own list; folded block pass: the union)
    (s in STORE && haskey(gi, :crop)) ? gi.sel_store : gi.sel_part
end
function dense_part(s, m, geoinfo)        # species s: dense DeepDisp up to BL_BASE (+ export of the base fields into its context), then the dense device state is released
    name = string(s); store = s in STORE; w = DD.KAWork(CUDABackend(), Float32); t0 = time()
    ctx = BL.bl_context(dn; l_base=BL_BASE, filt=nothing, order=1, S=48, hH=32, H2=24, B=64); ctx.tf = TABS[s]       # tf before the device state (bl_dev uploads ctx.tf)
    ctx.dev = BL.bl_dev(ctx, w; eng=BL_PANENG[]); push!(BL.ALL_CTX, ctx)
    lays = music_layouts(m); p = DD.deepdisp_provider_ka(lays; order=1, filter=nothing, backend=CUDABackend(), T=Float32, work=w, export_level=BL_BASE, export_cb=BL.bl_capture_ka(ctx))
    prov = BL.bl_provider(p, ctx)
    st = (; s, name, store, ctx, w, m, p, t0, crops=Dict{Int,Any}(), Vs=Dict{Int,Vector{Float64}}(), plev=Dict{Int,Matrix{Float64}}())
    for (il, lev) in enumerate(m.levels)
        l = lev.level; l > BL_BASE && break
        dx = Lbox / 2.0^l; gi = geoinfo[l]; sel = level_sel(s, gi)
        ld = (; level=l, dx, n=lev.n, start=gi.st, shift=m.shift, boxlength=Lbox, delta=ZL.music_delta(lev, 1.0), q_ref, D=1.0, order=1, first=il == 1, sel)
        res = prov(ld); ld = nothing
        process_level!(st, il, lev, res, sel)
    end
    p(:release); BL.BL_RECLAIM[](); phase("$name dense part done")
    for lev in m.levels; lev.level > BL_BASE && delete!(lev.fields, :delta); end
    return st
end
function folded_part!(sts)          # block-local levels of every species in one pass
    cs = [sts[s].ctx for s in RUNS]; m1 = sts[RUNS[1]].m; c = cs[1]; BL.HANDOFF_DONE[] = true
    for (il, lev) in enumerate(m1.levels)
        l = lev.level; l <= BL_BASE && continue
        gi = geoinfo[l]; st1 = gi.st; sel = (haskey(gi, :crop)) ? gi.sel_store : gi.sel_part; ne = length(sel); n = Tuple(lev.n)
        t_p0 = time(); BL.PLAN_TASK[] === nothing ? BL.plan_all!(c) : BL.wait_store(l); BL.HPSCALE[] = 1.0
        org = c.mt.lev[l].p_abs; cells = Matrix{Int64}(undef, 3, ne)
        Threads.@threads for e in 1:ne; @inbounds (s0 = sel[e] - 1; cells[1, e] = org[1] + s0 % n[1]; cells[2, e] = org[2] + (s0 ÷ n[1]) % n[2]; cells[3, e] = org[3] + s0 ÷ (n[1] * n[2])); end
        restr = l == c.mt.levelmax - 1; t_p1 = time()
        outs = BL.gather(c, l, cells; restricted=restr, multi=cs); t_p2 = time()
        dx = Lbox / 2.0^l; nlev = Int64(2)^l; fsh = Int64(2)^(l - c.mt.levelmin); gt = ntuple(d -> mod(Int64(floor(q_ref[d] / dx)), nlev), 3); gs = ntuple(d -> mod(gt[d] + Int64(m1.shift[d]) * fsh, nlev), 3)
        rc = reshape(Int64[gs[1], gs[2], gs[3]], 3, 1); Vr = BL.gather(c, l, rc; restricted=restr, multi=cs)
        for cc in cs; BL.dev_release!(cc.dev); end
        println(Libc.strftime("%H:%M:%S", time()), " [BL] folded level ", l, " (", length(cs), " species): wait_store+cells ", round(t_p1 - t_p0; digits=1), " s, gather ", round(t_p2 - t_p1; digits=1), " s, V gather ", round(time() - t_p2; digits=1), " s"); flush(stdout)
        for (si, s) in enumerate(RUNS)
            V = Vr[si][:, 1]; res = (outs[si] .- V, nothing, V, zeros(3))
            process_level!(sts[s], il, sts[s].m.levels[il], res, sel)
        end
    end
end
function finish_chain!(st)
    crops = st.crops; Vs = st.Vs; plev = st.plev; m = st.m; name = st.name
    Vf = Vs[m.levelmax]
    for (l, c) in crops
        if c.psi isa ZL.Species.BlockArr
            sh = Float32.(c.V .- Vf); for b in c.psi.grid; b === nothing && continue; for a in 1:3; view(b, :, :, :, a) .+= sh[a]; end; end
        else
            for a in 1:3; c.psi[:, :, :, a] .+= Float32(c.V[a] - Vf[a]); end
        end
    end
    pl = zeros(3, size(ic.q, 2))
    for (l, o) in plev; ids = PIDS[l]; for k in eachindex(ids), a in 1:3; pl[a, ids[k]] = o[a, k] + Float32(Vs[l][a] - Vf[a]); end; end
    BL.dev_release!(st.ctx.dev); DD._ka_release!(st.w); GC.gc(true); phase("$name chain end")
    return (; crops, Vfin=Vf, part=pl)
end

chains = Dict{Symbol,Any}(); part = Dict{Symbol,Matrix{Float64}}(); mean_abs = Dict{Symbol,Vector{Float64}}()
Vw = ic.V ./ sum(ic.V)
bl_hooks!()
# the dense hierarchy up to the base level of the first species fixes the level layout; the needed cells are fixed once for all species
RUNS = Symbol.(split(get(ENV, "SPEC_ONLY", "db,Gb,dc,Gc"), ","))
geoinfo = Dict{Int,Any}()
function build_geoinfo!(m)
    for lev in m.levels
        l = lev.level; dx = Lbox / 2.0^l; st = Int64.(ZL.music_true_start(m, l)); n = Tuple(lev.n)
        ax = [_axis_rel(origin, a, q_ref[a], l, dx, st[a] .+ (0:n[a]-1)) for a in 1:3]
        pl = haskey(PIDS, l) ? particle_cells(l, ax, n, dx) : Int[]
        d = Dict{Symbol,Any}(:st => st, :ax => ax, :part_lin => pl, :part_pos => pl)
        d[:sel_part] = sort!(unique(pl))
        if l >= lamr0; cr = crop_cells(l, st, ax, n, dx); d[:crop] = cr; d[:sel_store] = sort!(unique!(vcat(d[:sel_part], cr.cells))); end
        geoinfo[l] = (; (k => v for (k, v) in d)...)
        lg(@sprintf("  cells L%d: %d particle cells%s", l, length(d[:sel_part]), haskey(d, :crop) ? ", " * string(length(d[:crop].cells)) * " crop cells, union " * string(length(d[:sel_store])) : ""))
    end
end
sts = Dict{Symbol,Any}()
for (is, s) in enumerate(RUNS)
    r_ = ZL.music_conv_fields(dn; backend=CUDABackend(), T=CT, wait=false, shift=sh, lmax_conv=BL_BASE, noise=NOISE, tabs=[TABS[s]]); m_ = r_.fields[1]; rt_ = r_.times; r_ = nothing
    phase("conv $s (levels <= $BL_BASE; $(join([@sprintf("%s %.0f", k, v) for (k, v) in sort(collect(rt_); by=first) if v > 5], ", ")))")
    if is == 1
        build_geoinfo!(m_); phase("cells of all levels")
        geo = [(; level=lev.level, dx=Lbox / 2.0^lev.level, n=Tuple(lev.n), start=geoinfo[lev.level].st, sel=haskey(geoinfo[lev.level], :crop) ? geoinfo[lev.level].sel_store : geoinfo[lev.level].sel_part) for lev in m_.levels]
        BL.PLAN_GEO[] = geo; BL.start_plan_async!(BL.bl_context(dn; l_base=BL_BASE, filt=nothing, order=1, S=48, hH=32, H2=24, B=64, dev_w=DD.KAWork(CUDABackend(), Float32), dev_engine=BL_PANENG[]))
    end
    sts[s] = dense_part(s, m_, geoinfo); m_ = nothing
end
folded_part!(sts); phase("folded block pass done")
for s in RUNS
    chains[s] = finish_chain!(sts[s]); part[s] = chains[s].part; GC.gc(false); phase("$s chain + lookup done")
    mean_abs[s] = chains[s].Vfin .+ [sum(Vw .* part[s][a, :]) for a in 1:3]
    lg(@sprintf("  %s: <psi> over the %d particles (absolute, finest frame) = (%.6e, %.6e, %.6e) ; rms local psi' = %.4e", s, length(Vw), mean_abs[s]..., sqrt(mean(abs2, part[s] .- mean(part[s]; dims=2)))))
end

# dm, Gm by linearity (f_c x + f_b y): particle values, frame vectors, means
for (sm_, sc_, sb_) in ((:dm, :dc, :db), (:Gm, :Gc, :Gb))
    part[sm_] = (1 - fbar) .* part[sc_] .+ fbar .* part[sb_]; mean_abs[sm_] = (1 - fbar) .* mean_abs[sc_] .+ fbar .* mean_abs[sb_]
    chains[sm_] = (; crops=Dict{Int,Any}(), Vfin=(1 - fbar) .* chains[sc_].Vfin .+ fbar .* chains[sb_].Vfin, part=part[sm_])
end
valrows = NamedTuple[]      # (the CLASS ratio validation needs the delta crops of the dense species run; not produced by the block-local species)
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
    levels[l] = (; l_amr=l - lamr0, level=l, dx=cc.dx, first=cc.first, n=cc.n,
                 rc=rho(:dc), rb=rho(:db), rm=rho(:dm),                             # (the linear deltas are not stored: -div psi = delta_L to first order)
                 sc=disp(:dc, :dc), sb=disp(:db, :dc), sm=disp(:dm, :dm),            # displacements [h^-1 Mpc] relative to the CDM mean (db includes d_b) / the matter mean
                 vc=vel(:Gc, :Gc), vb=vel(:Gb, :Gc), vm=vel(:Gm, :Gm))              # velocities [km/s]: v_c, v_b rel. to the CDM mean; v_m rel. to the matter mean (control)
    phase("derived L$l (stored species only)")
    lg(@sprintf("  level %d crop %s: %s", l, string(cc.n), join(["rms(1/J-1) $(k) $(@sprintf("%.4e", rms_(getfield(levels[l], k))))" for k in (:rc, :rb, :rm) if getfield(levels[l], k) !== nothing], " ; ")))
end
sp = (; a0, cf, vbc, db_shift, vcm, kx, kp, kx_lin, kp_lin, fb=lt.bg.Ωb / (lt.bg.Ωb + lt.bg.Ωc), levels, xrel_new, prel_new, q_ref, RT, lamr0, lmax, npart=size(ic.q, 2),
      validation=valrows, provenance="species_ics.jl, A_s kernels, ONE PANPHASIA noise, $(now())")
phase("levels assembled"); serialize(joinpath(outdir, "species.jls"), sp); phase("serialize")
lg(@sprintf("wrote %s (levels %s: %s cells); total %.1f s", joinpath(outdir, "species.jls"), string(collect(lamr0:lmax)), join([levels[l].rb isa ZL.Species.BlockArr ? "$(prod(levels[l].n)) (sparse $(ZL.Species.nstored(levels[l].rb)))" : string(prod(levels[l].n)) for l in lamr0:lmax], "/"), time() - T0))
