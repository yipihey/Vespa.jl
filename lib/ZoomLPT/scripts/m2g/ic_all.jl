# Step 3/final driver: DM + species ICs from ONE noise pass, one MG solve per distinct right-hand side.
#   noise -> conv (4 species kernels dc, db, Gc, Gb)  -> MG solve + psi of each species (Gc, Gb kept)  -> DM first-order potential
#   u1 = (c/h/vfact)(w_c u_Gc + w_b u_Gb)   [MUSIC's theta_matter = ((Om-Ob) Tv_c + Ob Tv_b)/Om on the CLASS velocity columns; w_c = (Om-Ob)/Om, w_b = Ob/Om]
#   -> MUSIC 2LPT source, ONE more solve (u2), hybrid + FD6 outputs x = grad(u1 - 3/7 u2), v = vfact grad(u1 + 6/7 u2).
# psi_s (box units, padded level boxes) for dc, db, Gc, Gb are dumped for species_post.jl, x/v for ics_write.jl (same file formats as species_gpu.jl / l27_stream.jl).
#   env: M2G_MIXED=1 (default; 0 = Float64 V-cycles), M2G_TABN (kernel table nodes, default 2^20), SPEC_GROUP, M2G_RAD=1
#   flock gpu.lock numactl --cpunodebind=6 --preferred=6 julia -t 8 --project=lib/ZoomLPT/scripts/p10 ic_all.jl <noise dir> <total device budget GiB> <out dir> [lamr0=19]
using Printf, Statistics, KernelAbstractions, CUDA, FFTW, Panphasia
FFTW.set_num_threads(8)
include(joinpath(@__DIR__, "../../src/m2g_ic.jl")); using .M2GIC
include(joinpath(@__DIR__, "../../src/m2g_cosmo.jl")); using .M2GCosmo
include(joinpath(@__DIR__, "cuda_hooks.jl"))
import ZoomLPT; const ZL = ZoomLPT; const DD = ZL.DeepDisp; const SP = ZL.Species
include(joinpath(@__DIR__, "..", "p13b", "lin13.jl"))
const MG_ = M2GIC.M2GMG; const M = MG_.M2GStore; const P = Panphasia; const NB = 4
noisedir = ARGS[1]; TOT = parse(Float64, ARGS[2]) * 2^30; outdir = ARGS[3]; lamr0 = length(ARGS) >= 4 ? parse(Int, ARGS[4]) : 19
XDELTA = get(ENV, "M2G_XFROM", "delta") == "delta"      # DM displacement from the DENSITY transfer (dc, db), velocity from the VELOCITY transfer (Gc, Gb); M2G_XFROM=theta: MUSIC's single-field 2LPT branch (x and v both from theta)
MIXED = get(ENV, "M2G_MIXED", "1") == "1"; TABN = parse(Int, get(ENV, "M2G_TABN", string(1 << 20)))
FINE = get(ENV, "M2G_COVERED", "mg") == "fine" ? lamr0 : 0       # covered cells = 8-mean of the finest covering level, done on the device (dumps are then read with cmode mg)
xvdir = joinpath(outdir, "xv"); psidir = joinpath(outdir, "psi"); mkpath(xvdir); mkpath(psidir); be = CUDABackend()
rows = Any[]; stores = Ref{Any}(nothing)
rss_hwm() = (for l in eachline("/proc/self/status"); startswith(l, "VmHWM") && return parse(Int, split(l)[2]) / 2^20; end; NaN)
spin() = (s = CUDA.stream(); while !CUDA.isdone(s); end)
function tmrec(f, name, be)
    KernelAbstractions.synchronize(be); st = stores[]; b0 = st === nothing ? nothing : copy(st.st); ts = time(); r = f(); KernelAbstractions.synchronize(be); te = time()
    d(k) = st === nothing ? 0.0 : st.st[k] - b0[k]
    push!(rows, (; name, ts, te)); @printf("[stage] %-26s %8.2f s  H2D %6.2f GB  D2H %6.2f GB\n", name, te - ts, d(:h2d_bytes) / 1e9, d(:d2h_bytes) / 1e9); flush(stdout); return r
end
T00 = time()
DBG = get(ENV, "M2G_DBG", "0") == "1"
# ---------------------------------------------------------------------------------------------------------------- kernels (A_s normalisation, CLASS species)
a0 = 1 / 201.0; h = 0.67742; cf = 299792.458 / h; Om = 0.3099; Ob = 0.048891054; wc = (Om - Ob) / Om; wb = Ob / Om
bg, lt = load_lin13()
tf1 = DD.read_tf_table(joinpath(noisedir, "tf1.bin")); tfu1 = tf1.u0 + tf1.du * (tf1.n - 1)
DMDIRECT = get(ENV, "M2G_DMDIRECT", "0") == "1"       # DM u1 by its own solve of the combined f (the validated reference path) instead of the linear combination of the species u
# DM transfer functions (XDELTA): M2G_DMTF=music (default) = MUSIC's own camb_file kernels delta_matter / theta_matter (file spline, SP.music_file_kernel; validated 1e-14 vs MUSIC's kern_0/kern_3 dumps) for the DM x and v;
# M2G_DMTF=class = linear combinations of the CLASS species solutions (differs from MUSIC's spline interpolation by 1.8e-4 rms, 5e-4 max in k = 0.1-1 h/Mpc).  M2G_TFFILE = the camb_file.
DMTF = XDELTA ? get(ENV, "M2G_DMTF", "music") : "class"
TFFILE = get(ENV, "M2G_TFFILE", "/zpool/nvme/data/tabel_scratch/music_gpu_port/l27/tf_inside_class.txt")
ONLYDM = get(ENV, "M2G_ONLYG", "0") == "1"       # DM only (no species): music -> (Dt, Tt); class -> (Gc, Gb)
RUN = ONLYDM ? (DMTF == "music" ? (:Dt, :Tt) : (:Gc, :Gb)) : (DMTF == "music" ? (:Gc, :Gb, :dc, :db, :Dt, :Tt) : (:Gc, :Gb, :dc, :db))
mktab(s) = s === :Dt ? SP.music_file_kernel(TFFILE, :delta_matter; n=TABN, u0=SP.KERNEL_U0, u1=max(SP.KERNEL_U1, tfu1)) : s === :Tt ? SP.music_file_kernel(TFFILE, :theta_matter; n=TABN, u0=SP.KERNEL_U0, u1=max(SP.KERNEL_U1, tfu1)) :
    SP.kernel_table(lt, s, a0; n=TABN, u1=max(SP.KERNEL_U1, tfu1), ref=tf1)
TABS = Dict(s => mktab(s) for s in RUN)
RAD = get(ENV, "M2G_RAD", "1") == "1"
cosmo = MusicCosmo(Omega_m=0.3099, Omega_L=0.6900999999999999, H0=67.742, Omega_r=omega_r_music(h=0.67742, Tcmb=2.7255, N_ur=2.046, zero_radiation=!RAD))
vfact, _ = vfact_music(cosmo, 200.0)
@printf("== ic_all %s budget %.1f GiB  mixed=%s  tabn=%d  vfact %.10f  w_c %.8f w_b %.8f\n", noisedir, TOT / 2^30, MIXED, TABN, vfact, wc, wb)
pm = P.music_meta(noisedir); pe = P.Engine(be)
NTW = get(ENV, "M2G_NOISE_TW", "64") == "32" ? Float32 : Float64      # PANPHASIA FFT working precision (the cell evaluation stays Float64); 32 = faster, gated vs 64 by the species/DM comparison
ntimer = Dict{String,Float64}()
noise = (l, np) -> (g = P.level_geom(pm, l); Tuple(g.n) == Tuple(np) || error("geom $l"); P.level_noise(pe, g; Tw=NTW, device_gib=16, timer=ntimer))
FH = Dict{Symbol,Any}(); meta = nothing
tmrec("noise+conv", be) do
    rc = DD.music_conv(noisedir; backend=be, T=Float32, wait=false, noise, dc_fix=false, tabs=[TABS[s] for s in RUN])
    println("music_conv times: ", rc.times, "  panphasia timer: ", ntimer); global meta = rc.meta
    # AUDIT (halo study): M2G_YCROP=<noise dir of a LARGER geometry> replaces each level's convolved+spliced TF field y_L by the crop of the
    # large-geometry y_L (BEFORE coarsen/cut/normalise, so f stays FAS-consistent); the Poisson/MG geometry stays this run's -> isolates f vs MG geometry.
    # M2G_YCROP_LMIN (default levelmin+1): only levels >= this are substituted.
    if haskey(ENV, "M2G_YCROP")
        ydir = ENV["M2G_YCROP"]; pmB = P.music_meta(ydir)
        noiseB = (l, np) -> (g = P.level_geom(pmB, l); Tuple(g.n) == Tuple(np) || error("geomB $l"); P.level_noise(pe, g; Tw=NTW, device_gib=16))
        rB = DD.music_conv(ydir; backend=be, T=Float32, wait=false, noise=noiseB, dc_fix=false, tabs=[TABS[s] for s in RUN])
        l0 = parse(Int, get(ENV, "M2G_YCROP_LMIN", string(rc.meta.levelmin + 1)))
        for it in eachindex(RUN), l in l0:rc.meta.levelmax
            a = rc.meta.lev[l]; b = rB.meta.lev[l]
            rel = ntuple(r -> (x = mod(a.tf_abs[r] - b.tf_abs[r], 2^l); x >= 2^(l - 1) ? x - 2^l : x), 3)
            all(r -> rel[r] >= 0 && rel[r] + a.tf_n[r] <= b.tf_n[r], 1:3) || error("YCROP L$l: box not inside: rel $rel")
            Y = rB.data[it][l]; X = rc.data[it][l]; size(X) == (a.tf_n[3], a.tf_n[2], a.tf_n[1]) || error("YCROP L$l: size $(size(X))")
            d = maximum(abs, X .- Y[rel[3]+1:rel[3]+a.tf_n[3], rel[2]+1:rel[2]+a.tf_n[2], rel[1]+1:rel[1]+a.tf_n[1]])
            X .= Y[rel[3]+1:rel[3]+a.tf_n[3], rel[2]+1:rel[2]+a.tf_n[2], rel[1]+1:rel[1]+a.tf_n[1]]
            @printf("YCROP L%02d rel %s  max|y_small - y_large| %.3e\n", l, rel, d)
        end
        rB = nothing; GC.gc()
    end
    tfin = time(); mc = meta; dat = rc.data     # the four finishes (coarsen / cut / normalise, host) are independent: run them concurrently
    fres = Vector{Any}(undef, length(RUN)); @sync for it in eachindex(RUN); Threads.@spawn (fres[it] = DD.music_conv_finish(mc, dat[it])); end
    for (it, s) in enumerate(RUN); FH[s] = fres[it]; end
    println("music_conv_finish x", length(RUN), " (parallel): ", round(time() - tfin, digits=2), " s")
    rc = nothing; GC.gc(); CUDA.reclaim()
end
lmin, lmax = meta.levelmin, meta.levelmax; Ls = lmin:lmax
geo = Dict(L => MG_.Geo(meta.lev[L].p_n, meta.lev[L].p_off) for L in Ls)
open(joinpath(psidir, "meta.txt"), "w") do io; println(io, "lamr0 $lamr0\nlmax $lmax\nlmin $lmin"); end
gL = geo[lmax]; Nh = maximum(gL.n) + 64; hy_bytes = Nh^3 * 4 + (Nh ÷ 2 + 1) * Nh^2 * 8 + Nh^3 * 4
slack = 2.0 * 2^30; budget_mg = Int(floor(TOT - slack)); budget_hy = Int(floor(TOT - slack - hy_bytes))
hk = CudaHooks(); store = M.Cache(hk, budget_mg); stores[] = store; M.reset_stats!(store)
mg = MG_.make_mg(be, Float64, lmin, lmax, geo; store)
m32 = MIXED ? MG_.make_mg(be, Float32, lmin, lmax, geo; store) : nothing
solver = MIXED ? ((m; kw...) -> MG_.solve_mixed!(m, m32; kw...)) : ((m; kw...) -> MG_.solve!(m; kw...))
dvL = NTuple{3,Int}[MG_.dims(mg.geo[L+1]) for L in 1:lmax]; dv1 = NTuple{3,Int}[MG_.dims(mg.geo[lmax+1])]
outb = [M.LevelVec(store, Symbol(:psi_out, c), Float32, dvL) for c in 1:3]
keepu = Dict(s => (M.LevelVec(store, Symbol(:keep_u, s), Float64, dvL), M.LevelVec(store, Symbol(:keep_f, s), Float64, dv1)) for s in (XDELTA ? (DMTF == "music" ? RUN : (:dc, :db, :Gc, :Gb)) : (:Gc, :Gb)))
shared = M2GIC.psi_bufs(mg, geo, store; out=outb)
bufs = Dict(s => (haskey(keepu, s) ? (; u1=keepu[s][1], f1fin=keepu[s][2], out=outb) : shared) for s in RUN)
mkh = () -> (M.drain!(store); store.budget = budget_hy; M.make_room!(store, 0); M.drain!(store); M2GIC.make_hybrid(be, Float32, maximum(gL.n)))
freeh = hy -> (CUDA.unsafe_free!(hy.cube); CUDA.unsafe_free!(hy.Fc); GC.gc(); CUDA.reclaim(); store.budget = budget_mg)
# ---------------------------------------------------------------------------------------------------------------- stages
sc(f) = M.scoped(f, store)
function do_species(s)
    auxdm = s in (:Dt, :Tt)       # DM-only kernels: u1 and f only (no psi output / dump)
    tmrec("f -> slots $s", be) do; for L in Ls; MG_.set_f!(mg, L, Float64.(FH[s][L])); end; end
    (DMDIRECT && s in (:Gc, :Gb)) || (FH[s] = nothing); GC.gc()
    ns, out = tmrec("MG+psi $s", be) do
        M2GIC.run_psi_stream!(mg, geo, store, mkh, bufs[s]; solve_kw=(; syncf=be -> spin()), tm=(f, nm, be) -> f(), freehybrid=freeh, solver, fine_to=FINE, psi=!auxdm)
    end
    @printf("  %s: MG cycles %d final dpsi %.3e\n", s, ns[1], ns[2])
    auxdm && return
    tmrec("dump psi $s", be) do
        for L in lamr0:lmax, c in 1:3
            A = M.host_get!(out[c], L); open(io -> write(io, A), joinpath(psidir, @sprintf("%s_%d_L%02d.f32", s, c - 1, L)), "w")
        end
    end
    open(joinpath(psidir, "$(s).done"), "w") do io; println(io, "ok"); end          # species_post.jl gathers this species while the GPU continues
end
# DM: u1 = (c/h/vfact)(w_c u_Gc + w_b u_Gb) (linear combination of the Gc, Gb solutions; the f of the hybrid correction likewise), then MUSIC's 2LPT with ONE more solve.
# M2G_DMDIRECT=1: u1 from its own solve of the combined f instead (the reference path; identical to 2e-12 rel, gated)
function do_dm()
    u1 = M.LevelVec(store, :u1d, Float64, dvL); f1 = M.LevelVec(store, :f1d, Float64, dv1)
    al = cf / vfact * wc; be_ = cf / vfact * wb
    if DMTF == "music"
        # MUSIC's own transfer functions: u1x = u[delta_matter] (displacement + 2LPT source), u1v = u[theta_matter] (velocity); each with its own 2LPT term (MUSIC passes 1 and 2)
        ns, outx, outv, ex = M2GIC.run_ic_stream!(mg, geo, store, mkh, vfact; solve_kw=(; syncf=be -> spin()), tm=tmrec, freehybrid=freeh, solver, u1in=keepu[:Dt][1], f1in=keepu[:Dt][2], u1v=keepu[:Tt][1], f1v=keepu[:Tt][2], fine_to=FINE)
    elseif DMDIRECT
        tmrec("f -> slots DM", be) do; for L in Ls; MG_.set_f!(mg, L, al .* Float64.(FH[:Gc][L]) .+ be_ .* Float64.(FH[:Gb][L])); end; end
        ns, outx, outv, ex = M2GIC.run_ic_stream!(mg, geo, store, mkh, vfact; solve_kw=(; syncf=be -> spin()), tm=tmrec, freehybrid=freeh, solver, fine_to=FINE)
    else
        tmrec("DM u1 = comb(Gc,Gb)", be) do
            for L in Ls; sc() do; a = M.ro(keepu[:Gc][1], L); b = M.ro(keepu[:Gb][1], L); o = u1[L]; @. o = al * a + be_ * b; end; end
            sc() do; a = M.ro(keepu[:Gc][2], 1); b = M.ro(keepu[:Gb][2], 1); o = f1[1]; @. o = al * a + be_ * b; end
        end
        if XDELTA
            # x from the density transfer: u1x = w_c u_dc + w_b u_db (box-unit displacement potentials, coefficient 1), v from u1 above; 2LPT source from u1x
            wbx = lt.bg.Ωb / (lt.bg.Ωb + lt.bg.Ωc); wcx = 1 - wbx      # CLASS d_tot (MUSIC's delta_matter column) weights cdm + baryons only (no massive nu): Omega_c/(Omega_c+Omega_b); NOT the theta weights (Om-Ob)/Om
            u1x = M.LevelVec(store, :u1x, Float64, dvL); f1x = M.LevelVec(store, :f1x, Float64, dv1)
            tmrec("DM u1x = comb(dc,db)", be) do
                for L in Ls; sc() do; a = M.ro(keepu[:dc][1], L); b = M.ro(keepu[:db][1], L); o = u1x[L]; @. o = wcx * a + wbx * b; end; end
                sc() do; a = M.ro(keepu[:dc][2], 1); b = M.ro(keepu[:db][2], 1); o = f1x[1]; @. o = wcx * a + wbx * b; end
            end
            ns, outx, outv, ex = M2GIC.run_ic_stream!(mg, geo, store, mkh, vfact; solve_kw=(; syncf=be -> spin()), tm=tmrec, freehybrid=freeh, solver, u1in=u1x, f1in=f1x, u1v=u1, f1v=f1, fine_to=FINE)
        else
            ns, outx, outv, ex = M2GIC.run_ic_stream!(mg, geo, store, mkh, vfact; solve_kw=(; syncf=be -> spin()), tm=tmrec, freehybrid=freeh, solver, u1in=u1, f1in=f1, fine_to=FINE)
        end
    end
    @printf("  DM: u2(x) MG cycles %d final dpsi %.3e\n", ns[2][1], ns[2][2]); ns[3] === nothing || @printf("  DM: u2(v) MG cycles %d final dpsi %.3e\n", ns[3][1], ns[3][2])
    tmrec("dump x,v", be) do
        for L in Ls, c in 1:3, (nm, vec) in (("x", outx), ("v", outv))
            A = M.host_get!(vec[c], L); open(io -> write(io, A), joinpath(xvdir, @sprintf("%s_%d_L%02d.f32", nm, c - 1, L)), "w")
        end
    end
    open(joinpath(xvdir, "DONE"), "w") do io; println(io, "x v dumped"); end       # the CPU stage (ics_write.jl) can start while dc, db are still being solved
end
# order: Gc, Gb (needed by the DM), the DM (x, v), then dc, db (psi only) -- ics_write.jl overlaps with the dc, db solves
if XDELTA && DMTF == "music"
    for s in (:Dt, :Tt); do_species(s); end
    do_dm()
    for s in RUN; s in (:Dt, :Tt) || do_species(s); end       # species psi dumps (ics_write.jl overlaps with them)
elseif XDELTA
    all(s -> s in RUN, (:dc, :db, :Gc, :Gb)) && !DMDIRECT || error("M2G_XFROM=delta needs all four species and no M2G_DMDIRECT")
    for s in (:Gc, :Gb, :dc, :db); do_species(s); end       # (the DM needs all four u1)
    do_dm()
else
    for s in (:Gc, :Gb); s in RUN && do_species(s); end
    do_dm()
    for s in (:dc, :db); s in RUN && do_species(s); end
end
open(joinpath(outdir, "DONE"), "w") do io; println(io, "all dumped"); end
tot = time() - T00
println("STAGES_TSV"); for r in rows; @printf("%s\t%.3f\n", r.name, r.te - r.ts); end
@printf("ic_all total %.1f s (GPU stages; process wall incl. startup excluded) ; host RSS HWM %.1f GiB ; cache stats %s\n", tot, rss_hwm(), join(["$k=$(round(v, digits=2))" for (k, v) in sort(collect(M.stats(store)))], " "))
println("===== DONE =====")
