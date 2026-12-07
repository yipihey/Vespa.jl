# Step 4b driver: DM x, v (MUSIC delta_matter / theta_matter, as ic_all.jl ONLYG) with block-sparse fine levels.
#   julia -t 8 --project=../p10 sp_ic.jl <noise dir> <out dir> <full|mask> <H cells> <lsp: first sparse level> [lamr0=19]
# full: sparse levels tiled over the whole dense box (machinery check, stage A);  mask: tiles of the tier cells + coarsened finer set, dilated by H (stage B).
# Environment: M2G_MIXED (default 1), M2G_ICYML (ics layout for the tier masks, default the L27 production layout), M2G_B (tile edge, 16).
using Printf, Statistics, KernelAbstractions, CUDA, FFTW, Panphasia, Mmap, Serialization
FFTW.set_num_threads(8)
include(joinpath(@__DIR__, "../../src/m2g_ic.jl")); using .M2GIC
include(joinpath(@__DIR__, "../../src/m2g_sparse.jl")); using .M2GSP
include(joinpath(@__DIR__, "../../src/m2g_cosmo.jl")); using .M2GCosmo
import ZoomLPT; const ZL = ZoomLPT; const DD = ZL.DeepDisp; const SP = ZL.Species
using HDF5: attributes
include(joinpath(@__DIR__, "sp_geom.jl"))
const MG_ = M2GIC.M2GMG; const P = Panphasia; const NB = 4
noisedir = ARGS[1]; outdir = ARGS[2]; mode = ARGS[3]; H = parse(Int, ARGS[4]); lsp = parse(Int, ARGS[5]); lamr0 = length(ARGS) >= 6 ? parse(Int, ARGS[6]) : 19
B = parse(Int, get(ENV, "M2G_B", "16")); MIXED = get(ENV, "M2G_MIXED", "1") == "1"
ICS = get(ENV, "M2G_ICYML", "/zpool/nvme/data/tabel_scratch/deepzoom/gas/maskic/l27/ics.h5")
xvdir = joinpath(outdir, "xv"); mkpath(xvdir); be = CUDABackend()
rows = Any[]
spin() = (s = CUDA.stream(); while !CUDA.isdone(s); end)
rss_hwm() = (for l in eachline("/proc/self/status"); startswith(l, "VmHWM") && return parse(Int, split(l)[2]) / 2^20; end; NaN)
function tm(f, name)
    KernelAbstractions.synchronize(be); ts = time(); r = f(); KernelAbstractions.synchronize(be); te = time()
    push!(rows, (; name, t=te - ts)); @printf("[stage] %-30s %8.2f s  (GPU pool used %.2f GiB)\n", name, te - ts, (CUDA.total_memory() - CUDA.free_memory()) / 2^30); flush(stdout); r
end
T00 = time()
# ---------------------------------------------------------------------------------------------------------------- kernels (MUSIC camb_file delta_matter / theta_matter) and cosmology
TFFILE = get(ENV, "M2G_TFFILE", "/zpool/nvme/data/tabel_scratch/music_gpu_port/l27/tf_inside_class.txt")
TABN = parse(Int, get(ENV, "M2G_TABN", string(1 << 20)))
tf1 = DD.read_tf_table(joinpath(noisedir, "tf1.bin")); tfu1 = tf1.u0 + tf1.du * (tf1.n - 1)
RUN = (:Dt, :Tt)
mktab(s) = s === :Dt ? SP.music_file_kernel(TFFILE, :delta_matter; n=TABN, u0=SP.KERNEL_U0, u1=max(SP.KERNEL_U1, tfu1)) : SP.music_file_kernel(TFFILE, :theta_matter; n=TABN, u0=SP.KERNEL_U0, u1=max(SP.KERNEL_U1, tfu1))
TABS = Dict(s => mktab(s) for s in RUN)
cosmo = MusicCosmo(Omega_m=0.3099, Omega_L=0.6900999999999999, H0=67.742, Omega_r=omega_r_music(h=0.67742, Tcmb=2.7255, N_ur=2.046, zero_radiation=false))
vfact, _ = vfact_music(cosmo, 200.0)
@printf("== sp_ic %s mode %s H %d lsp %d B %d mixed %s vfact %.10f\n", noisedir, mode, H, lsp, B, MIXED, vfact)
pm = P.music_meta(noisedir); pe = P.Engine(be)
noise = (l, np) -> (g = P.level_geom(pm, l); Tuple(g.n) == Tuple(np) || error("geom $l"); P.level_noise(pe, g; Tw=Float64, device_gib=16))
FH = Dict{Symbol,Any}(); lmin = 0; lmax = 0; geoT = nothing
FC = get(ENV, "M2G_FCACHE", "")        # cache of the convolved f fields (host) to iterate on the solver without redoing noise+conv
if !isempty(FC) && isfile(joinpath(FC, "f.jls"))
    tm("load f cache") do
        c = Serialization.deserialize(joinpath(FC, "f.jls")); global lmin = c.lmin; global lmax = c.lmax; global geoT = c.geo; global FH = c.FH
    end
else
    tm("noise+conv") do
        rc = DD.music_conv(noisedir; backend=be, T=Float32, wait=false, noise, dc_fix=false, tabs=[TABS[s] for s in RUN])
        meta = rc.meta
        fres = Vector{Any}(undef, length(RUN)); dat_ = rc.data
        @sync for it in eachindex(RUN); Threads.@spawn (fres[it] = DD.music_conv_finish(meta, dat_[it])); end
        for (it, s) in enumerate(RUN); FH[s] = fres[it]; end
        global lmin = meta.levelmin; global lmax = meta.levelmax
        global geoT = Dict(L => (meta.lev[L].p_n, meta.lev[L].p_off) for L in lmin:lmax)
        rc = nothing; GC.gc(); CUDA.reclaim()
        if !isempty(FC); mkpath(FC); Serialization.serialize(joinpath(FC, "f.jls"), (; lmin, lmax, geo=geoT, FH)); end
    end
end
Ls = lmin:lmax
geo = Dict(L => MG_.Geo(geoT[L][1], geoT[L][2]) for L in Ls)
# ---------------------------------------------------------------------------------------------------------------- geometry
m2 = read_m2g_meta(noisedir)
slev = Dict{Int,M2GSP.SLev}()
if mode == "full"
    for L in lsp:lmax; slev[L] = M2GSP.make_slev(geo[L].n, B, M2GSP.full_tiles(geo[L].n, B)); end
else
    dt = test_layout(ICS, lmax)
    cells = Dict(L => local_cells(m2, dt, L) for L in lsp:lmax)
    D = mask_tiles(L -> cells[L], geo, lsp, lmax, B, H)
    for L in lsp:lmax; slev[L] = M2GSP.make_slev(geo[L].n, B, D[L]); end
end
global cellsD = 0; global cellsDense = 0
for L in Ls
    nd = prod(geo[L].n); cd = haskey(slev, L) ? length(slev[L].it) * B^3 : nd; global cellsD += cd; global cellsDense += nd
    @printf("  L%02d box %s  dense %.3e cells  %s %.3e cells (%d tiles + %d ghost)  fill %.3f\n", L, string(geo[L].n), nd, haskey(slev, L) ? "sparse" : "dense ", cd, haskey(slev, L) ? length(slev[L].it) : 0, haskey(slev, L) ? length(slev[L].gt) : 0, cd / nd)
end
@printf("cells total: dense %.3e  sparse-hybrid %.3e  (%.3fx)\n", cellsDense, cellsD, cellsDense / cellsD)
# ---------------------------------------------------------------------------------------------------------------- MG
mg = M2GSP.make_mgs(be, Float64, lmin, lmax, geo, slev; role=MIXED ? :f64 : :full)
m32 = MIXED ? M2GSP.make_mgs(be, get(ENV, "M2G_M32T", "32") == "64" ? Float64 : Float32, lmin, lmax, geo, slev; role=:f32) : nothing
solver = MIXED ? ((m; kw...) -> M2GSP.solve_mixed_sp!(m, m32; kw...)) : ((m; kw...) -> M2GSP.solve_sp!(m; kw...))
function load_f!(A)
    for L in Ls
        if haskey(slev, L); M2GSP.set_ta!(mg.f[L+1], slev[L], Float64.(A[L]))
        else MG_.set_f!(mg, L, Float64.(A[L])); end
    end
end
alloc_like(a, T) = a isa M2GSP.TA ? M2GSP.similar_ta(a, T) : KernelAbstractions.zeros(be, T, size(a)...)
# first-order potentials are kept on the HOST (pinned-free plain arrays; 8 B/cell each) and uploaded level by level: GPU memory = MG state only
struct HL; h::Dict{Int,Any}; end
getlev(x::HL, L) = (a = alloc_like(mg.u[L+1], Float64); copyto!(M2GSP.dat(a), x.h[L]); a)
putlev!(x::HL, L, a) = (x.h[L] = Array(M2GSP.dat(a)); nothing)
function keep_u(tag)
    u1 = HL(Dict(L => Array(M2GSP.dat(mg.u[L+1])) for L in Ls))
    f1 = (a = alloc_like(mg.f[lmax+1], Float64); M2GSP.cpy!(a, mg.f[lmax+1]); a)
    return u1, f1
end
keep = Dict{Symbol,Any}()
M2GSP.PROF[] = get(ENV, "M2G_PROF", "0") == "1"
for s in RUN
    tm("f -> device $s") do; load_f!(FH[s]); end; FH[s] = nothing; GC.gc()
    n1 = tm("MG u1 $s") do; solver(mg; syncf=be -> spin(), tag=string(s)); end
    @printf("  %s: MG cycles %d final dpsi %.3e\n", s, n1[1], n1[2])
    if get(ENV, "M2G_DEBUG_RES", "0") == "1"
        for L in (lmax, lmax - 1, lmax - 4, lmin + 1)
            haskey(slev, L) || continue
            u = mg.u[L+1]; f = mg.f[L+1]; r = alloc_like(u, Float64); g = geo[L]
            MG_.launch(M2GSP.k_resfield!, be, (g.n[3], g.n[2], g.n[1]), r, u, f, exp2(-2.0 * L))
            R = M2GSP.get_ta(r, slev[L]); F = M2GSP.get_ta(f, slev[L]); S = slev[L]
            msk = .!isnan.(R); rr = abs.(R[msk]); ff = abs.(F[msk])
            @printf("[dbg] L%d cells %d  rms res %.3e rms f %.3e max res %.3e\n", L, length(rr), sqrt(sum(abs2, rr) / length(rr)), sqrt(sum(abs2, ff) / length(ff)), maximum(rr))
            # distance (in tiles) to the boundary of D
            iset = Set(S.it); dist = Dict{NTuple{3,Int},Int}(); fr = NTuple{3,Int}[]
            for t in S.it
                for dz in -1:1, dy in -1:1, dx in -1:1
                    (t[1] + dx, t[2] + dy, t[3] + dz) in iset || (dist[t] = 1; push!(fr, t); @goto nx)
                end
                @label nx
            end
            while !isempty(fr)
                nf = NTuple{3,Int}[]
                for t in fr, dz in -1:1, dy in -1:1, dx in -1:1
                    q = (t[1] + dx, t[2] + dy, t[3] + dz); (q in iset && !haskey(dist, q)) && (dist[q] = dist[t] + 1; push!(nf, q))
                end
                fr = nf
            end
            sums = Dict{Int,Tuple{Float64,Int}}()
            for (sl, t) in enumerate(S.it)
                x0 = t[1] * B; y0 = t[2] * B; z0 = t[3] * B; dd = min(dist[t], 6)
                blk = view(R, z0+1:min(z0 + B, g.n[3]), y0+1:min(y0 + B, g.n[2]), x0+1:min(x0 + B, g.n[1]))
                a, nn = get(sums, dd, (0.0, 0)); sums[dd] = (a + sum(abs2, blk), nn + length(blk))
            end
            println("[dbg]   rms res by tile distance: ", join([@sprintf("d%d %.2e (%d)", k, sqrt(v[1] / v[2]), v[2]) for (k, v) in sort(collect(sums))], "  "))
            # location of the max
            ci = argmax(abs.(replace(R, NaN => 0.0))); println("[dbg]   max at (k,j,i)=", Tuple(ci) .- 1)
        end
        error("debug exit")
    end
    keep[s] = keep_u(s)
    if M2GSP.PROF[]
        println("[prof] kernel time by name for the solve of $s (sync after every launch):")
        for (k, v) in sort(collect(M2GSP.PROFT); by=x -> -x[2][1]); @printf("[prof]   %-16s %8.2f s %8d launches %8.1f us/launch\n", k, v[1], v[2], 1e6 * v[1] / v[2]); end
        empty!(M2GSP.PROFT)
        get(ENV, "M2G_PROF_EXIT", "1") == "1" && error("profile exit")
    end
end
# ---------------------------------------------------------------------------------------------------------------- DM (MUSIC x_from_delta branch: v from theta, x from delta, each with its own 2LPT term)
f2fin = alloc_like(mg.f[lmax+1], Float64)          # finest-level 2LPT source (the other levels live in mg.f only: saves 8 B/cell)
function lpt2!(uin, tag)
    tm("src2 $tag") do
        for L in Ls
            g = geo[L]; M2GSP.zer!(mg.f[L+1])
            MG_.launch(M2GIC.k_src2!, be, (g.n[3], g.n[2], g.n[1]), mg.f[L+1], getlev(uin, L), (2.0^L)^2 / 144.0)
        end
        for L in lmax:-1:lmin+1; M2GSP.restrict!(mg, mg.f[L+1], mg.f[L], geo[L]); end
        m = M2GSP.level_mean(mg.f[lmin+1], geo[lmin])
        for L in Ls; M2GSP.sub_const!(be, mg.f[L+1], geo[L], m); end
        M2GSP.cpy!(f2fin, mg.f[lmax+1])
    end
    n = tm("MG u2 $tag") do; solver(mg; syncf=be -> spin(), tag="u2" * tag); end
    @printf("  u2(%s): MG cycles %d final dpsi %.3e\n", tag, n[1], n[2])
    return n
end
u1x, f1x = keep[:Dt]; u1v, f1v = keep[:Tt]
fin = geo[lmax]
if haskey(slev, lmax)
    ts = slev[lmax].it; lo = ntuple(a -> minimum(t[a] for t in ts) * B, 3); hi = ntuple(a -> min(maximum(t[a] for t in ts) * B + B, fin.n[a]), 3)
else lo = (0, 0, 0); hi = fin.n; end
nbb = ntuple(a -> hi[a] - lo[a], 3)
@printf("hybrid bbox of the finest level: lo %s n %s  (dense %s)\n", string(lo), string(nbb), string(fin.n))
hy = nothing
mkhy() = (global hy; hy === nothing && (hy = M2GIC.make_hybrid(be, Float32, maximum(nbb))); hy)
xvd = xvdir
outbuf = Dict(L => alloc_like(mg.u[L+1], Float32) for L in Ls)       # one component at a time (4 B/cell)
function dump_level(path, a, L)
    g = geo[L]; dims = (g.n[3] + 2NB, g.n[2] + 2NB, g.n[1] + 2NB)
    if a isa M2GSP.TA
        s = slev[L]; open(path, "w") do io; truncate(io, prod(dims) * 4); end
        H_ = Array(a.d)
        A = open(io -> Mmap.mmap(io, Array{Float32,3}, dims; shared=true), path, "r+")
        for (sl, t) in enumerate(s.it)
            x0 = t[1] * B; y0 = t[2] * B; z0 = t[3] * B
            nxx = min(B, g.n[1] - x0); nyy = min(B, g.n[2] - y0); nzz = min(B, g.n[3] - z0)
            view(A, z0+NB+1:z0+NB+nzz, y0+NB+1:y0+NB+nyy, x0+NB+1:x0+NB+nxx) .= view(H_, 1:nzz, 1:nyy, 1:nxx, sl)
        end
        Mmap.sync!(A); finalize(A)
    else
        open(io -> write(io, Array(a)), path, "w")
    end
end
function out_comp!(nm, c, u1c, ffin, scale)
    h = mkhy()
    o = outbuf[lmax]
    M2GSP.hybrid_sp!(h, o, ffin, lo, nbb, c)
    M2GSP.scale_all!(be, o, 1.0 / 2.0^lmax)
    M2GSP.fd6_sp!(be, o, getlev(u1c, lmax), geo[lmax], lmax, c; scale)
    for L in lmin:lmax-1
        M2GSP.zer!(outbuf[L]); M2GSP.fd6_sp!(be, outbuf[L], getlev(u1c, L), geo[L], L, c; scale)
    end
    M2GSP.restrict!(mg, outbuf[lmax], outbuf[lmax-1], geo[lmax])
    m = M2GSP.level_mean(outbuf[lmin], geo[lmin]); M2GSP.sub_const!(be, outbuf[lmin], geo[lmin], m)
    KernelAbstractions.synchronize(be)
    tdump = @elapsed for L in lamr0:lmax; dump_level(joinpath(xvd, @sprintf("%s_%d_L%02d.f32", nm, c, L)), outbuf[L], L); end
    tdumps[1] += tdump
end
tdumps = [0.0]
n2v = lpt2!(u1v, "v")
fvfin = alloc_like(mg.f[lmax+1], Float64)
tm("combine v") do
    for L in Ls
        a = M2GSP.dat(mg.u[L+1]); ca = getlev(u1v, L); c = M2GSP.dat(ca); @. c = c + a * (6.0 / 7.0); putlev!(u1v, L, ca)
    end
    a = M2GSP.dat(f2fin); b = M2GSP.dat(fvfin); x1 = M2GSP.dat(f1v); @. b = x1 + a * (6.0 / 7.0)
end
t0 = time(); tm("hybrid+FD+coarsen v (all comps, excl dump)") do; for c in 0:2; out_comp!("v", c, u1v, fvfin, vfact); end; end
n2x = lpt2!(u1x, "x")
tm("combine d") do
    for L in Ls
        a = M2GSP.dat(mg.u[L+1]); ca = getlev(u1x, L); c = M2GSP.dat(ca); @. c = c + a * (3.0 / 7.0); putlev!(u1x, L, ca)
    end
    a = M2GSP.dat(f2fin); b = M2GSP.dat(fvfin); x1 = M2GSP.dat(f1x); @. b = x1 + a * (3.0 / 7.0)
end
tm("hybrid+FD+coarsen d (all comps, excl dump)") do; for c in 0:2; out_comp!("x", c, u1x, fvfin, 1.0); end; end
@printf("dump time (in the two stages above): %.1f s\n", tdumps[1])
@printf("GPU stages done; pool used %.2f GiB; wall %.1f s\n", (CUDA.total_memory() - CUDA.free_memory()) / 2^30, time() - T00)
open(joinpath(xvdir, "DONE"), "w") do io; println(io, "x v dumped"); end
println("STAGES_TSV"); for r in rows; @printf("%s\t%.3f\n", r.name, r.t); end
@printf("sp_ic total %.1f s; host RSS HWM %.1f GiB; GPU pool now %.2f GiB\n", time() - T00, rss_hwm(), (CUDA.total_memory() - CUDA.free_memory()) / 2^30)
println("===== DONE =====")
