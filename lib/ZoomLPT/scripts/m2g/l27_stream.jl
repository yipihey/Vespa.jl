# P6b: L27 (production region, padding 26) end to end with level streaming: GPU PANPHASIA noise -> conv -> f (host) -> streamed MG u1 / 2LPT / u2 / FD+hybrid -> x, v,
# gated against MUSIC2 (gpuref dump, MUSIC_DUMP_TAGS x,v,u1@27,f@27).
#   julia -t 8 l27_stream.jl <ref dump dir> <total device budget GiB> <mg type Float64|Float32> <out dir>
using Printf, Statistics, KernelAbstractions, CUDA, FFTW, Panphasia
FFTW.set_num_threads(8)
include(joinpath(@__DIR__, "../../src/m2g_ic.jl")); using .M2GIC
include(joinpath(@__DIR__, "../../src/m2g_cosmo.jl")); using .M2GCosmo
include(joinpath(@__DIR__, "cuda_hooks.jl"))
import ZoomLPT; const DD = ZoomLPT.DeepDisp
const MG_ = M2GIC.M2GMG; const M = MG_.M2GStore; const P = Panphasia; const NB = 4
refdir = ARGS[1]; TOT = parse(Float64, ARGS[2]) * 2^30; Tm = length(ARGS) >= 3 && ARGS[3] == "Float32" ? Float32 : Float64
noisedir = get(ENV, "M2G_NOISEDIR", "/zpool/nvme/data/tabel_scratch/music_gpu_port/l27/noise26/dump")
be = CUDABackend()
pool = CUDA.pool_create(CUDA.device())
poolhigh() = Float64(CUDA.attribute(UInt64, pool, CUDA.MEMPOOL_ATTR_USED_MEM_HIGH))
poolreset!() = CUDA.attribute!(pool, CUDA.MEMPOOL_ATTR_USED_MEM_HIGH, UInt64(0))
rss_hwm() = (for l in eachline("/proc/self/status"); startswith(l, "VmHWM") && return parse(Int, split(l)[2]) / 2^20; end; NaN)
rows = Any[]
stores = Ref{Any}(nothing)
function tmrec(f, name, be)
    KernelAbstractions.synchronize(be)
    st = stores[]; b0 = st === nothing ? nothing : copy(st.st)
    poolreset!(); ts = time(); r = f(); KernelAbstractions.synchronize(be); te = time()
    d(k) = st === nothing ? 0.0 : st.st[k] - b0[k]
    push!(rows, (; name, ts, te, h2d=d(:h2d_bytes), d2h=d(:d2h_bytes), block=d(:t_block) + d(:t_sync_d2h), high=poolhigh()))
    @printf("[stage] %-18s %8.2f s  H2D %6.2f GB  D2H %6.2f GB  host-blocked %6.2f s  pool-high %6.2f GiB\n", name, te - ts, d(:h2d_bytes) / 1e9, d(:d2h_bytes) / 1e9, d(:t_block) + d(:t_sync_d2h), poolhigh() / 2^30)
    return r
end
function rel_rms(Apad, b)      # Apad: padded (nz+8, ny+8, nx+8) array of any eltype vs b interior (nz,ny,nx) Float64
    nz, ny, nx = size(b); num = zeros(nx); den = zeros(nx)
    Threads.@threads for i in 1:nx
        a = 0.0; c = 0.0
        @inbounds for j in 1:ny, k in 1:nz
            x = Float64(Apad[k+NB, j+NB, i+NB]); y = b[k, j, i]; a += (x - y)^2; c += y^2
        end
        num[i] = a; den[i] = c
    end
    return sqrt(sum(num) / sum(den))
end
rel_rms_int(A, b) = (num = 0.0; den = 0.0; for i in eachindex(A); num += (A[i] - b[i])^2; den += b[i]^2; end; sqrt(num / den))
function readref(tag, L, n)
    A = Array{Float64,3}(undef, n[3], n[2], n[1]); open(io -> read!(io, A), joinpath(refdir, @sprintf("%s_L%02d.f64", tag, L))); A
end

# ---------------------------------------------------------------------------------------------------------------- noise + conv + f (host)
println("== L27 streamed P6b  total device budget ", TOT / 2^30, " GiB, mg type ", Tm)
pm = P.music_meta(noisedir); pe = P.Engine(be)
noise = (l, np) -> (g = P.level_geom(pm, l); Tuple(g.n) == Tuple(np) || error("geom $l"); P.level_noise(pe, g; Tw=Float64, device_gib=16))
rc = tmrec("noise+conv", be) do
    DD.music_conv(noisedir; backend=be, T=Float32, wait=false, noise, dc_fix=false, tfs=[get(ENV, "M2G_TF", "tf1.bin")])
end
println("music_conv times: ", rc.times)
meta = rc.meta; lmin, lmax = meta.levelmin, meta.levelmax; Ls = lmin:lmax
fh = tmrec("finish(host)", be) do
    DD.music_conv_finish(meta, rc.data[1])
end
rc = nothing; GC.gc(); CUDA.reclaim()
geo = Dict(L => MG_.Geo(meta.lev[L].p_n, meta.lev[L].p_off) for L in Ls)
for L in Ls; size(fh[L]) == (geo[L].n[3], geo[L].n[2], geo[L].n[1]) || error("f size L$L"); end
NOREF = haskey(ENV, "M2G_NOREF")     # production runs: no MUSIC reference dump (the CLASS-TF / A_s configuration has none at L27)
NOREF || (rf = rel_rms_int(fh[lmax], readref("f", lmax, geo[lmax].n)); @printf("f L%d vs MUSIC rel rms %.3e\n", lmax, rf))

# ---------------------------------------------------------------------------------------------------------------- plan
gL = geo[lmax]; Nh = maximum(gL.n) + 64
hy_bytes = Nh^3 * 4 + (Nh ÷ 2 + 1) * Nh^2 * 8 + Nh^3 * 4          # cube + spectrum + cuFFT workspace estimate (Float32 hybrid)
slack = 2.0 * 2^30
bytes(L, T) = prod(MG_.dims(geo[L])) * sizeof(T)
eT = sizeof(Tm)
need_mg = 2 * bytes(lmax, Tm) + 4 * bytes(lmax - 1, Tm)
need_hy = bytes(lmax, Tm) + bytes(lmax, Float32) + bytes(lmax, Tm) + bytes(lmax, Float32)
budget_mg = Int(floor(TOT - slack)); budget_hy = Int(floor(TOT - slack - hy_bytes))
@printf("plan: level sizes %s GiB (Tm); hybrid fixed %.2f GiB; budgets mg %.1f hy %.1f GiB; min working sets mg %.1f hy %.1f GiB\n",
        join([@sprintf("L%d %.2f", L, bytes(L, Tm) / 2^30) for L in (lmax - 2):lmax], ", "), hy_bytes / 2^30, budget_mg / 2^30, budget_hy / 2^30, need_mg / 2^30, need_hy / 2^30)
(budget_mg >= need_mg && budget_hy >= need_hy) || error("REFUSED: the device budget does not fit the minimal working set")

hk = CudaHooks(); store = M.Cache(hk, budget_mg); stores[] = store; M.reset_stats!(store)
mg = MG_.make_mg(be, Tm, lmin, lmax, geo; store)
MIXED = get(ENV, "M2G_MIXED", "0") == "1"      # Float64 u / residual, Float32 correction V-cycle (needs Tm = Float64)
m32 = MIXED ? MG_.make_mg(be, Float32, lmin, lmax, geo; store) : nothing
solver = MIXED ? ((m; kw...) -> MG_.solve_mixed!(m, m32; kw...)) : ((m; kw...) -> MG_.solve!(m; kw...))
tmrec("f -> host slots", be) do
    for L in Ls; MG_.set_f!(mg, L, Tm.(fh[L])); end
end
fh = nothing; GC.gc()
RAD = get(ENV, "M2G_RAD", "1") == "1"      # ZeroRadiation = no (Tom, 6 Dec): Omega_r from Tcmb, N_ur (cosmology_parameters.hh:180-192); M2G_RAD=0 = the old ZeroRadiation = yes reference
cosmo = MusicCosmo(Omega_m=0.3099, Omega_L=0.6900999999999999, H0=67.742, Omega_r=omega_r_music(h=0.67742, Tcmb=2.7255, N_ur=2.046, zero_radiation=!RAD))
vfact, _ = vfact_music(cosmo, 200.0)
@printf("vfact %.10f\n", vfact)
u1err = Ref(NaN)
keep_cb = (nm, u1, f1fin) -> begin
    A = M.host_get!(u1, lmax)
    haskey(ENV, "M2G_DUMP_U1") && (open(io -> write(io, A), ENV["M2G_DUMP_U1"], "w"); println("u1 L$lmax dumped to ", ENV["M2G_DUMP_U1"]))
    fu = joinpath(refdir, @sprintf("u1_L%02d.f64", lmax))
    if !NOREF && isfile(fu)
        u1err[] = rel_rms(A, readref("u1", lmax, geo[lmax].n))
        @printf("u1 L%d vs MUSIC rel rms %.3e\n", lmax, u1err[])
    else
        println("u1 ref not yet available")
    end
end
mkh = () -> begin
    M.drain!(store); store.budget = budget_hy; M.make_room!(store, 0); M.drain!(store)
    M2GIC.make_hybrid(be, Float32, maximum(gL.n))
end
freeh = hy -> (CUDA.unsafe_free!(hy.cube); CUDA.unsafe_free!(hy.Fc); GC.gc(); CUDA.reclaim(); store.budget = budget_mg)
HIST = Any[]
t0 = time()
# M2G_PRE_DIR: also write level lmax-1 x,v BEFORE the lmax -> lmax-1 restriction (MUSIC's own level-(lmax-1) solution in covered cells), for the covered-cell study
pre_cb = haskey(ENV, "M2G_PRE_DIR") ? ((nm, vec) -> (mkpath(ENV["M2G_PRE_DIR"]); for c in 1:3; A = M.host_get!(vec[c], lmax - 1); open(io -> write(io, A), joinpath(ENV["M2G_PRE_DIR"], @sprintf("%s_%d_L%02d.f32", nm, c - 1, lmax - 1)), "w"); end)) : nothing
ns, outx, outv, ex = M2GIC.run_ic_stream!(mg, geo, store, mkh, vfact; keep_cb, precoarsen_cb=pre_cb, solve_kw=(; hist=HIST, syncf=be -> (s = CUDA.stream(); while !CUDA.isdone(s); end)), tm=tmrec, freehybrid=freeh, solver)
twall = time() - t0
@printf("run_ic_stream! wall %.1f s  cycles u1 %d u2 %d (final err %.3e %.3e)\n", twall, ns[1][1], ns[2][1], ns[1][2], ns[2][2])
# ---------------------------------------------------------------------------------------------------------------- dump outputs for the offline gate B
for (ic, st) in enumerate(HIST); @printf("H cycle %d: %s\n", ic, join([@sprintf("L%d %.3e %.3e", L, st[L][1], st[L][2]) for L in eachindex(st)], " | ")); end
outdir = ARGS[4]; mkpath(outdir)
tmrec("dump x,v to disk", be) do
    for L in Ls, c in 1:3, (nm, vec) in (("x", outx), ("v", outv))
        A = M.host_get!(vec[c], L)
        open(io -> write(io, A), joinpath(outdir, @sprintf("%s_%d_L%02d.f32", nm, c - 1, L)), "w")
    end
end
st = M.stats(store)
println("cache stats: ", join(["$k=$(round(v, digits=3))" for (k, v) in sort(collect(st))], " "))
@printf("pinned host %.1f GiB (pin time %.1f s), host RSS HWM %.1f GiB, copy-stream busy %.1f s\n", hk.pinned_bytes / 2^30, hk.t_pin, rss_hwm(), M.copy_time(hk))
@printf("pool high (whole run, last stage reset) -- per-stage values above; cache peak %.2f GiB\n", st[:peak_cache_bytes] / 2^30)
println("STAGES_TSV")
for r in rows; @printf("%s\t%.3f\t%.3f\t%.3f\t%.3f\t%.3f\n", r.name, r.ts, r.te, r.h2d, r.d2h, r.block); end
println("===== DONE =====")
