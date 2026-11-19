# diag28 force decomposition at step 0: one force evaluation on the production-built HybridZoom (pstream), mean inward radial acceleration of tier-0 particles
# vs r/R_L for component toggles (grid self gravity incl. tiers + lattice hole; + shell; + Phi_ext; + analytic hole).  julia -t 16 --project=../p10 force_decomp.jl <prep dir> <out csv>
using BlockAMR, ZoomLPT, CUDA, HDF5, TOML, Printf, Statistics, LinearAlgebra
const BA = BlockAMR; const ZL = ZoomLPT
wd = ARGS[1]; outcsv = ARGS[2]; say(args...) = (println(args...); flush(stdout))
cfg = TOML.parsefile(joinpath(wd, "run.toml")); be = BA.backend(:cuda); CUDA.zeros(Float32, 1)
tab = ZL.read_table(cfg["table"]); ic = ZL.read_deep_zoom_ics(cfg["ics"])
tier_h5 = h5open(cfg["tiers"], "r") do h; (; tier = Int.(read(h["tier"])), r_out = read(h["r_out"]), d = read(h["d"])); end
NB = cfg["NB"]; L = cfg["L"]; RL = cfg["R_L"]; h_top = cfg["h_top"]; astart = cfg["a_start"]
LT = ZL.LawTime(tab.growth); mtier = Int8.(tier_h5.tier); tier0 = findall(==(0), tier_h5.tier); d_tier = tier_h5.d
LSTAT_MAX = parse(Int, get(ENV, "P18_LSTAT_MAX", "6")); d_tier = max.(d_tier, h_top / 2.0^LSTAT_MAX)
lstat = maximum(max(0, ceil(Int, log2(h_top / d) - 1e-9)) for d in d_tier); lmax = lstat
spec = BA.zoom_spec(be, tab; N = NB, L, Ωm = cfg["Omega_m"], lin = ZL.lin_option(LT.bg, :all))
hier = AMRHierarchy(; nbase = (NB, NB, NB), ng = 3, B = 8, backend = :cuda, T = Float32, nsp = 0, gamma = 5/3, cfl = 0.3, Lcap = max(lmax, 1), scheme = :ctu, gravity_only = true)
init_base_level!(hier); build_level_tables!(hier, 0)
it = BA.isolated_topgrid(be, NB, 1 / NB); ENV["BAM_PSPREAD"] = "1"; BlockAMR._RHODM[] = 1.0
NREF = 64.0; pol = BlockRefinementPolicy(; dthresh = NREF / 8.0^lstat, nbuf = 2, every = 4, lmax, dm_criterion = true, must_refine_lmax = lstat, must_refine_thr = 0.5)
hz = HybridZoom(hier, spec, it; x_rel = ic.xrel, p_rel = ic.prel, V = ic.V, a0 = astart, mode = :frame, gradient = :fd4amr, amr_levels = lmax, policy = pol, regrid_every = 4,
                mg = (ncycle = 12, mgeps = 1e-5), fine_idx = nothing, compensated = true, pstream = (tile = 4194304, K = 3))
BA.set_tiers!(hz, mtier; block = ic.V .^ (1 / 3), drive = mtier .== 0)
BA.set_tier_refinement!(hz, d_tier; rtier = mtier, r_out = tier_h5.r_out, nbuf = 2, marg_fac = 3.0)
BA.set_lattice_hole!(hz, ic.q)
for k_ in 1:lmax+1; BA.tier_regrid!(hz); end
say("built"); 
D_, xcq_, pf_, gf_, dq_ = BA._frame(spec, astart); gfv = collect(gf_)
ps = BA._PSTREAM[hz]; BA._ps_flush!(ps; positions = true); BA._ps_sync!(ps)
px = ps.main.host[:px]; py = ps.main.host[:py]; pz = ps.main.host[:pz]
function select_parts(tier0, q, px, py, pz, RL, L, stride)
    qn = Float64[sqrt(q[1, i]^2 + q[2, i]^2 + q[3, i]^2) for i in tier0]
    ok = [k for k in eachindex(tier0) if qn[k] < 3.0 * RL && (qn[k] < 0.5 * RL || (stride == 1 || (UInt32(tier0[k]) * 0x9E3779B1) >> 30 < UInt32(4 ÷ stride)))]
    sel = tier0[ok]; core = tier0[[k for k in eachindex(tier0) if qn[k] < 0.5 * RL]]
    cen = [sum(Float64(px[i]) for i in core) / length(core), sum(Float64(py[i]) for i in core) / length(core), sum(Float64(pz[i]) for i in core) / length(core)]
    rv = zeros(3, length(sel)); rr = zeros(length(sel))
    Threads.@threads for k in eachindex(sel)
        i = sel[k]; x = (Float64(px[i]) - cen[1]) * L; y = (Float64(py[i]) - cen[2]) * L; z = (Float64(pz[i]) - cen[3]) * L
        rv[1, k] = x; rv[2, k] = y; rv[3, k] = z; rr[k] = sqrt(x * x + y * y + z * z) / RL
    end
    return sel, cen, rv, rr
end
sel, cen, rv, rr = select_parts(tier0, ic.q, px, py, pz, RL, L, parse(Int, get(ENV, "FD_STRIDE", "1")))
say("selected ", length(sel), " centre ", cen)
edges = 10 .^ range(log10(0.05), log10(2.5), length = 21)
function binacc(sel, rv, rr, ax, ay, az, gfv, L, edges)    # per r-bin: plain mean inward a and the regression A = g0 + a rhat (removes the sampling-induced dipole)
    nb = length(edges) - 1; nt = Threads.maxthreadid(); S = zeros(9, nb, nt)    # n, sum rhat(3), sum A(3), sum A.rhat, (spare)
    Threads.@threads :static for k in eachindex(sel)
        b = searchsortedlast(edges, rr[k]); (b < 1 || b >= nb + 1) && continue
        i = sel[k]; t = Threads.threadid()
        r = sqrt(rv[1, k]^2 + rv[2, k]^2 + rv[3, k]^2); ux = rv[1, k] / r; uy = rv[2, k] / r; uz = rv[3, k] / r
        Ax = Float64(ax[i]) * L - gfv[1]; Ay = Float64(ay[i]) * L - gfv[2]; Az = Float64(az[i]) * L - gfv[3]
        S[1, b, t] += 1; S[2, b, t] += ux; S[3, b, t] += uy; S[4, b, t] += uz; S[5, b, t] += Ax; S[6, b, t] += Ay; S[7, b, t] += Az; S[8, b, t] += Ax * ux + Ay * uy + Az * uz
    end
    T = dropdims(sum(S; dims = 3); dims = 3); n = T[1, :]
    plain = -T[8, :] ./ max.(n, 1)
    reg = [(a = (T[8, b] - (T[2, b] * T[5, b] + T[3, b] * T[6, b] + T[4, b] * T[7, b]) / n[b]) / (n[b] - (T[2, b]^2 + T[3, b]^2 + T[4, b]^2) / n[b]); -a) for b in 1:nb]
    gn = [sqrt((T[5, b] - (-reg[b]) * T[2, b])^2 + (T[6, b] + reg[b] * T[3, b])^2 + (T[7, b] + reg[b] * T[4, b])^2) / n[b] for b in 1:nb]
    return reg, plain, Int.(n), gn
end
function prof(; ext, hole, shell)
    hz.use_ext = ext; hz.use_hole = hole; hz.use_shell = shell
    BA.hybrid_compute_accel!(hz, astart); CUDA.synchronize()
    ax = BA._hz_host(hz, :ax); ay = BA._hz_host(hz, :ay); az = BA._hz_host(hz, :az)
    return binacc(sel, rv, rr, ax, ay, az, gfv, L, edges)
end
cfgs = [("self", (ext = false, hole = false, shell = false)), ("shell", (ext = false, hole = false, shell = true)), ("ext", (ext = true, hole = false, shell = false)),
        ("hole", (ext = false, hole = true, shell = false)), ("total", (ext = true, hole = true, shell = true))]
open(outcsv, "w") do io
    println(io, "config,bin,r_lo,r_hi,r_mid,count,ainward,aplain,gdip")
    for (nm, kw) in cfgs
        a, a0, c, gn = prof(; kw...)
        for b in 1:length(a); @printf(io, "%s,%d,%.5g,%.5g,%.5g,%d,%.8e,%.8e,%.5e\n", nm, b, edges[b], edges[b+1], sqrt(edges[b] * edges[b+1]), c[b], a[b], a0[b], gn[b]); end
        flush(io); say("done ", nm)
    end
end
say("DONE")
