# ADR-0009 S5: offline (CPU) study of the level-MG solvers on dumped production level solves (bench_incore.jl BENCH_DUMP=1).
#
#   FFTW_NUM_THREADS=1 julia -t 8 --project=lib/ZoomLPT/scripts/p10 lib/BlockAMR/bench/overlap/bsmg_offline.jl <dump.h5> [dense=1]
#
# Loads the pre-pass state of one level solve (pool φ with the Dirichlet ring, rhs, block origins), runs the block-sparse
# solver (ENV BAM_BSMG_* parameters) and optionally the dense per-cluster reference loop on the CPU, and reports the
# per-iteration defect history, cycles, and the φ difference to the production (GPU dense) result.
using BlockAMR, HDF5, Printf, KernelAbstractions
const BA = BlockAMR
struct MockLev
    l::Int; B::Int; ng::Int; nd::Int; stride::Int; P::NTuple{3,UInt128}
    be::Any; meta::Vector{BA.BlockMeta}; live::Vector{Int32}; live_d::Vector{Int32}
    phi::Vector{Float32}; rhs::Vector{Float32}; tabs::Dict{Symbol,Any}
end
BA._tabt(::MockLev, ::Symbol) = BA.RectJobTable()
function load(fn)
    h5open(fn, "r") do h
        a = HDF5.attributes(h)
        B = Int(read(a["B"])); ng = Int(read(a["ng"])); nd = Int(read(a["nd"])); st = Int(read(a["stride"])); l = Int(read(a["l"]))
        rel = read(h["rel"]); nb = size(rel, 2)
        off = Int128(1) << 40
        meta = [BA.BlockMeta(ntuple(d -> UInt128(Int128(rel[d, i]) + off), 3), Int32(0), (Int16(0), Int16(0), Int16(0)), BA.FLAG_ALIVE) for i in 1:nb]
        lev = MockLev(l, B, ng, nd, st, ntuple(_ -> UInt128(1) << 50, 3), KernelAbstractions.CPU(), meta, Int32.(1:nb), Int32.(1:nb),
                      read(h["phi_pre"]), read(h["rhs"]), Dict{Symbol,Any}())
        info = Dict(k => read(a[k]) for k in keys(a))
        post = haskey(h, "phi_post") ? read(h["phi_post"]) : nothing
        return lev, info, post
    end
end
interior(lev, φ) = (out = Float32[]; for s in 1:length(lev.live), k in 0:lev.B-1, j in 0:lev.B-1, i in 0:lev.B-1
    push!(out, φ[(s-1)*lev.stride + ((k+lev.ng)*lev.nd + (j+lev.ng))*lev.nd + i + lev.ng + 1]); end; out)

# the dense per-cluster reference loop of solve_gravity_level_mg! (tolerance mode, no pipelining), returning cycles per cluster
function dense!(lev, info)
    mgeps = info["mgeps"]; nu1 = Int(info["nu1"]); nu2 = Int(info["nu2"]); nub = Int(info["nub"]); ω = Float32(info["ω"])
    hc = BA._mgd_clusters_host(lev); cl = BA._mgd_clusters_device(lev, hc)
    be = lev.be; cyc = Int[]; stall = 0; nrev = 0; revblk = 0
    for (livesub, nall, nown, dims, relsub, pyr) in cl
        φd, rhsd, maskd, rd, _ = pyr[1]
        fill!(φd, 0.0f0); fill!(rhsd, 0.0f0); fill!(maskd, 0.0f0)
        nx, ny, nz = Int32.(dims)
        BA._mgd_gather_int_k!(be)(φd, rhsd, maskd, lev.phi, lev.rhs, livesub, relsub, nx, ny, Int32(lev.B), Int32(lev.ng), Int32(lev.nd), Int32(lev.stride); ndrange = nall * lev.B^3)
        BA._mgd_gather_ring_k!(be)(φd, maskd, lev.phi, livesub, relsub, nx, ny, nz, Int32(lev.B), Int32(lev.ng), Int32(lev.nd), Int32(lev.stride); ndrange = nall * lev.nd^3)
        BA._mgd_resid_k!(be)(rd, φd, rhsd, maskd, nx, ny, nz; ndrange = prod(dims))
        r0 = maximum(abs, rd); tol = Float32(mgeps) * maximum(abs, rhsd)
        if r0 <= tol; push!(cyc, 0); continue; end
        n = 0; r1 = r0; ok = true
        while n < 60
            BA._mgd_vcycle!(be, pyr, 1, nu1, nu2, nub; ω); n += 1
            BA._mgd_resid_k!(be)(rd, φd, rhsd, maskd, nx, ny, nz; ndrange = prod(dims))
            r1 = maximum(abs, rd)
            ok = isfinite(r1) && (r1 <= r0 * 1.001f0 || r1 <= tol); ok || break
            r1 <= tol && break
        end
        push!(cyc, n); (r1 > tol) && (stall += 1); ok || (nrev += 1; revblk += nown)
        ok && BA._mgd_scatter_k!(be)(lev.phi, φd, livesub, relsub, nx, ny, Int32(lev.B), Int32(lev.ng), Int32(lev.nd), Int32(lev.stride); ndrange = nown * lev.B^3)
    end
    println("  dense reverts (monotone guard): $nrev clusters, $revblk blocks")
    return cyc, stall, length(cl)
end

fn = ARGS[1]; dodense = length(ARGS) >= 2 && ARGS[2] == "1"
lev, info, post = load(fn)
φpre = copy(lev.phi)
println(@sprintf("%s: L%d, %d blocks, mgeps %.1e, nu %d/%d, nub %d, ω %.2f; production defect %.3e", basename(fn), lev.l, length(lev.live),
                 info["mgeps"], info["nu1"], info["nu2"], info["nub"], info["ω"], get(info, "defect", NaN)))
hc = BA._bsmg_host(lev)
println("block-sparse hierarchy: levels ", length(hc.levels), ", blocks per level ", [L.n for L in hc.levels])
BA._BSMG_HIST[] = Any[]; BA.reset_bsmg_stats!()
t = @elapsed d = BA._bsmg_solve!(lev, lev.l; mgeps = info["mgeps"], ncycle = Int(info["ncycle"]), nu1 = Int(info["nu1"]), nu2 = Int(info["nu2"]))
hist = BA._BSMG_HIST[]
rhs∞ = hist[1][4]
println(@sprintf("sparse: %.2f s, defect %.3e (tol %.3e), stats %s", t, d, info["mgeps"] * rhs∞, string(BA.bsmg_stats())))
println("  r∞/‖rhs‖∞ per iteration: ", join([@sprintf("%d:%.2e", h[2], h[3] / rhs∞) for h in hist], " "))
rs = [h[3] for h in hist if h[2] >= 0]
length(rs) > 2 && println(@sprintf("  mean contraction per iteration %.3f", (rs[end] / rs[1])^(1 / (length(rs) - 1))))
φs = interior(lev, lev.phi)
if post !== nothing
    φp = interior(lev, post); φ0 = interior(lev, φpre)
    println(@sprintf("  sparse vs production dense: max|Δφ| %.3e, max|φ| %.3e, max|φ_dense − φ_pre| %.3e, max|φ_sparse − φ_pre| %.3e",
                     maximum(abs, φs .- φp), maximum(abs, φp), maximum(abs, φp .- φ0), maximum(abs, φs .- φ0)))
end
# parameter sweep: BSMG_SWEEP="NU1=1,NU2=1,W0=1.3;KRYLOV=0" (each config sets the BAM_BSMG_* variables, solves from the same state)
for cfgs in filter(!isempty, split(get(ENV, "BSMG_SWEEP", ""), ";"))
    kv = [Pair("BAM_BSMG_" * strip(first(split(c, "="))), strip(last(split(c, "=")))) for c in split(cfgs, ",")]
    withenv(kv...) do
        copyto!(lev.phi, φpre); empty!(lev.tabs); BA._BSMG_HIST[] = Any[]; BA.reset_bsmg_stats!()
        t = @elapsed d = BA._bsmg_solve!(lev, lev.l; mgeps = info["mgeps"], ncycle = Int(info["ncycle"]), nu1 = Int(info["nu1"]), nu2 = Int(info["nu2"]))
        h = BA._BSMG_HIST[]; rs = [x[3] for x in h if x[2] >= 0]
        println(@sprintf("sweep %-28s %.2f s, iters %2d, final r/rhs %.2e, contraction %.3f, revert %d", cfgs, t, BA.bsmg_stats()[:iters],
                         h[end][3] / rhs∞, (rs[end] / rs[1])^(1 / max(1, length(rs) - 1)), BA.bsmg_stats()[:revert]))
    end
end
if dodense
    copyto!(lev.phi, φpre)
    t = @elapsed (cyc, stall, ncl) = dense!(lev, info)
    φd = interior(lev, lev.phi)
    println(@sprintf("dense (CPU): %.2f s, %d clusters, cycles total %d (max %d), %d not at tol; histogram %s", t, ncl, sum(cyc), maximum(cyc), stall,
                     string(sort(collect(Dict(c => count(==(c), cyc) for c in unique(cyc)))))))
    println(@sprintf("  sparse vs CPU dense: max|Δφ| %.3e", maximum(abs, φs .- φd)))
end
