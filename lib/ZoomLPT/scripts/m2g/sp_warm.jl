# JIT warm-up on tiny synthetic problems, run in a spawned task while the real pipeline does host work / noise+conv:
# compiles the PANPHASIA + block-conv kernels (warm_conv) and the sparse MG / 2LPT / FD6 / hybrid kernels (warm_mg) with exactly the production types.
function warm_conv(; be, pm, tabs)
    L = 20; n = 32
    meta = (; boxlength=16384.0, lev=Dict(L => (; p_abs=(1000, 1000, 1000))))
    sl = Dict(L => M2GSP.make_slev((n, n, n), 16, [(0, 0, 0), (1, 0, 0)]))
    par = KernelAbstractions.zeros(be, Float32, n, n, n)
    M2GConv.blk_conv(; backend=be, pm, meta, tabs, slev=sl, lb=L, lmax=L, S=16, Hc=8, parent=[par for _ in tabs], geo=Dict(L => MG_.Geo((n, n, n), (8, 8, 8))), verbose=false)
    return nothing
end
function warm_mg(; be)
    lmin = 4; lmax = 6; B = 16
    geo = Dict(4 => MG_.Geo((16, 16, 16), (0, 0, 0)), 5 => MG_.Geo((24, 24, 24), (4, 4, 4)), 6 => MG_.Geo((24, 24, 24), (6, 6, 6)))
    slev = Dict(L => M2GSP.make_slev(geo[L].n, B, M2GSP.full_tiles(geo[L].n, B)) for L in 5:6)
    mg = M2GSP.make_mgs(be, Float64, lmin, lmax, geo, slev; role=:full)
    rng = Random.Xoshiro(1)
    for L in lmin:lmax
        n = geo[L].n; A = randn(rng, n[3], n[2], n[1]); L == lmin && (A .-= sum(A) / length(A))
        haskey(slev, L) ? M2GSP.set_ta!(mg.f[L+1], slev[L], A) : MG_.set_f!(mg, L, A)
    end
    try; M2GSP.solve_sp!(mg; syncf=be -> nothing, tag="warm"); catch e; end       # (random f: the stagnation rule may stop it; the kernels are compiled either way)
    for L in lmin:lmax
        g = geo[L]; M2GSP.zer!(mg.f[L+1])
        MG_.launch(M2GIC.k_src2!, be, (g.n[3], g.n[2], g.n[1]), mg.f[L+1], mg.u[L+1], (2.0^L)^2 / 144.0)
    end
    for L in lmax:-1:lmin+1; M2GSP.restrict!(mg, mg.f[L+1], mg.f[L], geo[L]); end
    m = M2GSP.level_mean(mg.f[lmin+1], geo[lmin])
    for L in lmin:lmax; M2GSP.sub_const!(be, mg.f[L+1], geo[L], m); end
    ob = Dict(L => (haskey(slev, L) ? M2GSP.alloc_ta(be, Float32, slev[L]) : KernelAbstractions.zeros(be, Float32, MG_.dims(geo[L])...)) for L in lmin:lmax)
    for c in 0:2
        M2GSP.fd6_sp!(be, ob[lmax], mg.u[lmax+1], geo[lmax], lmax, c; scale=1.0)
        M2GSP.scale_all!(be, ob[lmax], 0.5)
    end
    hy = M2GIC.make_hybrid(be, Float32, 16 + 2 * 8)
    M2GSP.hybrid_blk!(hy, ob[lmax], mg.f[lmax+1], slev[lmax], 0; S=16, Hh=8)
    M2GSP.restrict!((backend=be,), ob[lmax], ob[lmax-1], geo[lmax])
    KernelAbstractions.synchronize(be)
    return nothing
end
