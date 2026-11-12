# P3 unit tests (a): isolated topgrid vs direct sum, Φ_ext on a refined level, uniform ball + taper at rest,
# zone-S deposit positions, frame round trip and the frame-force identity.   GPU (RTX A6000), N <= 64.
#   JULIA_CUDA_HARD_MEMORY_LIMIT=20GiB julia -t 8 --project=lib/ZoomLPT/scripts/p3_blockamr lib/ZoomLPT/scripts/p3_blockamr/p3_unit_tests.jl
using BlockAMR, ZoomLPT, CUDA, FFTW, Test, Printf, Random
const BA = BlockAMR; const ZL = ZoomLPT
const EXT = Base.get_extension(BA, :BlockAMRZoomLPTExt)
const BEN = get(ENV, "P3_BACKEND", "cuda") == "cpu" ? :cpu : :cuda
const BE = BA.backend(BEN)
dev(x) = BA.to_device(BE, x, Float32)
mkparts(u, v = zeros(3, size(u, 2))) = (px = dev(u[1, :]), py = dev(u[2, :]), pz = dev(u[3, :]), vx = dev(v[1, :]), vy = dev(v[2, :]), vz = dev(v[3, :]))
mkhier(N; Lcap = 1) = (h = AMRHierarchy(; nbase = (N, N, N), B = 16, backend = BEN, T = Float32, nsp = 0, gamma = 5/3, cfl = 0.3, Lcap = Lcap, scheme = :ctu);
                       init_base_level!(h); build_level_tables!(h, 0); h)

@testset "P3 unit tests" begin
@testset "isolated topgrid vs direct sum (300 particles) and vs the Float64 reference solver" begin
    N = 48; h = 1 / N; Random.seed!(1)
    it = BA.isolated_topgrid(BE, N, h)
    n = 300
    u = 0.3 .+ 0.4 .* rand(3, n); V = 1e-6 .* (0.5 .+ rand(n))          # code volumes (mass)
    bad = BA.device_zeros(BE, Int32, (1,))
    rho = BA.device_zeros(BE, Float32, (N^3,)); φ = BA.device_zeros(BE, Float32, (N^3,))
    BA.deposit_topgrid!(rho, mkparts(u), dev(V), N, bad)
    BA.isolated_solve!(it, φ, rho)
    φh = reshape(Float64.(BA.to_host(φ)), N, N, N); ρh = reshape(Float64.(BA.to_host(rho)), N, N, N)
    @test sum(ρh) * h^3 ≈ sum(V) rtol = 1e-5
    # (i) Float64 reference solver (same matched kernel) on the same mesh source
    s = ZL.IsolatedPoisson(N, h, 0.0, FFTW.ESTIMATE, false; kernel = :spectral_matched, kernel_M = ZL._good_size(4N))
    Φg = zeros(N + 4, N + 4, N + 4); ZL.solve!(s, Φg, ρh)
    ref = Φg[3:N+2, 3:N+2, 3:N+2]
    e_ref = maximum(abs.(φh .- ref)) / maximum(abs.(ref))
    @printf("  max|φ_BlockAMR − φ_ZoomLPT(F64)|/max|φ| = %.2e\n", e_ref)
    @test e_ref < 2e-5
    # (ii) direct summation of the point masses, nodes ≥ 3 cells from every particle
    nodes = [((i + 0.5) * h, (j + 0.5) * h, (k + 0.5) * h) for i in 0:N-1, j in 0:N-1, k in 0:N-1]
    worst = 0.0; cnt = 0
    for idx in rand(1:N^3, 4000)
        x = nodes[idx]
        dmin = minimum(sqrt((x[1] - u[1, j])^2 + (x[2] - u[2, j])^2 + (x[3] - u[3, j])^2) for j in 1:n)
        dmin < 3h && continue
        d = -sum(V[j] / (4π * sqrt((x[1] - u[1, j])^2 + (x[2] - u[2, j])^2 + (x[3] - u[3, j])^2)) for j in 1:n)
        worst = max(worst, abs(φh[idx] - d) / abs(d)); cnt += 1
    end
    @printf("  direct sum: %d nodes >= 3h from any particle, max rel err = %.2e\n", cnt, worst)
    @test cnt > 500
    @test worst < 2e-2
    # edge nodes: the potential decays (isolated, not periodic): corner vs direct
    xk = nodes[1]; dk = -sum(V[j] / (4π * sqrt((xk[1] - u[1, j])^2 + (xk[2] - u[2, j])^2 + (xk[3] - u[3, j])^2)) for j in 1:n)
    @printf("  corner node: mesh %.4e direct %.4e\n", φh[1], dk)
    @test abs(φh[1] - dk) / abs(dk) < 1e-2
end

@testset "Φ_ext on a refined level: a = −∇Φ_ext to discretisation error" begin
    N = 48; L = 96.0; Random.seed!(2)
    lmax = 6; nl = (lmax + 1)^2
    alm = zeros(nl)
    for l in 1:4, m in -l:l; alm[ZL.lm_index(l, m)] = randn() * 2e-3 / 20.0^(l - 2) ; end   # |g| ~ 1e-1 .. at r~20
    hier = mkhier(N)
    p0 = hier.levels[1].byorigin[(UInt128(16), UInt128(16), UInt128(16))]
    for oz in (0, 8), oy in (0, 8), ox in (0, 8); add_block!(hier, 1, p0, (ox, oy, oz)); end
    build_level_tables!(hier, 0); build_level_tables!(hier, 1)
    ef = BA.ExternalField(BE, ZL.harm_table(lmax), L, 24.0)
    BA.set_external_coefficients!(ef, alm)
    φ = BA.device_zeros(BE, Float32, (N^3,))
    BA.add_external_potential!(φ, N, ef, (0.5, 0.5, 0.5), 10.0)
    phi_from_global!(hier, φ)
    rhoz = BA.device_zeros(BE, Float32, (N^3,))
    BA.refresh_phi_ghosts!(hier, 1)
    res = BA.solve_gravity_level_mg!(hier, 1; source_coef = 1.0, rho_mean = 0.0, use_dm = false, rho_ext = rhoz, ncycle = 20, mgeps = 1e-7)
    # probe points inside the refined cube [1/3, 2/3]^3 (stay 2 level-0 cells inside)
    np = 400
    pu = 0.36 .+ 0.28 .* rand(3, np)
    parts = mkparts(pu)
    ax1 = BA.device_zeros(BE, Float32, (np,)); ay1 = similar(ax1); az1 = similar(ax1)
    ax0 = similar(ax1); ay0 = similar(ax1); az0 = similar(ax1)
    gather_accel_particles!(hier, parts, ax1, ay1, az1; lmax_dm = 1)
    gather_accel_particles!(hier, parts, ax0, ay0, az0; lmax_dm = 0)
    X = (pu .- 0.5) .* L
    gref = ZL.eval_accel(alm, X; lmin = 1) ./ L                              # code acceleration g/L
    err(a1, a2, a3) = begin
        d = [Float64.(BA.to_host(a1)) Float64.(BA.to_host(a2)) Float64.(BA.to_host(a3))]'
        sqrt(sum(abs2, d .- gref) / sum(abs2, gref))
    end
    e1 = err(ax1, ay1, az1); e0 = err(ax0, ay0, az0)
    @printf("  rms |g_level - g_analytic|/rms|g|: level 1 = %.2e, topgrid (level 0) = %.2e, solver defect %.2e\n", e1, e0, res)
    @test e1 < 1e-2
    @test e1 <= 1.05 * e0
end

# --- a real table for the remaining tests -----------------------------------------------------
tpath = "/zpool/nvme/data/tabel_scratch/zoomlpt/wpN/tables/halo01_RT200.h5"
tab = ZL.read_table(tpath); Ωm = 0.3099
@testset "uniform ball with the taper stays at rest" begin
    N = 64; L = 64.0; h = L / N
    R = 18.0; t = 8.0
    hole = EXT.taper_hole(BE, R, t, L)
    rl, ru = R - t / 2, R + t / 2
    ctr = L / 2
    pts = Tuple{Float64,Float64,Float64}[]; w = Float64[]
    for k in 0:N-1, j in 0:N-1, i in 0:N-1
        x = ((i + 0.5) * h - ctr, (j + 0.5) * h - ctr, (k + 0.5) * h - ctr); r = sqrt(sum(abs2, x))
        r < ru && (push!(pts, x); push!(w, ZL.taper_weight(r; R, t)))
    end
    inner = findall(x -> sqrt(sum(abs2, x)) < rl, pts); band = setdiff(eachindex(pts), inner)
    # test particles (massless) at several radii, inner lattice particles carry the mass
    ntest = 200; Random.seed!(3)
    tp = [ (randn(3) |> v -> v ./ sqrt(sum(abs2, v)) .* (rand() * 24)) for _ in 1:ntest ]
    xin = hcat([collect(pts[j]) for j in inner]..., tp...)
    V = vcat(fill(h^3, length(inner)), zeros(ntest))
    nb = length(band)
    sh = BA.ShellData(dev(zeros(3, nb)), BA.to_device(BE, zeros(Float32, 3, nb, 1), Float32), dev(h^3 .* w[band]), nb, 1)
    qrel = Float32.(hcat([collect(pts[j]) for j in band]...)); sh = BA.ShellData(dev(qrel), sh.psi, sh.vw, nb, 1)
    ef = BA.ExternalField(BE, ZL.harm_table(2), L, 10.0)
    spec = BA.ZoomSpec(; Ωm, L, frame_state = a -> (1.0, (ctr, ctr, ctr), (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), (0.0, 0.0, 0.0)),
                       alm_at = D -> zeros(9), kick_factor = (a, b) -> 1.0, drift_factor = (a, b) -> 1.0, ext = ef, hole, shell = sh)
    hier = mkhier(N); it = BA.isolated_topgrid(BE, N, 1 / N)
    xw = xin .+ ctr .+ 0.0                                                    # world = box (W = xc − L/2 = 0)
    hz = HybridZoom(hier, spec, it; x = xw, p = zeros(3, size(xw, 2)), V = V, a0 = 0.5, mode = :frame, gradient = :fd4)
    hz.use_ext = false
    hybrid_compute_accel!(hz, 0.5)
    g = hcat(Float64.(BA.to_host(hz.ax)), Float64.(BA.to_host(hz.ay)), Float64.(BA.to_host(hz.az)))' .* L   # physical g
    gscale = R / 3
    gmax = maximum(sqrt.(sum(abs2, g; dims = 1)))
    # the same set WITHOUT the hole: self-gravity scale
    hz.use_hole = false; hybrid_compute_accel!(hz, 0.5)
    g0 = hcat(Float64.(BA.to_host(hz.ax)), Float64.(BA.to_host(hz.ay)), Float64.(BA.to_host(hz.az)))' .* L
    g0max = maximum(sqrt.(sum(abs2, g0; dims = 1)))
    @printf("  max|g| with hole = %.3e, without hole (self-gravity) = %.3e, R/3 = %.2f;  ratio = %.2e\n", gmax, g0max, gscale, gmax / g0max)
    @test gmax / g0max < 1e-2
end

@testset "zone-S deposit positions and mass" begin
    N = 64; L = 160.0
    spec = BA.zoom_spec(BE, tab; N, L, Ωm)
    a = 0.4
    D, xc, pf, gf, dq = spec.frame_state(a)
    cb = (0.5, 0.5, 0.5)
    rhos = BA.device_zeros(BE, Float32, (N^3,)); bad = BA.device_zeros(BE, Int32, (1,))
    # cut the shell to elements inside the box (the table shell reaches far beyond a 160 box)
    sh = spec.shell
    qr = Array(sh.qrel); ps = Array(sh.psi); vw = Array(sh.vw)
    xs = Float64.(qr) .+ collect(dq) .+ sum(D^o .* Float64.(ps[:, :, o]) for o in 1:sh.nord)
    keep = findall(j -> all(abs.(xs[:, j]) .< 0.4L), 1:sh.nS)
    @test length(keep) > 1000
    sub = BA.ShellData(dev(qr[:, keep]), BA.to_device(BE, ps[:, keep, :], Float32), dev(vw[keep]), length(keep), sh.nord)
    BA.deposit_shell!(rhos, sub, D, (dq[1] + cb[1] * L, dq[2] + cb[2] * L, dq[3] + cb[3] * L), L, N, bad)
    @test Array(bad)[1] == 0
    ρ = reshape(Float64.(BA.to_host(rhos)), N, N, N); hc = L / N
    mass = sum(ρ) * hc^3; mref = sum(Float64.(vw[keep]))
    @test mass ≈ mref rtol = 1e-5
    com = zeros(3); for k in 1:N, j in 1:N, i in 1:N; com .+= ρ[i, j, k] * hc^3 .* ((([i, j, k] .- 0.5) .* hc) .- 0.5L); end
    comref = sum(xs[:, keep] .* reshape(Float64.(vw[keep]), 1, :); dims = 2)[:]
    err = maximum(abs.(com .- comref)) / mref / hc
    @printf("  shell: %d elements, mass err %.1e, COM error %.2e cells\n", length(keep), abs(mass / mref - 1), err)
    @test err < 1e-4
end

@testset "frame: round trip and the fictitious-force identity" begin
    N = 64; L = 160.0; Random.seed!(5)
    spec = BA.zoom_spec(BE, tab; N, L, Ωm)
    hier = mkhier(N)
    it = BA.isolated_topgrid(BE, N, 1 / N)
    a0 = 0.02; D, xc, pf, gf, dq = spec.frame_state(a0)
    n = 200
    x = collect(xc) .+ (rand(3, n) .- 0.5) .* 60; p = (rand(3, n) .- 0.5) .* 0.01 .+ collect(pf)
    for mode in (:frame, :cells)
        hz = HybridZoom(hier, spec, it; x = x, p = p, V = fill(1.0, n), a0 = a0, mode = mode)
        xr = hybrid_positions(hz); pr = hybrid_momenta(hz)
        ex = maximum(abs.(xr .- x)) / (L / N); ep = maximum(abs.(pr .- p)) / maximum(abs.(p .- collect(pf)))
        @printf("  %s: round-trip position error %.2e cells, momentum error %.2e (rel to peculiar p)\n", mode, ex, ep)
        @test ex < 1e-3
        @test ep < 1e-5
    end
    # d p_f/da = −1.5 Ωm g_frame /(a² E)   (the kick law for p' = p − p_f)
    for a in (0.05, 0.2, 0.7)
        da = 1e-4 * a
        pfp = spec.frame_state(a + da)[3]; pfm = spec.frame_state(a - da)[3]
        dpf = (collect(pfp) .- collect(pfm)) ./ (2da)
        gfa = collect(spec.frame_state(a)[4])
        pred = -1.5 * Ωm .* gfa ./ (a^2 * ZL.pm_E(a, Ωm))
        e = maximum(abs.(dpf .- pred)) / maximum(abs.(pred))
        @printf("  a = %.2f: |dp_f/da − (−1.5Ωm g_frame/(a²E))| / |.| = %.2e\n", a, e)
        @test e < 1e-5
    end
end
end
