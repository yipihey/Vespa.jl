# Species-resolved ICs: kernel tables from CLASS A_s, the multi-transfer convolution of ONE noise field, per-level ratio spectra, cubic sampler.
using Test, ZoomLPT, Random, KernelAbstractions, FFTW
const ZS = ZoomLPT; const SP = ZoomLPT.Species

@testset "Species: cubic sampler" begin
    A = [sin(0.3 * i) * cos(0.2 * j) + 0.01 * k^2 for i in 1:20, j in 1:20, k in 1:20]
    f(x, y, z) = sin(0.3x) * cos(0.2y) + 0.01z^2
    err = maximum(abs(SP.cubic_sample(A, x, y, z) - f(x, y, z)) for (x, y, z) in ((5.3, 7.7, 9.1), (10.5, 3.2, 14.9), (8.0, 8.0, 8.0)))
    @test err < 2e-4
    @test isnan(SP.cubic_sample(A, 1.5, 5.0, 5.0)) && isnan(SP.cubic_sample(A, 5.0, 19.5, 5.0))
    @test SP.cubic_sample(A, 6.0, 7.0, 8.0) ≈ A[6, 7, 8]
    out = zeros(3); SP.cubic_sample!(out, A, [5.3, 6.0, 9.0], [7.7, 7.0, 3.5], [9.1, 8.0, 12.2]); @test out[2] ≈ A[6, 7, 8]
end

# toy meta of a 2-level nested hierarchy (top 32^3, a 24^3 child with margin 4 -> padded 32^3), analytic species kernels with a scale-dependent ratio
function _toy_dir()
    d = mktempdir()
    write(joinpath(d, "meta.txt"), """levelmin 5
levelmax 6
boxlength 64.0
margin 4
L 5 0 0 0 0 0 0 32 32 32 0 0 0 0 0 0 32 32 32
L 6 8 8 8 16 16 16 24 24 24 8 8 8 16 16 16 24 24 24
""")
    write(joinpath(d, "meta.done"), ""); d
end
function _toy_table(f; n = 4096, u0 = log(1e-3), u1 = log(1e2))
    (; u0, du = (u1 - u0) / (n - 1), lt = [log(f(exp(u0 + (u1 - u0) * (i - 1) / (n - 1)))) for i in 1:n], n)
end
@testset "Species: one noise, several transfers (music_conv tabs)" begin
    Tc = k -> 3k^-1.5 * exp(-0.5k); Rb = k -> 0.9 / (1 + (k / 2)^2) + 0.05; Rg = k -> 0.8 + 0.1 * tanh(log(k))
    fb = 0.16; fc = 1 - fb
    tabs = [_toy_table(Tc), _toy_table(k -> Tc(k) * Rb(k)), _toy_table(k -> fc * Tc(k) + fb * Tc(k) * Rb(k)), _toy_table(k -> Tc(k) * Rg(k))]
    d = _toy_dir(); Random.seed!(11)
    noise = (l, np) -> randn(np[3], np[2], np[1])
    r = ZS.DeepDisp.music_conv(d; backend = KernelAbstractions.CPU(), T = Float64, wait = false, tabs, noise)
    @test r.ntf == 4
    c, b, m, g = (r.data[t][5] for t in 1:4)               # periodic top grid: exact mode-by-mode ratios
    @test size(c) == (32, 32, 32)
    @test maximum(abs.(m .- (fc .* c .+ fb .* b))) / maximum(abs.(m)) < 1e-6          # delta_m = f_c dc + f_b db (to the table interpolation)
    rs = SP.ratio_spectrum(c, b; dx = 2.0, nbins = 8, kmin_cells = 2)
    kk = rs.k; @test maximum(abs.(rs.ratio ./ Rb.(kk) .- 1)) < 0.12       # shells average the ratio over a k range (window + shell width)
    # nested level: all four share the noise; the level fields obey the same linearity (splice is linear), and ratios hold on the interior
    c6, b6, m6, g6 = (r.data[t][6] for t in 1:4)
    @test maximum(abs.(m6 .- (fc .* c6 .+ fb .* b6))) / maximum(abs.(m6)) < 1e-6
    rs6 = SP.ratio_spectrum(c6, g6; dx = 1.0, nbins = 5, kmin_cells = 2, kmax_frac = 0.4)
    @test all(abs.(rs6.ratio ./ Rg.(rs6.k) .- 1) .< 0.2)
end

@testset "Species: CLASS kernels (A_s) against the P13 MUSIC tables" begin
    cdir = "/zpool/nvme/data/tabel_scratch/deepzoom/p13b/class"; tf1 = "/zpool/nvme/data/tabel_scratch/deepzoom/gas/species/noise25/tf1.bin"
    if isdir(cdir) && isfile(tf1)
        bg = ZS.LinBackground(joinpath(cdir, "p13_background.dat"); Ωc = 0.259605, Ωb = 0.0488911)
        lt = ZS.LinTransfer(cdir, "p13_", bg; kmax_ext = 1.0, h = 0.67742, zmax = 200.5)
        a0 = 1 / 201.0; fb = 0.0488911 / (0.259605 + 0.0488911)
        tm = SP.kernel_table(lt, :dm, a0); tc = SP.kernel_table(lt, :dc, a0); tb = SP.kernel_table(lt, :db, a0)
        ref = ZS.DeepDisp.read_tf_table(tf1)
        kt(t, k) = (x = (log(k) - t.u0) / t.du; i0 = floor(Int, x); f = x - i0; exp((1 - f) * t.lt[i0+1] + f * t.lt[i0+2]))
        for k in (0.01, 1.0, 100.0, 3000.0)
            @test kt(tm, k) / kt(ref, k) ≈ 1 atol = 2e-5
            @test kt(tm, k) ≈ (1 - fb) * kt(tc, k) + fb * kt(tb, k) rtol = 1e-4
        end
        # the baryon suppression below the Jeans/Silk scale and the CLASS velocity ratio
        @test SP.class_ratio(lt, :db, :dc, 100.0, a0) < 0.52 && SP.class_ratio(lt, :db, :dc, 1000.0, a0) < 0.2
        @test SP.class_ratio(lt, :Gb, :Gc, 100.0, a0) ≈ 0.874 atol = 0.01          # CLASS Newtonian t_b/t_cdm = 1 - 0.126 (P7b)
        @test SP.class_ratio(lt, :Gb, :Gc, 0.001, a0) ≈ 1 atol = 1e-3
    else
        @info "CLASS p13 tables / MUSIC tf1.bin not present: skipping the A_s kernel comparison"
    end
end

@testset "Species: per-level sampling with coarser-level fallback" begin
    f(x, y, z) = 1 + 0.1 * sin(0.7x) * cos(0.5y) + 0.05 * z; g(x, y, z) = 3 * sin(0.4x + 0.3z)
    mk(dx, h, n) = (; first = (-h, -h, -h), dx, n = (n, n, n),
                    db = [f(-h + dx * (i - 1), -h + dx * (j - 1), -h + dx * (k - 1)) for i in 1:n, j in 1:n, k in 1:n],
                    vb = cat((Float32[g(-h + dx * (i - 1), -h + dx * (j - 1), -h + dx * (k - 1)) * (a == 1) for i in 1:n, j in 1:n, k in 1:n] for a in 1:3)...; dims = 4))
    levels = [mk(0.2, 6.0, 61), mk(0.1, 2.0, 41)]                      # AMR 0 (coarse, wide), AMR 1 (fine, narrow)
    q = ([0.33, 3.0, 1.37], [0.21, -1.0, -0.4], [-0.9, 2.0, 0.55])       # the 2nd point is outside the fine crop
    D, V1, V2, V3 = ZoomLPT.Species.sample_levels(levels, 1, 1, q)
    @test all(isapprox.(D, f.(q...); atol = 2e-4)) && all(isapprox.(V1, g.(q...); atol = 2e-3)) && all(V2 .== 0)
    D0, = ZoomLPT.Species.sample_levels(levels, 1, 0, q); @test all(isapprox.(D0, f.(q...); atol = 2e-3))      # level 0 only: coarse resolution
    Dn, = ZoomLPT.Species.sample_levels(levels, 1, 1, ([30.0], [0.0], [0.0])); @test isnan(Dn[1])
end

@testset "Species: Zel'dovich Eulerian mapping of a Lagrangian crop" begin
    A = 0.4; kk = 2π / 20; n = 64; dx = 0.5
    ψx(q) = A / kk * sin(kk * q) * 0.3                      # 1-D displacement along x: J = 1 + 0.3 A cos(k q)
    first = (-16.0, -16.0, -16.0)
    qs(i) = first[1] + dx * (i - 1)
    psi = zeros(Float32, n, n, n, 3); for i in 1:n; psi[i, :, :, 1] .= ψx(qs(i)); end
    rE = ZoomLPT.Species.inv_jacobian_delta(psi, dx)
    @test maximum(abs(rE[i, 10, 10] - (1 / (1 + 0.3 * A * cos(kk * qs(i))) - 1)) for i in 6:n-5) < 2e-5
    vel = zeros(Float32, n, n, n, 3); for i in 1:n; vel[i, :, :, 1] .= 2 * ψx(qs(i)); end
    lev = (; first, dx, n = (n, n, n), sb = psi, rb = rE, vb = vel)
    xs = [-5.3, 1.7, 6.2]; ys = zeros(3); zs = zeros(3)
    D, V1, V2, V3 = ZoomLPT.Species.sample_levels_lag([lev], 1, 0, (xs, ys, zs))
    qtrue = [begin; q = x; for _ in 1:60; q = x - ψx(q); end; q; end for x in xs]
    @test maximum(abs.(D .- (1 ./ (1 .+ 0.3 * A .* cos.(kk .* qtrue)) .- 1))) < 2e-4
    @test maximum(abs.(V1 .- 2 .* ψx.(qtrue))) < 2e-4
end
