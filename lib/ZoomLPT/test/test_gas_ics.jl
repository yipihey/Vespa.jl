# test_gas_ics.jl — P7d+: baryon IC fields from CDM element fields with CLASS transfer-function ratios (TwoFluid.gas_ics_fields).
using ZoomLPT, Test
const TFg = ZoomLPT.TwoFluid
@testset "gas_ics_fields: δ_b = R_δ δ_c, v_b = R_θ v_c on a tier-free synthetic lattice" begin
    N = 48; L = 1.0; h = L / N; nl = 2 * 36                      # lattice spacing h/2 (a lattice with spacing = cell is CIC-resonant), covering cells 6..42
    k1 = 2π * 3 / L; A = 1.0e-3                                   # one mode along x: s_x = A sin(k1 x), 3 wavelengths
    cs = ((0:nl-1) .- (nl - 1) / 2) .* (h / 2) .+ L / 2
    n = nl^3; u = zeros(3, n); sx = zeros(3, n); pp = zeros(3, n); e = 0
    for kz in 1:nl, jy in 1:nl, ix in 1:nl
        e += 1; x = cs[ix]
        sx[1, e] = A * sin(k1 * x); pp[1, e] = 0.4 * A * sin(k1 * x)
        u[:, e] .= ((x + sx[1, e]) / L, cs[jy] / L, cs[kz] / L)
    end
    kt = 10 .^ range(-1, 3; length = 200); Rd(k) = 1 / (1 + (k / 60)^2); Rt(k) = 1 - 0.3 * k^2 / (k^2 + 400^2)
    z1 = ones(1, length(kt))
    tab = TFg.ClassTables([200.0], collect(kt), 2.0 .* z1, 2.0 .* Rd.(kt)', z1, 3.0 .* z1, 3.0 .* Rt.(kt)', z1, 0.67, 2e-9, 0.96, 0.05)
    r = TFg.gas_ics_fields(u, sx, pp, fill(h^3 / 8, n), N, L, tab, 1)
    xc(i) = (i - 0.5) * h; ci = 21:28
    amp = A * k1
    errc = maximum(abs(r.δc[i, 24, 24] + amp * cos(k1 * xc(i))) for i in ci)         # δ_c = -∇·s up to the O(δ²) Eulerian shift
    @test errc < 0.03 * amp
    kk = k1                                                                          # mode wavenumber [h/Mpc]: kt in h/Mpc, L in Mpc/h -> k = 2π n / L
    errb = maximum(abs(r.δb[i, 24, 24] - Rd(kk) * (-amp * cos(k1 * xc(i)))) for i in ci)
    @test errb < 0.03 * amp
    errv = maximum(abs(r.vb[1][i, 24, 24] - Rt(kk) * 0.4 * A * sin(k1 * xc(i)) / L) for i in ci)
    @test errv < 0.03 * 0.4 * A / L
    @test maximum(abs.(r.vb[2][ci, 24, 24])) < 1e-9
    # R = 1 (identical tables) leaves the CDM fields unchanged
    tab1 = TFg.ClassTables([200.0], collect(kt), 2.0 .* z1, 2.0 .* z1, z1, 3.0 .* z1, 3.0 .* z1, z1, 0.67, 2e-9, 0.96, 0.05)
    r1 = TFg.gas_ics_fields(u, sx, pp, fill(h^3 / 8, n), N, L, tab1, 1)
    @test maximum(abs.(r1.δb .- r1.δc)) < 1e-12 && maximum(abs.(r1.vb[1] .- r1.vc[1])) < 1e-12
end

@testset "cdm_split_amplitudes: f_c a_d + f_b R_d a_d = 1 (total matter conserved), identity for R = 1 / f_b = 0" begin
    kt = 10 .^ range(-1, 3; length = 200); z1 = ones(1, length(kt)); Rd(k) = 0.5 + 0.1 / (1 + (k / 60)^2); Rt(k) = 0.87
    tab = TFg.ClassTables([200.0], collect(kt), 2.0 .* z1, 2.0 .* Rd.(kt)', z1, 3.0 .* z1, 3.0 .* Rt.(kt)', z1, 0.67, 2e-9, 0.96, 0.05)
    fb = 0.1585; fc = 1 - fb
    ad, av = TFg.cdm_split_amplitudes(tab, 1, fc, fb; k = 100.0)
    @test isapprox(fc * ad + fb * Rd(100.0) * ad, 1; atol = 1e-3)
    @test isapprox(fc * av + fb * Rt(100.0) * av, 1; atol = 1e-12)
    @test 1.08 < ad < 1.09 && 1.01 < av < 1.03
    @test all(TFg.cdm_split_amplitudes(tab, 1, 1.0, 0.0) .== (1.0, 1.0))
end

@testset "gas_ics_fields deconv: high-k mode amplitude recovered (top-grid CIC + FD4 response)" begin
    N = 48; L = 1.0; h = L / N; nl = 2 * 36; nm = 9                # k = 2π 9/L: k h = 1.18 (response ~0.75)
    k1 = 2π * nm / L; A = 2.0e-4
    cs = ((0:nl-1) .- (nl - 1) / 2) .* (h / 2) .+ L / 2
    n = nl^3; u = zeros(3, n); sx = zeros(3, n); pp = zeros(3, n); e = 0
    for kz in 1:nl, jy in 1:nl, ix in 1:nl
        e += 1; x = cs[ix]; sx[1, e] = A * sin(k1 * x); pp[1, e] = 0.4 * A * sin(k1 * x); u[:, e] .= ((x + sx[1, e]) / L, cs[jy] / L, cs[kz] / L)
    end
    kt = 10 .^ range(-1, 3; length = 200); z1 = ones(1, length(kt)); tab = TFg.ClassTables([200.0], collect(kt), 2.0 .* z1, 2.0 .* z1, z1, 3.0 .* z1, 3.0 .* z1, z1, 0.67, 2e-9, 0.96, 0.05)
    r0 = TFg.gas_ics_fields(u, sx, pp, fill(h^3 / 8, n), N, L, tab, 1); r1 = TFg.gas_ics_fields(u, sx, pp, fill(h^3 / 8, n), N, L, tab, 1; deconv = true)
    amp = A * k1; xc(i) = (i - 0.5) * h; ci = 21:28
    e0 = maximum(abs(r0.δc[i, 24, 24] + amp * cos(k1 * xc(i))) for i in ci) / amp; e1 = maximum(abs(r1.δc[i, 24, 24] + amp * cos(k1 * xc(i))) for i in ci) / amp
    @test e0 > 0.15 && e1 < 0.05          # the plain estimator loses > 15 % of a k h = 1.2 mode; the deconvolved one recovers it to < 5 %
    v1 = maximum(abs(r1.vc[1][i, 24, 24] - 0.4 * A * sin(k1 * xc(i)) / L) for i in ci) / (0.4 * A / L)
    @test v1 < 0.05
end
