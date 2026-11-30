# test_chem.jl — the analytic H+H2 chemistry hook: block-batched results match a
# direct ChemistryKernels call on the same physical cells (to f16/codec
# quantization), and Tau moves by exactly ΔGe (dual-energy consistency).
import ChemistryKernels
const CKm = ChemistryKernels

for BE in BACKENDS
@testset "chem_level! matches direct ChemistryKernels [$BE]" begin
    MH = 1.6726e-24; KB = 1.380649e-16; FH = 0.76; GAM = 5/3
    z = 30.0; nH = 1.0e-1                              # cosmic gas, physical CGS
    T0 = 100.0; xe = 2e-4; xh2 = 1e-6
    hier = AMRHierarchy(; nbase = (32, 32, 32), B = 16, backend = BE,
                        T = Float16, nsp = 2, gamma = GAM)
    lev0 = init_base_level!(hier)
    p0 = lev0.byorigin[(UInt128(0), UInt128(0), UInt128(0))]
    add_block!(hier, 1, p0, (4, 4, 4))
    build_level_tables!(hier, 0); build_level_tables!(hier, 1)
    rho = nH * MH / FH
    eint = KB * T0 / ((GAM - 1) * 1.22 * MH)
    for l in 0:1
        lev = hier.levels[l+1]
        n = lev.cap * lev.stride
        hD = fill(0.0, n); hG = fill(0.0, n); hz = zeros(n)
        for s in lev.live, c in ((Int(s)-1)*lev.stride+1):((Int(s)-1)*lev.stride+lev.nd^3)
            hD[c] = rho; hG[c] = rho * eint
        end
        BlockAMR.encode_from_host!(lev, hD, hz, hz, hz, hG, hG)  # Tau = Ge (at rest)
        hh = fill(CKm.encode_log2sp(Float32(xe * FH)), n)        # HII mass fraction ≈ xe·FH
        hm = fill(CKm.encode_log2sp(Float32(2 * xh2 * FH)), n)
        copyto!(lev.sp[1], hh); copyto!(lev.sp[2], hm)
    end
    dt = 1e13
    for l in 0:1
        chem_level!(hier, l, dt; a_value = 1/(1+z), density_units = 1.0,
                    length_units = 1.0, time_units = 1.0, fh = FH,
                    mode = :analytic_u16)     # match the analytic reference below
    end
    # direct reference on ONE identical cell
    r = [Float32(rho)]; e = [Float32(eint)]
    h = [CKm.encode_log2sp(Float32(xe * FH))]; m = [CKm.encode_log2sp(Float32(2 * xh2 * FH))]
    CKm.solve_chem_analytic_u16!(r, e, h, m; a_value = 1/(1+z), dt = dt,
        density_units = 1.0, length_units = 1.0, time_units = 1.0, fh = FH,
        backend = :cpu, precision = Float32)
    for l in 0:1
        lev = hier.levels[l+1]
        s = lev.live[1]; base = (Int(s)-1)*lev.stride
        idx = base + (lev.ng*lev.nd + lev.ng)*lev.nd + lev.ng + 1
        esc = Array(lev.Esc)[s]
        ge  = Float64(Array(lev.Ge)[idx]) * esc
        tau = Float64(Array(lev.Tau)[idx]) * esc
        @test isapprox(ge / rho, Float64(e[1]); rtol = 5e-3)      # f16 quantization
        @test isapprox(tau, ge; rtol = 5e-3)                      # ΔTau ≡ ΔGe (at rest)
        hII = CKm.decode_log2sp(Float64, Array(lev.sp[1])[idx])
        h2  = CKm.decode_log2sp(Float64, Array(lev.sp[2])[idx])
        @test isapprox(hII, CKm.decode_log2sp(Float64, h[1]); rtol = 5e-3)
        @test isapprox(h2,  CKm.decode_log2sp(Float64, m[1]); rtol = 5e-3)
    end
end
end # for BE

for BE in BACKENDS
@testset "chem_level! with HD (nsp = 3) matches a direct deuterium solve [$BE]" begin
    MH = 1.6726e-24; KB = 1.380649e-16; FH = 0.76; GAM = 5/3
    z = 20.0; nH = 1.0e3; T0 = 300.0; xe = 1e-4; xh2 = 1e-3; xhd = 1e-9
    hier = AMRHierarchy(; nbase = (32, 32, 32), B = 16, backend = BE, T = Float16, nsp = 3, gamma = GAM)
    lev = init_base_level!(hier); build_level_tables!(hier, 0)
    rho = nH * MH / FH; eint = KB * T0 / ((GAM - 1) * 1.22 * MH)
    n = lev.cap * lev.stride
    hD = fill(0.0, n); hG = fill(0.0, n); hz = zeros(n)
    for s in lev.live, c in ((Int(s)-1)*lev.stride+1):((Int(s)-1)*lev.stride+lev.nd^3)
        hD[c] = rho; hG[c] = rho * eint
    end
    BlockAMR.encode_from_host!(lev, hD, hz, hz, hz, hG, hG)
    hh = fill(CKm.encode_log2sp(Float32(xe * FH)), n); hm = fill(CKm.encode_log2sp(Float32(2 * xh2 * FH)), n); hd = fill(CKm.encode_log2sp(Float32(xhd)), n)
    copyto!(lev.sp[1], hh); copyto!(lev.sp[2], hm); copyto!(lev.sp[3], hd)
    dt = 3e12       # ~0.1 Myr
    kw = (; a_value = 1/(1+z), density_units = 1.0, length_units = 1.0, time_units = 1.0, fh = FH)
    chem_level!(hier, 0, dt; kw...)
    # reference = the Float64 gate-free :unified oracle (ROS2, rtol 1e-6) on the same quantised initial state, NOT the code under test.
    dq(x) = Float64(CKm.decode_log2sp(Float64, CKm.encode_log2sp(Float32(x))))
    r = [Float64(rho)]; e = [Float64(eint)]
    H = [dq(xe * FH) * rho]; M = [dq(2 * xh2 * FH) * rho]; D = [dq(xhd) * rho]
    CKm.solve_chem_device!(r, e, H, M, D; dt = dt, deuterium = true, backend = :cpu, precision = Float64, solver = :unified, rtol = 1e-6,
                           itcap = 10^7, kw...)
    s = lev.live[1]; idx = (Int(s)-1)*lev.stride + (lev.ng*lev.nd + lev.ng)*lev.nd + lev.ng + 1
    hd1 = CKm.decode_log2sp(Float64, Array(lev.sp[3])[idx])
    ge = Float64(Array(lev.Ge)[idx]) * Array(lev.Esc)[s]; h2b = CKm.decode_log2sp(Float64, Array(lev.sp[2])[idx])
    @info "chem vs f64 unified" dev_HD = hd1 / Float64(D[1] / r[1]) - 1 dev_H2 = h2b / Float64(M[1] / r[1]) - 1 dev_e = ge / rho / Float64(e[1]) - 1
    @test hd1 != xhd                                                      # HD evolved
    # tolerances vs the f64 unified oracle (measured, CPU == CUDA): HD -1.8 % (default solver etol = 0.02 + u16 codec 0.06 %; scales with etol),
    # H2 -7e-4, e < 2e-3 (f16 Ge)
    @test isapprox(hd1, Float64(D[1] / r[1]); rtol = 3e-2)
    @test isapprox(CKm.decode_log2sp(Float64, Array(lev.sp[2])[idx]), Float64(M[1] / r[1]); rtol = 2e-2)
    ge = Float64(Array(lev.Ge)[idx]) * Array(lev.Esc)[s]
    @test isapprox(ge / rho, Float64(e[1]); rtol = 2e-2)
    # nsp = 2 hierarchies are untouched: no deuterium path, HD species absent
    hier2 = AMRHierarchy(; nbase = (32, 32, 32), B = 16, backend = BE, T = Float32, nsp = 2, gamma = GAM)
    @test BlockAMR.lev_nsp(hier2) == 2
end
end # for BE


# Deep-level sub-quantum chemistry: at the finest AMR levels the per-call dt (~10^3 yr) changes
# x_e / x_H2 by far less than half a log2-u16 ULP (0.058 %), so a u16-in/u16-out solve rounds the
# update away EVERY call and freezes the chemistry (gas_smoke.md s12: x_e stuck at its z = 200
# value, x_H2 stuck at ~2e-5 in the n_H ~ 0.7 cm^-3 halo core).  The default :full_f32 path must
# keep the sub-quantum remainder (sigma-Delta carry) and track an f64 reference to ~10 %.
for BE in BACKENDS
@testset "chem_level! sub-quantum steps accumulate (sigma-Delta carry) [$BE]" begin
    MH = 1.6726e-24; KB = 1.380649e-16; FH = 0.76; GAM = 5/3
    z = 15.0; nH = 0.65; T0 = 2300.0; xe = 3.35e-4; xh2 = 1.8e-5      # mass fraction of H2
    rho = nH * MH / FH; eint = KB * T0 / ((GAM - 1) * 1.22 * MH)
    dt = 2.0e10; nstep = 1500                                         # ~ 660 yr x 1500 ~ 1 Myr
    function run_mode(mode)
        hier = AMRHierarchy(; nbase = (8, 8, 8), B = 8, backend = BE, T = Float32, nsp = 3, gamma = GAM)
        lev = init_base_level!(hier); build_level_tables!(hier, 0)
        n = lev.cap * lev.stride
        hD = fill(0.0, n); hG = fill(0.0, n); hz = zeros(n)
        for s in lev.live, c in ((Int(s)-1)*lev.stride+1):((Int(s)-1)*lev.stride+lev.nd^3); hD[c] = 1.0; hG[c] = eint; end
        BlockAMR.encode_from_host!(lev, hD, hz, hz, hz, hG, hG)        # code density 1 <-> rho via density_units
        copyto!(lev.sp[1], fill(CKm.encode_log2sp(Float32(xe * FH)), n))
        copyto!(lev.sp[2], fill(CKm.encode_log2sp(Float32(xh2)), n))
        copyto!(lev.sp[3], fill(CKm.encode_log2sp(1.0f-9), n))
        for _ in 1:nstep
            chem_level!(hier, 0, dt; a_value = 1/(1+z), density_units = rho, length_units = 1.0, time_units = 1.0,
                        hubble = 67.66, Om = 0.3085, OL = 0.6915, fh = FH, mode = mode, tmax = 0.0)
        end
        s = lev.live[1]; idx = (Int(s)-1)*lev.stride + (lev.ng*lev.nd + lev.ng)*lev.nd + lev.ng + 1
        (CKm.decode_log2sp(Float64, Array(lev.sp[1])[idx]) / FH, CKm.decode_log2sp(Float64, Array(lev.sp[2])[idx]))
    end
    # f64 reference, same dt sequence, same e (cgs) -- CPU solve_chem!
    r = [rho]; e = [eint]; h = [xe * FH * rho]; m = [xh2 * rho]; d = [1.0e-9 * rho]
    for _ in 1:nstep
        CKm.solve_chem!(r, e, h, m, d; a_value = 1/(1+z), dt = dt, density_units = 1.0, length_units = 1.0, time_units = 1.0,
                        hubble = 67.66, Om = 0.3085, OL = 0.6915, fh = FH, deuterium = true, precision = Float64)
    end
    xe_ref = h[1] / rho / FH; xh2_ref = m[1] / rho
    @test xh2_ref > 1.3 * xh2                                         # the reference really evolves
    xe32, xh2_32 = run_mode(:full_f32)
    xe16, xh2_16 = run_mode(:full_u16)
    @test isapprox(xh2_32, xh2_ref; rtol = 0.15)
    @test isapprox(xe32, xe_ref; rtol = 0.05)
    @test abs(xh2_16 / xh2 - 1) < 0.02                                # documents the u16 freeze (why it is not the default)
end
end # for BE

# dt-LADDER regression (gas_smoke s15): the same physical time integrated with the root dt (L0, 3 calls/Myr)
# and the deepest-level dt (L9, ~1600 calls/Myr) must agree.  :full_f32 (u16 storage + f32 update + sigma-Delta
# carry in lev.spr) is dt-independent; :full_u16 (encode inside the solver, no carry) freezes at the L9 dt.
for BE in BACKENDS
@testset "chem_level! dt-ladder: x_H2 independent of call cadence; spr carry is live [$BE]" begin
    MH = 1.6726e-24; KB = 1.380649e-16; FH = 0.76; GAM = 5/3
    z = 15.0; nH = 0.65; T0 = 2300.0; xe = 3.35e-4; xh2 = 1.8e-5
    rho = nH * MH / FH; eint = KB * T0 / ((GAM - 1) * 1.22 * MH)
    tot = 3.156e13                                                    # 1 Myr
    function run(mode, dt)
        hier = AMRHierarchy(; nbase = (8, 8, 8), B = 8, backend = BE, T = Float32, nsp = 3, gamma = GAM)
        lev = init_base_level!(hier); build_level_tables!(hier, 0); n = lev.cap * lev.stride
        hD = fill(0.0, n); hG = fill(0.0, n); hz = zeros(n)
        for s in lev.live, c in ((Int(s)-1)*lev.stride+1):((Int(s)-1)*lev.stride+lev.nd^3); hD[c] = 1.0; hG[c] = eint; end
        BlockAMR.encode_from_host!(lev, hD, hz, hz, hz, hG, hG)
        copyto!(lev.sp[1], fill(CKm.encode_log2sp(Float32(xe * FH)), n))
        copyto!(lev.sp[2], fill(CKm.encode_log2sp(Float32(xh2)), n))
        copyto!(lev.sp[3], fill(CKm.encode_log2sp(1.0f-9), n))
        for _ in 1:round(Int, tot / dt)
            chem_level!(hier, 0, dt; a_value = 1/(1+z), density_units = rho, length_units = 1.0, time_units = 1.0,
                        hubble = 67.66, Om = 0.3085, OL = 0.6915, fh = FH, mode = mode)
        end
        s = lev.live[1]; idx = (Int(s)-1)*lev.stride + (lev.ng*lev.nd + lev.ng)*lev.nd + lev.ng + 1
        (CKm.decode_log2sp(Float64, Array(lev.sp[2])[idx]), maximum(abs, Array(lev.spr[2])))
    end
    h0, _ = run(:full_f32, 1.0e13); h9, spr9 = run(:full_f32, 1.93e10)
    @test isapprox(h9, h0; rtol = 0.05)                               # cadence-independent
    @test h9 > 1.5 * xh2                                              # and it really evolved
    @test spr9 > 0                                                    # the carry is actually used
    hu, _ = run(:full_u16, 1.93e10)
    @test abs(hu / xh2 - 1) < 0.02                                    # documents the frozen no-carry path
end
end # for BE

for BE in BACKENDS
@testset "species CMA: pulse advects with the flow [$BE]" begin
    hier = AMRHierarchy(; nbase = (32, 32, 32), B = 16, backend = BE, nsp = 2)
    lev = init_base_level!(hier); build_level_tables!(hier, 0)
    n = lev.cap * lev.stride
    hD = fill(1.0, n); hS = fill(0.5, n); hz = zeros(n)
    hG = fill(1.5, n); hT = fill(1.5 + 0.5 * 0.25, n)
    BlockAMR.encode_from_host!(lev, hD, hS, hz, hz, hT, hG)
    # X2: Gaussian pulse in x at x0 = 0.25
    hsp = fill(CKm.encode_log2sp(1.0f-6), n)
    for s in lev.live
        m = lev.meta[s]; base = (Int(s)-1)*lev.stride
        for k in 1:16, j in 1:16, i in 1:16
            x = (Float64(m.origin[1]) + i - 0.5) / 32
            X = 1e-6 + 0.01 * exp(-(mod(x - 0.25 + 0.5, 1.0) - 0.5)^2 / (2 * 0.06^2))
            hsp[base + ((lev.ng+k-1)*lev.nd + (lev.ng+j-1))*lev.nd + (lev.ng+i-1) + 1] =
                CKm.encode_log2sp(Float32(X))
        end
    end
    copyto!(lev.sp[2], hsp)
    copyto!(lev.sp[1], fill(CKm.encode_log2sp(0.76f0), n))
    t = 0.0
    for _ in 1:60
        dt = compute_dt(hier)
        hierarchy_rk2_step!(hier, dt); t += dt
    end
    # peak location tracks x0 + 0.5·t
    hs = Array(lev.sp[2]); best = 0.0; xb = 0.0
    for s in lev.live
        m = lev.meta[s]; base = (Int(s)-1)*lev.stride
        for i in 1:16
            X = CKm.decode_log2sp(Float64,
                hs[base + ((lev.ng+8-1)*lev.nd + (lev.ng+8-1))*lev.nd + (lev.ng+i-1) + 1])
            X > best && (best = X; xb = (Float64(m.origin[1]) + i - 0.5) / 32)
        end
    end
    xexp = mod(0.25 + 0.5 * t, 1.0)
    @test best > 3e-3                                   # pulse survived
    @test abs(mod(xb - xexp + 0.5, 1.0) - 0.5) < 0.08   # tracked the flow
end
end # for BE
