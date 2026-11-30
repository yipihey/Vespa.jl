# test_chem_highdens.jl — chem_level!(…; highdens = HighDensity(…)) on the :full_f32 path:
# block-batched result equals a direct ChemistryKernels f32 solve on the same cell (to the
# f16/u16 storage quantization), and differs from the default (the option is live).
# Standalone (not yet in runtests.jl to keep clear of concurrent edits there):
#   julia --project=<env with BlockAMR+ChemistryKernels@high-density> test/test_chem_highdens.jl
using Test, BlockAMR
import ChemistryKernels
const CKh = ChemistryKernels
const BACKENDS_HD = isdefined(Main, :BACKENDS) ? Main.BACKENDS : (:cpu,)

for BE in BACKENDS_HD
@testset "chem_level! highdens (3-body + opacity + CIE) matches direct solve [$BE]" begin
    MH = 1.6726e-24; KB = 1.380649e-16; FH = 0.76; GAM = 5/3; G = 6.674e-8
    nH = 1.0e11; T0 = 900.0; xe = 1e-8; fh2 = 0.2          # fh2 = 2 n_H2 / n_H
    rho = nH * MH / FH
    eint = 1.5 * nH * 1.3 * KB * T0 / rho
    dt = 0.02 * sqrt(3pi / (32G * rho))
    hdopt = CKh.HighDensity(three_body = :pss83, opacity = :jeans)
    function run_level(hd)
        hier = AMRHierarchy(; nbase = (32, 32, 32), B = 16, backend = BE, T = Float16, nsp = 2, gamma = GAM)
        lev = init_base_level!(hier); build_level_tables!(hier, 0)
        n = lev.cap * lev.stride
        hD = fill(0.0, n); hG = fill(0.0, n); hz = zeros(n)
        for s in lev.live, c in ((Int(s)-1)*lev.stride+1):((Int(s)-1)*lev.stride+lev.nd^3)
            hD[c] = rho; hG[c] = rho * eint
        end
        BlockAMR.encode_from_host!(lev, hD, hz, hz, hz, hG, hG)
        copyto!(lev.sp[1], fill(CKh.encode_log2sp(Float32(xe * FH)), n))
        copyto!(lev.sp[2], fill(CKh.encode_log2sp(Float32(fh2 * FH)), n))
        chem_level!(hier, 0, dt; a_value = 1/20, density_units = 1.0, length_units = 1.0,
                    time_units = 1.0, fh = FH, highdens = hd)
        s = lev.live[1]; idx = (Int(s)-1)*lev.stride + (lev.ng*lev.nd + lev.ng)*lev.nd + lev.ng + 1
        gE = Float64(Array(lev.Ge)[idx]) * Array(lev.Esc)[s] / rho   # (distinct names: the
        hM = CKh.decode_log2sp(Float64, Array(lev.sp[2])[idx])       #  closure must not capture ge/h2)
        return gE, hM
    end
    ge, h2 = run_level(hdopt)
    ge0, h20 = run_level(nothing)
    # direct reference (same quantized initial state the gather sees)
    hq = CKh.decode_log2sp(Float64, CKh.encode_log2sp(Float32(xe * FH)))
    mq = CKh.decode_log2sp(Float64, CKh.encode_log2sp(Float32(fh2 * FH)))
    r = [Float64(rho)]; e = [Float64(eint)]; H = [hq * rho]; M = [mq * rho]
    CKh.solve_chem_device!(r, e, H, M; a_value = 1/20, dt = dt, density_units = 1.0, length_units = 1.0,
        time_units = 1.0, fh = FH, solver = :unified, rtol = 1e-6, itcap = 10^7, highdens = hdopt, backend = :cpu, precision = Float64)   # reference: f64 :unified oracle, not the code under test
    @info "chem vs f64 unified" dev_e = ge / Float64(e[1]) - 1 dev_H2 = h2 / (Float64(M[1]) / rho) - 1
    # measured vs the f64 unified oracle: e -3.0e-3 (-5.9e-3 with another step sequence; solver error at etol = 0.02 in this 0.02 t_ff heating transient, -3.8e-3 at etol 0.01; f16 Ge adds 5e-4), H2 -2.4e-3
    @test isapprox(ge, Float64(e[1]); rtol = 8e-3)             # f16 quantization of Ge
    @test isapprox(h2, Float64(M[1]) / rho; rtol = 2e-2)       # u16 codec (σΔ) quantization
    @test abs(h2 / h20 - 1) > 5e-3 || abs(ge / ge0 - 1) > 5e-3 # option is live
    @test_throws ErrorException chem_level!(AMRHierarchy(; nbase = (32, 32, 32), B = 16, backend = BE,
        T = Float16, nsp = 2, gamma = GAM) |> (h -> (init_base_level!(h); build_level_tables!(h, 0); h)),
        0, dt; a_value = 1/20, density_units = 1.0, length_units = 1.0, time_units = 1.0,
        mode = :full_u16, highdens = hdopt)
end
end
