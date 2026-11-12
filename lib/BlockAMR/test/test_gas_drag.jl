# test_gas_drag.jl — ADR-0008 P7c: target-velocity Compton drag (port of the pmf-glm tests), isolated-domain gas boundaries, GasCosmo units.
#
# Ported from yipihey/pmf-glm (test/inherited/test_terminal_ct.jl: "exact linear drag preserves thermal energy",
# "exponential drag keeps the resolved force impulse"), with the same numbers; here on BlockAMR block pools (f32 and f16 storage).
import ChemistryKernels
const CK7 = ChemistryKernels

function _uniform_hier(BE, T; N = 16, B = 8, nsp = 2)
    hier = AMRHierarchy(; nbase = (N, N, N), B = B, backend = BE, T = T, nsp = nsp, gamma = 5/3, cfl = 0.3)
    init_base_level!(hier); build_level_tables!(hier, 0)
    return hier
end
function _fill_uniform!(hier; ρ, v, etherm, B3 = (0f0, 0f0, 0f0))
    lev = hier.levels[1]; n = lev.cap * lev.stride
    hD = fill(Float64(ρ), n); hS = [fill(Float64(ρ * v[d]), n) for d in 1:3]
    hG = fill(Float64(ρ * etherm), n); hT = fill(Float64(ρ * etherm + 0.5 * ρ * sum(abs2, v)), n)
    BlockAMR.encode_from_host!(lev, hD, hS[1], hS[2], hS[3], hT, hG)
    return nothing
end
function _cell(hier, f)   # first active cell, decoded
    lev = hier.levels[1]; s = lev.live[1]; idx = (Int(s) - 1) * lev.stride + ((lev.ng) * lev.nd + lev.ng) * lev.nd + lev.ng + 1
    sc = f === :D ? lev.Dsc : (f in (:S1, :S2, :S3) ? lev.Ssc : f === :Tau ? lev.Esc : lev.Gsc)
    return Float64(Array(getfield(lev, f))[idx]) * Float64(Array(sc)[s])
end

for BE in BACKENDS, T in (Float32, Float16)
@testset "target-velocity linear drag [$BE,$T]" begin
    hier = _uniform_hier(BE, T)
    ρ = 2.0; v = (3.0, -2.0, 1.0); eth = 4.0 / 2.0
    _fill_uniform!(hier; ρ, v, etherm = eth)
    vt = (0.25, -0.5, 0.125); q = 3.0
    compton_drag!(hier, exp(-q); target_velocity = vt)
    tol = T === Float16 ? 2e-3 : 2e-6
    for (d, f) in enumerate((:S1, :S2, :S3))
        @test _cell(hier, f) / _cell(hier, :D) ≈ vt[d] + (v[d] - vt[d]) * exp(-q) rtol = tol atol = tol
    end
    # thermal energy preserved: Tau - KE == Ge
    ke = 0.5 * (_cell(hier, :S1)^2 + _cell(hier, :S2)^2 + _cell(hier, :S3)^2) / _cell(hier, :D)
    @test _cell(hier, :Tau) - ke ≈ _cell(hier, :Ge) rtol = (T === Float16 ? 5e-3 : 1e-5)
end

@testset "exponential drag keeps the resolved force impulse [$BE,$T]" begin
    ρ0 = 2.0; v0 = (0.8, -0.3, 0.2); dv = (0.4, -0.2, 0.1); target = (0.1, -0.05, 0.02)
    tol = T === Float16 ? 3e-3 : 3e-6
    for q in (0.0, 1e-6, 0.1, 1.0, 10.0, 1000.0)
        hier = _uniform_hier(BE, T)
        _fill_uniform!(hier; ρ = ρ0, v = v0, etherm = 2.0)
        drag_snapshot!(hier)
        _fill_uniform!(hier; ρ = 2.5, v = v0 .+ dv, etherm = 2.0)     # "trial" no-drag update: new density, v + dv
        drag_exponential!(hier, q; target_velocity = target)
        phi1 = q < 1e-4 ? 1 - q / 2 : -expm1(-q) / q
        for (d, f) in enumerate((:S1, :S2, :S3))
            want = target[d] + exp(-q) * (v0[d] - target[d]) + phi1 * dv[d]
            @test _cell(hier, f) / _cell(hier, :D) ≈ want rtol = tol atol = tol
        end
        q == 0 && @test _cell(hier, :S1) / _cell(hier, :D) ≈ v0[1] + dv[1] rtol = tol
    end
    # stiff limit: terminal velocity target + dv/q (the force is NOT erased)
    hier = _uniform_hier(BE, T)
    _fill_uniform!(hier; ρ = ρ0, v = v0, etherm = 2.0); drag_snapshot!(hier)
    _fill_uniform!(hier; ρ = ρ0, v = v0 .+ dv, etherm = 2.0)
    drag_exponential!(hier, 1000.0; target_velocity = target)
    @test _cell(hier, :S1) / _cell(hier, :D) ≈ target[1] + dv[1] / 1000 rtol = 1e-2 atol = 2e-3
end
end

for BE in BACKENDS
@testset "uniform streaming through an isolated gas domain stays uniform [$BE]" begin
    hier = _uniform_hier(BE, Float32; N = 16, B = 8)
    ρ = 0.16; v = (0.02, -0.01, 0.0); e = 1.0e-3
    N = 16
    ones3 = ones(N^3)
    set_gas_bc!(hier; rho = ρ, v = v, e = e, sp = (CK7.encode_log2sp(1.0f-3), CK7.encode_log2sp(1.0f-9)))
    # interior perturbed: a density blob in the middle; inflow faces: lo-x, hi-y (vx>0, vy<0); lo-z/hi-z outflow (vz = 0)
    set_level0_gas!(hier; D = fill(ρ, N^3), vx = fill(v[1], N^3), vy = fill(v[2], N^3), vz = fill(v[3], N^3), e = fill(e, N^3),
                    sp1 = fill(CK7.encode_log2sp(1.0f-3), N^3), sp2 = fill(CK7.encode_log2sp(1.0f-9), N^3))
    hier.λ = 0.3f0 / Float32(0.1)
    for _ in 1:6
        advance_hierarchy!(hier)
    end
    D = level0_field(hier, :D); S1 = level0_field(hier, :S1); S2 = level0_field(hier, :S2)
    @test maximum(abs.(D .- ρ)) < 2e-6
    @test maximum(abs.(S1 ./ D .- v[1])) < 2e-6
    @test maximum(abs.(S2 ./ D .- v[2])) < 2e-6
    # an off-state interior blob advects OUT at the downstream faces without wrapping around (no periodic re-entry)
    Dp = fill(ρ, N^3); for k in 7:10, j in 7:10, i in 7:10; Dp[i + N * ((j - 1) + N * (k - 1))] = 2ρ; end
    set_level0_gas!(hier; D = Dp, vx = fill(v[1], N^3), vy = fill(v[2], N^3), vz = fill(v[3], N^3), e = fill(e, N^3),
                    sp1 = fill(CK7.encode_log2sp(1.0f-3), N^3), sp2 = fill(CK7.encode_log2sp(1.0f-9), N^3))
    m0 = sum(level0_field(hier, :D))
    for _ in 1:60; advance_hierarchy!(hier); end
    D2 = level0_field(hier, :D)
    @test sum(D2) < m0                                  # blob left through the outflow face
    @test maximum(abs.(D2 .- ρ)) < 0.6ρ                 # blob smeared/advected, no wrap-around re-entry of the excess
end
end

@testset "GasCosmo: radiation-aware units and rates" begin
    Ωb = 0.048891; Ωc = 0.259605; h = 0.67742; Ωr = 9.1e-5
    E(a) = sqrt((Ωb + Ωc) / a^3 + Ωr / a^4 + (1 - Ωb - Ωc - Ωr))
    gc = GasCosmo(; E, drift = (a1, a2) -> sum(w * 1 / (x^3 * E(x)) for (x, w) in zip(range(a1, a2; length = 201), [1; repeat([4, 2], 99); 4; 1] .* (a2 - a1) / 600)),
                  kick = (a1, a2) -> 0.0, Ωb, Ωc, h, box = 1.0)
    # Γ/H at z = 1000, x_e = 0.0486: ≈ 6 (NOT 6e3)
    @test 5.5 < gas_drag_over_H(gc, 1 / 1001, 0.0486) < 7.0
    # unit consistency: velocity round trip and l/t = 100 L km/s / a
    u = gas_units(gc, 0.01); @test u.v / 1e5 ≈ 100 * gc.box / 0.01 rtol = 1e-12
    @test gas_kms(gc, 0.01, gas_code_velocity(gc, 0.01, (3.0, 0.0, -1.0)))[1] ≈ 3.0
    # da/dτ = a³E and the drift factor invert each other
    a = 1 / 1001; an = a * 1.01; d = gc.drift(a, an)
    @test d ≈ (an - a) / (0.5 * (a + an))^3 / E(0.5 * (a + an)) rtol = 1e-4
    # e(T) round trip
    e = gas_e_of_T(gc, 2728.0, 0.0486); @test gas_T_of_e(gc, e, 0.0486) ≈ 2728.0
end
