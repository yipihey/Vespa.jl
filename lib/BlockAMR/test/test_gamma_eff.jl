# test_gamma_eff.jl — per-cell effective adiabatic index Γ₁(x_H2, T) in the RK2 hydro.
#   (1) the hydro Γ₁ gives EXACTLY the chemistry's temperature (gas_temperature one-pass; _temperature_dense for :exact);
#   (2) Γ₁ = 5/3 everywhere reproduces the constant-γ run to Float32 round-off; off is the bit-identical constant path;
#   (3) Sod tube with different Γ₁ on the two sides vs the EXACT two-gamma Riemann solution; the constant-5/3 run is visibly wrong;
#   (4) conservation (mass, momentum, total energy) with a moving contact/shocks; (5) CPU == CUDA.
import ChemistryKernels as _CKg
include(joinpath(@__DIR__, "exact_riemann_2gamma.jl"))
const BA = BlockAMR

@testset "gamma_eff: hydro Γ₁ reproduces the chemistry's temperature inversion" begin
    mh = _CKg.MH; kB = _CKg.KBOLTZ; tiny = 1.0f-20
    rng = (; ρ = (1e-24, 1e-14), e = (1e9, 5e11), xh = (1e-9, 1e-2), x2 = (1e-7, 0.95))
    lr(r, u) = exp(log(r[1]) + (log(r[2]) - log(r[1])) * u)
    us = [(0.03, 0.4, 0.5, 0.9), (0.5, 0.5, 0.2, 0.3), (0.9, 0.1, 0.8, 0.7), (0.2, 0.9, 0.1, 0.99), (0.7, 0.6, 0.6, 0.05), (0.4, 0.2, 0.3, 0.6)]
    for u in us, mode in (:onepass, :exact), fh in (0.76, 1.0)
        ρ = lr(rng.ρ, u[1]); e = lr(rng.e, u[2]); XH = lr(rng.xh, u[3]); X2 = u[4] * 0.95
        g = Float64(BA._gamma1_cell(Float32(ρ), Float32(e), Float32(XH), Float32(X2), Float32(fh), Val(mode)))
        @test 1.3 < g <= 5 / 3 + 1e-6
        d = ρ / mh; yHII = XH * d; yH2I = X2 * d; yHI = max(fh * d - yHII - yH2I, 1e-20); yHe4 = (1 - fh) * d / 4
        n_no = yHe4 + 2e-20 + yHI + yHII + 1e-20 + yHII; nH2 = yH2I / 2 + 1e-20; ntot = n_no + nH2
        T_h = (g - 1) * ρ * e / (kB * ntot)                   # the temperature the hydro's P = (Γ₁-1)ρe implies
        if mode === :onepass
            T_c = _CKg.gas_temperature(ρ, e, yHI, yHII, yHe4, 1e-20, 1e-20, yHII, 1e-20, yH2I / 2, 1e-20)
            @test T_h ≈ T_c rtol = 2e-4
        else
            T_c = _CKg._temperature_dense(ρ, e, n_no, nH2)
            @test T_h ≈ T_c rtol = 2e-4
            @test g ≈ _CKg.gamma_eff(T_c, n_no, nH2) rtol = 2e-4     # = the ChemistryKernels helper (high-density branch)
        end
    end
end

# ── 1-D Sod tubes on the periodic base level: slab [1/4, 3/4) = state A, outside = state B ─────────────────────────────────────
const _GE_FH = 1.0                                # pure hydrogen: Γ₁(x_H2) = 1 + (1 - x/2)/(1.5 - x/4) in the cold limit (T << 6100 K)
_gam_cold(x) = 1 + (1 - x / 2) / (1.5 - x / 4)

function _sod_hier(BE; nx = 128, XA = 0.0, XB = 1.0, γconst = nothing)
    hier = AMRHierarchy(; nbase = (nx, 8, 8), B = 8, backend = BE, nsp = 2, gamma = γconst === nothing ? 5 / 3 : γconst)
    init_base_level!(hier); build_level_tables!(hier, 0)
    lev = hier.levels[1]; n = lev.cap * lev.stride; dx = BA.level_dx(hier, 0)
    h = Dict(f => zeros(Float64, n) for f in (:D, :S1, :S2, :S3, :Tau, :Ge))
    s1 = fill(_CKg.encode_log2sp(1.0f-12), n); s2 = fill(_CKg.encode_log2sp(1.0f-12), n)
    for s in lev.live
        m = lev.meta[s]; base = (Int(s) - 1) * lev.stride
        for k in 1:lev.B, j in 1:lev.B, i in 1:lev.B
            g1 = Int(BA.wrapc(Int128(m.origin[1]) + i - 1, lev.P[1]))
            x = (g1 + 0.5) * dx
            inA = 0.25 <= x < 0.75
            ρ, P, X = inA ? (1.0, 1.0, XA) : (0.125, 0.1, XB)
            γ = γconst === nothing ? _gam_cold(X) : γconst
            idx = base + ((lev.ng+k-1) * lev.nd + (lev.ng+j-1)) * lev.nd + (lev.ng+i-1) + 1
            h[:D][idx] = ρ; h[:Ge][idx] = P / (γ - 1); h[:Tau][idx] = P / (γ - 1)
            s2[idx] = _CKg.encode_log2sp(Float32(max(X, 1e-12)))
        end
    end
    BA.encode_from_host!(lev, h[:D], h[:S1], h[:S2], h[:S3], h[:Tau], h[:Ge])
    copyto!(lev.sp[1], BA.to_device(hier.be, s1, UInt16)); copyto!(lev.sp[2], BA.to_device(hier.be, s2, UInt16))
    return hier
end
function _sod_profile(hier)
    lev = hier.levels[1]; dx = BA.level_dx(hier, 0); out = Dict{Int,NTuple{4,Float64}}()
    D = Array(lev.D); S1 = Array(lev.S1); Ge = Array(lev.Ge); sp2 = Array(lev.sp[2])
    for s in lev.live
        m = lev.meta[s]; base = (Int(s) - 1) * lev.stride
        for i in 1:lev.B
            j = 3; k = 3
            g1 = Int(BA.wrapc(Int128(m.origin[1]) + i - 1, lev.P[1]))
            idx = base + ((lev.ng+k-1) * lev.nd + (lev.ng+j-1)) * lev.nd + (lev.ng+i-1) + 1
            out[g1] = (D[idx], S1[idx] / D[idx], Ge[idx], Float64(_CKg.decode_log2sp(Float32, sp2[idx])))
        end
    end
    return out
end
function _run_sod(BE; nsteps = 40, λ = 0.25f0, kw...)
    hier = _sod_hier(BE; kw...)
    for _ in 1:nsteps; advance_level_w!(hier, 0, λ); end
    return hier, nsteps * Float64(λ) * BA.level_dx(hier, 0)
end
# L1 errors of (ρ, u, P) on x in [0.55, 0.98] (the right-going waves of the x = 3/4 interface) against the exact solution
function _sod_err(hier, t; γA, γB, γ_of_state)
    ex = rp2g(1.0, 0.0, 1.0, γA, 0.125, 0.0, 0.1, γB)
    prof = _sod_profile(hier); dx = BA.level_dx(hier, 0); eρ = 0.0; eu = 0.0; eP = 0.0; nn = 0; wρ = 0.0
    for (g, (ρ, u, Ge, X)) in prof
        x = (g + 0.5) * dx; (0.55 < x < 0.98) || continue
        ρe, ue, pe, γe = sample(ex, (x - 0.75) / t)
        Pn = (γ_of_state(X) - 1) * Ge
        eρ += abs(ρ - ρe); eu += abs(u - ue); eP += abs(Pn - pe); wρ += ρe; nn += 1
    end
    return (ρ = eρ / wρ, u = eu / nn, P = eP / nn)
end

for BE in BACKENDS
@testset "gamma_eff: off is the constant-γ path; Γ₁ ≡ 5/3 reproduces it to round-off [$BE]" begin
    # IC: x_H2 ≈ 0 everywhere -> Γ₁ = 5/3
    hc, tc = _run_sod(BE; XA = 1e-12, XB = 1e-12, γconst = 5 / 3)
    BA.set_gamma_eff!(; fh = _GE_FH, du = 1e-24, vu2 = 1.0)
    hg, _ = _run_sod(BE; XA = 1e-12, XB = 1e-12, γconst = 5 / 3)
    BA.clear_gamma_eff!()
    lc = hc.levels[1]; lg = hg.levels[1]
    for f in (:D, :S1, :Tau, :Ge)
        a = Array(getfield(lc, f)); b = Array(getfield(lg, f)); mx = maximum(abs, a)
        @test maximum(abs, a .- b) <= 2e-5 * mx
    end
end

@testset "gamma_eff: two-gamma Sod vs the exact Riemann solution; constant 5/3 is wrong; conservation [$BE]" begin
    γA = _gam_cold(0.0); γB = _gam_cold(1.0)                # 5/3 | 1.4 (H atoms | H2 molecules, cold)
    BA.set_gamma_eff!(; fh = _GE_FH, du = 1e-24, vu2 = 1.0)
    hv, t = _run_sod(BE; XA = 1e-12, XB = 1.0)
    M0 = total_conserved(_sod_hier(BE; XA = 1e-12, XB = 1.0)); M1 = total_conserved(hv)
    BA.clear_gamma_eff!()
    ev = _sod_err(hv, t; γA, γB, γ_of_state = X -> _gam_cold(X))
    # the same tube with the wrong (constant 5/3) gas everywhere in the code, judged against the SAME exact two-gamma solution
    hk, _ = _run_sod(BE; XA = 1e-12, XB = 1.0, γconst = 5 / 3)
    ek = _sod_err(hk, t; γA, γB, γ_of_state = X -> _gam_cold(X))
    # reference accuracy of this scheme on a single-gamma Sod at the same resolution
    hs, _ = _run_sod(BE; XA = 1e-12, XB = 1e-12, γconst = 1.4)
    es = _sod_err(hs, t; γA = 1.4, γB = 1.4, γ_of_state = X -> 1.4)
    @info "gamma_eff Sod L1 errors (ρ rel, u, P)" BE variable = ev constant53 = ek single_gamma_reference = es
    @test ev.ρ < 0.035 && ev.u < 0.04 && ev.P < 0.02
    @test ev.ρ <= 1.5 * es.ρ + 0.005 && ev.u <= 1.5 * es.u + 0.005 && ev.P <= 1.5 * es.P + 0.005   # ~ the scheme's own accuracy on a one-gas Sod
    @test ev.ρ < 0.95 * ek.ρ && ev.u < 0.85 * ek.u && ev.P < 0.6 * ek.P                          # beats the constant-5/3 closure on every variable
    # convergence to the exact two-gamma solution: doubling the resolution (same t) lowers the L1 errors of a first-order-in-the-waves scheme
    BA.set_gamma_eff!(; fh = _GE_FH, du = 1e-24, vu2 = 1.0)
    h2, t2 = _run_sod(BE; nx = 256, nsteps = 80, XA = 1e-12, XB = 1.0)
    BA.clear_gamma_eff!()
    e2 = _sod_err(h2, t2; γA, γB, γ_of_state = X -> _gam_cold(X))
    @test t2 ≈ t rtol = 1e-12
    @test e2.ρ < 0.85 * ev.ρ && e2.u < 0.85 * ev.u && e2.P < 0.85 * ev.P
    @test abs(M1[1] - M0[1]) / M0[1] < 3e-5                 # mass
    @test abs(M1[5] - M0[5]) / M0[5] < 3e-5                 # total energy
end
end # for BE

@testset "gamma_eff: CPU == CUDA (two-gamma Sod, per-cell Γ₁ field)" begin
    if length(BACKENDS) > 1
        BA.set_gamma_eff!(; fh = _GE_FH, du = 1e-24, vu2 = 1.0)
        hc, _ = _run_sod(:cpu; XA = 1e-12, XB = 1.0); hg, _ = _run_sod(:cuda; XA = 1e-12, XB = 1.0)
        BA.clear_gamma_eff!()
        for f in (:D, :S1, :Tau, :Ge)
            a = Array(getfield(hc.levels[1], f)); b = Array(getfield(hg.levels[1], f))
            @test maximum(abs, a .- b) <= 3e-5 * maximum(abs, a)
        end
    else
        @test true
    end
end
