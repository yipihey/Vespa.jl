# Shared helpers for T1a (WP-E): Gaussian random field, Zel'dovich parent, oracle table, measurement.
using ZoomLPT, FFTW, Random, Statistics, LinearAlgebra, Printf
const ZL = ZoomLPT

"""
    gaussian_psi(Np, h, σ0, seed; n=-2, kfrac=0.5) -> (q, ψ)
Zel'dovich displacement amplitude ψ (3×Np³, value at D=1) of a Gaussian field with P(k) ∝ k^n exp(−(k/k_c)²),
k_c = kfrac·k_Nyq, normalised so rms δ_lin(D=1) per grid cell is σ0.  q is the half-cell-offset lattice (i+½)h.
∇·ψ = −δ.
"""
function gaussian_psi(Np, h, σ0, seed; n = -2, kfrac = 0.5)
    rng = MersenneTwister(seed)
    w = randn(rng, Np, Np, Np)
    ŵ = rfft(w)
    kf = 2π / (Np * h); kc = kfrac * π / h
    kv(i) = (i <= Np ÷ 2 ? i : i - Np) * kf
    nx = Np ÷ 2 + 1
    δ̂ = zeros(ComplexF64, nx, Np, Np)
    ψ̂ = [zeros(ComplexF64, nx, Np, Np) for _ in 1:3]
    ph(k) = exp(1im * k * h / 2)                     # evaluate at the half-cell-offset lattice
    for kz in 0:Np-1, ky in 0:Np-1, kx in 0:nx-1
        (kx == Np ÷ 2 || ky == Np ÷ 2 || kz == Np ÷ 2) && continue
        k = (kv(kx), kv(ky), kv(kz)); k2 = sum(abs2, k)
        k2 == 0 && continue
        amp = sqrt(k2^(n / 2) * exp(-k2 / kc^2))
        d = ŵ[kx+1, ky+1, kz+1] * amp
        δ̂[kx+1, ky+1, kz+1] = d
        for c in 1:3
            ψ̂[c][kx+1, ky+1, kz+1] = 1im * k[c] * d / k2 * ph(k[1]) * ph(k[2]) * ph(k[3])
        end
    end
    δ = irfft(δ̂, Np)
    s = σ0 / std(δ)
    ψ = zeros(3, Np^3)
    for c in 1:3
        ψ[c, :] = vec(irfft(ψ̂[c], Np)) .* s
    end
    q = zeros(3, Np^3)
    idx = 0
    for k in 1:Np, j in 1:Np, i in 1:Np
        idx += 1
        q[1, idx] = (i - 0.5) * h; q[2, idx] = (j - 0.5) * h; q[3, idx] = (k - 0.5) * h
    end
    return q, ψ
end

"""
    run_parent(q, ψ, Np, h, Ωm, a_list; sigma...) -> (sim, rec)
Periodic parent PM from Zel'dovich ICs at a_list[1]; records positions and forces at every step.
"""
function run_parent(q, ψ, Np, h, Ωm, a_list)
    a0 = a_list[1]
    gm = ZL.GrowthMemo(Ωm); D0, dD0 = ZL.growth_at(gm, a0)
    x = q .+ D0 .* ψ
    p = a0^3 * ZL.pm_E(a0, Ωm) * dD0 .* ψ
    sim = ZL.PMSim(; mode = :periodic, N = Np, h, Ωm, x, p, V = fill(h^3, size(q, 2)), a = a0)
    rec = ZL.ParentRecord(q, sim.V, Np * h)
    ZL.compute_accel!(sim, a0); ZL.record!(rec, sim)
    ZL.run!(sim, a_list[2:end]; callback = (s, i) -> ZL.record!(rec, s))
    return sim, rec
end

"Oracle/LPT-frame ZoomTable (1LPT frame x_c = q̄ + Dψ̄ of zone N; no shell, zero far table)."
function make_frame_table(q, ψ, idxN, Vw, q_c, R_N, R_S, Ωm, a0, a1; taper_t, L, lmax = 24, Nt = 16)
    W = Vw[idxN]; W ./= sum(W)
    qbar = q[:, idxN] * W; ψbar = ψ[:, idxN] * W
    gm = ZL.GrowthMemo(Ωm)
    D0 = ZL.growth_at(gm, a0)[1]; D1 = ZL.growth_at(gm, a1)[1]
    Dn = ZL.table_nodes(D0, D1, Nt)
    xc = hcat([qbar .+ D .* ψbar for D in Dn]...)
    dxc = hcat([ψbar for _ in Dn]...)
    ddxc = zeros(3, Nt)
    ZL.ZoomTable(; cosmology = Dict{String,Any}("Omega_m" => Ωm, "box_size" => L), provenance = Dict{String,Any}(),
        q_c = q_c, R_N = R_N, R_S = R_S, filter_n = 0.0, filter_kc = 0.0, lpt_order = 1,
        D = Dn, lna = log.(Dn), x_c = xc, dx_c_dD = dxc, frame_accel = ddxc,
        alm = zeros((lmax + 1)^2, Nt), l_max = lmax, R_valid = fill(R_S, Nt),
        shell = ZL.ShellData(zeros(3, 0), zeros(0), zeros(3, 0), zeros(3, 0)))
end

mind(d, L) = d .- L .* round.(d ./ L)

"""
    t1a_measure(rec, zr_state...) helpers: errors of a ZoomRun vs the parent record at record index k.
"""
function zoom_errors(zr, rec, idxN, k)
    L = rec.L
    dx = mind(ZL.positions(zr; wrap = false) .- rec.X[k][:, idxN], L)
    gz = ZL.accel_physical(zr)
    gp = rec.G[k][:, idxN]
    q = rec.q[:, idxN]
    Psi = mind(rec.X[k][:, idxN] .- q, L)
    rmsPsi = sqrt(mean(sum(abs2, Psi; dims = 1)))
    rmsg = sqrt(mean(sum(abs2, gp; dims = 1)))
    ndx = vec(sqrt.(sum(abs2, dx; dims = 1))); ndg = vec(sqrt.(sum(abs2, gz .- gp; dims = 1)))
    return (dx = maximum(ndx) / rmsPsi, g = maximum(ndg) / rmsg, dx_rms = sqrt(mean(abs2, ndx)) / rmsPsi,
            ndg = ndg, ndx = ndx, rmsPsi = rmsPsi, rmsg = rmsg)
end

"Cell-lattice linear density δ (Np³ array, rms σ0) from the same Gaussian P(k) as `gaussian_psi` (white noise seed `seed`)."
function gaussian_delta(Np, h, σ0, seed; n = -2, kfrac = 0.5, kcut_h = Inf)
    rng = MersenneTwister(seed)
    ŵ = rfft(randn(rng, Np, Np, Np))
    kf = 2π / (Np * h); kc = kfrac * π / h
    kv(i) = (i <= Np ÷ 2 ? i : i - Np) * kf
    δ̂ = zeros(ComplexF64, Np ÷ 2 + 1, Np, Np)
    for kz in 0:Np-1, ky in 0:Np-1, kx in 0:Np÷2
        (kx == Np ÷ 2 || ky == Np ÷ 2 || kz == Np ÷ 2) && continue
        k2 = kv(kx)^2 + kv(ky)^2 + kv(kz)^2
        k2 == 0 && continue
        sqrt(k2) * h > kcut_h && continue                 # band limit: P = 0 for k h > kcut_h
        δ̂[kx+1, ky+1, kz+1] = ŵ[kx+1, ky+1, kz+1] * sqrt(k2^(n / 2) * exp(-k2 / kc^2))
    end
    δ = irfft(δ̂, Np)
    return δ .* (σ0 / std(δ))
end
