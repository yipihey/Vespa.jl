# test_evolve_grav.jl — M21 S3a: gas self-gravity on the per-level steps (`set_evolve!(hier; grav = ...)`, evolve_grav.jl; SPEC.md Amendment 3).  CPU, Float32 fields, root <= 32^3.
#   A3  Jeans waves, periodic root FFT, static refined patch: omega^2 = cs^2 k^2 - 4 pi G rho within 2 % (one stable and one unstable wave);
#   A6  n = 1 polytrope (gamma = 2) in hydrostatic equilibrium with a refined centre: central-density drift < 2 % in 5 sound crossings;
#   A4  uniform pressureless sphere, isolated root solve, refinement by mass per cell, regridding at every level step: the time each density decade is reached within 1 % of t_ff;
#   A5  Larson-Penston isothermal collapse: 4 pi G rho_c (t_c - t)^2 -> 1.667 within 10 % over >= 3 decades;
#   negative controls A4-, A5- (phi frozen over the root step, root step ~ 3 t_ff), and eta_acc / eta_ff halving.
# Short versions run by default; the long runs (A4, A5, controls, convergence) are behind BAM_EVOLVE_GRAV=1 (run by hand, logged).
const BA = BlockAMR
@isdefined(_ev_hier) || include(joinpath(@__DIR__, "fixtures_evolve.jl"))
try; @eval using ZoomLPT; catch; end

# nested cubes of blocks (as test_evolve_a2.jl): level l gets the children of every level-(l-1) block whose origin lies in [lo, hi)
function _eg_nest!(hier, ranges)
    B = hier.B
    for (l, (lo, hi)) in enumerate(ranges)
        plev = hier.levels[l]; lev = BA.ensure_level!(hier, l)
        parents = [s for s in plev.live if all(d -> lo[d] <= Int(plev.meta[s].origin[d]) < hi[d], 1:3)]
        for p in parents, oz in (0, B ÷ 2), oy in (0, B ÷ 2), ox in (0, B ÷ 2); add_block!(hier, l, p, (ox, oy, oz); sync = false); end
        BA.sync_live!(lev)
    end
    for l in 0:length(hier.levels)-1; build_level_tables!(hier, l); l >= 1 && build_cf_register!(hier, l); end
    return hier
end

# ── root solvers (callbacks (hier, coef) -> flat nbase^3 Float32 phi) ───────────────────────────────────────────
# small radix-2 FFT (no dependency): in-place on a Vector{ComplexF64}, length a power of two
function _eg_fft!(a::Vector{ComplexF64}, inv::Bool)
    n = length(a); j = 0
    for i in 1:n-1
        bit = n >> 1
        while j & bit != 0; j ⊻= bit; bit >>= 1; end
        j ⊻= bit
        i < j && ((a[i + 1], a[j + 1]) = (a[j + 1], a[i + 1]))
    end
    len = 2
    while len <= n
        w = exp((inv ? 2π : -2π) * im / len)
        for i in 0:len:n-1
            wk = 1.0 + 0.0im
            for k in 0:len÷2-1
                u = a[i + k + 1]; v = a[i + k + len ÷ 2 + 1] * wk
                a[i + k + 1] = u + v; a[i + k + len ÷ 2 + 1] = u - v; wk *= w
            end
        end
        len <<= 1
    end
    return a
end
function _eg_fft3!(c::Array{ComplexF64,3}, inv::Bool)
    N = size(c, 1); buf = Vector{ComplexF64}(undef, N)
    for d in 1:3, j in 1:N, i in 1:N
        for k in 1:N; buf[k] = d == 1 ? c[k, i, j] : d == 2 ? c[i, k, j] : c[i, j, k]; end
        _eg_fft!(buf, inv)
        for k in 1:N; d == 1 ? (c[k, i, j] = buf[k]) : d == 2 ? (c[i, k, j] = buf[k]) : (c[i, j, k] = buf[k]); end
    end
    return c
end
# periodic: lap(phi) = coef (rho - mean(rho)), spectral -1/k^2 (the continuous operator of BlockAMR's topgrid FFT), box = 1
function _eg_periodic_root(hier)
    N = hier.nbase[1]; g = BA.device_zeros(hier.be, Float32, (N^3,))
    kk = [2π * (m <= N ÷ 2 ? m : m - N) for m in 0:N-1]
    return (h, coef) -> begin
        BA.global_from_level0!(h, g; f = :D)
        c = reshape(ComplexF64.(Float64.(Array(g))), N, N, N)
        _eg_fft3!(c, false)
        for k in 1:N, j in 1:N, i in 1:N
            k2 = kk[i]^2 + kk[j]^2 + kk[k]^2
            c[i, j, k] = k2 == 0 ? 0.0im : -coef * c[i, j, k] / k2
        end
        _eg_fft3!(c, true)
        return BA.to_device(h.be, Float32.(real.(vec(c)) ./ N^3), Float32)
    end
end
# isolated: lap(phi) = coef rho, zero-padded Hockney FFT with the matched kernel (extension BlockAMRZoomLPTExt)
function _eg_isolated_root(hier)
    N = hier.nbase[1]; it = BA.isolated_topgrid(hier.be, N, 1 / N)
    g = BA.device_zeros(hier.be, Float32, (N^3,)); φ = BA.device_zeros(hier.be, Float32, (N^3,))
    return (h, coef) -> begin
        BA.global_from_level0!(h, g; f = :D)
        BA.isolated_solve!(it, φ, g)
        return Float32(coef) .* φ
    end
end

# leaf-cell (composite) amplitude of a plane wave: 2 sum (rho - rho0) sin(k x) dV
function _eg_wave_amp(h, rho0)
    c = _ev_cells(h); s = 0.0
    for i in eachindex(c.l); s += (c.ρ[i] - rho0) * sin(2π * c.x[i]) * c.dV[i]; end
    return 2s
end

_eg_rho_center(h, r0) = (c = _ev_cells(h); m = [i for i in eachindex(c.l) if sqrt((c.x[i] - .5)^2 + (c.y[i] - .5)^2 + (c.z[i] - .5)^2) < r0]; sum(c.ρ[m] .* c.dV[m]) / sum(c.dV[m]))

if get(ENV, "BAM_EVOLVE_GRAV_SHORT", "1") == "1"
for BE in BACKENDS
BE === :cpu || continue

# ── A3: Jeans waves ─────────────────────────────────────────────────────────────────────────────────────────────
@testset "evolve grav A3: Jeans waves, periodic root FFT, static refined patch [$BE]" begin
    γ = 5 / 3; ρ0 = 1.0; cs2 = 1.0; P0 = cs2 * ρ0 / γ; k = 2π; δ = 1e-2
    for (name, coef) in (("stable (4 pi G rho = 15.8)", 15.8), ("unstable (4 pi G rho = 79)", 79.0))
        ω2th = cs2 * k^2 - coef * ρ0
        prof = x -> (ρ0 * (1 + δ * sin(2π * x[1])), 0.0, 0.0, 0.0, P0 * (1 + δ * γ * sin(2π * x[1])))     # adiabatic density-pressure perturbation, v = 0
        h = _ev_hier(32, 16; gamma = γ, cfl = 0.4, patch = true, plo = 0.25, phi = 0.75)
        for l in 0:1; set_ic!(h, l, prof); end
        BA.set_evolve!(h; grav = (; coef, root = _eg_periodic_root(h), solve = (; rho_mean = ρ0)))
        ts = Float64[0.0]; As = Float64[_eg_wave_amp(h, ρ0)]
        Tend = ω2th > 0 ? 1.2 * 2π / sqrt(ω2th) : 0.45
        for i in 1:12
            t_i = Tend * i / 12
            BA.evolve_root!(h, t_i)
            push!(ts, t_i); push!(As, _eg_wave_amp(h, ρ0))
        end
        BA.clear_evolve!()
        # fit omega^2 : A(t)/A(0) = cos(w t) (w^2 > 0) or cosh(g t) (w^2 = -g^2 < 0)
        r = As ./ As[1]
        model(w2, t) = w2 >= 0 ? cos(sqrt(w2) * t) : cosh(sqrt(-w2) * t)
        best = (Inf, 0.0)
        for w2 in range(-2 * abs(ω2th) - 1, 2 * abs(ω2th) + 1; length = 40001)
            e = sum((r[i] - model(w2, ts[i]))^2 / (i == 1 ? 1.0 : model(w2, ts[i])^2 + 1.0) for i in eachindex(ts)); e < best[1] && (best = (e, w2))
        end
        ω2 = best[2]
        @info "A3 $name" omega2_measured = ω2 omega2_theory = ω2th rel = (ω2 - ω2th) / abs(ω2th) nstep = h.nstep amp_ratio_end = r[end]
        @test abs(ω2 - ω2th) / abs(ω2th) < 0.02
    end
end

# ── A6: n = 1 polytrope in hydrostatic equilibrium, refined centre ─────────────────────────────────────────────
# P = K rho^2, rho = rho_c sin(xi)/xi, xi = pi r / R, a = R/pi, a^2 = K/(2 pi G) = 2K/coef; vacuum ambient rho_amb (pressure K rho_amb^2).  Isolated root solve.
@testset "evolve grav A6: n=1 polytrope, hydrostatic, refined centre, 5 sound crossings [$BE]" begin
    coef = 10.0; R = 0.3; a = R / π; K = coef * a^2 / 2; ρc = 1.0; ρamb = 1e-3; cs = sqrt(2K * ρc)
    prof = x -> (r = sqrt(sum((x .- 0.5) .^ 2)); ρ = r < R ? max(ρc * sin(π * r / R) / (π * r / R + 1e-300), ρamb) : ρamb; (r < 1e-12 ? ρc : ρ, 0.0, 0.0, 0.0, K * (r < 1e-12 ? ρc : ρ)^2))
    h = _ev_hier(32, 8; gamma = 2.0, cfl = 0.4, patch = true, plo = 0.25, phi = 0.75)
    for l in 0:1; set_ic!(h, l, prof); end
    BA.set_evolve!(h; grav = (; coef, root = _eg_isolated_root(h), solve = (; rho_mean = 0.0)))
    Tc = R / cs; M0 = total_conserved(h)[1]
    ρ_0 = _eg_rho_center(h, 0.035); drift = Float64[0.0]; ts = Float64[0.0]
    ncs = parse(Int, get(ENV, "BAM_A6_NCROSS", "5"))
    for i in 1:4ncs
        BA.evolve_root!(h, Tc * i / 4); push!(ts, Tc * i / 4); push!(drift, _eg_rho_center(h, 0.035) / ρ_0 - 1)
    end
    BA.clear_evolve!()
    M1 = total_conserved(h)[1]
    @info "A6 polytrope" sound_crossing_time = Tc nstep = h.nstep rho_c0 = ρ_0 max_abs_drift = maximum(abs, drift) final_drift = drift[end] drift mass_change = (M1 - M0) / M0
    @test maximum(abs, drift) < 0.02
end
end
end
