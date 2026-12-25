# test_evolve_grav.jl — M21 S3a: gas self-gravity on the per-level steps (`set_evolve!(hier; grav = ...)`, evolve_grav.jl; SPEC.md Amendment 3).  CPU, Float32 fields, root <= 32^3.
#   A3  Jeans waves, periodic root FFT, static refined patch: omega^2 = cs^2 k^2 - 4 pi G rho within 2 % (one stable and one unstable wave);
#   A6  n = 1 polytrope (gamma = 2) in hydrostatic equilibrium with a refined centre: central-density drift < 2 % in 5 sound crossings;
#   A4  uniform pressureless sphere, isolated root solve, refinement by mass per cell, regridding at every level step: the time each density decade is reached within 1 % of t_ff;
#   A5  Larson-Penston isothermal collapse: 4 pi G rho_c (t_c - t)^2 -> 1.667 within 10 % over >= 3 decades;
#   negative controls A4-, A5- (phi frozen over the root step, root step ~ 3 t_ff), and eta_acc / eta_ff halving.
# Short versions run by default; the long runs (A4, A5, controls, convergence) are behind BAM_EVOLVE_GRAV=1 (run by hand, logged).
const BA = BlockAMR
@isdefined(_ev_hier) || include(joinpath(@__DIR__, "fixtures_evolve.jl"))
@isdefined(_st_hier) || include(joinpath(@__DIR__, "test_stream.jl"))
# (the fixtures of test_evolve_regrid.jl, copied: including that file would run its tests)
_rg_blob(; σ = 0.05, xc = (0.3, 0.4, 0.5), v = (0.5, 0.3, 0.0), amp = 0.6, P = 1.0) =
    x -> (r2 = sum(d -> min(abs(x[d] - xc[d]), 1 - abs(x[d] - xc[d]))^2, 1:3); (1.0 + amp * exp(-r2 / (2σ^2)), v[1], v[2], v[3], P))
function _rg_fields(hier)
    out = Dict{Any,Any}()
    for (il, lev) in enumerate(hier.levels), f in (:D, :S1, :S2, :S3, :Tau, :Ge, :phi)       # (+ the potential's active cells)
        isempty(lev.live) && continue
        a = Array(getfield(lev, f))
        out[(il - 1, f)] = Dict(lev.meta[s].origin => Float32[a[(Int(s) - 1) * lev.stride + ((k + lev.ng) * lev.nd + (j + lev.ng)) * lev.nd + i + lev.ng + 1]
                                for k in 0:lev.B-1 for j in 0:lev.B-1 for i in 0:lev.B-1] for s in lev.live)
    end
    return out
end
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

_eg_sel(n) = (s = get(ENV, "BAM_EGRAV_SEL", "all"); s == "all" || occursin(n, s))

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

# ── helpers of the collapse tests ───────────────────────────────────────────────────────────────────────────────
function _eg_settle!(h, pol, prof; jc = 0.0, maxit = 24)
    for _ in 1:maxit
        ch = evolve_rebuild!(h, 0, pol; jeans_coef = jc)
        for l in 1:length(h.levels)-1; isempty(h.levels[l + 1].live) || set_ic!(h, l, prof); end
        ch || return h
    end
    error("_eg_settle!: no topology fixed point in $maxit iterations")
end
_eg_rhomax(h) = maximum(BA.max_rho(h, l) for l in 0:length(h.levels)-1)
# time at which the record first reaches rho = target (log-linear interpolation between the two bracketing root steps)
function _eg_time_at(rec, target)
    for i in 2:length(rec)
        if rec[i][2] >= target >= rec[i - 1][2] && rec[i][2] > rec[i - 1][2]
            f = (log(target) - log(rec[i - 1][2])) / (log(rec[i][2]) - log(rec[i - 1][2]))
            return rec[i - 1][1] + f * (rec[i][1] - rec[i - 1][1])
        end
    end
    return NaN
end

# ── A4: pressureless uniform sphere (exact cycloid), isolated root solve, refinement by mass per cell, regrid at every level step ──────────────────────────────
# G = 1 (coef = 4 pi), R0 = 0.25, rho0 = 1: t_ff = sqrt(3 pi / 32 G rho0); r = R0 cos^2 chi, t = t_ff (chi + sin chi cos chi)/(pi/2), rho = rho0 / cos^6 chi.
_eg_cycloid_t(ρ) = (χ = acos(ρ^(-1 / 6)); (χ + sin(χ) * cos(χ)) / (π / 2))        # t / t_ff at density rho/rho0
function _eg_run_a4(; ndec, eta = (0.3, 0.03), frozen = false, eps = 1e-9, ρamb = 1e-5, log = nothing)
    coef = 4π; R0 = 0.25; ρ0 = 1.0; tff = sqrt(3π / (32 * (coef / 4π) * ρ0)); GMR = (coef / 4π) * (4π / 3 * ρ0 * R0^3) / R0; cs2 = eps * GMR
    prof = x -> (r = sqrt(sum((x .- 0.5) .^ 2)); ρ = r < R0 ? ρ0 : ρamb; (ρ, 0.0, 0.0, 0.0, ρ * cs2 / (5 / 3)))
    Lc = ceil(Int, log2(10.0^ndec / 0.1) / 3) + 1                      # level l is flagged at rho > 0.1 * 8^l
    pol = BlockRefinementPolicy(; dthresh = 0.1, lfac = 8.0, nbuf = 2, every = 1, lmax = Lc)
    h = AMRHierarchy(; nbase = (32, 32, 32), B = 8, ng = 2, backend = :cpu, T = Float32, nsp = 0, gamma = 5 / 3, cfl = 0.3, Lcap = Lc, scheme = :rk2)
    init_base_level!(h); build_level_tables!(h, 0); set_ic!(h, 0, prof); _eg_settle!(h, pol, prof)
    floor = frozen ? 3 * tff * 10.0^(-ndec / 2) : 0.0
    BA.set_evolve!(h; regrid = (hh, l, th) -> evolve_rebuild!(hh, l, pol; th),
                   grav = (; coef, root = _eg_isolated_root(h), periodic = false, eta_acc = eta[1], eta_ff = eta[2], frozen, root_floor = floor, solve = (; rho_mean = 0.0)))
    rec = Tuple{Float64,Float64}[(0.0, _eg_rhomax(h))]; t0 = time()
    BA.evolve_root!(h, 1.3 * tff; on_step = (hh, t) -> (push!(rec, (t, _eg_rhomax(hh))); log === nothing || log(length(rec), t / tff, rec[end][2], hh, time() - t0); rec[end][2] >= 10.0^ndec * 1.02))
    nst = copy(h.nstep); nlive = [length(l.live) for l in h.levels]; BA.clear_evolve!()
    return (; rec, tff, nstep = nst, nlive, tdec = [(_eg_time_at(rec, 10.0^n) / tff, _eg_cycloid_t(10.0^n)) for n in 1:ndec], levels = length(h.levels))
end

# ── A5: Larson-Penston solution (isothermal, c = 1): rho = alpha(x) / (4 pi G tau^2), u = c v(x), x = r / (c tau), tau = t_c - t ──────────────────────────────────
# similarity ODEs (D = x + v, M' = x^2 alpha):  v' (D^2 - 1) = N,  N = 2 + 2 v / x - D M / x^2;   (ln alpha)' = -(2 + 2 v / x + v') / D.
# Centre: v = -2x/3 + c3 x^3, alpha = a0 (1 + b x^2 / 2), b = 2/9 - a0/3, c3 = -b/15, M = a0 x^3 / 3.  a0 = 1.667 (spec); the sonic point D = 1 is crossed by linear extrapolation of the smooth slopes.
function _lp_rhs(x, y)
    v, la, M = y; D = x + v; N = 2 + 2v / x - D * M / x^2; vp = N / (D^2 - 1)
    return (vp, -(2 + 2v / x + vp) / D, x^2 * exp(la)), N, D
end
function _lp_integrate(a0; xmax = 60.0, dx = 2e-4, stopD = 0.999)
    x = 1e-3; b = 2 / 9 - a0 / 3; c3 = -b / 15
    y = (-2x / 3 + c3 * x^3, log(a0 * (1 + b * x^2 / 2)), a0 * x^3 / 3)
    xs = [x]; ys = [y]; sgn = 0
    while x < xmax
        k1, N, D = _lp_rhs(x, y)
        if D >= stopD; sgn = N > 0 ? 1 : -1; break; end
        abs(k1[1]) > 1e5 && (sgn = N > 0 ? 1 : -1; break)
        h = dx * (1 + x)
        f(xx, yy) = _lp_rhs(xx, yy)[1]
        k2 = f(x + h / 2, y .+ (h / 2) .* k1); k3 = f(x + h / 2, y .+ (h / 2) .* k2); k4 = f(x + h, y .+ h .* k3)
        y = y .+ (h / 6) .* (k1 .+ 2 .* k2 .+ 2 .* k3 .+ k4); x += h; push!(xs, x); push!(ys, y)
    end
    return xs, ys, sgn
end
"Larson-Penston similarity solution: (alpha0, table x, alpha(x), v(x)) up to x = xmax (the critical point is crossed by linear extrapolation of the last smooth slopes)."
function _lp_solution(; xmax = 60.0, a0 = 1.667)
    # a0: the LP central value (spec).  The sonic point of this family is a node (N -> 0 as D -> 1 for every a0), so a bisection on the sign of N does NOT select it; the check is the far field:
    # a0 = 1.667 gives alpha x^2 -> 8.83 (LP: 8.86, i.e. 4.4 x the singular isothermal sphere) and v -> -3.16 at x = 60 (LP: -3.28 at infinity); a0 = 1.0 / 2.0 give 10.6 / 8.2.
    xs, ys, _ = _lp_integrate(a0; stopD = 0.9999)
    # cross D = 1: slopes from the last 50 points, extrapolated across the critical point by 2e-3 in x
    n = length(xs); i0 = max(1, n - 50); dxs = xs[n] - xs[i0]
    sl_ = ntuple(k -> (ys[n][k] - ys[i0][k]) / dxs, 3)
    x = xs[n] + 2e-3; y = ntuple(k -> ys[n][k] + sl_[k] * 2e-3, 3); push!(xs, x); push!(ys, y)
    while x < xmax
        k1 = _lp_rhs(x, y)[1]; h = 2e-4 * (1 + x)
        f(xx, yy) = _lp_rhs(xx, yy)[1]
        k2 = f(x + h / 2, y .+ (h / 2) .* k1); k3 = f(x + h / 2, y .+ (h / 2) .* k2); k4 = f(x + h, y .+ h .* k3)
        y = y .+ (h / 6) .* (k1 .+ 2 .* k2 .+ 2 .* k3 .+ k4); x += h; push!(xs, x); push!(ys, y)
    end
    return a0, xs, [exp(y[2]) for y in ys], [y[1] for y in ys]
end
function _lp_interp(tab, x)
    a0, xs, al, vv = tab
    x <= xs[1] && return (a0 * (1 + (2 / 9 - a0 / 3) * x^2 / 2), -2x / 3)
    x >= xs[end] && return (al[end] * (xs[end] / x)^2, vv[end])
    i = searchsortedlast(xs, x); f = (x - xs[i]) / (xs[i + 1] - xs[i])
    return ((1 - f) * al[i] + f * al[i + 1], (1 - f) * vv[i] + f * vv[i + 1])
end

struct _EgStop <: Exception end
function _eg_run_a5(; ndec, tab, NJ = 64.0, eta = (0.3, 0.03), frozen = false, γ = 1.001, τi = 0.0125, log = nothing, cad = nothing)
    coef = 4π; G = 1.0; α0 = tab[1]
    prof = x -> begin
        d = x .- 0.5; r = sqrt(sum(d .^ 2)); (al, v) = _lp_interp(tab, r / τi)
        ρ = al / (coef * τi^2); u = v * (r > 0 ? 1.0 / r : 0.0)
        (ρ, u * d[1], u * d[2], u * d[3], ρ / γ)                         # c = 1: gamma P / rho = 1
    end
    jc = π * γ * (γ - 1) / G
    Lc = 12
    pol = BlockRefinementPolicy(; dthresh = 1e30, nbuf = 2, every = 1, lmax = Lc, jeans_ncells = NJ)
    h = AMRHierarchy(; nbase = (32, 32, 32), B = 8, ng = 2, backend = :cpu, T = Float32, nsp = 0, gamma = γ, cfl = 0.3, Lcap = Lc, scheme = :rk2)
    init_base_level!(h); build_level_tables!(h, 0); set_ic!(h, 0, prof); _eg_settle!(h, pol, prof; jc)
    floor = frozen ? 3 * 1.49 * τi * 10.0^(-ndec / 2) : 0.0
    # sampling: at the entry of EVERY level step (the rebuild hook) the levels >= l are synchronised with level l's clock, so (t_l, max rho over levels >= l) is a consistent sample of the
    # central density; a root step can span several decades (the root level's own t_ff), so root-step samples alone would skip them.  The run stops at the first sample >= 1.02 x 10^ndec rho_0.
    rho0 = _eg_rhomax(h); target = 1.02 * 10.0^ndec * rho0
    rec = Tuple{Float64,Float64}[(0.0, rho0)]; t0 = time(); nsamp = Ref(0); nroot = Ref(0)
    function hook(hh, l, th)
        ρ = maximum(BA.max_rho(hh, ll) for ll in l:length(hh.levels)-1); t = BA.EVOLVE[].tl[l + 1]
        (t > rec[end][1] || ρ > rec[end][2]) && push!(rec, (t, ρ))
        nsamp[] += 1; log === nothing || nsamp[] % 25 == 0 && log(nsamp[], t, ρ, hh, time() - t0)
        ρ >= target && throw(_EgStop())
        return evolve_rebuild!(hh, l, pol; th, jeans_coef = jc)
    end
    BA.set_evolve!(h; regrid = hook, grav = (; coef, root = _eg_isolated_root(h), periodic = false, eta_acc = eta[1], eta_ff = eta[2], frozen, root_floor = floor, solve = (; rho_mean = 0.0)))
    try
        if cad === nothing
            BA.evolve_root!(h, τi * (1 - 1e-3))
        else                                                      # K5 (S4): root steps of `cad` x the free-fall time of the densest cell (GAS_CADENCE)
            t = 0.0
            while t < τi * (1 - 1e-3)
                ρ = maximum(BA.max_rho(h, ll) for ll in 0:length(h.levels)-1)
                t = min(t + cad * sqrt(3π / (32 * (coef / 4π) * ρ)), τi * (1 - 1e-3)); BA.evolve_root!(h, t); nroot[] += 1
            end
        end
    catch e
        e isa _EgStop || rethrow()
    end
    nst = copy(h.nstep); nlive = [length(l.live) for l in h.levels]; BA.clear_evolve!()
    q = [(t, coef * ρ * (τi - t)^2, ρ / rho0) for (t, ρ) in rec]
    return (; rec, q, nstep = nst, nlive, levels = length(h.levels), nroot = nroot[])
end

# ── streamed == resident, bitwise, with varying steps (gravity + the forced variation of dtfun) and rebuilds at every level step ────────────────────────────
function _eg_stream_run(BE, pol; levels = Int[], nroot = 4, coef = 4.0, chunk = 3)
    BA.set_memory_mode!(isempty(levels) ? :device : :stream)
    try
        prof = _rg_blob(amp = 0.8, v = (0.3, 0.2, 0.0), σ = 0.06)
        hier = _st_hier(BE; scheme = :rk2, s1 = 32, s2 = 32, s3 = 32)
        for l in 0:length(hier.levels)-1; set_ic!(hier, l, prof); end
        M0 = total_conserved(hier)[1]
        for l in levels; BA.stream_level!(hier, l; chunk_blocks = chunk, K = 2); end
        tr = Any[]; BA.EVOLVE_TRACE[] = tr; BA.reset_evolve_regrid_stats!()
        BA.set_evolve!(hier; dtfun = _ev_dtfun(hier.cfl; amp = 0.35), regrid = (hh, l, th) -> evolve_rebuild!(hh, l, pol; th),
                       grav = (; coef, root = _eg_periodic_root(hier), solve = (; rho_mean = M0)))
        for k in 1:nroot; BA.evolve_root!(hier, 0.004 * k); end
        BA.clear_evolve!(); BA.EVOLVE_TRACE[] = nothing
        st = BA.EVOLVE_RGSTAT; added = sum(v[3] for v in values(st)); removed = sum(v[4] for v in values(st))
        for l in reverse(levels); BA.is_streamed(hier, l) && BA.stream_unconfigure!(hier, l); end
        return (; f = _rg_fields(hier), added, removed, live = [length(l.live) for l in hier.levels], nstep = copy(hier.nstep),
                nfrac = length(unique(round(f; digits = 6) for (l, k, f, λc) in tr if l == 1)),
                nan = any(l -> any(!isfinite, Array(l.D)), hier.levels))
    finally
        BA.set_memory_mode!(:device); BA.clear_evolve!(); BA.EVOLVE_TRACE[] = nothing
    end
end

if get(ENV, "BAM_EVOLVE_GRAV_SHORT", "1") == "1"
for BE in BACKENDS
BE === :cpu || continue

# ── A3: Jeans waves ─────────────────────────────────────────────────────────────────────────────────────────────
_eg_sel("a3") && @testset "evolve grav A3: Jeans waves, periodic root FFT, static refined patch [$BE]" begin
    γ = 5 / 3; ρ0 = 1.0; cs2 = 1.0; P0 = cs2 * ρ0 / γ; k = 2π; δ = 1e-2
    for (name, coef) in (("stable (4 pi G rho = 15.8)", 15.8), ("unstable (4 pi G rho = 79)", 79.0))
        ω2th = cs2 * k^2 - coef * ρ0
        prof = x -> (ρ0 * (1 + δ * sin(2π * x[1])), 0.0, 0.0, 0.0, P0 * (1 + δ * γ * sin(2π * x[1])))     # adiabatic density-pressure perturbation, v = 0
        h = _ev_hier(32, 16; gamma = γ, cfl = 0.3, patch = true, plo = 0.25, phi = 0.75)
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
_eg_sel("a6") && @testset "evolve grav A6: n=1 polytrope, hydrostatic, refined centre, 5 sound crossings [$BE]" begin
    coef = 10.0; R = 0.3; a = R / π; K = coef * a^2 / 2; ρc = 1.0; ρamb = 1e-5; cs = sqrt(2K * ρc)
    prof = x -> (r = sqrt(sum((x .- 0.5) .^ 2)); ρ = r < R ? max(ρc * sin(π * r / R) / (π * r / R + 1e-300), ρamb) : ρamb; (r < 1e-12 ? ρc : ρ, 0.0, 0.0, 0.0, K * (r < 1e-12 ? ρc : ρ)^2))
    # finest dx = 1/128 (SPEC Amendment 3b): L1 encloses the star (0.125-0.875), the L2 faces (0.25-0.75) cut it
    h = AMRHierarchy(; nbase = (32, 32, 32), B = 4, ng = 2, backend = BE, T = Float32, nsp = 0, gamma = 2.0, cfl = 0.3, Lcap = 2, scheme = :rk2)
    init_base_level!(h); _eg_nest!(h, [((4, 4, 4), (28, 28, 28)), ((16, 16, 16), (48, 48, 48))]); @test check_nesting(h)
    for l in 0:2; set_ic!(h, l, prof); end
    BA.set_evolve!(h; grav = (; coef, root = _eg_isolated_root(h), periodic = false, solve = (; rho_mean = 0.0)))
    Tc = R / cs; M0 = total_conserved(h)[1]
    ρ_0 = _eg_rho_center(h, 0.035); drift = Float64[0.0]; ts = Float64[0.0]
    ncs = parse(Int, get(ENV, "BAM_A6_NCROSS", "5"))
    for i in 1:40ncs                                       # 4 samples per crossing miss short extrema
        BA.evolve_root!(h, Tc * i / 40); push!(ts, Tc * i / 40); push!(drift, _eg_rho_center(h, 0.035) / ρ_0 - 1)
    end
    BA.clear_evolve!()
    M1 = total_conserved(h)[1]
    @info "A6 polytrope" sound_crossing_time = Tc nstep = h.nstep rho_c0 = ρ_0 max_abs_drift = maximum(abs, drift) final_drift = drift[end] drift mass_change = (M1 - M0) / M0
    @test maximum(abs, drift) < 0.02
end

_eg_sel("stream") && @testset "evolve grav: streamed == resident, bitwise, varying steps and rebuilds at every level step (levels [1], [2], [1,2]) [$BE]" begin
    pol3 = BlockRefinementPolicy(; dthresh = 1.15, nbuf = 2, every = 1, lmax = 3)
    env = ("BAM_STREAM_SEG" => "1", "BAM_STREAM_PACKPARENT" => "1", "BAM_FRESH_PGHOST" => "1", "BAM_FRESH_NEWS" => "1", "BAM_STREAM_INCR" => "1")
    withenv(env...) do
        ref = _eg_stream_run(BE, pol3)
        @info "streamed grav reference" live = ref.live added = ref.added removed = ref.removed nstep = ref.nstep distinct_child_fractions = ref.nfrac
        @test ref.added > 0 && ref.removed > 0                                  # blocks are born AND freed by the per-level rebuilds
        @test !ref.nan && ref.nfrac >= 2                                       # the steps really vary
        for levels in ([1], [2], [1, 2])
            str = _eg_stream_run(BE, pol3; levels)
            @test str.live == ref.live && str.nstep == ref.nstep
            ok = keys(ref.f) == keys(str.f) && all(k -> ref.f[k] == str.f[k], keys(ref.f))
            ok || @info "streamed grav mismatch" levels [(k, maximum(o -> maximum(abs, ref.f[k][o] .- str.f[k][o]), keys(ref.f[k]))) for k in keys(ref.f) if haskey(str.f, k) && keys(ref.f[k]) == keys(str.f[k]) && ref.f[k] != str.f[k]]
            @test ok
            @test !str.nan
        end
    end
end

# ── A4 / A5 ───────────────────────────────────────────────────────────────────────────────────────────────────────
# short versions (default): A4 to 3 decades, A5 to 1 decade at N_J = 16; long (BAM_EVOLVE_GRAV=1): A4 6 decades, A5 3 decades at N_J = 64, the negative controls and the eta halving (hours on the CPU).
_eg_long = get(ENV, "BAM_EVOLVE_GRAV", "0") == "1"
_eg_sel("a4") && @testset "evolve grav A4: pressureless uniform sphere (gas), exact cycloid, decade times within 1 % of t_ff [cpu]" begin
    nd = _eg_long ? 6 : 3
    r = _eg_run_a4(; ndec = nd)
    errs = [tm - te for (tm, te) in r.tdec]
    @info "A4 gas" decades = nd nstep = r.nstep nlive = r.nlive diffs_over_tff = errs
    @test all(e -> abs(e) < 0.01, errs)
    if _eg_long
        rc = _eg_run_a4(; ndec = nd, frozen = true); ec = [tm - te for (tm, te) in rc.tdec]
        @info "A4- (phi frozen over the root step, root step -> 3 t_ff)" diffs_over_tff = ec nstep = rc.nstep
        @test maximum(abs, ec) > 0.01                                   # the control must FAIL the limit
        rh = _eg_run_a4(; ndec = nd, eta = (0.15, 0.015)); eh = [tm - te for (tm, te) in rh.tdec]
        @info "A4 eta halved" diffs_over_tff = eh change_vs_base = eh .- errs nstep = rh.nstep
        @test all(e -> abs(e) < 0.01, eh) && maximum(abs, eh .- errs) < 0.005
    end
end
_eg_sel("a5") && @testset "evolve grav A5: Larson-Penston collapse, 4 pi G rho_c (t_c - t)^2 within 10 % of 1.667 [cpu]" begin
    nd = _eg_long ? 3.0 : 1.0; NJ = _eg_long ? 64.0 : 16.0
    tab = _lp_solution()
    @test 8.4 < tab[3][end] * tab[2][end]^2 < 9.2                          # the far field of the table is the LP one (alpha x^2 -> 8.86)
    r = _eg_run_a5(; ndec = nd, tab, NJ)
    q = [qq for (t, qq, d) in r.q]; dd = [d for (t, qq, d) in r.q]
    @info "A5 LP" decades = log10(maximum(dd)) NJ nstep = r.nstep q_min = minimum(q) q_max = maximum(q) q_last = q[end]
    @test log10(maximum(dd)) >= nd * 0.99 && all(x -> abs(x / 1.667 - 1) < 0.10, q)
    if _eg_long
        rc = _eg_run_a5(; ndec = nd, tab, NJ, frozen = true); qc = [qq for (t, qq, d) in rc.q]
        @info "A5- (frozen)" decades = log10(maximum(d for (t, qq, d) in rc.q)) q_min = minimum(qc) q_max = maximum(qc) nstep = rc.nstep
        @test any(x -> abs(x / 1.667 - 1) >= 0.10, qc)                   # the control must FAIL the limit
        rh = _eg_run_a5(; ndec = nd, tab, NJ, eta = (0.15, 0.015)); qh = [qq for (t, qq, d) in rh.q]
        @info "A5 eta halved" q_min = minimum(qh) q_max = maximum(qh) q_last = qh[end] nstep = rh.nstep
        @test all(x -> abs(x / 1.667 - 1) < 0.10, qh)
    end
end
end
end
