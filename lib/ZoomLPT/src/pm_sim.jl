# PMSim: particle state, hooks, KDK stepping.

"""
    PMSim(; mode=:periodic|:isolated, N, h, origin=(0,0,0), Ωm, x, p, V, a,
            lin=nothing, soft=0.0, deconvolve=false, margin=1, fft_flags=FFTW.MEASURE, fft_threads=1)

Particles: `x`,`p` are 3×n Float64 (comoving h⁻¹Mpc; p = a²dx/dt, H0=1), `V` volume weights
(mean density 1 ⇔ ΣV = box volume, periodic).  Mesh: N³ nodes at `origin + (i-1)h`.
- `:periodic`: box L = N h (`N` may be an `(Nx,Ny,Nz)` tuple; isolated needs a cube); the k=0 mode is dropped (δ = ρ − mean); Green's function −1/k²
  (continuous), optional Gaussian smoothing exp(−k²soft²/2) of Φ̂; positions are wrapped.
- `:isolated`: Hockney zero-padded free-space solve (no images) of ∇²Φ̂ = ρ (ρ in units of ρ̄,
  *not* δ: the −1 background is the analytic ball term, below); `soft` = Plummer ε;
  particles must lie inside the grid with `margin` nodes to spare (otherwise an error).
`fft_threads` (default 1, max 32): FFTW.jl's task-threaded transforms segfault intermittently on
this machine even at 16 threads (FFTW.jl #236, see the memory note), so the default is serial FFTs;
CIC, FD and kicks/drifts are threaded by Julia tasks regardless.

Forces: g = −∇Φ̂ from the 4th-order centred FD of the mesh potential, CIC-interpolated.
Hooks (all optional, set as fields):
- `operator = :cic_fd4 | :pcs_spectral`: the classic CIC + 4th-order FD, or PM-HA (PCS, W_PCS⁻²-deconvolved spectral force; isolated = matched force kernels, see pm_mesh.jl);
- `pre!(sim, a)`: called first in every force evaluation (e.g. to move `sim.origin`); `post!(sim, a)`: after the Poisson solve, before the gradient (may modify the ghosted potential `sim.Φg`);
- `kernel = :sampled | :spectral_matched` (isolated only, `kernel_M` = periodic grid M ≥ 4N of the
  matched Green's function): the matched kernel is the inverse FFT of the periodic mode's
  −1/k² on an M³ grid with its −r²/(6V_M) background and constant removed, see `matched_green_octant`;
- `extra_source!(rho, a)`: add density (units of ρ̄, mesh array N³) before the solve;
- `extra_accel!(acc, x, a)`: add reduced acceleration g (3×n) per particle;
- `ball = (center = c | a->c, R = R [, t = 0])`: analytic hole (not deposited), applied as an
  acceleration: t = 0 the uniform δ=−1 ball (g = +r/3 inside, R³r/(3|r|³) outside); t > 0 the
  smooth profile δ = −taper_weight(r; R, t) of `TaperProfile`; r = x − c(a).
"""
mutable struct PMSim
    mode::Symbol
    N::NTuple{3,Int}
    h::Float64
    origin::NTuple{3,Float64}
    Ωm::Float64
    x::Matrix{Float64}
    p::Matrix{Float64}
    V::Vector{Float64}
    a::Float64
    acc::Matrix{Float64}
    acc_valid::Bool
    margin::Int
    extra_source!::Any
    extra_accel!::Any
    ball::Any
    rho::Array{Float64,3}
    Φg::Array{Float64,3}
    g::NTuple{3,Array{Float64,3}}
    bufs::Vector{Array{Float64,3}}
    solver::Any
    pre!::Any
    post!::Any
    operator::Symbol
    lin::Any                 # nothing | lin_option(bg, mode): P7a radiation-aware background / smooth-baryon source (opt-in)
end

function PMSim(; mode::Symbol, N, h::Real, origin = (0.0, 0.0, 0.0), Ωm::Real,
               x::AbstractMatrix, p::AbstractMatrix, V::AbstractVector, a::Real,
               soft::Real = 0.0, deconvolve::Bool = false, margin::Int = 1, fft_flags = FFTW.MEASURE, fft_threads::Int = 1,
               kernel::Symbol = :sampled, kernel_M::Int = 0,
               extra_source! = nothing, extra_accel! = nothing, ball = nothing, pre! = nothing, post! = nothing, operator::Symbol = :cic_fd4, lin = nothing)
    mode in (:periodic, :isolated) || error("mode must be :periodic or :isolated")
    dims = N isa Integer ? (Int(N), Int(N), Int(N)) : Tuple{Int,Int,Int}(Tuple(N))
    mode === :isolated && !(dims[1] == dims[2] == dims[3]) && error("isolated mode needs a cubic grid")
    FFTW.set_num_threads(clamp(fft_threads, 1, 32))   # plans keep this thread count
    n = size(x, 2)
    size(x, 1) == 3 && size(p) == size(x) && length(V) == n || error("x,p must be 3×n, V length n")
    operator in (:cic_fd4, :pcs_spectral) || error("operator must be :cic_fd4 or :pcs_spectral")
    solver = operator === :pcs_spectral ?
             (mode === :periodic ? PeriodicSpectral(dims, h, fft_flags) :
                                   IsolatedSpectral(dims[1], h, fft_flags; kernel_M)) :
             (mode === :periodic ? PeriodicPoisson(dims, h, soft, fft_flags, deconvolve) :
                                   IsolatedPoisson(dims[1], h, soft, fft_flags, deconvolve; kernel, kernel_M))
    nc = _nchunks(n)
    return PMSim(mode, dims, Float64(h), Float64.(Tuple(origin)), Float64(Ωm),
                 Matrix{Float64}(x), Matrix{Float64}(p), Vector{Float64}(V), Float64(a),
                 zeros(3, n), false, margin, extra_source!, extra_accel!, ball,
                 zeros(dims), zeros(dims .+ 4),
                 (zeros(dims), zeros(dims), zeros(dims)),
                 [zeros(dims) for _ in 1:nc], solver, pre!, post!, operator, lin)
end

# --- analytic ball / taper hook (ball.jl): t = 0 sharp δ=-1 ball, t > 0 smooth profile δ = −taper_weight
function ball_hook_accel!(acc, x, c, R, t)
    if t > 0
        prof = TaperProfile(R, t)
        @inbounds for j in 1:size(x, 2)
            g = profile_accel(prof, view(x, :, j); c)
            acc[1, j] += g[1]; acc[2, j] += g[2]; acc[3, j] += g[3]
        end
    else
        @inbounds for j in 1:size(x, 2)
            g = ball_accel(view(x, :, j), R; c)
            acc[1, j] += g[1]; acc[2, j] += g[2]; acc[3, j] += g[3]
        end
    end
    return acc
end

"Mesh density ρ/ρ̄ of the particles (+ extra_source!) at scale factor `a`."
function deposit!(sim::PMSim, a)
    N = sim.N; n = size(sim.x, 2); per = sim.mode === :periodic
    nc = length(sim.bufs); rngs = _chunks(n, nc)
    bad = zeros(Int, nc)
    tasks = [Threads.@spawn begin
                 fill!(sim.bufs[c], 0)
                 bad[c] = (sim.operator === :pcs_spectral ? _pcs_deposit! : _cic_deposit!)(sim.bufs[c], sim.x, sim.V, rngs[c], sim.origin,
                                        1 / sim.h, N, per, sim.margin)
             end for c in 1:nc]
    foreach(wait, tasks)
    nb = sum(bad)
    nb > 0 && error("PMSim: $nb particle(s) outside the open grid (margin = $(sim.margin) nodes)")
    rho = sim.rho
    _pfor(_chunks(prod(N), nc)) do rr
        @inbounds for i in rr
            s = 0.0
            for b in sim.bufs; s += b[i]; end
            rho[i] = s
        end
    end
    sim.extra_source! === nothing || sim.extra_source!(rho, a)
    return rho
end

"Evaluate the reduced acceleration g = −∇Φ̂ (plus hooks) at all particles for scale factor `a`."
function compute_accel!(sim::PMSim, a = sim.a)
    sim.pre! === nothing || sim.pre!(sim, a)
    deposit!(sim, a)
    if sim.operator === :pcs_spectral
        solve_force!(sim.solver, sim.g, sim.rho)
    else
        solve!(sim.solver, sim.Φg, sim.rho)
        sim.post! === nothing || sim.post!(sim, a)
        _neg_grad!(sim.g[1], sim.g[2], sim.g[3], sim.Φg, sim.h, sim.N)
    end
    n = size(sim.x, 2); per = sim.mode === :periodic
    nc = _nchunks(n); rngs = _chunks(n, nc); bad = zeros(Int, nc)
    _pfor(1:nc) do c
        bad[c] = (sim.operator === :pcs_spectral ? _pcs_interp! : _cic_interp!)(sim.acc, sim.g[1], sim.g[2], sim.g[3], sim.x, rngs[c],
                              sim.origin, 1 / sim.h, sim.N, per, sim.margin)
    end
    sum(bad) > 0 && error("PMSim: particle(s) outside the open grid during interpolation")
    if sim.ball !== nothing
        c = sim.ball.center isa Function ? sim.ball.center(a) : sim.ball.center
        ball_hook_accel!(sim.acc, sim.x, c, sim.ball.R, get(sim.ball, :t, 0.0))
    end
    sim.extra_accel! === nothing || sim.extra_accel!(sim.acc, sim.x, a)
    sim.acc_valid = true
    return sim.acc
end

function _kick!(p, acc, coef)
    n = size(p, 2)
    _pfor(_chunks(n, _nchunks(n))) do r
        @inbounds for j in r, c in 1:3
            p[c, j] += coef * acc[c, j]
        end
    end
end

function _drift!(sim::PMSim, fac)
    x = sim.x; p = sim.p; n = size(x, 2)
    per = sim.mode === :periodic; Ls = sim.N .* sim.h; o = sim.origin
    _pfor(_chunks(n, _nchunks(n))) do r
        @inbounds for j in r, c in 1:3
            xn = x[c, j] + fac * p[c, j]
            per && (xn = o[c] + mod(xn - o[c], Ls[c]))
            x[c, j] = xn
        end
    end
end

"""
    step!(sim, a_next)

One KDK leapfrog step in ln a (half-kick to the geometric midpoint, full drift over [a,a_next],
half-kick), with drift ∫da/(a³E) and kick ∫da/(a²E) factors by 10-point Gauss–Legendre
quadrature over each sub-interval.  One force evaluation per step (the end-of-step force is
cached for the next step; hooks are evaluated at the scale factor of the positions).
"""
function step!(sim::PMSim, a_next)
    a = sim.a
    a_next > a || error("step!: a_next must exceed sim.a")
    sim.acc_valid || compute_accel!(sim, a)
    am = sqrt(a * a_next); Ωm = sim.Ωm; lin = sim.lin
    _kick!(sim.p, sim.acc, _kdk_kick(lin, Ωm, a, am))
    _drift!(sim, _kdk_drift(lin, Ωm, a, a_next))
    compute_accel!(sim, a_next)
    _kick!(sim.p, sim.acc, _kdk_kick(lin, Ωm, am, a_next))
    sim.a = a_next
    return sim
end

"Run through the scale factors `a_list` (ascending); `callback(sim, i)` after each step."
function run!(sim::PMSim, a_list; callback = nothing)
    for (i, an) in enumerate(a_list)
        an <= sim.a && continue
        step!(sim, an)
        callback === nothing || callback(sim, i)
    end
    return sim
end

"Σ V_j p_j (conserved by CIC–CIC pairing absent hooks/ball)."
total_momentum(sim::PMSim) = [sum(sim.V[j] * sim.p[c, j] for j in eachindex(sim.V)) for c in 1:3]
