# P10 parent PM (included by ZoomLPTCUDAExt).  Periodic N^3-particle PM on an N^3 mesh for 1024^3 and beyond.
# OPERATOR (identical to `gpu_periodic` and the ZoomRun parent of T3/T4/P9, so that parity holds): CIC deposit with unit weights,
# continuous periodic -1/k^2 (k = 0 dropped, CUFFT R2C/C2R), 4th-order FD gradient, CIC interpolation, KDK with the Gauss-Legendre kick/drift
# factors of `_kdk_kick/_kdk_drift` (optionally the radiation-aware `lin=` E(a), P7a).
# STATE.  Per particle only the displacement s from its cell-centred Lagrangian lattice site (mesh units) and the momentum p, 24 B/particle
# (the index IS the lattice site).  u = (i + 1/2) + s is never formed in Float32: the integer part of s is added to the lattice index exactly
# and the fraction is exact, so the CIC position is accurate to ~6e-8 cell at any N (the hi/lo pair of `gpu_periodic` is not needed).
# One force evaluation per step (merged KDK: p += (K(a_{n-1/2},a_n) + K(a_n,a_{n+1/2})) g(a_n)), identical to the split KDK algebraically.
# Memory in-core: 24 B/particle + rho/phi (4 B) + R2C spectrum (~4 B) + gradient mesh (4 B per component held; 1 or 3).
# CHUNKED: S and P live in pinned host memory; every pass (deposit | force-kick-drift) streams chunks of `chunk` particles through two
# device slots on two CUDA streams (H2D copy, kernel, D2H copy overlap).  Mesh, FFT and gradient stay on the device; the Poisson solve may be
# replaced by `poisson(phi, rho)` (host Float32 arrays, e.g. a StreamFFT Path-B solve) for meshes that do not fit.
using Printf

mutable struct ParentPM
    n::Int; N::Int; h::Float64; L::Float64; Ωm::Float64; a::Float64; lin::Any
    chunked::Bool; nc::Int; all3::Bool
    S::Any; P::Any                      # CuMatrix (in-core) or pinned host Matrix (chunked)
    rho::CuF3                           # density, then potential
    spec::Any                           # complex half spectrum (nothing when `poisson` is used)
    gs::Vector{CuF3}                    # gradient mesh(es): 3 (all3) or 1
    pf::Any; pb::Any
    poisson::Any
    Sb::Vector{Any}; Pb::Vector{Any}; Qb::Vector{Any}; streams::Vector{Any}
    timers::Dict{Symbol,Float64}
    nforce::Int
    Psnap::Any
end

# ---- kernels ------------------------------------------------------------------------------------------------------------------
# Exact CIC split: lattice index iq (0-based), displacement sc (cells) -> (cell index base (Int), fraction f in [0,1)) of u = iq + 1/2 + sc.
@inline function _split(iq::Int, sc::Float32)
    fl = floor(sc)
    fr = sc - fl                          # exact, in [0,1)
    f = fr + 0.5f0
    b = iq + unsafe_trunc(Int, fl)
    if f >= 1f0
        f -= 1f0; b += 1
    end
    return b, f
end
@inline function _lat(e::Int, N::Int)
    e0 = e - 1
    return e0 % N, (e0 ÷ N) % N, e0 ÷ (N * N)
end

function k_sdeposit!(rho, S, c0, m, N)
    jj = _tid(); jj > m && return nothing
    @inbounds begin
        i, j, k = _lat(c0 + jj, N)
        b1, f1 = _split(i, S[1, jj]); b2, f2 = _split(j, S[2, jj]); b3, f3 = _split(k, S[3, jj])
        g1 = 1f0 - f1; g2 = 1f0 - f2; g3 = 1f0 - f3
        ax = mod(b1, N) + 1; ay = mod(b2, N) + 1; az = mod(b3, N) + 1
        bx = ax == N ? 1 : ax + 1; by = ay == N ? 1 : ay + 1; bz = az == N ? 1 : az + 1
        CUDA.@atomic rho[ax, ay, az] += g1 * g2 * g3
        CUDA.@atomic rho[bx, ay, az] += f1 * g2 * g3
        CUDA.@atomic rho[ax, by, az] += g1 * f2 * g3
        CUDA.@atomic rho[bx, by, az] += f1 * f2 * g3
        CUDA.@atomic rho[ax, ay, bz] += g1 * g2 * f3
        CUDA.@atomic rho[bx, ay, bz] += f1 * g2 * f3
        CUDA.@atomic rho[ax, by, bz] += g1 * f2 * f3
        CUDA.@atomic rho[bx, by, bz] += f1 * f2 * f3
    end
    return nothing
end

# FD4 gradient of one component: g = -(1/12h) [8 (phi+1 - phi-1) - (phi+2 - phi-2)] along axis `comp`
function k_pgrad1!(g, phi, N, c, comp)
    idx = _tid(); idx > N * N * N && return nothing
    @inbounds begin
        i = (idx - 1) % N + 1; j = ((idx - 1) ÷ N) % N + 1; k = (idx - 1) ÷ (N * N) + 1
        if comp == 1
            g[i, j, k] = -c * (8f0 * (phi[_wrap(N, i + 1), j, k] - phi[_wrap(N, i - 1), j, k]) - (phi[_wrap(N, i + 2), j, k] - phi[_wrap(N, i - 2), j, k]))
        elseif comp == 2
            g[i, j, k] = -c * (8f0 * (phi[i, _wrap(N, j + 1), k] - phi[i, _wrap(N, j - 1), k]) - (phi[i, _wrap(N, j + 2), k] - phi[i, _wrap(N, j - 2), k]))
        else
            g[i, j, k] = -c * (8f0 * (phi[i, j, _wrap(N, k + 1)] - phi[i, j, _wrap(N, k - 1)]) - (phi[i, j, _wrap(N, k + 2)] - phi[i, j, _wrap(N, k - 2)]))
        end
    end
    return nothing
end

@inline function _gather(g, ax, ay, az, bx, by, bz, f1, f2, f3)
    g1 = 1f0 - f1; g2 = 1f0 - f2; g3 = 1f0 - f3
    return g1 * g2 * g3 * g[ax, ay, az] + f1 * g2 * g3 * g[bx, ay, az] + g1 * f2 * g3 * g[ax, by, az] + f1 * f2 * g3 * g[bx, by, az] +
           g1 * g2 * f3 * g[ax, ay, bz] + f1 * g2 * f3 * g[bx, ay, bz] + g1 * f2 * f3 * g[ax, by, bz] + f1 * f2 * f3 * g[bx, by, bz]
end

# Force pass.  Components in `comps` (1 or 3) are interpolated from gs[1..], kicked by `fac` (and, when Q !== nothing, the half-kicked
# synchronised momentum p + fsnap*acc is written to Q), and with `drift != 0` (all3 only) the displacement is advanced s += drift * p_new.
function k_pkick!(P, S, Q, gA, gB, gC, comp0, c0, m, N, fac, fsnap, drift)
    jj = _tid(); jj > m && return nothing
    @inbounds begin
        i, j, k = _lat(c0 + jj, N)
        b1, f1 = _split(i, S[1, jj]); b2, f2 = _split(j, S[2, jj]); b3, f3 = _split(k, S[3, jj])
        ax = mod(b1, N) + 1; ay = mod(b2, N) + 1; az = mod(b3, N) + 1
        bx = ax == N ? 1 : ax + 1; by = ay == N ? 1 : ay + 1; bz = az == N ? 1 : az + 1
        if comp0 == 0       # all three components, g arrays gA gB gC
            a1 = _gather(gA, ax, ay, az, bx, by, bz, f1, f2, f3)
            a2 = _gather(gB, ax, ay, az, bx, by, bz, f1, f2, f3)
            a3 = _gather(gC, ax, ay, az, bx, by, bz, f1, f2, f3)
            if Q !== nothing
                Q[1, jj] = P[1, jj] + fsnap * a1; Q[2, jj] = P[2, jj] + fsnap * a2; Q[3, jj] = P[3, jj] + fsnap * a3
            end
            p1 = P[1, jj] + fac * a1; p2 = P[2, jj] + fac * a2; p3 = P[3, jj] + fac * a3
            P[1, jj] = p1; P[2, jj] = p2; P[3, jj] = p3
            if drift != 0f0
                S[1, jj] += drift * p1; S[2, jj] += drift * p2; S[3, jj] += drift * p3
            end
        else
            a1 = _gather(gA, ax, ay, az, bx, by, bz, f1, f2, f3)
            if Q !== nothing
                Q[comp0, jj] = P[comp0, jj] + fsnap * a1
            end
            P[comp0, jj] += fac * a1
        end
    end
    return nothing
end

function k_pdrift3!(S, P, m, drift)
    jj = _tid(); jj > m && return nothing
    @inbounds begin
        S[1, jj] += drift * P[1, jj]; S[2, jj] += drift * P[2, jj]; S[3, jj] += drift * P[3, jj]
    end
    return nothing
end

function k_ppos!(out, S, c0, m, N, h)
    jj = _tid(); jj > m && return nothing
    @inbounds begin
        i, j, k = _lat(c0 + jj, N)
        for (c, q) in ((1, i), (2, j), (3, k))
            b, f = _split(q, S[c, jj])
            x = (Float64(mod(b, N)) + Float64(f)) * h
            out[c, jj] = Float32(x)
        end
    end
    return nothing
end

# multiply the half spectrum by -1/k^2/N^3 (physical k = 2π/L × signed integer frequency; k = 0 -> 0).  Layout (N/2+1, N, N).
function k_pgreen!(spec, N, kf)
    idx = _tid(); idx > (N ÷ 2 + 1) * N * N && return nothing
    @inbounds begin
        nh = N ÷ 2 + 1
        i = (idx - 1) % nh; j = ((idx - 1) ÷ nh) % N; k = (idx - 1) ÷ (nh * N)
        fj = j <= N ÷ 2 ? j : j - N; fk = k <= N ÷ 2 ? k : k - N
        k2 = (Float64(i)^2 + Float64(fj)^2 + Float64(fk)^2) * kf * kf
        g = k2 == 0.0 ? 0f0 : Float32(-1 / (k2 * Float64(N)^3))
        spec[idx] *= g
    end
    return nothing
end

# ---- construction -------------------------------------------------------------------------------------------------------------
pm_state_bytes(n) = 24 * n
# usable device bytes: free memory capped by JULIA_CUDA_HARD_MEMORY_LIMIT (e.g. "44GiB", "8GB", or a byte count), with a 4 % margin
function pm_default_budget()
    b = Float64(CUDA.free_memory())
    s = get(ENV, "JULIA_CUDA_HARD_MEMORY_LIMIT", "")
    m = match(r"^\s*([0-9.]+)\s*([KMGT]i?B?)?\s*$"i, s)
    if m !== nothing
        u = m.captures[2] === nothing ? "" : uppercase(m.captures[2])
        mult = isempty(u) ? 1.0 : u[1] == 'K' ? 2.0^10 : u[1] == 'M' ? 2.0^20 : u[1] == 'G' ? 2.0^30 : 2.0^40
        b = min(b, parse(Float64, m.captures[1]) * mult)
    end
    return 0.96 * b
end
function ZL.parent_pm(S::AbstractMatrix{Float32}, P::AbstractMatrix{Float32}; N::Int, L::Real, Ωm::Real, a::Real, lin = nothing,
                      chunk::Int = 0, budget::Real = pm_default_budget(), mesh_comps::Symbol = :auto, poisson = nothing, pin::Bool = true)
    n = N^3
    size(S) == (3, n) && size(P) == (3, n) || error("parent_pm: S, P must be 3×N³ (got $(size(S)))")
    meshb = 4 * n + 8 * N * N * 2 * (poisson === nothing ? 0 : 0)      # rho (padded, in-place R2C/C2R: the spectrum lives in the same memory)
    chunked = chunk > 0 || pm_state_bytes(n) + meshb + 4 * n + (1 << 30) > budget
    all3 = mesh_comps === :all3 ? true : mesh_comps === :seq ? false : (pm_state_bytes(n) * !chunked + meshb + 12 * n + 2 * 3 * 4 * (1 << 24) + (1 << 30) <= budget)
    nc = chunk > 0 ? chunk : (chunked ? max(1 << 20, cld(n, 64)) : n)
    nc = min(nc, n)
    Sd = Pd = nothing; Sb = Any[]; Pb = Any[]; Qb = Any[]; streams = Any[]
    # allocation order matters at the memory limit: the biggest, longest-lived blocks first, the CUFFT plans (with their work areas) last
    if !chunked
        Sd = CuArray(S); Pd = CuArray(P)
    end
    rho = CUDA.zeros(Float32, 2 * (N ÷ 2 + 1), N, N)                 # padded rows: in-place R2C (N/2+1 complex per row)
    gs = [CUDA.zeros(Float32, N, N, N) for _ in 1:(all3 ? 3 : 1)]
    spec = pf = pb = nothing
    ncq = chunked ? nc : min(n, 1 << 24)           # in-core: small staging buffers for snapshots
    for _ in 1:2; push!(Qb, CUDA.zeros(Float32, 3, ncq)); end
    if chunked
        if pin
            CUDA.pin(S); CUDA.pin(P)
        end
        Sd = S; Pd = P
        for _ in 1:2
            push!(Sb, CUDA.zeros(Float32, 3, nc)); push!(Pb, CUDA.zeros(Float32, 3, nc))
            push!(streams, CUDA.CuStream())
        end
    end
    if poisson === nothing
        # in-place CUFFT R2C / C2R on the padded rho (no second 4 GiB spectrum, no CUDA.jl c2r input copy)
        r1 = Ref{CUDA.CUFFT.cufftHandle}(); CUDA.CUFFT.cufftPlan3d(r1, N, N, N, CUDA.CUFFT.CUFFT_R2C)
        r2 = Ref{CUDA.CUFFT.cufftHandle}(); CUDA.CUFFT.cufftPlan3d(r2, N, N, N, CUDA.CUFFT.CUFFT_C2R)
        pf = r1[]; pb = r2[]; spec = reshape(reinterpret(ComplexF32, vec(rho)), N ÷ 2 + 1, N, N)
    end
    CUDA.reclaim()
    return ParentPM(n, N, Float64(L) / N, Float64(L), Float64(Ωm), Float64(a), lin, chunked, nc, all3, Sd, Pd, rho, spec, gs, pf, pb, poisson,
                    Sb, Pb, Qb, streams, Dict{Symbol,Float64}(), 0, nothing)
end

# ---- chunk driver --------------------------------------------------------------------------------------------------------------
# f(Sv, Pv, Qv, c0, m): Sv/Pv device (3, >=m) arrays valid for the chunk (in-core: views of the resident state).  `needP`/`writeP`: P is copied in/out;
# `writeS`: S is copied out (drift); `Qhost`: optional host array that receives the (3, m) device buffer Qv of every chunk (snapshot staging).
function pm_foreach!(f, pm::ParentPM; needP::Bool, writeP::Bool, writeS::Bool, Qhost = nothing)
    n = pm.n
    if !pm.chunked
        if Qhost === nothing
            f(pm.S, pm.P, nothing, 0, n)
        else
            ncq = size(pm.Qb[1], 2)
            for c0 in 0:ncq:n-1
                m = min(ncq, n - c0)
                f(view(pm.S, :, c0+1:c0+m), view(pm.P, :, c0+1:c0+m), pm.Qb[1], c0, m)
                CUDA.synchronize()
                copyto!(Qhost, 3c0 + 1, pm.Qb[1], 1, 3m)
            end
        end
        return nothing
    end
    nc = pm.nc
    for (ci, c0) in enumerate(0:nc:n-1)
        slot = (ci - 1) % 2 + 1; stm = pm.streams[slot]
        CUDA.synchronize(stm)
        m = min(nc, n - c0)
        CUDA.stream!(stm) do
            Sv = pm.Sb[slot]; Pv = pm.Pb[slot]; Qv = pm.Qb[slot]
            copyto!(Sv, 1, pm.S, 3c0 + 1, 3m)
            needP && copyto!(Pv, 1, pm.P, 3c0 + 1, 3m)
            f(Sv, Pv, Qhost === nothing ? nothing : Qv, c0, m)
            writeP && copyto!(pm.P, 3c0 + 1, Pv, 1, 3m)
            writeS && copyto!(pm.S, 3c0 + 1, Sv, 1, 3m)
            Qhost === nothing || copyto!(Qhost, 3c0 + 1, Qv, 1, 3m)
        end
    end
    foreach(CUDA.synchronize, pm.streams)
    return nothing
end

# ---- density, Poisson, forces ----------------------------------------------------------------------------------------------------
function pm_deposit!(pm::ParentPM)
    fill!(pm.rho, 0f0)
    N = pm.N
    pm_foreach!(pm; needP = false, writeP = false, writeS = false) do Sv, Pv, Qv, c0, m
        @cuda threads = 128 blocks = cld(m, 128) k_sdeposit!(pm.rho, Sv, c0, m, N)
    end
    CUDA.synchronize()
end

function pm_poisson!(pm::ParentPM)
    N = pm.N
    if pm.poisson === nothing
        st = CUDA.stream()
        CUDA.CUFFT.cufftSetStream(pm.pf, st); CUDA.CUFFT.cufftSetStream(pm.pb, st)
        CUDA.CUFFT.cufftExecR2C(pm.pf, pointer(pm.rho), reinterpret(CuPtr{ComplexF32}, pointer(pm.rho)))
        nspec = (N ÷ 2 + 1) * N * N
        @cuda threads = 256 blocks = cld(nspec, 256) k_pgreen!(pm.spec, N, 2π / pm.L)
        CUDA.CUFFT.cufftExecC2R(pm.pb, reinterpret(CuPtr{ComplexF32}, pointer(pm.rho)), pointer(pm.rho))
    else
        rh = Array(pm.rho)[1:N, :, :]; ph = similar(rh)
        pm.poisson(ph, rh)
        pm.rho[1:N, :, :] .= CuArray(ph)
    end
    CUDA.synchronize()
end

function pm_drift!(pm::ParentPM, drift::Float32)
    pm_foreach!(pm; needP = true, writeP = false, writeS = true) do Sv, Pv, Qv, c0, m
        @cuda threads = 128 blocks = cld(m, 128) k_pdrift3!(Sv, Pv, m, drift)
    end
    CUDA.synchronize()
end

# force pass at the current node: kick by `fac` (and the synchronised snapshot momentum p + fsnap*acc into Phost), drift by `drift` (cells per unit p)
function pm_force!(pm::ParentPM; fac::Float32, fsnap::Float32 = 0f0, drift::Float32 = 0f0, Phost = nothing)
    N = pm.N; c = Float32(1 / (12pm.h))
    phi = pm.rho
    if pm.all3
        for comp in 1:3
            @cuda threads = 128 blocks = cld(N^3, 128) k_pgrad1!(pm.gs[comp], phi, N, c, comp)
        end
        CUDA.synchronize()
        pm_foreach!(pm; needP = true, writeP = true, writeS = drift != 0f0, Qhost = Phost) do Sv, Pv, Qv, c0, m
            @cuda threads = 128 blocks = cld(m, 128) k_pkick!(Pv, Sv, Qv, pm.gs[1], pm.gs[2], pm.gs[3], 0, c0, m, N, fac, fsnap, drift)
        end
    else
        g = pm.gs[1]
        for comp in 1:3
            @cuda threads = 128 blocks = cld(N^3, 128) k_pgrad1!(g, phi, N, c, comp)
            CUDA.synchronize()
            pm_foreach!(pm; needP = true, writeP = true, writeS = false, Qhost = Phost) do Sv, Pv, Qv, c0, m
                @cuda threads = 128 blocks = cld(m, 128) k_pkick!(Pv, Sv, Qv, g, g, g, comp, c0, m, N, fac, fsnap, 0f0)
            end
        end
        drift != 0f0 && pm_drift!(pm, drift)
    end
    CUDA.synchronize()
end

"Wrapped positions in [0, L) (Float32, h^-1Mpc), 3xn, lattice order, of the current state."
function ZL.parent_pm_positions(pm::ParentPM, out::AbstractMatrix{Float32} = Array{Float32}(undef, 3, pm.n))
    N = pm.N; h = pm.h
    pm_foreach!(pm; needP = false, writeP = false, writeS = false, Qhost = out) do Sv, Pv, Qv, c0, m
        @cuda threads = 128 blocks = cld(m, 128) k_ppos!(Qv, Sv, c0, m, N, h)
    end
    return out
end

"""
    parent_pm_run!(pm, a_list; snapshots = Dict{Int,Function}(), verbose = 0)

Advance from `pm.a == a_list[1]`; `a_list` are the force nodes (the state is left at the last node, kicked to a_N, not drifted).  `snapshots[n]` is called as
`cb(pm, n, Psync)` at node n with the synchronised momenta p(a_n) (host 3xn Float32, reused buffer) while the positions (`parent_pm_positions`) are still those of a_n.
Returns the per-node wall times.
"""
function ZL.parent_pm_run!(pm::ParentPM, alist::AbstractVector{<:Real}; snapshots = Dict{Int,Function}(), verbose::Int = 0)
    abs(alist[1] - pm.a) < 1e-14 || error("parent_pm_run!: a_list[1] must equal pm.a")
    nn = length(alist); tsteps = zeros(nn)
    for n in 1:nn
        t0 = time()
        a = alist[n]
        am_prev = n > 1 ? sqrt(alist[n-1] * a) : a
        am_next = n < nn ? sqrt(a * alist[n+1]) : a
        k1 = n > 1 ? ZL._kdk_kick(pm.lin, pm.Ωm, am_prev, a) : 0.0
        k2 = n < nn ? ZL._kdk_kick(pm.lin, pm.Ωm, a, am_next) : 0.0
        dr = Float32(n < nn ? ZL._kdk_drift(pm.lin, pm.Ωm, a, alist[n+1]) / pm.h : 0.0)
        t = @elapsed pm_deposit!(pm); pm.timers[:deposit] = get(pm.timers, :deposit, 0.0) + t
        t = @elapsed pm_poisson!(pm); pm.timers[:poisson] = get(pm.timers, :poisson, 0.0) + t
        snap = get(snapshots, n, nothing)
        if snap !== nothing
            pm.Psnap === nothing && (pm.Psnap = Array{Float32}(undef, 3, pm.n); CUDA.pin(pm.Psnap))
            t = @elapsed pm_force!(pm; fac = Float32(k1 + k2), fsnap = Float32(k1), drift = 0f0, Phost = pm.Psnap)
            snap(pm, n, pm.Psnap)
            dr != 0f0 && pm_drift!(pm, dr)
        else
            t = @elapsed pm_force!(pm; fac = Float32(k1 + k2), drift = dr)
        end
        pm.timers[:force] = get(pm.timers, :force, 0.0) + t
        pm.nforce += 1
        pm.a = n < nn ? alist[n+1] : a
        tsteps[n] = time() - t0
        verbose > 0 && n % verbose == 0 && @printf("  node %d/%d a=%.6f  %.2f s\n", n, nn, a, tsteps[n])
    end
    return tsteps
end

"Host copy of the displacement and momentum state (Float32, 3xn)."
ZL.parent_pm_state(pm::ParentPM) = pm.chunked ? (pm.S, pm.P) : (Array(pm.S), Array(pm.P))
