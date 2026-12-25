# zoom_hybrid.jl — DM-only "hybrid zoom" driver on the BlockAMR hierarchy (ADR-0008 P3).  OPT-IN.
#
# A hybrid zoom = a fine N-body region + coarse merged N-body shells inside an ISOLATED domain; the rest of
# the universe enters through the ZoomLPT table (interior multipole expansion Φ_ext, zone-S LPT shell, analytic
# taper hole).  Gravity per force evaluation (all box-normalised code units, see zoom_external.jl):
#   topgrid:  ρ = CIC(particles) + CIC(zone-S)   →  isolated (Hockney, matched kernel) φ
#             φ += Φ_hole(r) + Φ_ext(x)          (analytic, about the expansion centre x_c)
#             phi_from_global!                    (level-0 φ pool; levels ≥ 1 take Dirichlet rings from it)
#   levels≥1: ∇²φ_l = ρ_dm,l + rho_ext,  rho_ext = ρ_S − W(r)   (masked MG; Φ_ext enters through the rings)
#   gather:   native BlockAMR (2nd-order, finest covering level) or `:fd4` (topgrid FD4 + CIC, ZoomLPT's operator)
# Time: ZoomLPT's KDK (kick = 1.5Ωm ∫da/(a²E), drift = ∫da/(a³E), one force evaluation per step), velocity
# variable = canonical momentum p = a² dx/dt (H0 = 1) / L.
#
# FRAME (domain follows the region):
#   mode = :frame — x' = x − x_c(D), p' = p − p_f, p_f = a³E D′ dx_c/dD; the box is centred on x_c; the fictitious
#       acceleration g_frame = −[D dx_c/dD + a⁵E²D′²/(1.5Ωm) d²x_c/dD²] is added to the particle acceleration
#       (ZoomLPT `frame_force`).  AMR-compatible (the region is ~static in the box).
#   mode = :cells — parent coordinates, no fictitious force; the box origin jumps by whole topgrid cells to follow
#       x_c (particle positions are shifted by the integer cell vector).  This is the ZoomLPT reference's mode
#       (parent-coordinate mode); it is the parity control that isolates the frame discretisation.
# World coordinates: x = u·L + W(a)  (W = box corner, recorded in `hz.Wlog`), p = v·L (+ p_f in :frame mode).
#
# FRAME-RELATIVE COORDINATES (ADR-0008 P6a).  Everything the integrator touches is relative to the target q_c (`spec.q_c`, the table's Lagrangian centre) or to the frame
# x_c(a): the window W_q(a) = x_c(a) − q_c − L/2, the shell offsets (ψ_rel, dq = 0 for frame-relative tables), and the particle IC through `x_rel` = x − x_c(a0),
# `p_rel` = p − p_f(a0).  The absolute origin q_c enters only the OUTPUT bookkeeping (`hz.W`, `hz.xc`, `hybrid_positions`: world = q_c + relative, Float64).  The legacy
# world-coordinate IC (`x`, `p`) is still accepted (x − q_c is formed once, in Float64) and tables with absolute ψ keep the old dq path.

"""
    zoom_spec(be, table; N, L, Ωm, ...) -> ZoomSpec

Build the spec from a `ZoomLPT.ZoomTable` (extension `BlockAMRZoomLPTExt`, needs `using ZoomLPT`).
"""
function zoom_spec end

"Spec of the ZoomLPT outside, built by the extension from a `ZoomTable` (all device objects in code units)."
Base.@kwdef struct ZoomSpec{F1,F2,F3,F4,E,H,S}
    Ωm::Float64
    L::Float64
    frame_state::F1       # a -> (D, xc::NTuple3, pf::NTuple3, gf::NTuple3, dq::NTuple3)  (physical)
    alm_at::F2            # D -> Vector{Float64}  raw interior coefficients about x_c
    kick_factor::F3       # (a1,a2) -> ∫da/(a²E)
    drift_factor::F4      # (a1,a2) -> ∫da/(a³E)
    ext::E                # ExternalField
    hole::H               # ZoomHole
    shell::S              # ShellData or nothing
    q_c::Vector{Float64} = zeros(3)   # absolute target (Float64, bookkeeping only); frame_rel / frame_state positions are relative to it when `frame_rel` is given
    frame_rel::Any = nothing          # a -> (D, xc_rel::NTuple3, pf, gf, dq): x_c(a) − q_c.  `nothing`: derived from frame_state (xc − q_c)
    origin::Any = nothing             # exact origin of q_c (ZoomLPT `lattice_origin`-like NamedTuple), bookkeeping only
    shell_pw::Any = nothing           # a -> 4-tuple p-weights: shell element momentum (frame-relative, a²dx/dt, H0 = 1) = Σ_o shell_pw(a)[o] ψ_o (law tables); the outer-gas LPT state needs it
end

mutable struct HybridZoom{H,P,S,I,V,A,B}
    hier::H
    parts::P
    mass::V               # per-particle code mass V/L³ (device Float32)
    spec::S
    iso::I
    N::Int
    L::Float64
    mode::Symbol
    gradient::Symbol      # :native | :fd4
    rho::A; rhos::A; rhoext::A; φ::A; g1::A; g2::A; g3::A
    ax::V; ay::V; az::V
    bad::B
    a::Float64
    W::Vector{Float64}
    pf::Vector{Float64}
    xc::Vector{Float64}
    D::Float64
    acc_valid::Bool
    started::Bool
    use_ext::Bool; use_hole::Bool; use_shell::Bool
    amr_levels::Int       # solve levels 1..amr_levels (0 = topgrid only)
    phase::Vector{Float64}  # :cells mode only — sub-cell mesh phase (cells); 0 = nodes on the parent lattice
    mg::NamedTuple
    Wlog::Vector{NTuple{4,Float64}}   # (a, Wx, Wy, Wz) at every force evaluation
    xclog::Vector{NTuple{4,Float64}}
    policy::Any           # BlockRefinementPolicy (dynamic regrid on the particle density) or nothing
    regrid_every::Int
    nstep::Int
    fine_idx::Any         # device Int32 indices of the particles that drive refinement (e.g. the finest mass tier) or nothing = all
    ldm::Int              # deepest level with a raw particle deposit; deeper levels inject the parent's dm
    q_c::Vector{Float64}      # absolute target (bookkeeping): hz.W, hz.xc = q_c + (relative)
    Wq::Vector{Float64}       # box corner relative to q_c
    xcq::Vector{Float64}      # frame centre relative to q_c
    x0q::Vector{Float64}      # frame centre at a_start relative to q_c
    Wqlog::Vector{NTuple{4,Float64}}
end

const _PERDIP = IdDict{Any,Any}()
"""
    set_periodic_dipole!(hz; L_box, shell, coef = -1/3)

Opt-in periodic-parent parity term (ADR-0008 P10d'): adds the uniform acceleration `coef · p / L_box³` (reduced units ∇²Φ = δ) with p the dipole of the zone-S shell displacement
about the frame centre, p(D) = Σ_n Dⁿ Σ_s w_s ψ_n(s) − (x_c − q_c) Σ_s w_s (the zone-N part vanishes by the definition of x_c).  `shell` is the table's `ShellData` (host).  Off by default; for a
physical (isolated) zoom this term does not exist.  `coef` was fitted to the sign of the measured identity residual (the tin-foil value is ±1/3).
"""
function set_periodic_dipole!(hz::HybridZoom; L_box::Real, shell, coef::Real = -1 / 3)
    nord = 2 + length(shell.psi_higher)
    Ws = Vector{NTuple{3,Float64}}()
    for P in (shell.psi1, shell.psi2, shell.psi_higher...)
        push!(Ws, ntuple(c -> sum(shell.V[j] * P[c, j] for j in eachindex(shell.V)), 3))
    end
    _PERDIP[hz] = (; W = Ws, Wtot = sum(shell.V), L_box = Float64(L_box), coef = Float64(coef))
    hz.acc_valid = false
    return hz
end

# frame at scale factor a RELATIVE to the target: (D, xc − q_c, pf, gf, dq)
function _frame(sp, a)
    sp.frame_rel !== nothing && return sp.frame_rel(a)
    D, xc, pf, gf, dq = sp.frame_state(a)
    return (D, Tuple(collect(xc) .- sp.q_c), pf, gf, dq)
end

"""
    HybridZoom(hier, spec, iso; x | x_rel, p | p_rel, V, a0, mode = :frame, gradient = :native, amr_levels = 0, mg = (;))

DM-only hybrid zoom state.  Particles at scale factor `a0` are given EITHER
* frame-relative (deep zooms): `x_rel` = x − x_c(a0) (3×n Float64, h⁻¹Mpc), `p_rel` = p − p_f(a0) (canonical momentum relative to the frame momentum); or
* in WORLD coordinates (legacy): `x`, `p` (p = a²dx/dt, H0 = 1); x − q_c is formed once in Float64.
`V` (n, (h⁻¹Mpc)³ volumes).  `hier` is a (gas-free) `AMRHierarchy` with `box = 1`, `nbase = (N,N,N)` and level 0 built; the box edge is `spec.L`.
"""
function HybridZoom(hier::AMRHierarchy, spec::ZoomSpec, iso::IsolatedTopgrid; x = nothing, p = nothing, x_rel = nothing, p_rel = nothing, V, a0,
                    mode::Symbol = :frame, gradient::Symbol = :native, amr_levels::Int = 0, mg::NamedTuple = (;),
                    phase = (0.0, 0.0, 0.0), policy = nothing, regrid_every::Int = 4, ldm::Int = amr_levels, fine_idx = nothing, allow_invalid_ext::Bool = false, compensated::Bool = false,
                    pstream = nothing)
    mode in (:frame, :cells) || error("mode must be :frame or :cells")
    gradient in (:native, :fd4, :fd4amr) || error("gradient must be :native, :fd4 (topgrid only) or :fd4amr (FD4 on every AMR level, needs hier.ng >= 3)")
    N = hier.nbase[1]; L = spec.L; be = hier.be
    set_phi_periodic!(hier, false)        # isolated root
    (x === nothing) != (x_rel === nothing) && (p === nothing) != (p_rel === nothing) || error("HybridZoom: give x (world) or x_rel, and p (world) or p_rel")
    (x === nothing) == (p === nothing) || error("HybridZoom: x and p must be given in the same form (world or relative)")
    n = size(x_rel === nothing ? x : x_rel, 2)
    z = () -> device_zeros(be, Float32, (N^3,))
    pst = pstream !== nothing             # ADR-0009 S7: particles born in pinned host memory (`enable_particle_stream!` keywords)
    nd_ = pst ? 0 : n
    hz = HybridZoom(hier, nothing, pst ? device_zeros(be, Float32, (0,)) : to_device(be, Float32.(V ./ L^3), Float32), spec, iso, N, L, mode, gradient,
                    z(), z(), z(), z(), z(), z(), z(),
                    device_zeros(be, Float32, (nd_,)), device_zeros(be, Float32, (nd_,)), device_zeros(be, Float32, (nd_,)),
                    device_zeros(be, Int32, (1,)), Float64(a0), zeros(3), zeros(3), zeros(3), 0.0, false, false,
                    true, true, true, amr_levels, collect(Float64.(phase)), mg, NTuple{4,Float64}[], NTuple{4,Float64}[], policy, regrid_every, 0, fine_idx, ldm,
                    collect(Float64.(spec.q_c)), zeros(3), zeros(3), zeros(3), NTuple{4,Float64}[])
    D, xcq, pf, gf, dq = _frame(spec, a0)
    Wq = _window(hz, xcq)
    xq0 = collect(Float64.(xcq))
    # position relative to the target, then to the box corner: all Float64 differences of frame-sized numbers
    xq = x_rel === nothing ? (x .- hz.q_c) : (x_rel .+ xq0)
    u = [(xq[c, j] - Wq[c]) / L for c in 1:3, j in 1:n]
    pr = p_rel === nothing ? (p .- (mode === :frame ? collect(pf) : zeros(3))) : (mode === :frame ? p_rel : p_rel .+ collect(pf))
    v = pr ./ L
    dev(a) = to_device(be, Float32.(a), Float32)
    phost = nothing
    if pst
        hostf(a) = (h = _st_host_alloc(be, Float32, n); @inbounds for i in 1:n; h[i] = Float32(a[i]); end; h)
        phost = Dict{Symbol,Any}(:px => hostf(view(u, 1, :)), :py => hostf(view(u, 2, :)), :pz => hostf(view(u, 3, :)),
                                 :vx => hostf(view(v, 1, :)), :vy => hostf(view(v, 2, :)), :vz => hostf(view(v, 3, :)))
        e0() = device_zeros(be, Float32, (0,))
        parts = (px = e0(), py = e0(), pz = e0(), vx = e0(), vy = e0(), vz = e0())
        if compensated
            for (c, k, kc) in ((1, :px, :cx), (2, :py, :cy), (3, :pz, :cz))
                h = phost[k]; phost[kc] = hostf([u[c, j] - Float64(h[j]) for j in 1:n])
            end
            parts = merge(parts, (cx = e0(), cy = e0(), cz = e0()))
        end
        phost[:mass] = hostf(V ./ L^3)
        for k in (:ax, :ay, :az); phost[k] = _st_host_alloc(be, Float32, n); end
    else
    parts = (px = dev(u[1, :]), py = dev(u[2, :]), pz = dev(u[3, :]), vx = dev(v[1, :]), vy = dev(v[2, :]), vz = dev(v[3, :]))
    if compensated    # ADR-0008 P11: low parts of the positions (true position = px + cx): the Float32 fraction of a 1e4-fold zoom domain is too coarse for per-step increments
        lo(a, h) = dev(a .- Float64.(Array(h)))
        parts = merge(parts, (cx = lo(u[1, :], parts.px), cy = lo(u[2, :], parts.py), cz = lo(u[3, :], parts.pz)))
    end
    end
    hz.Wq .= Wq; hz.xcq .= xq0; hz.x0q .= xq0
    hz.W .= hz.q_c .+ Wq; hz.pf .= pf; hz.xc .= hz.q_c .+ xq0; hz.D = D; hz.started = true
    hz2 = HybridZoom(hier, parts, hz.mass, spec, iso, N, L, mode, gradient, hz.rho, hz.rhos, hz.rhoext, hz.φ, hz.g1, hz.g2, hz.g3,
                      hz.ax, hz.ay, hz.az, hz.bad, hz.a, hz.W, hz.pf, hz.xc, hz.D, false, true, true, true, true,
                      amr_levels, hz.phase, mg, NTuple{4,Float64}[], NTuple{4,Float64}[], policy, regrid_every, 0, fine_idx, ldm,
                      hz.q_c, hz.Wq, hz.xcq, hz.x0q, NTuple{4,Float64}[])
    allow_invalid_ext && (_ALLOW_BAD_EXT[hz2] = true)
    pst && _ps_new!(hz2, phost, n; pstream...)
    return hz2
end

"""
Box corner relative to the target, W_q(a), for the frame centre `xcq` = x_c(a) − q_c.  `:frame`: xcq − L/2 (no absolute number is formed).  `:cells` (the parent-lattice reference
mode): the whole-cell jumps are defined on the ABSOLUTE parent lattice, so q_c + xcq is formed in Float64 there (legacy, shallow parity runs only).
"""
function _window(hz::HybridZoom, xcq)
    h = hz.L / hz.N
    if hz.mode === :frame
        return collect(Float64.(xcq)) .- hz.L / 2
    else
        xc = hz.q_c .+ collect(Float64.(xcq))
        On = round.(xc ./ h .- (hz.N - 1) / 2) .* h       # world position of node 0 (parent lattice)
        return (On .- h / 2 .+ hz.phase .* h) .- hz.q_c   # cell i centre = On + i h
    end
end

"""
    hybrid_compute_accel!(hz, a)

One force evaluation at scale factor `a`: frame update, topgrid source, isolated solve, Φ_hole + Φ_ext,
(optional) level solves, gather.  Fills `hz.ax/ay/az` with the code acceleration (incl. the fictitious force in
`:frame` mode).
"""
function hybrid_compute_accel!(hz::HybridZoom, a::Real)
    ps = get(_PSTREAM, hz, nothing)
    ps === nothing || return _hz_accel_streamed!(hz, a, ps)            # ADR-0009 S7: streamed particles (particle_stream.jl)
    ctx = _hz_root_part!(hz, a)
    if hz.amr_levels > 0 && length(hz.hier.levels) > 1
        _hz_level_background!(hz, ctx)
        for l in 1:min(hz.amr_levels, length(hz.hier.levels) - 1)
            _hz_level_solve!(hz, l)
        end
    end
    _hz_gather_frame!(hz, ctx)
    return nothing
end

# The four parts of one force evaluation, shared with the EvolveLevel zoom path (evolve_zoom.jl): the root part (frame, topgrid source, isolated solve, Phi_hole + Phi_ext, level-0 pool phi),
# the background of the refined levels (`hz.rhoext`), one refined-level solve, and the gather + frame part.  `log = false`: no entry in Wlog / xclog / Wqlog (a repeated evaluation at the same a).
function _hz_root_part!(hz::HybridZoom, a::Real; log::Bool = true, lmax_dep::Int = typemax(Int))
    ps = get(_PSTREAM, hz, nothing)
    ps === nothing || return _hz_root_part_streamed!(hz, a, ps; log, lmax_dep)        # S3b-2c-2: streamed particles (particle_stream.jl); `lmax_dep` = highest level that gets a DM deposit (the resident part deposits in the level solves)
    sp = hz.spec; N = hz.N; L = hz.L; parts = hz.parts; hier = hz.hier; be = hier.be
    _t = _tic(be)
    D, xcq, pf, gf, dq = _frame(sp, a)
    dyn = get(_DYNFRAME, hz, nothing)                      # P14 (opt-in): dynamic frame; the window and the frame momentum follow the integrated frame, the expansion centre stays at the table's x_c(D)
    xwin = dyn === nothing ? xcq : Tuple(dyn.xd)
    pwin = dyn === nothing ? pf : Tuple(dyn.pd)
    Wn = _window(hz, xwin)
    if hz.mode === :cells && any(Wn .!= hz.Wq)
        sh = (hz.Wq .- Wn) ./ L
        shift_particles!(parts, sh)
    end
    if get(_PSORT, hz, nothing) !== nothing           # ADR-0009 S2 (opt-in): particles sorted by owner block at the final positions
        _ts = _tic(be); psort!(hz); _toc(be, :hz_psort, 0, _ts)
    end
    hz.Wq .= Wn; hz.xcq .= xwin; hz.pf .= pwin; hz.D = D
    dyn === nothing || (dyn.xtab .= collect(Float64.(xcq)))
    hz.W .= hz.q_c .+ Wn; hz.xc .= hz.q_c .+ collect(Float64.(xwin))                     # absolute: bookkeeping only
    if log
        push!(hz.Wlog, (Float64(a), hz.W[1], hz.W[2], hz.W[3])); push!(hz.xclog, (Float64(a), hz.xc[1], hz.xc[2], hz.xc[3]))
        push!(hz.Wqlog, (Float64(a), Wn[1], Wn[2], Wn[3]))
    end
    cb = ((xcq[1] - Wn[1]) / L, (xcq[2] - Wn[2]) / L, (xcq[3] - Wn[3]) / L)
    _toc(be, :hz_frame, 0, _t); _t = _tic(be)
    # largest particle radius about the expansion centre (+4 cells): the Φ_ext evaluation ball
    nw = overlap(:nowait)
    nb_ = _hz_bufs(hz)
    if nw && hz.use_ext                      # ADR-0009 S1: the max stays on the device; the kernel reads Rev² from there
        pxx = parts.px
        _devreduce!(nb_.r2max, identity, max, (pxx .- Float32(cb[1])) .^ 2 .+ (parts.py .- Float32(cb[2])) .^ 2 .+ (parts.pz .- Float32(cb[3])) .^ 2)
        Rev = NaN
    elseif nw
        Rev = NaN                            # Φ_ext off: the radius is never used
    else
        _hwa!(:hz_rmax, parts.px, 4)
        pxx = parts.px; Rmax = sqrt(Float64(maximum((pxx .- Float32(cb[1])) .^ 2 .+ (parts.py .- Float32(cb[2])) .^ 2 .+
                                                       (parts.pz .- Float32(cb[3])) .^ 2)))
        Rev = Rmax + 4 / N
    end
    Rbterm = -Inf
    # P6c: the refined levels take their Dirichlet rings from the topgrid φ, so Φ_ext must be evaluated out to the farthest corner of the refined union too
    # (it was only evaluated within the particles' radius: blocks reaching beyond the particles then carried a ring WITHOUT Φ_ext, which removed the whole
    # l >= 1 outside force from every particle gathered at a refined level -> the CoM lagged the frame, ADR-0008 P6c)
    if hz.amr_levels > 0 && length(hier.levels) > 1 && !isempty(hier.levels[2].live)
        Rb = refined_union_radius(hier, cb)
        Rev = max(Rev, Rb + 4 / N); Rbterm = Rb + 4 / N
        # ADR-0008 P9c: Φ_ext is an interior multipole expansion, valid only inside the sphere free of explicit sources (≈ the taper's inner radius).  A refined union that reaches beyond it puts the
        # divergent series into the Dirichlet rings of the refined levels (observed: bulk force errors of 1e-2 and runaway particles).  Keep the level-1 footprint inside `hole.rl`.
        Rb > sp.hole.rl && !get(_ALLOW_BAD_EXT, hz, false) && error("HybridZoom: the refined union reaches r = $(round(Rb * L, sigdigits = 4)) from the expansion centre but Φ_ext is valid only to $(round(sp.hole.rl * L, sigdigits = 4)) (hole.rl): refined-level forces are WRONG; reduce the refined footprint (larger topgrid resolution / fewer AMR levels, policy zoom_r), or pass allow_invalid_ext = true to HybridZoom for debugging (ADR-0008 P9c)")
    end
    _toc(be, :hz_rmax, 0, _t); _t = _tic(be)
    nw && _hz_check_bad!(hz)                 # the PREVIOUS evaluation's edge counter (lagged read)
    fill!(hz.bad, Int32(0))
    tiers = get(_TIERS, hz, nothing)                     # ADR-0008 P9 (opt-in): cube-averaged force of the coarse tiers
    if tiers !== nothing && tiers.nsoft > 0
        _tier_deposit!(hz, tiers)
    else
        deposit_topgrid!(hz.rho, parts, hz.mass, N, hz.bad)
    end
    _toc(be, :hz_deposit_top, 0, _t); _t = _tic(be)
    if sp.shell !== nothing && hz.use_shell
        off = (dq[1] + cb[1] * L, dq[2] + cb[2] * L, dq[3] + cb[3] * L)
        deposit_shell!(hz.rhos, sp.shell, D, off, L, N, hz.bad)
    else
        fill!(hz.rhos, 0.0f0)
    end
    if nw                                    # lagged: copied now, read (and errored on) at the next evaluation / output
        copyto!(nb_.bad.dev, hz.bad); issue!(nb_.bad, Float64(a))
    else
        _hwa!(:hz_bad, hz.bad, 4)
        nb = Int(Array(hz.bad)[1])
        nb > 0 && error("HybridZoom: $nb particle/shell element(s) within 2 cells of the box edge at a = $a (enlarge the box)")
    end
    _toc(be, :hz_shell_bad, 0, _t); _t = _tic(be)
    hz.rhoext .= hz.rho .+ hz.rhos
    lat = get(_LATHOLE, hz, nothing)                     # ADR-0008 P9b (opt-in): lattice hole
    if lat !== nothing
        _lattice_hole!(hz, lat, tiers, D, (cb[1] * L, cb[2] * L, cb[3] * L))     # the ψ = 0 image sits at q_rel + c_b L (no frame offset dq)
        hz.rhoext .+= lat.buf
    end
    gh = get(_GASHOOK, hz, nothing)                       # ADR-0008 P7c (opt-in): gas density + no-table background in the topgrid source
    gh === nothing || _gas_topgrid_source!(hz, gh)
    _toc(be, :hz_lathole, 0, _t); _t = _tic(be)
    isolated_solve!(hz.iso, hz.φ, hz.rhoext)
    hz.use_hole && add_hole_potential!(hz.φ, N, sp.hole, cb)
    if hz.use_ext
        set_external_coefficients!(sp.ext, sp.alm_at(D))
        if nw
            _rev2_k!(be)(nb_.rev2, nb_.r2max, Float64(4 / N), Float64(Rbterm), isfinite(Rbterm); ndrange = 1)
            add_external_potential!(hz.φ, N, sp.ext, cb, nb_.rev2)
        else
            add_external_potential!(hz.φ, N, sp.ext, cb, Rev)
        end
    end
    phi_from_global!(hier, hz.φ)
    _toc(be, :hz_topsolve, 0, _t)
    return (; dyn, tiers, lat, gh, cb, D, xcq, gf, dq)
end

"Background density of the refined levels (shell + hole + lattice hole + gas background) into `hz.rhoext`; a function of the frame at the time of the root part only, not of the gas state."
function _hz_level_background!(hz::HybridZoom, ctx)
    sp = hz.spec
    hz.rhoext .= hz.rhos
    hz.use_hole && add_hole_density!(hz.rhoext, hz.N, sp.hole, ctx.cb)
    ctx.lat === nothing || (hz.rhoext .+= ctx.lat.buf)
    ctx.gh === nothing || _gas_level_background!(hz, ctx.gh)
    return nothing
end

"Solve of refined level `l` from its current gas, the DM deposit (`dmfill(l)` replaces the deposit / parent injection) and `hz.rhoext`; the ring and the interior seed come from the parent's pool phi."
function _hz_level_solve!(hz::HybridZoom, l::Int; dmfill = nothing)
    hier = hz.hier; be = hier.be; parts = hz.parts
    isempty(hier.levels[l+1].live) && return nothing
    _ensure_tables!(hier, l)         # ADR-0009 S1: this level's async-regrid tables (no-op unless pending)
    _st_with_parent!(hier, l) do      # ADR-0009 S7: a streamed parent is read through its window (no-op otherwise)
        _t = _tic(be)
        refresh_phi_ghosts!(hier, l)
        if dmfill !== nothing
            dmfill(l)
        elseif haskey(_PSTREAM, hz)         # streamed particles: the DM of the levels <= ldm was deposited in pass A of the root part (S3b-2c-2 P1)
            l <= hz.ldm || dm_from_parent!(hier, l)
        elseif l <= hz.ldm
            deposit_particles_level!(hier, l, parts; mass_code = hz.mass)
        else
            dm_from_parent!(hier, l)
        end
        _toc(be, :hz_ldeposit, l, _t); _t = _tic(be)
        solve_gravity_level_mg!(hier, l; source_coef = 1.0, rho_mean = 0.0, use_dm = true, rho_ext = hz.rhoext,
                                init = :parent, hz.mg...)
        _toc(be, :hz_lsolve, l, _t)
    end
    return nothing
end

"Gather of the particle accelerations from the level potentials + tiers + frame force / dynamic-frame correction (the part of a force evaluation after the solves)."
function _hz_gather_frame!(hz::HybridZoom, ctx)
    ps = get(_PSTREAM, hz, nothing)
    ps === nothing || return _hz_gather_frame_streamed!(hz, ctx, ps)
    (; dyn, tiers, D, xcq, gf) = ctx
    sp = hz.spec; N = hz.N; L = hz.L; parts = hz.parts; hier = hz.hier; be = hier.be
    amr = hz.amr_levels > 0 && length(hier.levels) > 1
    _ensure_all_tables!(hier)
    _t = _tic(be)
    if hz.gradient === :fd4
        gather_topgrid_fd4!(hz.ax, hz.ay, hz.az, parts, hz.φ, N, hz.g1, hz.g2, hz.g3)
    else
        gather_accel_particles!(hier, parts, hz.ax, hz.ay, hz.az; lmax_dm = amr ? hz.amr_levels : 0, order = hz.gradient === :fd4amr ? 4 : 2)
    end
    _toc(be, :hz_gather, 0, _t); _t = _tic(be)
    tiers !== nothing && tiers.nsoft > 0 && _tier_gather!(hz, tiers, amr)
    _toc(be, :hz_tiergather, 0, _t); _t = _tic(be)
    if hz.mode === :frame && dyn === nothing
        hz.ax .+= Float32(gf[1] / L); hz.ay .+= Float32(gf[2] / L); hz.az .+= Float32(gf[3] / L)
    end
    pd = get(_PERDIP, hz, nothing)
    if pd !== nothing          # P10d': tin-foil field of the isolated region's own dipole in its periodic universe, g = coef p / L_box^3, p = sum_S w (sum_n D^n psi_n - (x_c - q_c))  (shell part; opt-in parity term)
        p = zeros(3)
        for c in 1:3
            p[c] = sum(D^n * pd.W[n][c] for n in eachindex(pd.W)) - Float64(xcq[c]) * pd.Wtot
        end
        gd = pd.coef .* p ./ pd.L_box^3
        hz.ax .+= Float32(gd[1] / L); hz.ay .+= Float32(gd[2] / L); hz.az .+= Float32(gd[3] / L)
    end
    if dyn !== nothing           # P14: dynamic frame — the frame accelerates with the external force on the particle set (see `set_dynamic_frame!`)
        g = _dyn_external_accel!(hz, dyn, D)
        (pbg = get(_PBINS, hz, nothing)) === nothing || (pbg.gprev .= dyn.g)
        dyn.g .= g
        hz.ax .-= Float32(g[1] / L); hz.ay .-= Float32(g[2] / L); hz.az .-= Float32(g[3] / L)
    end
    if get(_MEANACC, hz, false)      # ADR-0008 P11 (opt-in): remove the net (mass-weighted mean) acceleration, so the particle set's centre of mass stays on the table frame (identity <g'> = 0 enforced)
        _zero_mean_accel!(hz)
    end
    _toc(be, :hz_frameforce, 0, _t)
    hz.acc_valid = true
    return nothing
end


# ── P14: dynamic frame ─────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────
mutable struct DynFrame
    source::Symbol            # :gathered | :l1
    xd::Vector{Float64}       # frame position relative to q_c (Float64, h^-1 Mpc)
    pd::Vector{Float64}       # frame canonical momentum p_f (physical units)
    g::Vector{Float64}        # external (frame) acceleration of the last force evaluation, physical (h^-1 Mpc units, as the table's g = -grad Phi_hat)
    xtab::Vector{Float64}     # the table's frame x_c(D) at the last evaluation, relative to q_c: the multipole EXPANSION CENTRE (Phi_ext, hole and shell are defined about it)
    gx::Vector{Float64}       # EXTRA frame acceleration (time-dependent frame boost, `set_frame_accel!`; added to g, so gas and DM feel -gx consistently); 0 = none
    DynFrame(source, xd, pd, g, xtab, gx = zeros(3)) = new(source, xd, pd, g, xtab, gx)
end
const _DYNFRAME = IdDict{Any,Any}()

"""
    set_dynamic_frame!(hz; source = :gathered)

Opt-in DYNAMIC frame (ADR-0008 P14).  The frame is one more KDK particle: it starts at the table frame `x_c(a0)`, `p_f(a0)` (which is the particles' mean position and momentum by construction of the ICs)
and is kicked with the *external force on the particle set*, instead of the table's d²x_c/dt² (`frame_force`).  Each force evaluation the frame acceleration is

* `source = :gathered` (default): the mass-weighted mean over all (= zone-N) particles of the gathered acceleration before any fictitious force (table l = 1 + zone-S net force + l ≥ 2 + hole + the
  mesh's own self-force residual).  Then <g′> = 0 and <p′> = 0 hold to roundoff, and the frame IS the centre of mass of the particle set;
* `source = :l1`: the table's own l = 1 field, g = −(a₁₁, a₁,₋₁, a₁₀)(D) (exactly the uniform external field the particles feel; the zone-S net force is ≈ 1e-7 of it and the mean of the l ≥ 2 tide over a
  set centred on the frame vanishes to first order).  Then <g′> is the mesh's self/shell residual (≈ 1e-3 |g_f|), not zero.

The window (box), the particle coordinates and the output follow the dynamic frame; the expansion centre of Φ_ext, the hole and the shell stays at the TABLE frame x_c(D) (the multipoles are defined
about it), so the particles sit at `x′ + (x_dyn − x_c,table)` from it.  This differs from `set_zero_mean_accel!` (post hoc): that one subtracts the same mean acceleration but keeps the window and the
momentum reference on the table frame, pinning the centre of mass to x_c(D) even if the modelled external force would move it; here the CoM follows the modelled force, the drift x_dyn − x_c(D) is a
result (`dynamic_frame_state`), and the particles are evaluated at their true offset from the expansion centre.  Mutually exclusive with `set_zero_mean_accel!` and with `:cells` mode.
"""
function set_dynamic_frame!(hz::HybridZoom; source::Symbol = :gathered, xd0 = nothing, pd0 = nothing)
    source in (:gathered, :l1) || error("set_dynamic_frame!: source must be :gathered or :l1")
    hz.mode === :frame || error("set_dynamic_frame!: needs mode = :frame")
    get(_MEANACC, hz, false) && error("set_dynamic_frame!: incompatible with set_zero_mean_accel!")
    hz.nstep == 0 || error("set_dynamic_frame!: call before the first step")
    # xd0 / pd0 (relative to q_c, physical): initial frame position and momentum, default the table's x_c(a0), p_f(a0).  For a RESTART from a run that used another frame, pass the particle set's mass-weighted
    # mean position / momentum (x_c + <x′>, p_f + <p′>): the window and the particle coordinates are re-expressed about it so that <x′> = <p′> = 0 holds from the first step (true positions unchanged).
    xt = copy(hz.xcq); pt = copy(hz.pf)
    x0 = xd0 === nothing ? xt : Float64.(collect(xd0)); p0 = pd0 === nothing ? pt : Float64.(collect(pd0))
    δx = x0 .- xt; δp = p0 .- pt
    if (any(!iszero, δx) || any(!iszero, δp)) && haskey(_PSTREAM, hz)      # ADR-0009 S7: the same arithmetic as deferred ops
        L = hz.L; ps = _PSTREAM[hz]
        push!(ps.pend, (:shift, (-Float32(δx[1] / L), -Float32(δx[2] / L), -Float32(δx[3] / L))))
        push!(ps.pend, (:vshift, (-Float32(δp[1] / L), -Float32(δp[2] / L), -Float32(δp[3] / L))))
        _ps_flush!(ps)
        hz.Wq .+= δx
    elseif any(!iszero, δx) || any(!iszero, δp)
        P = hz.parts; L = hz.L
        P.px .-= Float32(δx[1] / L); P.py .-= Float32(δx[2] / L); P.pz .-= Float32(δx[3] / L)
        P.vx .-= Float32(δp[1] / L); P.vy .-= Float32(δp[2] / L); P.vz .-= Float32(δp[3] / L)
        hz.Wq .+= δx
    end
    hz.xcq .= x0; hz.pf .= p0
    _DYNFRAME[hz] = DynFrame(source, copy(x0), copy(p0), zeros(3), xt)
    hz.acc_valid = false
    return hz
end

"""
    set_frame_accel!(hz, gx)

Time-dependent frame boost (minihalo-following frame, docs/zoomlpt/reports/collapse_convergence.md): add the EXTRA frame acceleration `gx` (physical, h^-1 Mpc units like `dyn.g`) to the dynamic frame's
acceleration.  The frame is kicked with g + gx (`_dyn_kick_drift!`, positions follow through the drift), and every particle gets the fictitious acceleration -gx/L through the same `-g` subtraction as the
l = 1 force (the gas gets -kf gx/L from `gaszoom_step!`), so DM, gas, the outer-stream offset and the table/hole/shell offsets (x_d - x_c,table) stay consistent.  Call between steps; a valid cached
acceleration is corrected in place (no re-evaluation), later evaluations include `gx` themselves.  `gx = 0` restores the constant frame.
"""
function set_frame_accel!(hz, gx)
    d = get(_DYNFRAME, hz, nothing); d === nothing && error("set_frame_accel!: needs a dynamic frame (set_dynamic_frame! / set_baryon_frame!)")
    g1 = Float64.(collect(gx)); Δ = g1 .- d.gx
    if hz.acc_valid && any(!iszero, Δ)
        L = hz.L; ps = get(_PSTREAM, hz, nothing)
        if ps === nothing
            hz.ax .-= Float32(Δ[1] / L); hz.ay .-= Float32(Δ[2] / L); hz.az .-= Float32(Δ[3] / L)
        else          # streamed particles: the cached acceleration lives in the pinned host store -- the same Float32 subtraction as a deferred op (applied before the next kick); without it the DM's K1 of the boosted step missed the boost (half the kick)
            push!(ps.pend, (:sub, (Float32(Δ[1] / L), Float32(Δ[2] / L), Float32(Δ[3] / L))))
        end
        d.g .+= Δ
    end
    d.gx .= g1
    return hz
end

"`(; xd, pd, xtab, drift, g)` of the dynamic frame (relative to q_c; `drift` = x_dyn − x_c,table), or `nothing`."
function dynamic_frame_state(hz::HybridZoom)
    d = get(_DYNFRAME, hz, nothing); d === nothing && return nothing
    return (; xd = copy(d.xd), pd = copy(d.pd), xtab = copy(d.xtab), drift = d.xd .- d.xtab, g = copy(d.g), gx = copy(d.gx))
end

# expansion centre relative to the window (box units): the table frame; for a dynamic frame the window follows the dynamic frame
_expansion_cb(hz) = (d = get(_DYNFRAME, hz, nothing); ntuple(c -> ((d === nothing ? hz.xcq[c] : d.xtab[c]) - hz.Wq[c]) / hz.L, 3))

"Frame KDK half step: kick with g(a) (`kf` = 1.5 Ωm ∫da/(a²E)), then drift with the half-step momentum (`df` = ∫da/(a³E)): p += kf g, x += df p."
function _dyn_kick_drift!(d::DynFrame, kf::Real, df::Real)
    d.pd .+= kf .* d.g
    d.xd .+= df .* d.pd
    return d
end

_dyn_external_accel!(hz, d::DynFrame, D) = (g = _dyn_external_accel0!(hz, d, D); iszero(d.gx) ? g : g .+ d.gx)
function _dyn_external_accel0!(hz, d::DynFrame, D)
    pbq = get(_PBINS, hz, nothing)
    (pbq !== nothing && pbq.active && d.source !== :l1) && return _pb_dyn_g_incore(hz, pbq)     # ADR-0009 S9: per-bin sums
    if d.source === :l1
        al = hz.spec.alm_at(D)
        return [-al[4], -al[2], -al[3]]                         # g = −∇(a₁,₋₁ y + a₁₀ z + a₁₁ x)
    end
    if overlap(:nowait) && hz isa HybridZoom   # ADR-0009 S1: cached Σm, the three dot products on the device, ONE read
        wsum = _mass_sum(hz)
        nb_ = _hz_bufs(hz)
        for (c, a) in enumerate((hz.ax, hz.ay, hz.az))
            _devreduce!(view(nb_.g3.dev, c:c), (u, v) -> Float64(u) * Float64(v), +, a, hz.mass)
        end
        issue!(nb_.g3)
        G, _ = fetch!(nb_.g3; site = :hz_dyn_g)
        return [hz.L * G[c] / wsum for c in 1:3]
    end
    _hwa!(:hz_dyn_wsum, hz.mass, 8); for _ in 1:3; _hwa!(:hz_dyn_mean, hz.mass, 8); end
    wsum = sum(Float64, hz.mass)
    return [hz.L * mapreduce((u, v) -> Float64(u) * Float64(v), +, a, hz.mass) / wsum for a in (hz.ax, hz.ay, hz.az)]      # Float64 products and sums (no Float32 temporary)
end

const _MEANACC = IdDict{Any,Bool}()
"Opt-in: enforce <g'> = 0 (mass-weighted mean particle acceleration, frame force included) at every force evaluation.  Used when the table's l = 1 field and its frame force are inconsistent at the % level (DeepDisp smooth-part accuracy)."
set_zero_mean_accel!(hz::HybridZoom, on::Bool = true) = (on && haskey(_DYNFRAME, hz) && error("set_zero_mean_accel!: incompatible with the dynamic frame"); _MEANACC[hz] = on; hz.acc_valid = false; hz)
function _zero_mean_accel!(hz::HybridZoom)
    overlap(:nowait) || return _zero_mean_accel!(hz.ax, hz.ay, hz.az, hz.mass)
    wsum = _mass_sum(hz); nb_ = _hz_bufs(hz)        # ADR-0009 S1: no read at all — the mean is subtracted on the device
    for (c, a) in enumerate((hz.ax, hz.ay, hz.az))
        _devreduce!(view(nb_.g3.dev, c:c), Float64, Base.add_sum, a .* hz.mass)
    end
    for (c, a) in enumerate((hz.ax, hz.ay, hz.az))
        _sub_mean_k!(hz.hier.be)(a, nb_.g3.dev, Int32(c), wsum; ndrange = length(a))
    end
    return nothing
end
@kernel function _sub_mean_k!(a, @Const(S), c::Int32, wsum::Float64)
    i = @index(Global)
    @inbounds a[i] -= Float32(S[c] / wsum)
end
function _zero_mean_accel!(ax, ay, az, mass)
    _hwa!(:hz_zm_wsum, mass, 8)
    wsum = sum(Float64, mass)
    for a in (ax, ay, az)
        _hwa!(:hz_zm_mean, mass, 8)
        mu = sum(Float64, a .* mass) / wsum
        a .-= Float32(mu)
    end
    return nothing
end

# ── ADR-0009 S1: per-HybridZoom device scalars + lagged reads ──────────────────────────────────────────────────────────
const _HZBUF = IdDict{Any,Any}()
function _hz_bufs(hz::HybridZoom)
    b = get(_HZBUF, hz, nothing)
    b === nothing || return b
    be = hz.hier.be
    b = (r2max = device_zeros(be, Float32, (1,)), rev2 = device_zeros(be, Float32, (1,)),
         bad = LaggedRead(be, Int32, 1), g3 = LaggedRead(be, Float64, 3))
    _HZBUF[hz] = b
    return b
end
const _MASSSUM = IdDict{Any,Any}()
"Σ m (Float64) of the particle masses, cached per HybridZoom (one read ever; `invalidate_mass_cache!` after editing `hz.mass`)."
function _mass_sum(hz::HybridZoom)
    c = get(_MASSSUM, hz, nothing)
    (c !== nothing && c[1] === hz.mass && c[2] == length(hz.mass)) && return c[3]
    _hwa!(:hz_mass_sum, hz.mass, 8)
    w = sum(Float64, hz.mass)
    _MASSSUM[hz] = (hz.mass, length(hz.mass), w)
    return w
end
"Drop the cached particle-mass sum (call after changing `hz.mass` in place)."
invalidate_mass_cache!(hz::HybridZoom) = (delete!(_MASSSUM, hz); hz)

"""
    hybrid_check!(hz) -> hz

Read the pending lagged edge check (`:nowait`): errors if the last force evaluation found particles/shell elements
within 2 cells of the box edge.  Called automatically at the next force evaluation and by the output readers.
"""
function hybrid_check!(hz::HybridZoom)
    _hz_check_bad!(hz); return hz
end
function _hz_check_bad!(hz)
    b = get(_HZBUF, hz, nothing)
    (b === nothing || !b.bad.pending) && return nothing
    h, a = fetch!(b.bad; site = :hz_bad_lagged)
    nb = Int(h[1])
    nb > 0 && error("HybridZoom: $nb particle/shell element(s) within 2 cells of the box edge at a = $a (enlarge the box; detected one force evaluation late, ADR-0009 S1 lagged check)")
    return nothing
end

"One KDK step to `a_next` (ZoomLPT's step!: half-kick to the geometric mid-point, drift, force, half-kick)."
# ── ADR-0009 S4 (opt-in, a PHYSICS change): per-tier power-of-two time bins ──────────────────────────────────────────
# A particle in bin b takes ONE KDK step per 2^b base steps: its first half kick at the start of the long step (with the
# acceleration there and the kick factor to a PREDICTED midpoint — base steps are adaptive, so the long step's end is
# predicted from the current base step: a_end ≈ a_s·(a_next/a)^(2^b)), its second half kick at the end (acceleration at the
# end, kick factor from the predicted midpoint to the true end: the total kick factor over the long step is exact).
# Between its kicks the momentum is constant, so drifting it every base step equals one drift over the long step — the
# positions every force evaluation sees stay current.  Bin 0 is the ordinary KDK.  Not the default: see ADR-0009 S4.
const _TIMEBINS = IdDict{Any,Any}()
@kernel function _pkick_bin_k!(vx, vy, vz, @Const(ax), @Const(ay), @Const(az), @Const(bin), f::NTuple{8,Float32})
    p = @index(Global)
    @inbounds begin
        dt = f[Int(bin[p]) + 1]
        if dt != 0.0f0
            vx[p] += ax[p] * dt; vy[p] += ay[p] * dt; vz[p] += az[p] * dt
        end
    end
end
"""
    set_time_bins!(hz, bins)  /  set_time_bins!(hz; tier, bmax = 2, tmin = 1)

Opt-in per-particle power-of-two time bins (0 … 7): `bins[i] = b` ⇒ particle i takes one KDK step per 2^b base steps.
The keyword form bins by tier: tier t ≥ tmin → min(t − tmin + 1, bmax), finer tiers bin 0.  `clear_time_bins!(hz)`
restores the global KDK.  Call between steps; positions of bin-b particles are synchronised (both kicks applied) when
`hz.nstep` (counted from this call) is a multiple of 2^b.
"""
function set_time_bins!(hz::HybridZoom, bins::AbstractVector{<:Integer})
    haskey(_PSTREAM, hz) && return _ps_set_time_bins!(hz, bins)
    length(bins) == length(hz.parts.px) || error("set_time_bins!: one bin per particle")
    all(b -> 0 <= b <= 7, bins) || error("set_time_bins!: bins are 0 … 7")
    bmax = maximum(bins; init = 0)
    _TIMEBINS[hz] = (bin = to_device(hz.hier.be, UInt8.(_slot_host(hz, collect(bins))), UInt8), bmax = Int(bmax), n0 = hz.nstep,
                     amid = zeros(Float64, 8), astart = zeros(Float64, 8), counts = [count(==(b), bins) for b in 0:7])
    return _TIMEBINS[hz]
end
set_time_bins!(hz::HybridZoom; tier::AbstractVector{<:Integer}, bmax::Int = 2, tmin::Int = 1) =
    set_time_bins!(hz, [t >= tmin ? min(t - tmin + 1, bmax) : 0 for t in tier])
clear_time_bins!(hz::HybridZoom) = (delete!(_TIMEBINS, hz); nothing)

function _binned_factors!(hz, tb, which::Symbol, a, a_next, am)
    k = 1.5 * hz.spec.Ωm; sp = hz.spec; n = hz.nstep - tb.n0          # base steps completed before this one
    f = zeros(Float32, 8)
    for b in 0:tb.bmax
        P = 1 << b
        if which === :K1 && n % P == 0                                  # start of a long step of bin b
            aend = b == 0 ? a_next : a * (a_next / a)^P
            amid = b == 0 ? am : sqrt(a * aend)
            tb.amid[b+1] = amid; tb.astart[b+1] = a
            f[b+1] = Float32(k * sp.kick_factor(a, amid))
        elseif which === :K2 && (n + 1) % P == 0                       # end of a long step of bin b
            f[b+1] = Float32(k * sp.kick_factor(b == 0 ? am : tb.amid[b+1], a_next))
        end
    end
    return ntuple(i -> f[i], 8)
end
function _binned_kick!(hz, tb, which::Symbol, a, a_next, am)
    ft = _binned_factors!(hz, tb, which, a, a_next, am)
    P_ = hz.parts
    for r in ptile_ranges(length(P_.px))
        _pkick_bin_k!(hz.hier.be)(view(P_.vx, r), view(P_.vy, r), view(P_.vz, r), view(hz.ax, r), view(hz.ay, r),
                                  view(hz.az, r), view(tb.bin, r), ft; ndrange = length(r))
    end
    return nothing
end

function hybrid_step!(hz::HybridZoom, a_next::Real)
    ps = get(_PSTREAM, hz, nothing)
    ps === nothing || return _hz_step_streamed!(hz, a_next, ps)        # ADR-0009 S7
    a = hz.a; sp = hz.spec
    a_next > a || error("hybrid_step!: a_next must exceed a")
    hz.acc_valid || hybrid_compute_accel!(hz, a)
    be = hz.hier.be
    pb = get(_PBINS, hz, nothing)
    pb === nothing || (pb.dl = log(a_next / a); _pb_rebin_maybe!(hz, pb, a, a_next))         # ADR-0009 S9: bins change only at a global synchronisation (criterion on the hierarchy of the last evaluation)
    if hz.policy !== nothing && hz.nstep % hz.regrid_every == 0
        _t = _tic(be)
        _do_regrid!(hz, get(_TIERREF, hz, nothing))
        _toc(be, :hz_regrid, 0, _t)
    end
    pb === nothing || pb.active && _pb_account!(hz, pb, hz.nstep - pb.n0)
    hz.nstep += 1
    am = sqrt(a * a_next); k = 1.5 * sp.Ωm
    dyn = get(_DYNFRAME, hz, nothing)
    kf1 = k * sp.kick_factor(a, am); df = sp.drift_factor(a, a_next)
    _t = _tic(be)
    tb = (pb !== nothing && !pb.active) ? nothing : get(_TIMEBINS, hz, nothing)
    if tb === nothing
        particles_kick!(hz.hier, hz.parts, hz.ax, hz.ay, hz.az, kf1)
    else
        hz.nstep -= 1; _binned_kick!(hz, tb, :K1, a, a_next, am); hz.nstep += 1
    end
    dyn === nothing || _dyn_kick_drift!(dyn, kf1, df)             # the frame is a KDK particle: half kick with g(a), drift with the half-step momentum
    _toc(be, :hz_kick, 0, _t); _t = _tic(be)
    particles_drift!(hz.hier, hz.parts, df)
    _toc(be, :hz_drift, 0, _t)
    hybrid_compute_accel!(hz, a_next)
    kf2 = k * sp.kick_factor(am, a_next)
    _t = _tic(be)
    if tb === nothing
        particles_kick!(hz.hier, hz.parts, hz.ax, hz.ay, hz.az, kf2)
    else
        hz.nstep -= 1; _binned_kick!(hz, tb, :K2, a, a_next, am); hz.nstep += 1
    end
    dyn === nothing || (dyn.pd .+= kf2 .* dyn.g)                  # second half kick with g(a_next) (set by the force evaluation just made)
    _toc(be, :hz_kick, 0, _t)
    hz.a = a_next
    pb === nothing || haskey(_PSTREAM, hz) || _pb_after_step!(hz, pb)
    _t = _tic(be)
    HYBRIDMOVIE[] === nothing || _hybrid_movie_hook!(hz)
    _toc(be, :hz_movie, 0, _t)         # opt-in zoom movie (zoommovie_writer.jl): one Ref test when off
    return hz
end

function hybrid_run!(hz::HybridZoom, a_list; callback = nothing)
    for (i, an) in enumerate(a_list)
        an <= hz.a && continue
        hybrid_step!(hz, an)
        callback === nothing || callback(hz, i)
    end
    _hz_check_bad!(hz)
    return hz
end

_hz_vel_host(hz::HybridZoom) = haskey(_PSTREAM, hz) ? _ps_vel_host(hz) :
    (Float64.(_orig_host(hz, hz.parts.vx)), Float64.(_orig_host(hz, hz.parts.vy)), Float64.(_orig_host(hz, hz.parts.vz)))
"Domain-fraction positions (Float64, 3-tuple): px (+ cx when the drift is compensated)."
function _upos(hz::HybridZoom)
    _hz_check_bad!(hz)
    haskey(_PSTREAM, hz) && return _ps_upos(hz)
    P = hz.parts; oh(a) = Float64.(_orig_host(hz, a))
    u = (oh(P.px), oh(P.py), oh(P.pz))
    hasproperty(P, :cx) && (u = (u[1] .+ oh(P.cx), u[2] .+ oh(P.cy), u[3] .+ oh(P.cz)))
    return u
end

"""
    hybrid_positions_rel(hz; to = :frame) -> 3×n Float64

Positions at the last force-evaluation scale factor WITHOUT any absolute number: `to = :frame` relative to the current frame centre x_c(a); `:frame0` relative to x_c(a_start)
(the frame of the `x_rel` IC); `:target` relative to q_c.  Exact to the Float32 box resolution (≈6e-8 of the domain edge), independent of the depth of the universe.
"""
function hybrid_positions_rel(hz::HybridZoom; to::Symbol = :frame)
    u = _upos(hz)
    off = to === :frame ? hz.Wq .- hz.xcq : to === :frame0 ? hz.Wq .- hz.x0q : to === :target ? hz.Wq : error("to must be :frame, :frame0 or :target")
    return [u[c][j] * hz.L + off[c] for c in 1:3, j in eachindex(u[1])]
end
"World positions (3×n Float64, q_c + relative: exact only to ~level 35) at the last force-evaluation scale factor."
function hybrid_positions(hz::HybridZoom)
    u = _upos(hz)
    return [u[c][j] * hz.L + hz.W[c] for c in 1:3, j in eachindex(u[1])]
end
"Canonical momenta p − p_f (the peculiar part; `:frame` mode) or p (`:cells`), 3×n Float64 — no absolute number."
function hybrid_momenta_rel(hz::HybridZoom)
    v = _hz_vel_host(hz)
    return [v[c][j] * hz.L for c in 1:3, j in eachindex(v[1])]
end
"World canonical momenta p = a²dx/dt (3×n Float64)."
function hybrid_momenta(hz::HybridZoom)
    v = _hz_vel_host(hz)
    return [v[c][j] * hz.L + (hz.mode === :frame ? hz.pf[c] : 0.0) for c in 1:3, j in eachindex(v[1])]
end
