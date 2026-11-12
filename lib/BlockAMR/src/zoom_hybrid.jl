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
end

"""
    HybridZoom(hier, spec, iso; x, p, V, a0, mode = :frame, gradient = :native, amr_levels = 0, mg = (;))

DM-only hybrid zoom state.  `x`, `p` (3×n Float64, WORLD coordinates / canonical momentum p = a²dx/dt, H0 = 1),
`V` (n, (h⁻¹Mpc)³ volumes) at scale factor `a0`.  `hier` is a (gas-free) `AMRHierarchy` with `box = 1`,
`nbase = (N,N,N)` and level 0 built; the box edge is `spec.L`.
"""
function HybridZoom(hier::AMRHierarchy, spec::ZoomSpec, iso::IsolatedTopgrid; x, p, V, a0,
                    mode::Symbol = :frame, gradient::Symbol = :native, amr_levels::Int = 0, mg::NamedTuple = (;),
                    phase = (0.0, 0.0, 0.0), policy = nothing, regrid_every::Int = 4, ldm::Int = amr_levels, fine_idx = nothing)
    mode in (:frame, :cells) || error("mode must be :frame or :cells")
    gradient in (:native, :fd4) || error("gradient must be :native or :fd4")
    N = hier.nbase[1]; L = spec.L; be = hier.be
    n = size(x, 2)
    z = () -> device_zeros(be, Float32, (N^3,))
    hz = HybridZoom(hier, nothing, to_device(be, Float32.(V ./ L^3), Float32), spec, iso, N, L, mode, gradient,
                    z(), z(), z(), z(), z(), z(), z(),
                    device_zeros(be, Float32, (n,)), device_zeros(be, Float32, (n,)), device_zeros(be, Float32, (n,)),
                    device_zeros(be, Int32, (1,)), Float64(a0), zeros(3), zeros(3), zeros(3), 0.0, false, false,
                    true, true, true, amr_levels, collect(Float64.(phase)), mg, NTuple{4,Float64}[], NTuple{4,Float64}[], policy, regrid_every, 0, fine_idx, ldm)
    D, xc, pf, gf, dq = spec.frame_state(a0)
    W = _window(hz, xc)
    u = [(x[c, j] - W[c]) / L for c in 1:3, j in 1:n]
    v = [(p[c, j] - (mode === :frame ? pf[c] : 0.0)) / L for c in 1:3, j in 1:n]
    dev(a) = to_device(be, Float32.(a), Float32)
    parts = (px = dev(u[1, :]), py = dev(u[2, :]), pz = dev(u[3, :]), vx = dev(v[1, :]), vy = dev(v[2, :]), vz = dev(v[3, :]))
    hz.W .= W; hz.pf .= pf; hz.xc .= xc; hz.D = D; hz.started = true
    return HybridZoom(hier, parts, hz.mass, spec, iso, N, L, mode, gradient, hz.rho, hz.rhos, hz.rhoext, hz.φ, hz.g1, hz.g2, hz.g3,
                      hz.ax, hz.ay, hz.az, hz.bad, hz.a, hz.W, hz.pf, hz.xc, hz.D, false, true, true, true, true,
                      amr_levels, hz.phase, mg, NTuple{4,Float64}[], NTuple{4,Float64}[], policy, regrid_every, 0, fine_idx, ldm)
end

"Box corner W(a) in world coordinates for expansion centre `xc`."
function _window(hz::HybridZoom, xc)
    h = hz.L / hz.N
    if hz.mode === :frame
        return collect(xc) .- hz.L / 2
    else
        On = round.(collect(xc) ./ h .- (hz.N - 1) / 2) .* h       # world position of node 0 (parent lattice)
        return On .- h / 2 .+ hz.phase .* h                                          # cell i centre = On + i h
    end
end

"""
    hybrid_compute_accel!(hz, a)

One force evaluation at scale factor `a`: frame update, topgrid source, isolated solve, Φ_hole + Φ_ext,
(optional) level solves, gather.  Fills `hz.ax/ay/az` with the code acceleration (incl. the fictitious force in
`:frame` mode).
"""
function hybrid_compute_accel!(hz::HybridZoom, a::Real)
    sp = hz.spec; N = hz.N; L = hz.L; parts = hz.parts; hier = hz.hier
    D, xc, pf, gf, dq = sp.frame_state(a)
    Wn = _window(hz, xc)
    if hz.mode === :cells && any(Wn .!= hz.W)
        sh = (hz.W .- Wn) ./ L
        shift_particles!(parts, sh)
    end
    hz.W .= Wn; hz.pf .= pf; hz.xc .= xc; hz.D = D
    push!(hz.Wlog, (Float64(a), Wn[1], Wn[2], Wn[3])); push!(hz.xclog, (Float64(a), xc[1], xc[2], xc[3]))
    cb = ((xc[1] - Wn[1]) / L, (xc[2] - Wn[2]) / L, (xc[3] - Wn[3]) / L)
    # largest particle radius about the expansion centre (+4 cells): the Φ_ext evaluation ball
    pxx = parts.px; Rmax = sqrt(Float64(maximum((pxx .- Float32(cb[1])) .^ 2 .+ (parts.py .- Float32(cb[2])) .^ 2 .+
                                                   (parts.pz .- Float32(cb[3])) .^ 2)))
    Rev = Rmax + 4 / N
    fill!(hz.bad, Int32(0))
    deposit_topgrid!(hz.rho, parts, hz.mass, N, hz.bad)
    if sp.shell !== nothing && hz.use_shell
        off = (dq[1] + cb[1] * L, dq[2] + cb[2] * L, dq[3] + cb[3] * L)
        deposit_shell!(hz.rhos, sp.shell, D, off, L, N, hz.bad)
    else
        fill!(hz.rhos, 0.0f0)
    end
    nb = Int(Array(hz.bad)[1])
    nb > 0 && error("HybridZoom: $nb particle/shell element(s) within 2 cells of the box edge at a = $a (enlarge the box)")
    hz.rhoext .= hz.rho .+ hz.rhos
    isolated_solve!(hz.iso, hz.φ, hz.rhoext)
    hz.use_hole && add_hole_potential!(hz.φ, N, sp.hole, cb)
    if hz.use_ext
        set_external_coefficients!(sp.ext, sp.alm_at(D))
        add_external_potential!(hz.φ, N, sp.ext, cb, Rev)
    end
    phi_from_global!(hier, hz.φ)
    amr = hz.amr_levels > 0 && length(hier.levels) > 1
    if amr
        hz.rhoext .= hz.rhos
        hz.use_hole && add_hole_density!(hz.rhoext, N, sp.hole, cb)
        for l in 1:min(hz.amr_levels, length(hier.levels) - 1)
            isempty(hier.levels[l+1].live) && continue
            refresh_phi_ghosts!(hier, l)
            if l <= hz.ldm
                deposit_particles_level!(hier, l, parts; mass_code = hz.mass)
            else
                dm_from_parent!(hier, l)
            end
            solve_gravity_level_mg!(hier, l; source_coef = 1.0, rho_mean = 0.0, use_dm = true, rho_ext = hz.rhoext,
                                    init = :parent, hz.mg...)
        end
    end
    if hz.gradient === :fd4
        gather_topgrid_fd4!(hz.ax, hz.ay, hz.az, parts, hz.φ, N, hz.g1, hz.g2, hz.g3)
    else
        gather_accel_particles!(hier, parts, hz.ax, hz.ay, hz.az; lmax_dm = amr ? hz.amr_levels : 0)
    end
    if hz.mode === :frame
        hz.ax .+= Float32(gf[1] / L); hz.ay .+= Float32(gf[2] / L); hz.az .+= Float32(gf[3] / L)
    end
    hz.acc_valid = true
    return nothing
end

"One KDK step to `a_next` (ZoomLPT's step!: half-kick to the geometric mid-point, drift, force, half-kick)."
function hybrid_step!(hz::HybridZoom, a_next::Real)
    a = hz.a; sp = hz.spec
    a_next > a || error("hybrid_step!: a_next must exceed a")
    hz.acc_valid || hybrid_compute_accel!(hz, a)
    if hz.policy !== nothing && hz.nstep % hz.regrid_every == 0
        if hz.fine_idx === nothing
            regrid!(hz.hier, hz.policy; parts = hz.parts, mass_code = hz.mass)
        else
            ix = hz.fine_idx; pt = hz.parts
            fp = (px = pt.px[ix], py = pt.py[ix], pz = pt.pz[ix], vx = pt.vx[ix], vy = pt.vy[ix], vz = pt.vz[ix])
            regrid!(hz.hier, hz.policy; parts = fp, mass_code = hz.mass[ix])
        end
    end
    hz.nstep += 1
    am = sqrt(a * a_next); k = 1.5 * sp.Ωm
    particles_kick!(hz.hier, hz.parts, hz.ax, hz.ay, hz.az, k * sp.kick_factor(a, am))
    particles_drift!(hz.hier, hz.parts, sp.drift_factor(a, a_next))
    hybrid_compute_accel!(hz, a_next)
    particles_kick!(hz.hier, hz.parts, hz.ax, hz.ay, hz.az, k * sp.kick_factor(am, a_next))
    hz.a = a_next
    return hz
end

function hybrid_run!(hz::HybridZoom, a_list; callback = nothing)
    for (i, an) in enumerate(a_list)
        an <= hz.a && continue
        hybrid_step!(hz, an)
        callback === nothing || callback(hz, i)
    end
    return hz
end

"World positions (3×n Float64) at the last force-evaluation scale factor."
function hybrid_positions(hz::HybridZoom)
    u = (Float64.(to_host(hz.parts.px)), Float64.(to_host(hz.parts.py)), Float64.(to_host(hz.parts.pz)))
    return [u[c][j] * hz.L + hz.W[c] for c in 1:3, j in eachindex(u[1])]
end
"World canonical momenta p = a²dx/dt (3×n Float64)."
function hybrid_momenta(hz::HybridZoom)
    v = (Float64.(to_host(hz.parts.vx)), Float64.(to_host(hz.parts.vy)), Float64.(to_host(hz.parts.vz)))
    return [v[c][j] * hz.L + (hz.mode === :frame ? hz.pf[c] : 0.0) for c in 1:3, j in eachindex(v[1])]
end
