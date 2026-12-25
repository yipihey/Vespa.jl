# zoom_gas.jl — two-fluid (CDM particles + baryon gas) hybrid-zoom driver on the BlockAMR hierarchy (ADR-0008 P7c).  OPT-IN:
# nothing here is called by any existing BlockAMR path (the only hooks are the `:gasbc` ghost overwrite in `fill_ghosts!`
# and the `_GASHOOK` lookup in `hybrid_compute_accel!`; both are inert unless this file's setters are called).
#
# 1. RADIATION-AWARE GAS COSMOLOGY.  The gas runs in RAMSES super-comoving variables, in which the hydro is PLAIN for ANY
#    expansion history: with dτ = dt/a² (t in 1/H0), x comoving, ṽ = dx/dτ = a²dx/dt = a v_pec (so v_pec = 100 L ṽ / a km/s
#    for x in box units of L Mpc/h), ρ̃ = a³ρ/ρ̄_m0 (a-independent for undisturbed matter) and a specific internal energy
#    ẽ = a² e (T ∝ a⁻² adiabatically at constant ẽ), the equations are  ∂ρ̃/∂τ + ∇·(ρ̃ṽ) = 0,  ∂(ρ̃ṽ)/∂τ + ∇·(ρ̃ṽṽ + P̃) = −ρ̃∇φ̃,
#    ∇²φ̃ = 1.5 Ω_m,clust a (ρ̃/ρ̄ − 1)  (Martel & Shapiro 1998; RAMSES).  Hubble drag, adiabatic cooling and the mean-field
#    (ä) terms are absorbed by the transformation; radiation and Λ enter ONLY through the map da/dτ = a³E(a), the per-a unit
#    scalings and Ω_m,clust = Ω_c + Ω_b (photons and massive-ν smooth: they set E(a) and nothing else).  `GasCosmo` therefore
#    takes the CLASS-based E(a) of ZoomLPT's `lincosmo.jl` (as a closure; BlockAMR does not depend on ZoomLPT) together with its kick and
#    drift factors.  The unit scalings are RAMSES' (cosmo_units): sd = Ω_m ρcrit h² / a³, sl = a L Mpc/h, st = a²/H0.
# 2. COMPTON DRAG toward a TARGET velocity with pmf-glm's exact constant-force update (`drag_snapshot!`/`drag_exponential!`, gravity.jl).
# 3. CHEMISTRY: ChemistryKernels' recombination network + the implicit CMB-Compton term through `chem_level!` (unchanged), plus a 0-D
#    "outside" track with the SAME operator for the boundary state.
# 4. GAS BOUNDARIES of the isolated domain (level 0 faces): upstream faces take the OUTSIDE baryon state (uniform ρ, the
#    frame-relative streaming velocity, T and x_e of the unperturbed universe), downstream faces zero-gradient outflow.
# 5. GRAVITY.  Inside the domain both species are live: CDM particles carry the fraction f_c = Ω_c/Ω_m of the matter, the gas f_b.  The
#    outside table (Φ_ext, taper hole W(r), zone-S shell) is a TOTAL-matter field.  To avoid double counting, in the topgrid source
#    the gas is weighted by the SAME taper W(r) as the hole/shell (W = 1 in the N-body zone, 0 outside the taper band) and the shell
#    weights are multiplied by f_c by the caller; baryons beyond the taper band are represented only by the table (as total matter,
#    baryons following the CDM there, valid for scales ≫ Jeans/streaming, ~tenths of a percent difference at z_start).  Refined levels
#    (inside W = 1) take the gas D pool + CDM deposit natively and ρ_ext = f_c·shell − W.
# Hydro time is the drift factor Δτ = ∫da/(a³E); the particle KDK is unchanged (kick = 1.5 Ω_m ∫da/(a²E)).

import ChemistryKernels

const _GASHOOK = IdDict{Any,Any}()

# ── cosmology ────────────────────────────────────────────────────────────────────────────────────────────────────────
"""
    GasCosmo(; E, drift, kick, Ωb, Ωc, h, box, YHe = 0.245, Tcmb0 = 2.7255, Om_chem, OL_chem)

Radiation-aware background for the gas.  `E(a)` = H/H0; `drift(a1,a2) = ∫da/(a³E)`, `kick(a1,a2) = ∫da/(a²E)` (the SAME E,
e.g. ZoomLPT's `lin_E(bg, a)` / `drift_factor` / `kick_factor`); `Ωb, Ωc` density parameters; `h = H0/100`; `box` [Mpc/h].
`Om_chem, OL_chem` are the (Om, OL) handed to ChemistryKernels, whose internal H(z) is `hubble_z_of` with Ω_r = 4.15e-5/h² and
curvature closing the budget; choose them so that it reproduces E(a) (see `match_chem_cosmology`).
"""
Base.@kwdef struct GasCosmo{F1,F2,F3}
    E::F1
    drift::F2
    kick::F3
    Ωb::Float64
    Ωc::Float64
    h::Float64
    box::Float64
    YHe::Float64 = 0.245
    Tcmb0::Float64 = 2.7255
    Om_chem::Float64 = Ωb + Ωc
    OL_chem::Float64 = 1 - (Ωb + Ωc)
end

const _G_MPC = 3.0856775807e24       # cm
const _G_RHOC = 1.87847e-29          # g/cm³ per h² (ρcrit0 / h²)
const _G_ARAD = 7.5657e-15
const _G_SIGT = 6.6524e-25
const _G_CL = 2.99792458e10

gas_Ωm(gc::GasCosmo) = gc.Ωb + gc.Ωc
gas_fh(gc::GasCosmo) = 1 - gc.YHe
gas_H0_s(gc::GasCosmo) = 100 * gc.h * 1.0e5 / _G_MPC
"Physical Hubble rate [1/s] from the radiation-aware E(a)."
gas_hubble_s(gc::GasCosmo, a) = gas_H0_s(gc) * gc.E(a)
"da/dτ = a³E(a) in super-conformal time (H0 = 1)."
gas_dadtau(gc::GasCosmo, a) = a^3 * gc.E(a)

"RAMSES super-comoving unit scalings at `a`: (d [g/cc], l [cm], t [s], v [cm/s], T2 = (l/t)² mH/kB)."
function gas_units(gc::GasCosmo, a)
    sd = gas_Ωm(gc) * _G_RHOC * gc.h^2 / a^3
    st = a^2 / gas_H0_s(gc)
    sl = a * gc.box * _G_MPC / gc.h
    sv = sl / st
    (d = sd, l = sl, t = st, v = sv, T2 = ChemistryKernels.MH / ChemistryKernels.KBOLTZ * sv^2)
end

"code (box-normalised, super-comoving) velocity ṽ of a frame-relative PROPER peculiar velocity `v_kms` [km/s] at `a`: ṽ = a v/(100 L)."
gas_code_velocity(gc::GasCosmo, a, v_kms) = ntuple(i -> a * v_kms[i] / (100 * gc.box), 3)
"inverse of [`gas_code_velocity`](@ref): km/s."
gas_kms(gc::GasCosmo, a, vc) = ntuple(i -> 100 * gc.box * vc[i] / a, 3)

"Compton drag rate Γ(a, x_e) [1/s] = (4/3) a_R T_cmb⁴ x_e f_H σ_T/(c m_H) (identical to `MultiCode.compton_drag_over_H`·H and pmf-glm `_compton_drag_rate_s`)."
function gas_drag_rate(gc::GasCosmo, a, xe)
    T = gc.Tcmb0 / a
    (4 / 3) * _G_ARAD * T^4 * xe * gas_fh(gc) * _G_SIGT / (_G_CL * ChemistryKernels.MH)
end
"Γ/H at `a`."
gas_drag_over_H(gc::GasCosmo, a, xe) = gas_drag_rate(gc, a, xe) / gas_hubble_s(gc, a)

"Specific internal energy [erg/g] of gas at `T` with H ionisation `xe` (He neutral) — the inverse of ChemistryKernels.gas_temperature at γ = 5/3."
function gas_e_of_T(gc::GasCosmo, T, xe; γ = 5 / 3)
    fh = gas_fh(gc)
    ntot_over_rho = (fh * (1 + xe) + (1 - fh) / 4) / ChemistryKernels.MH
    return ChemistryKernels.KBOLTZ * T * ntot_over_rho / (γ - 1)
end
"Temperature [K] of the specific energy `e` [erg/g] (He neutral)."
function gas_T_of_e(gc::GasCosmo, e, xe; γ = 5 / 3)
    fh = gas_fh(gc)
    ntot_over_rho = (fh * (1 + xe) + (1 - fh) / 4) / ChemistryKernels.MH
    return (γ - 1) * e / (ChemistryKernels.KBOLTZ * ntot_over_rho)
end

"""
    match_chem_cosmology(E, h, zs) -> (Om, OL)

(Om, OL) such that ChemistryKernels' `hubble_z_of` (Ω_r = 4.15e-5/h², Ω_k closing) matches `E(a)` in a least-squares sense on the redshifts `zs`
(the chemistry takes only (Om, OL), not a table).  Returns the pair and prints nothing.
"""
function match_chem_cosmology(E, h, zs)
    Or = ChemistryKernels._OR_FAC / h^2
    # H²/H0² = Or z⁴ + Om z³ + (1-Om-OL-Or) z² + OL, with zp = 1+z: linear in (Om, OL)
    rows = Float64[]; rhs = Float64[]
    A = zeros(0, 2)
    for z in zs
        zp = 1 + z
        A = vcat(A, [(zp^3 - zp^2) (1 - zp^2)] ./ E(1 / zp)^2)
        push!(rhs, (E(1 / zp)^2 - Or * zp^4 + Or * zp^2 - zp^2) / E(1 / zp)^2)
    end
    x = A \ rhs
    return (Om = x[1], OL = x[2])
end

# ── boundary conditions ──────────────────────────────────────────────────────────────────────────────────────────────
@kernel function _gasbc_k!(D, S1, S2, S3, Tau, Ge, sp1, sp2, sp3,
                           @Const(live_d), @Const(gi0), @Const(Dsc), @Const(Ssc), @Const(Esc), @Const(Gsc),
                           @Const(bcv), @Const(bcsp), @Const(bcf),
                           N1::Int32, N2::Int32, N3::Int32, B::Int32, ng::Int32, nd::Int32, stride::Int32, usehd::Bool)
    t = @index(Global)
    t0 = Int32(t) - Int32(1)
    nd3 = nd * nd * nd
    bi = t0 ÷ nd3; c = t0 % nd3
    @inbounds begin
        i = c % nd; j = (c ÷ nd) % nd; k = c ÷ (nd * nd)
        slot = live_d[bi + Int32(1)]
        gx = gi0[3 * (slot - Int32(1)) + Int32(1)] + i - ng
        gy = gi0[3 * (slot - Int32(1)) + Int32(2)] + j - ng
        gz = gi0[3 * (slot - Int32(1)) + Int32(3)] + k - ng
        lox = gx < Int32(0); hix = gx >= N1
        loy = gy < Int32(0); hiy = gy >= N2
        loz = gz < Int32(0); hiz = gz >= N3
        if lox | hix | loy | hiy | loz | hiz
            base = (slot - Int32(1)) * stride
            idx = base + _lidx(i, j, k, nd)
            inflow = (lox & (bcf[1] != Int32(0))) | (hix & (bcf[2] != Int32(0))) |
                     (loy & (bcf[3] != Int32(0))) | (hiy & (bcf[4] != Int32(0))) |
                     (loz & (bcf[5] != Int32(0))) | (hiz & (bcf[6] != Int32(0)))
            if inflow
                ρ = bcv[1]; vx = bcv[2]; vy = bcv[3]; vz = bcv[4]; e = bcv[5]
                D[idx]   = _narrow(eltype(D),  ρ / Dsc[slot])
                S1[idx]  = _narrow(eltype(S1), ρ * vx / Ssc[slot])
                S2[idx]  = _narrow(eltype(S2), ρ * vy / Ssc[slot])
                S3[idx]  = _narrow(eltype(S3), ρ * vz / Ssc[slot])
                Ge[idx]  = _narrow(eltype(Ge), ρ * e / Gsc[slot])
                Tau[idx] = _narrow(eltype(Tau), ρ * (e + 0.5f0 * (vx*vx + vy*vy + vz*vz)) / Esc[slot])
                sp1[idx] = bcsp[1]; sp2[idx] = bcsp[2]; usehd && (sp3[idx] = bcsp[3])
            else
                is = (lox | hix) ? (lox ? ng : ng + B - Int32(1)) : i
                js = (loy | hiy) ? (loy ? ng : ng + B - Int32(1)) : j
                ks = (loz | hiz) ? (loz ? ng : ng + B - Int32(1)) : k
                src = base + _lidx(is, js, ks, nd)
                D[idx] = D[src]; S1[idx] = S1[src]; S2[idx] = S2[src]; S3[idx] = S3[src]
                Tau[idx] = Tau[src]; Ge[idx] = Ge[src]; sp1[idx] = sp1[src]; sp2[idx] = sp2[src]; usehd && (sp3[idx] = sp3[src])
            end
        end
    end
end

"""
    set_gas_bc!(hier; rho, v, e, sp, inflow = nothing)

Install / update the isolated-domain gas boundary on level 0's 6 faces.  `rho` (code density), `v` (code velocity 3-tuple, frame-relative),
`e` (code specific internal energy) and `sp = (code_HII, code_H2)` (UInt16 log₂ species codes) are the OUTSIDE baryon state.  `inflow`
= 6 Bools (lo-x, hi-x, lo-y, hi-y, lo-z, hi-z) selecting the faces that impose that state; default: face-normal component of `v` pointing INTO the
domain (|v_n| > 0).  All other faces are zero-gradient outflow.  Ghost cells outside several faces take the inflow state if ANY of their out-of-domain
faces is an inflow face.  Takes effect through `fill_ghosts!` (level 0).  Remove with [`clear_gas_bc!`](@ref).
"""
function set_gas_bc!(hier::AMRHierarchy; rho, v, e, sp, inflow = nothing)
    lev = hier.levels[1]
    fl = inflow === nothing ? Bool[v[1] > 0, v[1] < 0, v[2] > 0, v[2] < 0, v[3] > 0, v[3] < 0] : collect(Bool, inflow)
    lev.tabs[:gasbc] = (v = to_device(lev.be, Float32[rho, v[1], v[2], v[3], e], Float32),
                        sp = to_device(lev.be, UInt16[sp...], UInt16), nsp = length(sp),
                        f = to_device(lev.be, Int32.(fl), Int32), flags = fl)
    return nothing
end
clear_gas_bc!(hier::AMRHierarchy) = (delete!(hier.levels[1].tabs, :gasbc); nothing)

function apply_gas_bc!(lev::Level, buf::Symbol)
    bc = lev.tabs[:gasbc]
    isempty(lev.live) && return nothing
    haskey(lev.tabs, :gi0) || sync_block_geometry!(lev)
    f = buf === :R ? gasfields(lev) : gasfields_o(lev)
    sp = buf === :R ? lev.sp : lev.spo
    n = length(lev.live) * lev.nd^3
    N = lev.P            # level-0 period = nbase
    usehd = lev.nsp >= 3 && bc.nsp >= 3
    _gasbc_k!(lev.be)(f[1], f[2], f[3], f[4], f[5], f[6], sp[1], sp[2], usehd ? sp[3] : sp[1], lev.live_d, _tabi(lev, :gi0),
                      lev.Dsc, lev.Ssc, lev.Esc, lev.Gsc, bc.v, bc.sp, bc.f,
                      Int32(N[1]), Int32(N[2]), Int32(N[3]), Int32(lev.B), Int32(lev.ng), Int32(lev.nd), Int32(lev.stride), usehd; ndrange = n)
    return nothing
end


# ── outer buffer: relax the gas beyond the particle zone to the UNPERTURBED outside state ────────────────────────────────────────────────────────
# Beyond R_T the CDM is represented only by the table/shell (LPT), so a gas that is NOT advected with that displacement field feels an unbalanced frame force
# (measured: 0.5 km/s per step at z = 200 outside R_T, 0.01 km/s inside).  The gas there is therefore held at the outside state (uniform ρ, stream velocity, T, x_e);
# the interior r < r_reset keeps the full physics.  Level 0 only (refined levels live inside the particle zone).
@kernel function _gasreset_k!(D, S1, S2, S3, Tau, Ge, sp1, sp2, sp3,
                              @Const(live_d), @Const(gi0), @Const(Dsc), @Const(Ssc), @Const(Esc), @Const(Gsc), @Const(bcv), @Const(bcsp),
                              N1::Int32, N2::Int32, N3::Int32, B::Int32, ng::Int32, nd::Int32, stride::Int32, r2max::Float32, usehd::Bool)
    t = @index(Global)
    t0 = Int32(t) - Int32(1)
    nd3 = nd * nd * nd
    bi = t0 ÷ nd3; c = t0 % nd3
    @inbounds begin
        i = c % nd; j = (c ÷ nd) % nd; k = c ÷ (nd * nd)
        slot = live_d[bi + Int32(1)]
        gx = gi0[3 * (slot - Int32(1)) + Int32(1)] + i - ng
        gy = gi0[3 * (slot - Int32(1)) + Int32(2)] + j - ng
        gz = gi0[3 * (slot - Int32(1)) + Int32(3)] + k - ng
        fx = (Float32(gx) + 0.5f0) / Float32(N1) - 0.5f0
        fy = (Float32(gy) + 0.5f0) / Float32(N2) - 0.5f0
        fz = (Float32(gz) + 0.5f0) / Float32(N3) - 0.5f0
        if fx * fx + fy * fy + fz * fz > r2max
            idx = (slot - Int32(1)) * stride + _lidx(i, j, k, nd)
            ρ = bcv[1]; vx = bcv[2]; vy = bcv[3]; vz = bcv[4]; e = bcv[5]
            D[idx]   = _narrow(eltype(D),  ρ / Dsc[slot])
            S1[idx]  = _narrow(eltype(S1), ρ * vx / Ssc[slot])
            S2[idx]  = _narrow(eltype(S2), ρ * vy / Ssc[slot])
            S3[idx]  = _narrow(eltype(S3), ρ * vz / Ssc[slot])
            Ge[idx]  = _narrow(eltype(Ge), ρ * e / Gsc[slot])
            Tau[idx] = _narrow(eltype(Tau), ρ * (e + 0.5f0 * (vx*vx + vy*vy + vz*vz)) / Esc[slot])
            sp1[idx] = bcsp[1]; sp2[idx] = bcsp[2]; usehd && (sp3[idx] = bcsp[3])
        end
    end
end

"""
    gas_reset_outer!(hier, rfrac)

Reset every level-0 cell (ghosts included) whose centre lies farther than `rfrac` (box fractions) from the box centre to the outside state installed with [`set_gas_bc!`](@ref).
"""
function gas_reset_outer!(hier::AMRHierarchy, rfrac::Real)
    lev = hier.levels[1]; bc = lev.tabs[:gasbc]
    isempty(lev.live) && return nothing
    haskey(lev.tabs, :gi0) || sync_block_geometry!(lev)
    f = gasfields(lev); N = lev.P; n = length(lev.live) * lev.nd^3
    usehd = lev.nsp >= 3 && bc.nsp >= 3
    _gasreset_k!(lev.be)(f[1], f[2], f[3], f[4], f[5], f[6], lev.sp[1], lev.sp[2], usehd ? lev.sp[3] : lev.sp[1], lev.live_d, _tabi(lev, :gi0),
                         lev.Dsc, lev.Ssc, lev.Esc, lev.Gsc, bc.v, bc.sp, Int32(N[1]), Int32(N[2]), Int32(N[3]), Int32(lev.B), Int32(lev.ng), Int32(lev.nd), Int32(lev.stride),
                         Float32(rfrac^2), usehd; ndrange = n)
    return nothing
end
const _GASRESET = IdDict{Any,Float64}()
"Enable the outer buffer for a `GasZoom`: gas beyond `rfrac` (box fraction) is reset to the outside state at the end of every step.  `nothing`/0 disables."
# Reference mode (GAS_REF): pin the gas of EVERY level to the uniform outside state (density f_b, bulk velocity of the outside stream) at the end of each step = a smooth, non-clustering baryon background that gravitates only as the mean.  `nothing` disables.
const _GASPIN = IdDict{Any,Any}()
set_gas_pinned!(gs, on::Bool) = (on ? (_GASPIN[gs] = nothing) : delete!(_GASPIN, gs); gs)
set_gas_reset!(gs, rfrac) = (rfrac === nothing || rfrac <= 0 ? delete!(_GASRESET, gs) : (_GASRESET[gs] = Float64(rfrac)); gs)

# ── outer gas that follows the table's LPT field ─────────────────────────────────────────────────────────────────────────────────────────────────
# Beyond R_T the CDM (and, in the gravity source, the baryons) are represented by the table's zone-S shell: elements at x = q + Σ W_o(D) ψ_o with canonical momentum
# p = a³E Σ_o dW_o/da ψ_o (frame-relative).  A gas that is merely held UNIFORM there sees the table's force (the LPT field's own acceleration, ~0.5 km/s per step at z = 200 in the
# P16 target) without the matching flow.  Instead the outer gas takes the SHELL's state:   ρ_g = f_b (1 + ρ_sh − ρ_0),   ṽ_g = ṽ_stream + p_sh/(ρ_sh L)  with ρ_sh the shell's CIC
# density at the current D, ρ_0 the same deposit with zero displacement (coverage; the difference is the displacement-induced contrast, = 0 beyond the shell) and p_sh the shell
# momentum density.  A uniform mode (ψ_rel = const) therefore leaves ρ_g = f_b and gives a uniform velocity; a linear mode δ ∝ cos(kx) gives ρ_g = f_b(1 + δ), v ∝ the CDM v.
@inline function _tri3(A, i0, i1, tx, j0, j1, ty, k0, k1, tz, N0)
    @inbounds begin
        c00 = A[i0 + N0 * (j0 + N0 * k0) + Int32(1)] * (1.0f0 - tx) + A[i1 + N0 * (j0 + N0 * k0) + Int32(1)] * tx
        c10 = A[i0 + N0 * (j1 + N0 * k0) + Int32(1)] * (1.0f0 - tx) + A[i1 + N0 * (j1 + N0 * k0) + Int32(1)] * tx
        c01 = A[i0 + N0 * (j0 + N0 * k1) + Int32(1)] * (1.0f0 - tx) + A[i1 + N0 * (j0 + N0 * k1) + Int32(1)] * tx
        c11 = A[i0 + N0 * (j1 + N0 * k1) + Int32(1)] * (1.0f0 - tx) + A[i1 + N0 * (j1 + N0 * k1) + Int32(1)] * tx
        return (c00 * (1.0f0 - ty) + c10 * ty) * (1.0f0 - tz) + (c01 * (1.0f0 - ty) + c11 * ty) * tz
    end
end

# Every level's cells (ghosts included) beyond the radius take the target: level l reads the level-0 target arrays (N0^3) TRILINEARLY at its own cell centre (level 0: exact).  Refined levels
# reach beyond R_T (block-granular footprint), so a level-0-only reset is overridden by the restriction of the un-reset fine gas every step.
@kernel function _gasreset_field_k!(D, S1, S2, S3, Tau, Ge, sp1, sp2, sp3, @Const(Dt), @Const(S1t), @Const(S2t), @Const(S3t),
                                    @Const(live_d), @Const(gi0), @Const(Dsc), @Const(Ssc), @Const(Esc), @Const(Gsc), @Const(bcv), @Const(bcsp),
                                    N1::Int32, N2::Int32, N3::Int32, N0::Int32, lsh::Int32, B::Int32, ng::Int32, nd::Int32, stride::Int32, r2max::Float32, usehd::Bool)
    t = @index(Global)
    t0 = Int32(t) - Int32(1)
    nd3 = nd * nd * nd
    bi = t0 ÷ nd3; c = t0 % nd3
    @inbounds begin
        i = c % nd; j = (c ÷ nd) % nd; k = c ÷ (nd * nd)
        slot = live_d[bi + Int32(1)]
        gx = gi0[3 * (slot - Int32(1)) + Int32(1)] + i - ng
        gy = gi0[3 * (slot - Int32(1)) + Int32(2)] + j - ng
        gz = gi0[3 * (slot - Int32(1)) + Int32(3)] + k - ng
        fx = (Float32(gx) + 0.5f0) / Float32(N1) - 0.5f0
        fy = (Float32(gy) + 0.5f0) / Float32(N2) - 0.5f0
        fz = (Float32(gz) + 0.5f0) / Float32(N3) - 0.5f0
        if fx * fx + fy * fy + fz * fz > r2max
            idx = (slot - Int32(1)) * stride + _lidx(i, j, k, nd)
            inb = gx >= Int32(0) && gx < N1 && gy >= Int32(0) && gy < N2 && gz >= Int32(0) && gz < N3     # ghost cells beyond the domain: the uniform outside state
            ρ = bcv[1]; sx = bcv[1] * bcv[2]; sy = bcv[1] * bcv[3]; sz = bcv[1] * bcv[4]
            if inb
                sc = 1.0f0 / Float32(Int32(1) << lsh)
                px = (Float32(gx) + 0.5f0) * sc - 0.5f0; py = (Float32(gy) + 0.5f0) * sc - 0.5f0; pz = (Float32(gz) + 0.5f0) * sc - 0.5f0
                i0 = unsafe_trunc(Int32, floor(px)); j0 = unsafe_trunc(Int32, floor(py)); k0 = unsafe_trunc(Int32, floor(pz))
                tx = px - Float32(i0); ty = py - Float32(j0); tz = pz - Float32(k0)
                i1 = clamp(i0 + Int32(1), Int32(0), N0 - Int32(1)); j1 = clamp(j0 + Int32(1), Int32(0), N0 - Int32(1)); k1 = clamp(k0 + Int32(1), Int32(0), N0 - Int32(1))
                i0 = clamp(i0, Int32(0), N0 - Int32(1)); j0 = clamp(j0, Int32(0), N0 - Int32(1)); k0 = clamp(k0, Int32(0), N0 - Int32(1))
                ρ = _tri3(Dt, i0, i1, tx, j0, j1, ty, k0, k1, tz, N0)
                sx = _tri3(S1t, i0, i1, tx, j0, j1, ty, k0, k1, tz, N0); sy = _tri3(S2t, i0, i1, tx, j0, j1, ty, k0, k1, tz, N0); sz = _tri3(S3t, i0, i1, tx, j0, j1, ty, k0, k1, tz, N0)
            end
            e = bcv[5]
            D[idx]   = _narrow(eltype(D),  ρ / Dsc[slot])
            S1[idx]  = _narrow(eltype(S1), sx / Ssc[slot])
            S2[idx]  = _narrow(eltype(S2), sy / Ssc[slot])
            S3[idx]  = _narrow(eltype(S3), sz / Ssc[slot])
            Ge[idx]  = _narrow(eltype(Ge), ρ * e / Gsc[slot])
            Tau[idx] = _narrow(eltype(Tau), (ρ * e + 0.5f0 * (sx * sx + sy * sy + sz * sz) / ρ) / Esc[slot])
            sp1[idx] = bcsp[1]; sp2[idx] = bcsp[2]; usehd && (sp3[idx] = bcsp[3])
        end
    end
end

"""
    gas_reset_field!(hier, rfrac, Dt, S1t, S2t, S3t)

Like [`gas_reset_outer!`](@ref) but every cell of EVERY level (ghosts inside the domain included) farther than `rfrac` (box fractions) takes the per-cell target density `Dt` and momentum density
`S1t,S2t,S3t` (level-0 N³ device arrays, code units, index i + N(j + N k); refined levels interpolate them trilinearly) and the outside thermal/species state of [`set_gas_bc!`](@ref).
"""
function gas_reset_field!(hier::AMRHierarchy, rfrac::Real, Dt, S1t, S2t, S3t)
    bc = hier.levels[1].tabs[:gasbc]; N0 = hier.nbase[1]
    for (l, lev) in enumerate(hier.levels)
        isempty(lev.live) && continue
        # Exact skip: the kernel writes only cells with r^2 > rfrac^2 (box fractions about the centre). A level whose blocks (ghosts included) all lie inside rfrac is
        # untouched by it, so skip it on the host (Int128 origins, Float64 test of each block's farthest corner). This is what keeps deep levels (period >= 2^31 at AMR >= 24
        # with nbase 128) out of the Int32 kernel; a level that does reach beyond rfrac at such depth is an error, not a silent overflow.
        let P = lev.P, r2 = Float64(rfrac)^2, ng = lev.ng, B = lev.B
            far = false
            for sl in lev.live
                o = lev.meta[sl].origin; d2 = 0.0
                for d in 1:3
                    lo = (Float64(Int128(o[d]) - ng)) / P[d] - 0.5; hi = (Float64(Int128(o[d]) + B + ng)) / P[d] - 0.5
                    d2 += max(lo^2, hi^2)
                end
                d2 > r2 && (far = true; break)
            end
            far || continue
            maximum(P) < typemax(Int32) || error("gas_reset_field!: level $(l - 1) (period $(maximum(P))) has blocks beyond rfrac = $rfrac but its cell indices overflow the Int32 kernel")
        end
        # LEVEL-l cell index of each block origin (`:gi0` is origin >> l, the level-0 cell, not the cell index of level l)
        usehd = lev.nsp >= 3 && bc.nsp >= 3
        if _isstreamed(lev)                                     # gaszoom-stream G4: chunk pass over R + species, face buffers re-exported
            ss = _stream(lev); gk = vcat(collect(_ST_GAS), _st_spkeys(ss))
            _st_pass!(ss, gk, gk; tag = :st_resetfield) do ch, cl
                org = zeros(Int32, 3 * cl.cap); for sl in cl.live, d in 1:3; org[3 * (Int(sl) - 1) + d] = Int32(cl.meta[sl].origin[d]); end
                orgd = to_device(cl.be, org, Int32); fc = gasfields(cl); Nc = cl.P
                _gasreset_field_k!(cl.be)(fc[1], fc[2], fc[3], fc[4], fc[5], fc[6], cl.sp[1], cl.sp[2], usehd ? cl.sp[3] : cl.sp[1], Dt, S1t, S2t, S3t, cl.live_d, orgd,
                                          cl.Dsc, cl.Ssc, cl.Esc, cl.Gsc, bc.v, bc.sp, Int32(Nc[1]), Int32(Nc[2]), Int32(Nc[3]), Int32(N0), Int32(l - 1), Int32(cl.B), Int32(cl.ng), Int32(cl.nd), Int32(cl.stride),
                                          Float32(rfrac^2), usehd; ndrange = ch.nl * cl.nd^3)
                _st_export_gas!(ss, ch, cl, gk, 1)
            end
            ss.smax_ok = false
            continue
        end
        org = zeros(Int32, 3 * lev.cap); for sl in lev.live, d in 1:3; org[3 * (Int(sl) - 1) + d] = Int32(lev.meta[sl].origin[d]); end
        orgd = to_device(lev.be, org, Int32)
        f = gasfields(lev); N = lev.P; n = length(lev.live) * lev.nd^3
        _gasreset_field_k!(lev.be)(f[1], f[2], f[3], f[4], f[5], f[6], lev.sp[1], lev.sp[2], usehd ? lev.sp[3] : lev.sp[1], Dt, S1t, S2t, S3t, lev.live_d, orgd,
                                   lev.Dsc, lev.Ssc, lev.Esc, lev.Gsc, bc.v, bc.sp, Int32(N[1]), Int32(N[2]), Int32(N[3]), Int32(N0), Int32(l - 1), Int32(lev.B), Int32(lev.ng), Int32(lev.nd), Int32(lev.stride),
                                   Float32(rfrac^2), usehd; ndrange = n)
    end
    return nothing
end

# mismatch of the evolved level-0 gas against the outer target just before the reset: rms velocity [km/s] and density in the bands rr < r < rr + w (about to be overwritten) and rr - w < r < rr (kept)
function _outer_mismatch!(gs, lp, rr, a; w = 0.04)
    hier = gs.hier; N = gs.hz.N; be = hier.be
    D = device_zeros(be, Float32, (N^3,)); S = [device_zeros(be, Float32, (N^3,)) for _ in 1:3]
    global_from_level0!(hier, D; f = :D); for (c, f) in enumerate((:S1, :S2, :S3)); global_from_level0!(hier, S[c]; f); end
    Dh = Float64.(to_host(D)); Sh = [Float64.(to_host(x)) for x in S]; Dt = Float64.(to_host(lp.Dt)); St = [Float64.(to_host(x)) for x in (lp.S1, lp.S2, lp.S3)]
    r = [sqrt(((i - 0.5) / N - 0.5)^2 + ((j - 0.5) / N - 0.5)^2 + ((k - 0.5) / N - 0.5)^2) for i in 1:N, j in 1:N, k in 1:N]
    kms = gas_kms(gs.gc, a, (1.0, 0.0, 0.0))[1]
    function band(m)
        any(m) || return (NaN, NaN)
        Dm = Dh[m]; Dtm = Dt[m]; s2 = 0.0
        for c in 1:3; s2 += sum(abs2, Sh[c][m] ./ Dm .- St[c][m] ./ Dtm) / length(Dm); end
        return (kms * sqrt(s2), sqrt(sum(abs2, Dm ./ Dtm .- 1) / length(Dm)))
    end
    dvo, dro = band(vec((r .> rr) .& (r .< rr + w))); dvi, dri = band(vec((r .> rr - w) .& (r .<= rr)))
    push!(lp.hist, (a = a, dv_out_kms = dvo, drho_out = dro, dv_in_kms = dvi, drho_in = dri))
    return nothing
end

# The shell lattice has the spacing of the topgrid cell, where CIC mass deposit is RESONANT (O(∇s) sawtooth, ~50 % of δ at z = 200): the force tolerates it (hz.rhos), a gas TARGET does not
# (the evolved gas, smoothed by the hydro, then differs from the noisy target by the full LPT velocity every step, measured: 5-12 km/s).  The target is therefore built from RATIOS:
# value-weighted CIC of the displacement orders ψ_o at the LAGRANGIAN positions (weights cancel), s(a) = Σ W_o ψ_o and p(a) = Σ pw_o ψ_o on the grid, and ρ = 1/det(I + ∂s/∂q) (exact
# continuity for the Lagrangian lattice, no deposit noise).  Shell taper: s and p are faded with c = clamp(Σw/0.45, 0, 1) where the coverage weight (taper) falls.
@inline _sadd!(acc::AbstractArray{Float32}, i, x::Float32, S::Float32) = (KA.@atomic acc[i] += x; nothing)
@inline _sadd!(acc::AbstractArray{Int64}, i, x::Float32, S::Float32) = (KA.@atomic acc[i] += unsafe_trunc(Int64, Float64(x) * Float64(S) + copysign(0.5, Float64(x))); nothing)
@kernel function _acc_i2f_k!(acc, @Const(acc64), invS::Float64)
    t = @index(Global)
    @inbounds acc[t] = Float32(Float64(acc64[t]) * invS)
end
@kernel function _shell_lag_k!(acc, @Const(qrel), @Const(psi), @Const(wv), nord::Int32, nS::Int32, o1::Float32, o2::Float32, o3::Float32, invL::Float32, fac::Float32, N::Int32, bad, S::Float32)
    j = @index(Global)
    @inbounds begin
        ux = (qrel[1, j] + o1) * invL; uy = (qrel[2, j] + o2) * invL; uz = (qrel[3, j] + o3) * invL
        gx = ux * N - 0.5f0; gy = uy * N - 0.5f0; gz = uz * N - 0.5f0
        i0 = unsafe_trunc(Int32, floor(gx)); j0 = unsafe_trunc(Int32, floor(gy)); k0 = unsafe_trunc(Int32, floor(gz))
        if i0 < Int32(2) || j0 < Int32(2) || k0 < Int32(2) || i0 > N - Int32(4) || j0 > N - Int32(4) || k0 > N - Int32(4) || !(isfinite(gx) & isfinite(gy) & isfinite(gz))
            KA.@atomic bad[1] += Int32(1)
        else
            fx = gx - Float32(i0); fy = gy - Float32(j0); fz = gz - Float32(k0); N3 = N * N * N; w = wv[j] * fac
            for c3 in Int32(0):Int32(1), c2 in Int32(0):Int32(1), c1 in Int32(0):Int32(1)
                wt = w * (c1 == 0 ? 1.0f0 - fx : fx) * (c2 == 0 ? 1.0f0 - fy : fy) * (c3 == 0 ? 1.0f0 - fz : fz)
                cell = (i0 + c1) + N * ((j0 + c2) + N * (k0 + c3)) + Int32(1)
                _sadd!(acc, cell, wt, S)
                for o in Int32(1):nord, c in Int32(1):Int32(3)
                    _sadd!(acc, cell + (Int32(3) * (o - Int32(1)) + c) * N3, wt * psi[c, j, o], S)
                end
            end
        end
    end
end

# per cell: s = Σ_o pw_o ψ_o / Σw, p = Σ_o vw_o ψ_o / Σw (faded by c), into gs/gp (3 + 3 arrays)
@kernel function _shell_sp_k!(sx, sy, sz, px, py, pz, @Const(acc), nord::Int32, pw1::Float32, pw2::Float32, pw3::Float32, pw4::Float32,
                              vw1::Float32, vw2::Float32, vw3::Float32, vw4::Float32, N3::Int32, wref::Float32)
    t = @index(Global)
    @inbounds begin
        den = acc[t]
        if den > 1.0f-6 * wref
            c = min(den / wref, 1.0f0); inv = 1.0f0 / den
            for d in Int32(1):Int32(3)
                s = 0.0f0; p = 0.0f0
                for o in Int32(1):nord
                    pw = o == 1 ? pw1 : o == 2 ? pw2 : o == 3 ? pw3 : pw4
                    vw = o == 1 ? vw1 : o == 2 ? vw2 : o == 3 ? vw3 : vw4
                    a = acc[t + (Int32(3) * (o - Int32(1)) + d) * N3] * inv
                    s += pw * a; p += vw * a
                end
                if d == 1; sx[t] = c * s; px[t] = c * p; elseif d == 2; sy[t] = c * s; py[t] = c * p; else; sz[t] = c * s; pz[t] = c * p; end
            end
        else
            sx[t] = 0.0f0; sy[t] = 0.0f0; sz[t] = 0.0f0; px[t] = 0.0f0; py[t] = 0.0f0; pz[t] = 0.0f0
        end
    end
end

@inline _d4(f, t, st, cc) = (8.0f0 * (f[t + st] - f[t - st]) - (f[t + 2 * st] - f[t - 2 * st])) * cc
# ρ/ρ̄ = 1/det(I + ∂s/∂q) (4th-order central differences, unit rim of 2 cells = unperturbed), gas target Dt = fb ρ, S = Dt (ṽ_stream + p/L)
@kernel function _jac_target_k!(Dt, S1, S2, S3, @Const(sx), @Const(sy), @Const(sz), @Const(px), @Const(py), @Const(pz), N::Int32, invh::Float32, invL::Float32, fb::Float32,
                                vb1::Float32, vb2::Float32, vb3::Float32)
    t = @index(Global)
    t0 = Int32(t) - Int32(1)
    i = t0 % N; j = (t0 ÷ N) % N; k = t0 ÷ (N * N)
    @inbounds begin
        ρ = 1.0f0
        if i >= Int32(2) && j >= Int32(2) && k >= Int32(2) && i < N - Int32(2) && j < N - Int32(2) && k < N - Int32(2)
            si = Int32(1); sj = N; sk = N * N
            cc = invh / 12.0f0
            a11 = 1.0f0 + _d4(sx, t, si, cc); a12 = _d4(sx, t, sj, cc); a13 = _d4(sx, t, sk, cc)
            a21 = _d4(sy, t, si, cc); a22 = 1.0f0 + _d4(sy, t, sj, cc); a23 = _d4(sy, t, sk, cc)
            a31 = _d4(sz, t, si, cc); a32 = _d4(sz, t, sj, cc); a33 = 1.0f0 + _d4(sz, t, sk, cc)
            J = a11 * (a22 * a33 - a23 * a32) - a12 * (a21 * a33 - a23 * a31) + a13 * (a21 * a32 - a22 * a31)
            ρ = 1.0f0 / clamp(J, 0.2f0, 5.0f0)
        end
        D = fb * ρ
        Dt[t] = D
        S1[t] = D * (vb1 + px[t] * invL); S2[t] = D * (vb2 + py[t] * invL); S3[t] = D * (vb3 + pz[t] * invL)
    end
end

mutable struct GasOuterLPT
    fb::Float64
    acc::Any
    sg::NTuple{3,Any}; pg::NTuple{3,Any}
    Dt::Any; S1::Any; S2::Any; S3::Any
    bad::Any
    hist::Vector{NamedTuple}     # per step: mismatch between the evolved gas and the target in the bands just outside / inside the buffer radius (before the reset)
end
const _GASLPT = IdDict{Any,GasOuterLPT}()
const _GASLPT_I64 = IdDict{Any,Any}()
"""
    set_gas_outer_lpt!(gs, fb)

Make the outer buffer of `gs` (see [`set_gas_reset!`](@ref), which gives the radius) follow the table's shell (LPT) state instead of the uniform outside state: ρ_g = f_b / det(I + ∂s/∂q),
velocity = stream + shell velocity (ratio-CIC fields, see above).  Needs `gs.hz` with a `ZoomSpec` carrying a shell AND `shell_pw` (law tables).  `nothing`/`0` removes it.
"""
function set_gas_outer_lpt!(gs, fb)
    (fb === nothing || fb <= 0) && (delete!(_GASLPT, gs); return gs)
    hz = gs.hz; (hz === nothing || hz.spec.shell === nothing || hz.spec.shell_pw === nothing) && error("set_gas_outer_lpt!: needs a HybridZoom whose ZoomSpec has a shell and shell_pw (law table)")
    be = gs.hier.be; N = hz.N; z() = device_zeros(be, Float32, (N^3,))
    _GASLPT[gs] = GasOuterLPT(Float64(fb), device_zeros(be, Float32, (13 * N^3,)), (z(), z(), z()), (z(), z(), z()), z(), z(), z(), z(), device_zeros(be, Int32, (1,)), NamedTuple[])
    return gs
end

"""
    gas_outer_lpt_fields!(gs, a) -> GasOuterLPT

Fill the outer target arrays at scale factor `a` from the shell (position weights at the table's D(a), momentum weights `spec.shell_pw(a)`): `Dt = f_b/det(I + ∂s/∂q)`,
`S = Dt (ṽ_stream + p/L)`.
"""
function gas_outer_lpt_fields!(gs, a)
    st = _GASLPT[gs]; hz = gs.hz; sp = hz.spec; N = hz.N; L = hz.L; sh = sp.shell; be = gs.hier.be
    D, _, _, _, dq = _frame(sp, a); cb = _expansion_cb(hz)
    off = (dq[1] + cb[1] * L, dq[2] + cb[2] * L, dq[3] + cb[3] * L)
    wcell = Float64(sum(Array(sh.vw)) / sh.nS) * N^3 / L^3                      # full-coverage weight sum per cell (lattice spacing = cell)
    fill!(st.bad, Int32(0))
    if _depint_on()     # BAM_DEPINT: Int64 fixed-point accumulation (order-independent), scale 2^40 per full-coverage cell weight; ONE Float32 rounding
        S = Float64(Float32(2.0^40 / wcell)); a64 = get!(() -> device_zeros(be, Int64, (13 * N^3,)), _GASLPT_I64, gs); fill!(a64, Int64(0))
        _shell_lag_k!(be)(a64, sh.qrel, sh.psi, sh.vw, Int32(sh.nord), Int32(sh.nS), Float32(off[1]), Float32(off[2]), Float32(off[3]), Float32(1 / L), Float32(N^3 / L^3), Int32(N), st.bad, Float32(S); ndrange = sh.nS)
        _acc_i2f_k!(be)(st.acc, a64, 1 / S; ndrange = 13 * N^3)
    else
        fill!(st.acc, 0.0f0)
        _shell_lag_k!(be)(st.acc, sh.qrel, sh.psi, sh.vw, Int32(sh.nord), Int32(sh.nS), Float32(off[1]), Float32(off[2]), Float32(off[3]), Float32(1 / L), Float32(N^3 / L^3), Int32(N), st.bad, 1.0f0; ndrange = sh.nS)
    end
    pp = ntuple(o -> Float32(shell_pos_weights(sh, D)[o]), 4); pv = ntuple(o -> Float32(sp.shell_pw(a)[o]), 4)
    wref = Float32(0.45 * N^3 / L^3 * Float64(sum(Array(sh.vw)) / sh.nS))          # half the full-coverage weight sum per cell (lattice spacing = cell: one element per cell)
    _shell_sp_k!(be)(st.sg[1], st.sg[2], st.sg[3], st.pg[1], st.pg[2], st.pg[3], st.acc, Int32(sh.nord), pp..., pv..., Int32(N^3), wref; ndrange = N^3)
    vb = _stream_code(gs, a)
    _jac_target_k!(be)(st.Dt, st.S1, st.S2, st.S3, st.sg..., st.pg..., Int32(N), Float32(N / L), Float32(1 / L), Float32(st.fb), Float32(vb[1]), Float32(vb[2]), Float32(vb[3]); ndrange = N^3)
    return st
end

# ── level-0 initialisation from global arrays ────────────────────────────────────────────────────────────────────────
"""
    set_level0_gas!(hier; D, vx, vy, vz, e, sp1, sp2)

Fill level 0 from host `N³` arrays (index order i + N(j + N k), code units): density `D`, velocity (`vx,vy,vz`), specific internal energy `e`, and
UInt16 species codes.  Total energy Tau = D(e + ½v²).  Builds the ghost shells (and the gas boundary if installed).
"""
function set_level0_gas!(hier::AMRHierarchy; D, vx, vy, vz, e, sp1, sp2, sp3 = nothing)
    lev = hier.levels[1]; N = hier.nbase; B = lev.B; ng = lev.ng; nd = lev.nd
    n = lev.cap * lev.stride
    hD = zeros(Float32, n); hS1 = zeros(Float32, n); hS2 = zeros(Float32, n); hS3 = zeros(Float32, n)
    hT = zeros(Float32, n); hG = zeros(Float32, n)
    h1 = zeros(UInt16, n); h2 = zeros(UInt16, n); h3 = sp3 === nothing ? nothing : zeros(UInt16, n)
    for s in lev.live
        m = lev.meta[s]; base = (Int(s) - 1) * lev.stride
        for ck in 0:B-1, cj in 0:B-1, ci in 0:B-1
            gi = mod(Int(m.origin[1]) + ci, N[1]); gj = mod(Int(m.origin[2]) + cj, N[2]); gk = mod(Int(m.origin[3]) + ck, N[3])
            g = gi + N[1] * (gj + N[2] * gk) + 1
            idx = base + ((ck + ng) * nd + (cj + ng)) * nd + (ci + ng) + 1
            ρ = Float32(D[g]); hD[idx] = ρ
            hS1[idx] = ρ * Float32(vx[g]); hS2[idx] = ρ * Float32(vy[g]); hS3[idx] = ρ * Float32(vz[g])
            hG[idx] = ρ * Float32(e[g])
            hT[idx] = ρ * (Float32(e[g]) + 0.5f0 * (Float32(vx[g])^2 + Float32(vy[g])^2 + Float32(vz[g])^2))
            h1[idx] = sp1[g]; h2[idx] = sp2[g]; h3 === nothing || (h3[idx] = sp3[g])
        end
    end
    encode_from_host!(lev, hD, hS1, hS2, hS3, hT, hG)
    copyto!(lev.sp[1], h1); copyto!(lev.sp[2], h2); h3 === nothing || copyto!(lev.sp[3], h3)
    isempty(lev.spo) || (copyto!(lev.spo[1], h1); copyto!(lev.spo[2], h2); h3 === nothing || copyto!(lev.spo[3], h3))
    fill_ghosts!(hier, 0)
    return nothing
end

"""
    set_level_gas!(hier, l, f; e) -> number of cells set

Species-resolved gas ICs on a REFINED (or the base) level `l`: `f(X, Y, Z)` (vectors of the level-l cell centres in BOX FRACTIONS, i + 1/2 over the level period) returns
`(D, vx, vy, vz, set)` (code density, code velocity, Bool mask); the cells with `set == true` of every live block get (D, D v, D e, D (e + v^2/2)) (specific internal energy `e`
uniform: the IC has no temperature fluctuation), the others keep their decoded current state (the prolongation of the parent).  Ghosts are refilled; the species codes are untouched
(uniform in the IC).  Level data are re-encoded with `encode_from_host!` (per-block scales recomputed).  Call ascending in `l`, then `restrict_level!` from the finest down so that the
coarse cells below the refined region are the conservative means of the new fine values (see `set_species_gas!`).
"""
function set_level_gas!(hier::AMRHierarchy, l::Int, f::Function; e::Real)
    lev = hier.levels[l+1]; N = hier.nbase; B = lev.B; ng = lev.ng; nd = lev.nd
    P = Float64(N[1]) * 2.0^l
    n = lev.cap * lev.stride
    cur = (Array(lev.D), Array(lev.S1), Array(lev.S2), Array(lev.S3), Array(lev.Tau), Array(lev.Ge))
    scl = (Array(lev.Dsc), Array(lev.Ssc), Array(lev.Ssc), Array(lev.Ssc), Array(lev.Esc), Array(lev.Gsc))
    hout = ntuple(_ -> zeros(Float64, n), 6)
    live = collect(lev.live); nb = length(live)
    X = Vector{Float64}(undef, nb * B^3); Y = similar(X); Z = similar(X); ix = Vector{Int}(undef, nb * B^3)
    q = 0
    for s in live
        m = lev.meta[s]; base = (Int(s) - 1) * lev.stride
        for ck in 0:B-1, cj in 0:B-1, ci in 0:B-1
            q += 1
            X[q] = (Float64(m.origin[1]) + ci + 0.5) / P; Y[q] = (Float64(m.origin[2]) + cj + 0.5) / P; Z[q] = (Float64(m.origin[3]) + ck + 0.5) / P
            ix[q] = base + ((ck + ng) * nd + (cj + ng)) * nd + (ci + ng) + 1
        end
    end
    D, vx, vy, vz, set = f(X, Y, Z)
    nset = 0; q = 0
    for s in live
        base = (Int(s) - 1) * lev.stride
        for ck in 0:B-1, cj in 0:B-1, ci in 0:B-1
            q += 1; idx = ix[q]
            if set[q]
                ρ = Float64(D[q]); nset += 1
                hout[1][idx] = ρ; hout[2][idx] = ρ * vx[q]; hout[3][idx] = ρ * vy[q]; hout[4][idx] = ρ * vz[q]
                hout[6][idx] = ρ * e; hout[5][idx] = ρ * (e + 0.5 * (vx[q]^2 + vy[q]^2 + vz[q]^2))
            else
                for fi in 1:6; hout[fi][idx] = Float64(cur[fi][idx]) * Float64(scl[fi][s]); end
            end
        end
    end
    encode_from_host!(lev, hout[1], hout[2], hout[3], hout[4], hout[5], hout[6])
    fill_ghosts!(hier, l)
    return nset
end

"""
    set_species_gas!(hier, fs::Function; e, lmax = length(hier.levels) - 1) -> Vector{Int}

`fs(l, X, Y, Z)` as `set_level_gas!`'s callback for level l; sets levels 1..lmax ascending, restricts them back (finest first) onto the parents, and re-derives the scales.
Level 0 is set by the caller (`set_level0_gas!`; its cells under refined blocks are then replaced by the restriction).
"""
function set_species_gas!(hier::AMRHierarchy, fs::Function; e::Real, lmax::Int = length(hier.levels) - 1)
    ns = Int[]
    for l in 1:lmax
        isempty(hier.levels[l+1].live) && (push!(ns, 0); continue)
        push!(ns, set_level_gas!(hier, l, (X, Y, Z) -> fs(l, X, Y, Z); e))
    end
    for l in lmax:-1:1
        isempty(hier.levels[l+1].live) && continue
        restrict_level!(hier, l)
    end
    for l in 0:lmax; update_scales!(hier, l); end
    return ns
end

"Level-0 composite (host) of a gas field: `:D`, `:S1`, `:S2`, `:S3`, `:Tau` as an N³ Float64 array (decoded, i + N(j + N k) order)."
function level0_field(hier::AMRHierarchy, f::Symbol)
    N = hier.nbase[1]
    g = device_zeros(hier.be, Float32, (N^3,))
    global_from_level0!(hier, g; f)
    return Float64.(to_host(g))
end

# ── outside (unperturbed) baryon state: 0-D evolution with the SAME chemistry operator ───────────────────────────────────
"""
    GasOutside

The undisturbed-universe baryon state used for the inflow boundary: code density (ρ̃_b·(1+δ_b)), code specific energy `e`, species codes, evolved by one call
of ChemistryKernels per root step (same solver, same Δt, same unit scalings as the interior cells, so a uniform interior stays EXACTLY equal to it up to
the f32 round-off of the solver on identical inputs).
"""
mutable struct GasOutside
    rho::Float64          # code density (mean baryon fraction)
    e::Float64            # code specific internal energy
    X_HII::Float64        # HII mass fraction (= f_H x_e)
    X_H2::Float64
    a::Float64
    X_HD::Float64         # HDI mass fraction (held at its initial value outside; only used when the hierarchy has nsp = 3)
end
GasOutside(rho, e, X_HII, X_H2, a) = GasOutside(rho, e, X_HII, X_H2, a, 1.0e-14)

"x_e of the outside state."
gas_xe(gc::GasCosmo, o::GasOutside) = o.X_HII / gas_fh(gc)

"""
    outside_chem_step!(o, gc, a0, a1, dt; chem...) -> o

Advance the outside state over `dt` (code time) from `a0` to `a1` with `ChemistryKernels.solve_chem_device!`, units evaluated at the geometric mid-point
(same as the interior path).  `chem` = the keyword arguments shared with `chem_level!` (itcap, mode, rate_tables, ...).
"""
function outside_chem_step!(o::GasOutside, gc::GasCosmo, a0, a1, dt; itcap::Int = 5000, dtfrac::Real = 0.1, tcmb_floor::Real = 0.0,
                            gamma::Real = 5 / 3, backend::Symbol = :cpu)
    am = sqrt(a0 * a1); u = gas_units(gc, am)
    fh = gas_fh(gc)
    rho32 = Float32[o.rho]; e32 = Float32[o.e]
    hf = Float32[o.X_HII * o.rho]; mf = Float32[o.X_H2 * o.rho]
    ChemistryKernels.solve_chem_device!(rho32, e32, hf, mf; a_value = am, dt = dt, density_units = u.d, length_units = u.l, time_units = u.t,
                                        hubble = 100 * gc.h, Om = gc.Om_chem, OL = gc.OL_chem, fh = fh, dtfrac = dtfrac, itcap = itcap,
                                        rate_tables = nothing, cool_tables = nothing, backend = backend, precision = Float32)
    en = Float64(e32[1])
    if tcmb_floor > 0
        T2 = u.T2
        efl = tcmb_floor * gc.Tcmb0 / am / ((gamma - 1) * 1.22 * T2)
        en = max(en, efl)
    end
    o.e = en; o.X_HII = Float64(hf[1]) / o.rho; o.X_H2 = Float64(mf[1]) / o.rho; o.a = a1
    return o
end

# ── gas gravity helpers ──────────────────────────────────────────────────────────────────────────────────────────────
@kernel function _uniform_kick_k!(S1, S2, S3, Tau, @Const(D), @Const(live_d), @Const(Dsc), @Const(Ssc), @Const(Esc),
                                  gx::Float32, gy::Float32, gz::Float32, B::Int32, ng::Int32, nd::Int32, stride::Int32)
    t = @index(Global)
    t0 = Int32(t) - Int32(1)
    B3 = B * B * B
    bi = t0 ÷ B3; c = t0 % B3
    @inbounds begin
        slot = live_d[bi + Int32(1)]
        base = (slot - Int32(1)) * stride
        i = c % B + ng; j = (c ÷ B) % B + ng; k = c ÷ (B * B) + ng
        idx = base + _lidx(i, j, k, nd)
        dsc = Dsc[slot]; ssc = Ssc[slot]; esc = Esc[slot]
        ρ = Float32(D[idx]) * dsc
        s1 = Float32(S1[idx]) * ssc; s2 = Float32(S2[idx]) * ssc; s3 = Float32(S3[idx]) * ssc
        d1 = ρ * gx; d2 = ρ * gy; d3 = ρ * gz
        τ = Float32(Tau[idx]) * esc + (s1 * d1 + s2 * d2 + s3 * d3 + 0.5f0 * (d1*d1 + d2*d2 + d3*d3)) / max(ρ, 1f-30)
        S1[idx] = _narrow(eltype(S1), (s1 + d1) / ssc)
        S2[idx] = _narrow(eltype(S2), (s2 + d2) / ssc)
        S3[idx] = _narrow(eltype(S3), (s3 + d3) / ssc)
        Tau[idx] = _narrow(eltype(Tau), τ / esc)
    end
end

"Uniform acceleration kick `Δṽ = g` (code velocity increment, e.g. the frame's fictitious force × kick factor) on every gas cell of every level."
function gas_uniform_kick!(hier::AMRHierarchy, g)
    (g[1] == 0 && g[2] == 0 && g[3] == 0) && return nothing
    for lev in hier.levels
        isempty(lev.live) && continue
        if _isstreamed(lev)                                     # gaszoom-stream G4: one chunk pass, the kicked R re-exported to the face buffers
            ss = _stream(lev)
            _st_pass!(ss, Symbol[:D, :S1, :S2, :S3, :Tau], collect(_ST_KICK); tag = :st_ukick) do ch, cl
                _uniform_kick_k!(cl.be)(cl.S1, cl.S2, cl.S3, cl.Tau, cl.D, cl.live_d, cl.Dsc, cl.Ssc, cl.Esc,
                                        Float32(g[1]), Float32(g[2]), Float32(g[3]), Int32(cl.B), Int32(cl.ng), Int32(cl.nd), Int32(cl.stride); ndrange = ch.nl * cl.B^3)
                _st_export_gas!(ss, ch, cl, _ST_KICK, 1)
            end
            ss.smax_ok = false
            continue
        end
        n = length(lev.live) * lev.B^3
        _uniform_kick_k!(lev.be)(lev.S1, lev.S2, lev.S3, lev.Tau, lev.D, lev.live_d, lev.Dsc, lev.Ssc, lev.Esc,
                                 Float32(g[1]), Float32(g[2]), Float32(g[3]), Int32(lev.B), Int32(lev.ng), Int32(lev.nd), Int32(lev.stride); ndrange = n)
    end
    return nothing
end

"""
    gas_kick_fused!(hier, kfac, g)

`gas_gravity_kick!(hier, kfac)` followed by `gas_uniform_kick!(hier, g)`, level by level: on a STREAMED level both kicks run in ONE chunk pass (the same kernels in the same
order on the chunk, so the result is bit-identical; one pass over the level instead of two) — gaszoom-stream speed lever.
"""
function gas_kick_fused!(hier::AMRHierarchy, kfac::Real, g)
    zero_g = g[1] == 0 && g[2] == 0 && g[3] == 0
    for l in 0:length(hier.levels)-1
        lev = hier.levels[l + 1]
        if !zero_g && _isstreamed(lev) && !isempty(lev.live) && !_stream(lev).gravity_only
            ss = _stream(lev); proxy = _st_proxy!(ss, hier)
            _st_pass!(ss, Symbol[:phi, :D, :S1, :S2, :S3, :Tau], collect(_ST_KICK); tag = :st_kickfuse) do ch, cl
                proxy.levels[l + 1] = cl
                grav_kick_level_pool!(proxy, l, kfac)
                _uniform_kick_k!(cl.be)(cl.S1, cl.S2, cl.S3, cl.Tau, cl.D, cl.live_d, cl.Dsc, cl.Ssc, cl.Esc,
                                        Float32(g[1]), Float32(g[2]), Float32(g[3]), Int32(cl.B), Int32(cl.ng), Int32(cl.nd), Int32(cl.stride); ndrange = ch.nl * cl.B^3)
                _st_export_gas!(ss, ch, cl, _ST_KICK, 1)
            end
            proxy.levels[l + 1] = lev; ss.smax_ok = false
        else
            grav_kick_level_pool!(hier, l, kfac)
            zero_g || isempty(lev.live) || _uniform_kick_k!(lev.be)(lev.S1, lev.S2, lev.S3, lev.Tau, lev.D, lev.live_d, lev.Dsc, lev.Ssc, lev.Esc,
                    Float32(g[1]), Float32(g[2]), Float32(g[3]), Int32(lev.B), Int32(lev.ng), Int32(lev.nd), Int32(lev.stride); ndrange = length(lev.live) * lev.B^3)
        end
    end
    return nothing
end

"Gravity kick of the gas on every level from that level's φ pool with the combined factor `kfac = 1.5 Ω_m ∫da/(a²E)` over the half step."
function gas_gravity_kick!(hier::AMRHierarchy, kfac::Real)
    for l in 0:length(hier.levels)-1
        grav_kick_level_pool!(hier, l, kfac)
    end
    return nothing
end

# ── topgrid source hook ──────────────────────────────────────────────────────────────────────────────────────────────
"""
    GasGravity(N, be; wmask = nothing, background = false)

State of the gas ⇄ gravity coupling of a `HybridZoom` (installed with [`attach_gas!`](@ref)).  `wmask` (N³ Float32 device array or `nothing`): the taper weight
W(r) multiplying the gas density in the topgrid source (derive it from the table's hole with [`hole_weight`](@ref); `nothing` = 1 everywhere).
`background = true` (no-table mode) or an N³ device array (e.g. −W): the matter background is subtracted over the whole box / that array (topgrid source and refined-level `ρ_ext`)
instead of the analytic hole; otherwise the hole of the spec does it.
"""
mutable struct GasGravity{A}
    scratch::A
    wmask::Any
    bg::Any
    taper::Any                  # nothing | (; R_T, L, fb, cb) : opt-in recentring of W and the background -fb W on the expansion centre of a dynamic (baryon) frame, see `set_gas_taper!`
end
function GasGravity(be, N::Int; wmask = nothing, background = false)
    s = device_zeros(be, Float32, (N^3,))
    bg = background === true ? (b = device_zeros(be, Float32, (N^3,)); fill!(b, -1.0f0); b) : (background === false ? nothing : background)
    return GasGravity(s, wmask, bg, nothing)
end

@kernel function _taper_k!(W, @Const(dummy), N::Int32, c1::Float64, c2::Float64, c3::Float64, L::Float64, R_T::Float64, wid::Float64)
    t = @index(Global)
    t0 = Int32(t) - Int32(1)
    i = t0 % N; j = (t0 ÷ N) % N; k = t0 ÷ (N * N)
    @inbounds begin
        x = (Float64(i) + 0.5) / N - c1; y = (Float64(j) + 0.5) / N - c2; z = (Float64(k) + 0.5) / N - c3
        r = L * sqrt(x * x + y * y + z * z)
        W[t] = Float32(clamp((R_T - r) / wid, 0.0, 1.0))
    end
end

"""
    set_gas_taper!(gg, N; R_T, L, fb)

The gas taper W(r) = clamp((R_T - r)/(3 L/N), 0, 1) and its background -f_b W are centred on the BOX centre.  With a dynamic (baryon) frame the matter sources (lattice hole, shell, Φ_ext) stay centred on the table frame's expansion centre
`c_b`, which is displaced from the box centre by the DM drift; this opt-in recentres W and -f_b W on `c_b` at every force evaluation (otherwise the mismatch is a displaced uniform sphere = a spurious dipole force on the gas).
"""
set_gas_taper!(gg::GasGravity; R_T::Real, L::Real, fb::Real) = (gg.taper = (; R_T = Float64(R_T), L = Float64(L), fb = Float32(fb), cb = Ref((NaN, NaN, NaN))); gg)

function _gas_update_taper!(hz, gg::GasGravity)
    tp = gg.taper; (tp === nothing || !haskey(_DYNFRAME, hz)) && return nothing
    cb = _expansion_cb(hz); cb == tp.cb[] && return nothing
    N = hz.N; be = hz.hier.be
    _taper_k!(be)(gg.wmask, gg.wmask, Int32(N), Float64(cb[1]), Float64(cb[2]), Float64(cb[3]), tp.L, tp.R_T, 3 * tp.L / N; ndrange = N^3)
    gg.bg .= .-tp.fb .* gg.wmask
    tp.cb[] = cb
    return nothing
end

"W(r) on the N³ topgrid from a `ZoomHole` (the hole is −W as a density)."
function hole_weight(be, N::Int, hole::ZoomHole, c_box)
    w = device_zeros(be, Float32, (N^3,))
    add_hole_density!(w, N, hole, c_box)
    w .*= -1.0f0
    return w
end

attach_gas!(hz::HybridZoom, gg::GasGravity) = (_GASHOOK[hz] = gg; hz)
detach_gas!(hz::HybridZoom) = (delete!(_GASHOOK, hz); hz)

function _gas_topgrid_source!(hz::HybridZoom, gg::GasGravity)
    _gas_update_taper!(hz, gg)
    global_from_level0!(hz.hier, gg.scratch; f = :D)           # composite gas density (units of ρ̄_m: mean = f_b)
    if gg.wmask === nothing
        hz.rhoext .+= gg.scratch
    else
        hz.rhoext .+= gg.scratch .* gg.wmask
    end
    gg.bg === nothing || (hz.rhoext .+= gg.bg)
    return nothing
end
function _gas_level_background!(hz::HybridZoom, gg::GasGravity)
    _gas_update_taper!(hz, gg)
    gg.bg === nothing || (hz.rhoext .+= gg.bg)
    return nothing
end

# ── the driver ───────────────────────────────────────────────────────────────────────────────────────────────────────
"""
    GasZoom

State of a two-fluid gas run.  Build with [`GasZoom`](@ref)`(; gc, hier, hz, outside, vbc, vtarget, ...)`:
* `gc`  — [`GasCosmo`](@ref);   `hier` — the gas `AMRHierarchy` (nsp = 2, box = 1, level 0 built);
* `hz`  — an optional `HybridZoom` on the same `hier` (CDM particles + gravity; attach the gas source with [`attach_gas!`](@ref)); `nothing` = gas only, no gravity;
* `outside` — [`GasOutside`](@ref) (boundary state); `vbc(a)` — frame-relative upstream gas velocity [km/s] (3-tuple); `vtarget(a)` — drag target velocity [km/s];
* `dlnamax`, `cfl_particle`: step controls; `chem` — NamedTuple of extra `chem_level!` keywords (`itcap` stays at its default); `drag = true`.
"""
mutable struct GasZoom{C,H,F1,F2,F3}
    gc::C
    hier::AMRHierarchy
    hz::H
    outside::GasOutside
    vbc::F1
    vtarget::F2
    dlt_b::F3                    # outside baryon contrast δ_b(a) (scalar function; 0 = uniform)
    a::Float64
    dlnamax::Float64
    drag::Bool
    chem::Any                    # NamedTuple or nothing
    inflow::Any
    nstep::Int
    log::Vector{NamedTuple}
end

function GasZoom(; gc, hier, hz = nothing, outside, vbc, vtarget, dlt_b = a -> 0.0, a0, dlnamax = 0.01, drag = true, chem = (;), inflow = nothing)
    return GasZoom(gc, hier, hz, outside, vbc, vtarget, dlt_b, Float64(a0), Float64(dlnamax), drag, chem, inflow, 0, NamedTuple[])
end

function _chem_args(gs::GasZoom, am)
    gc = gs.gc; u = gas_units(gc, am)
    return (a_value = am, density_units = u.d, length_units = u.l, time_units = u.t, hubble = 100 * gc.h,
            Om = gc.Om_chem, OL = gc.OL_chem, fh = gas_fh(gc), gs.chem...)
end

"""
Install the boundary state for the step [a0, a1]: the outside state at the START of the step (density, species, energy AND velocity).  The drag is applied at
the END of the step (operator-split from the hydro), so the hydro pass must see the start-of-step velocity at the boundary: a uniform stream then has zero
gradient across the boundary and stays exactly uniform.
"""
function install_bc!(gs::GasZoom, a0, a1)
    gc = gs.gc; o = gs.outside
    vb = _stream_code(gs, a0)
    ρ = o.rho * (1 + gs.dlt_b(a0))
    set_gas_bc!(gs.hier; rho = ρ, v = vb, e = o.e,
                sp = gs.hier.levels[1].nsp >= 3 ?
                     (ChemistryKernels.encode_log2sp(Float32(max(o.X_HII, 1.0e-12))), ChemistryKernels.encode_log2sp(Float32(max(o.X_H2, 1.0e-12))), ChemistryKernels.encode_log2sp(Float32(max(o.X_HD, 1.0e-30)))) :
                     (ChemistryKernels.encode_log2sp(Float32(max(o.X_HII, 1.0e-12))), ChemistryKernels.encode_log2sp(Float32(max(o.X_H2, 1.0e-12)))),
                inflow = gs.inflow)
    return nothing
end

"""
    tier0_envelope(hz; q = 0.99) -> (; center, r, n)

Centre (mean) and q-quantile radius (box units) of the fine (tier-0, `hz.fine_idx`) particles: the envelope of the uncontaminated fine region.  Device reductions, no particle host copy.
"""
const _PD_LAST = Ref{Any}(nothing)
function tier0_envelope(hz; q::Real = 0.99)
    if haskey(_PSTREAM, hz)            # gaszoom-stream G5: streamed particles — host copies of the tier-0 subset (original order), same arithmetic on the host
        # O(n_fine) threaded gathers through the store's inverse permutation (hz_gather_host: same values, same order as the full original-order copy + index, which cost
        # ~6 x 1.4e9-element host copies per call at L29); positions only need the pending MOVES applied, which hz_gather_host does
        if _passdiag_on()
            _tpe = time(); e = pass_envelope(hz; q, src = hz.fine_idx); _pdwhy("envelope pass_envelope ", round(time() - _tpe, digits = 3), " s")                     # in-pass exact record of the last pass A (particle_diag.jl)
            if e !== nothing && get(ENV, "BAM_PDCHECK", "0") != "1"; return e; end
            _PD_LAST[] = e
        end
        ix = hz.fine_idx === nothing ? (1:hz_nparticles(hz)) : Array(hz.fine_idx)
        comp = haskey(_PSTREAM[hz].main.host, :cx)
        prof = get(ENV, "GAS_HOSTPROF", "0") == "1"; t0 = time()
        ps = _PSTREAM[hz]; _ps_flush!(ps; positions = true); _ps_sync!(ps); tf = time() - t0
        sl = _psg_slots_t(ps, ix)                                           # slots computed once for the six classes
        gth(k) = (h = ps.main.host[k]; o = similar(h, length(sl)); _ps_tgather!(o, h, sl); o)
        xs = ntuple(d -> gth((:px, :py, :pz)[d]), 3)
        cs = comp ? ntuple(d -> gth((:cx, :cy, :cz)[d]), 3) : nothing
        tgat = time() - t0 - tf
        n = length(xs[1]); n > 0 || error("tier0_envelope: no fine particles")
        ref = ntuple(d -> Float32(sum(identity, view(xs[d], 1:min(n, 1000))) / min(n, 1000)), 3)
        # the same elementwise Float32 expressions as before, threaded; the mean keeps the single-threaded pairwise sum (its rounding order), the quantile is the exact order statistic (radix select)
        rel = ntuple(d -> _ps_trel(xs[d], comp ? cs[d] : nothing, ref[d]), 3)
        mrel = ntuple(d -> Float64(sum(x -> Float64(x), rel[d])) / n, 3)
        r2 = _ps_tr2(rel[1], rel[2], rel[3], Float32(mrel[1]), Float32(mrel[2]), Float32(mrel[3]))
        r = sqrt(Float64(kth_smallest_host(r2, clamp(ceil(Int, q * n), 1, n))))      # the kq-th order statistic: == sort!(r2)[kq] == partialsort!(r2, kq)
        prof && println(stderr, "   HOSTPROF tier0_envelope: n=$n flush $(round(tf, digits = 2)) s, gather $(round(tgat, digits = 2)) s, rel+sums+r2+select $(round(time() - t0 - tf - tgat, digits = 2)) s")
        res = (; center = ntuple(d -> Float64(ref[d]) + mrel[d], 3), r, n)
        if _passdiag_on()
            if get(ENV, "BAM_PDCHECK", "0") == "1" && _PD_LAST[] !== nothing
                f = _PD_LAST[]; println(stderr, "   PDCHECK envelope: r ", f.r == res.r ? "IDENTICAL" : "DIFFER $(f.r) vs $(res.r)", " | centre max|d| ", maximum(abs.(f.center .- res.center)))
                _PD_LAST[] = nothing
            end
            pass_envelope_seed!(hz, res; q, idx = ix, src = hz.fine_idx)
        end
        return res
    end
    # ic-l29: chunked (the former whole-array gathers + sort! allocated ~10 GiB transient at 1.6e8 fine particles and OOM'd the 44 GiB card); the q-quantile of r² is found by bisection on counts
    P = hz.parts; ix = hz.fine_idx
    comp = hasproperty(P, :cx)
    n = ix === nothing ? length(P.px) : length(ix); n > 0 || error("tier0_envelope: no fine particles")
    CH = 1 << 24; chunks = [i:min(i + CH - 1, n) for i in 1:CH:n]
    pos(a, r) = ix === nothing ? view(a, r) : a[view(ix, r)]
    xyz(r) = ntuple(d -> pos(d == 1 ? P.px : d == 2 ? P.py : P.pz, r), 3)
    cmp(r) = comp ? ntuple(d -> pos(d == 1 ? P.cx : d == 2 ? P.cy : P.cz, r), 3) : nothing
    r0 = 1:min(n, 1000); x0 = xyz(r0)
    ref = ntuple(d -> Float32(sum(identity, x0[d]) / length(r0)), 3)       # f32 reference near the centre (compensated positions: px + cx)
    relc(r) = (x = xyz(r); c = cmp(r); ntuple(d -> c === nothing ? x[d] .- ref[d] : (x[d] .- ref[d]) .+ c[d], 3))
    msum = zeros(Float64, 3)
    for r in chunks; rl = relc(r); for d in 1:3; msum[d] += Float64(sum(x -> Float64(x), rl[d])); end; end
    mrel = msum ./ n
    r2c(r) = (rl = relc(r); (rl[1] .- Float32(mrel[1])) .^ 2 .+ (rl[2] .- Float32(mrel[2])) .^ 2 .+ (rl[3] .- Float32(mrel[3])) .^ 2)
    # r2 is evaluated ONCE into a Float32 buffer (4 B x n: 0.64 GB at 1.6e8) and the bisection counts on it: the old code re-gathered the particles and recomputed r2 for every one of the ~30 bisection passes
    # (~1.9 s per call, three calls per step).  Same elementwise expression, same Float32 values, integer counts are order-independent => identical result.
    r2all = similar(r2c(1:1), n); for r in chunks; copyto!(view(r2all, r), r2c(r)); end
    hi = Float32(maximum(r2all))
    kq = clamp(ceil(Int, q * n), 1, n); lo = 0.0f0
    for _ in 1:60                                  # smallest t with count(r2 <= t) >= kq (the kq-th order statistic)
        mid = 0.5f0 * (lo + hi); (mid == lo || mid == hi) && break
        cnt = count(<=(mid), r2all)
        cnt >= kq ? (hi = mid) : (lo = mid)
    end
    return (; center = ntuple(d -> Float64(ref[d]) + mrel[d], 3), r = sqrt(Float64(hi)), n)
end
const _GASJFAC = IdDict{Any,Float64}()
const _GASJENV = IdDict{Any,Any}()
const _GASJENVC = IdDict{Any,Any}()      # (stamp = (hz.nstep, a), envelope, q) of the last update_jeans_region!
const _GASJOVR = IdDict{Any,NamedTuple}()   # M21 S2b: persistent override of the Jeans sphere (centre, radius in box units); `update_jeans_region!` installs it instead of fac x envelope
const JEANS_REGION_AT_REGRID = IdDict{Any,NamedTuple}()   # M21 S2b: (nstep, a, center, radius, override) of the sphere installed just before the last regrid check / regrid
"""
    set_gas_jeans_override!(gs; center, radius)

Register a persistent Jeans sphere (box units, periodic) that `update_jeans_region!` installs in place of `fac` x the tier-0 envelope.  The envelope record (`gas_jeans_envelope`) is still refreshed
(r_env, diagnostics).  Call again to move it (the target core); `clear_gas_jeans_override!` restores the envelope behaviour.  With no override set nothing changes.
"""
set_gas_jeans_override!(gs::GasZoom; center, radius::Real) = (_GASJOVR[gs] = (; center = NTuple{3,Float64}(center), radius = Float64(radius)); gs)
clear_gas_jeans_override!(gs::GasZoom) = (delete!(_GASJOVR, gs); gs)
gas_jeans_override(gs::GasZoom) = get(_GASJOVR, gs, nothing)
"""
    set_gas_jeans_confine!(gs; fac = 1.5, q = 0.99)

Confine the gas Jeans refinement of `gs` to `fac` x the tier-0 particle envelope (q-quantile radius about the tier-0 centroid), recomputed before every regrid (`update_jeans_region!`).  `fac = 0` removes the confinement.
"""
function set_gas_jeans_confine!(gs::GasZoom; fac::Real = 1.5, q::Real = 0.99)
    if fac <= 0; delete!(_GASJFAC, gs); clear_jeans_region!(gs.hier); delete!(_GASJENV, gs); else _GASJFAC[gs] = Float64(fac); _GASJENV[gs] = (; q = Float64(q)); end
    return gs
end
function update_jeans_region!(gs::GasZoom)
    fac = get(_GASJFAC, gs, 0.0); (fac > 0 && gs.hz !== nothing) || return nothing
    # the particles do not move between the driver's refresh_region! and the regrid check / regrid of the same step (same hz.nstep, same a): reuse the envelope (the region is still re-installed from it,
    # exactly as before -- the driver may have overridden it with a target sphere in between)
    stamp = (gs.hz.nstep, gs.a); cached = get(_GASJENVC, gs, nothing)
    e = (cached !== nothing && cached.stamp == stamp && cached.q == _GASJENV[gs].q) ? cached.e : tier0_envelope(gs.hz; q = _GASJENV[gs].q)
    _GASJENVC[gs] = (; stamp, e, q = _GASJENV[gs].q)
    ov = get(_GASJOVR, gs, nothing)
    set_jeans_region!(gs.hier; center = ov === nothing ? e.center : ov.center, radius = ov === nothing ? fac * e.r : ov.radius)
    _GASJENV[gs] = merge(_GASJENV[gs], (; center = e.center, r_env = e.r, radius = fac * e.r))
    rg = jeans_region(gs.hier); JEANS_REGION_AT_REGRID[gs] = (; nstep = gs.hz.nstep, a = gs.a, center = rg.center, radius = rg.radius, override = ov !== nothing)
    return nothing
end
"Last tier-0 envelope / Jeans-region record of `gs` (`nothing` when not confined)"
gas_jeans_envelope(gs::GasZoom) = get(_GASJENV, gs, nothing)

"""
    gas_timestep(gs) -> (a_next, dτ)

Step size: the smaller of the expansion limit (Δln a ≤ `dlnamax`) and the hydro CFL (`compute_lambda!`) / particle CFL (0.3 dx0).
"""
# per-cell gamma_eff (gamma_eff.jl): keep its code -> cgs conversions at the gas units of scale factor `a` (no-op when off)
function _gm_units!(gs::GasZoom, a::Real)
    gamma_eff_active() || return nothing
    u = gas_units(gs.gc, a)
    set_gamma_eff_units!(; du = u.d, vu2 = (u.l / u.t)^2, fh = gas_fh(gs.gc))
end

"The two CFL limits of the root step in drift units: `(gas, particles)` = (level-0 hydro CFL `lambda dx0`, `cfl_part dx0 / max|v|` of the particles; Inf without particles).  `gas_timestep` takes their minimum."
function _gas_dtau_limits(gs::GasZoom; cfl_part::Real = 0.3)
    hier = gs.hier; a = gs.a
    _gm_units!(gs, a)
    dx0 = level_dx(hier, 0)
    # ADR-0009 S10: with per-level steps the root is limited by level 0's OWN CFL (the finer levels take more substeps), not by the global max signal
    λ = LEVELSTEP[] === nothing ? compute_lambda!(hier) : levelstep_root_λ(hier)
    dτ_gas = Float64(λ) * dx0
    dτ_part = Inf
    if gs.hz !== nothing && (haskey(_PSTREAM, gs.hz) || !isempty(gs.hz.parts.vx))
        vp = _gz_vmax(gs.hz)
        dτ_part = cfl_part * dx0 / max(Float64(vp), 1e-30)
    end
    return dτ_gas, dτ_part
end

function gas_timestep(gs::GasZoom; cfl_part::Real = 0.3)
    gc = gs.gc; a = gs.a
    dτ_cfl = min(_gas_dtau_limits(gs; cfl_part)...)
    a_exp = a * exp(gs.dlnamax)
    # largest a_next with drift(a, a_next) <= dτ_cfl: fixed-point on the RK2 map, then exact drift
    dτ_exp = gc.drift(a, a_exp)
    if dτ_cfl >= dτ_exp
        return a_exp, dτ_exp
    end
    k1 = gas_dadtau(gc, a); amid = a + 0.5 * k1 * dτ_cfl
    an = a + gas_dadtau(gc, amid) * dτ_cfl
    for _ in 1:3                                           # correct to the exact drift factor
        d = gc.drift(a, an)
        an += (dτ_cfl - d) * gas_dadtau(gc, 0.5 * (a + an))
    end
    return an, gc.drift(a, an)
end

# particle kick / drift of the CDM: resident arrays directly, streamed particles as deferred ops (applied tile by tile in the next pass; the same kernels,
# the same factors as `particles_kick!` / `particles_drift!` — gaszoom-stream G5)
function _gz_pkick!(hz, kf)
    ps = get(_PSTREAM, hz, nothing)
    ps === nothing ? particles_kick!(hz.hier, hz.parts, hz.ax, hz.ay, hz.az, kf) : push!(ps.pend, (:kick, Float32(kf)))
    return nothing
end
function _gz_pdrift!(hz, dτ)
    ps = get(_PSTREAM, hz, nothing)
    ps === nothing ? particles_drift!(hz.hier, hz.parts, dτ) : push!(ps.pend, (:drift, Float32(dτ / hz.hier.box)))
    return nothing
end
"Max |v| of the particles of `hz` (code units; streamed: one pass over the tiles)."
const _PS_VMAX = IdDict{Any,Any}()          # PStream -> (nstep, a, vm): max|v| per tile left by the fused pass B
function _gz_vmax(hz)
    ps = get(_PSTREAM, hz, nothing)
    if ps === nothing
        isempty(hz.parts.vx) && return 0.0f0
        return max(maximum(abs, hz.parts.vx), maximum(abs, hz.parts.vy), maximum(abs, hz.parts.vz))
    end
    fv = get(_PS_VMAX, ps, nothing)               # fused pass B (K2 + max|v| in the gather pass): valid while nothing touched the velocities since
    if fv !== nothing
        delete!(_PS_VMAX, ps)
        (isempty(ps.pend) && fv.nstep == hz.nstep && fv.a == hz.a) && return maximum(Array(fv.vm))
    end
    nt = cld(ps.main.n, ps.tile); vm = device_zeros(ps.be, Float32, (3 * nt,))
    if !isempty(ps.pend) && !(ps.pb !== nothing && ps.pb.active)      # ONE pass: apply the deferred ops (what `_ps_flush!` does) and reduce max|v| (was: a flush pass + a vmax pass)
        L, S = _ps_pend_classes(ps); mv = _ps_moves(ps)
        _ps_pass!(ps, ps.main, unique(vcat(L, collect(_PS_V))), S; tag = :ps_vmax) do t, r, k
            _ps_apply_pending!(ps, t, length(r))
            for (j, q) in enumerate((:vx, :vy, :vz)); _devreduce!(view(vm, (3 * (k - 1) + j):(3 * (k - 1) + j)), abs, max, t[q]); end
        end
        empty!(ps.pend); mv && _ps_note_moves!(ps)
        g = _psg(ps); (mv && g !== nothing) && (g.ovf_ok = false)
    else
        _ps_flush!(ps)
        _ps_pass!(ps, ps.main, [:vx, :vy, :vz], Symbol[]; tag = :ps_vmax) do t, r, k
            for (j, q) in enumerate((:vx, :vy, :vz)); _devreduce!(view(vm, (3 * (k - 1) + j):(3 * (k - 1) + j)), abs, max, t[q]); end
        end
    end
    _ps_sync!(ps)
    return maximum(Array(vm))
end

"Root-step regrid of the two-fluid run (adaptive trigger or the fixed cadence), before the drag snapshot; fresh phi on the new blocks.  Shared by `gaszoom_step!` and `gaszoom_evolve_step!`."
function _gz_regrid!(gs::GasZoom, a)
    gc = gs.gc; hier = gs.hier; hz = gs.hz; did = false
    trig = get(_RGTRIG, gs, nothing)                     # adaptive regrid trigger (set_adaptive_regrid!); nothing = the fixed cadence hz.regrid_every
    if hz !== nothing && hz.policy !== nothing && (trig === nothing ? hz.nstep % hz.regrid_every == 0 : _regrid_due!(gs, trig, a))          # AMR: regrid BEFORE the drag snapshot; fresh φ on the new blocks
        # same path as hybrid_step! (tier-following static refinement, fine-particle subset) + the gas Jeans criterion when the policy asks for it
        update_jeans_region!(gs)
        set_jeans_efix!(gs.gc, a, hier.gamma)
        jc = hz.policy.jeans_ncells > 0 ? 8π^2 * hier.gamma * (hier.gamma - 1) / (3 * hz.spec.Ωm * a) : 0.0
        trig !== nothing && trig.verify && get(ENV, "GAS_RGWHERE", "0") == "1" && (empty!(trig.born); for l in 0:length(hier.levels)-1; trig.born[l] = Set{Any}(hier.levels[l + 1].meta[s].origin for s in hier.levels[l + 1].live); end)
        _do_regrid!(hz, get(_TIERREF, hz, nothing); jeans_coef = jc, grow_only = trig !== nothing && trig.go, margin = trig === nothing ? 0.0 : trig.build_margin)
        (trig === nothing || get(ENV, "GAS_RGCASCADE", "1") == "0") || _regrid_cascade!(gs, trig, a, jc)       # GAS_RGCASCADE=0: pre-fix behaviour (diagnostic baseline)
        hz.acc_valid = false; did = true
        trig === nothing || _regrid_done!(gs, trig)                       # (M15: before the accel; it only records trig.last / dref)
        RG_DONE_HOOK[] === nothing || RG_DONE_HOOK[]()                    # M15: driver hook (GAS_CKPT_AFTER_REGRID: write a restartable checkpoint of the regridded state; the accel of the new mesh needs +75 GB host RSS)
        AW_HOOK[] === nothing || AW_HOOK[](hier, -4, :R1_afterregrid)
        _host_gc_if_low!("before the accel of the new mesh")
        hybrid_compute_accel!(hz, a)
        AW_HOOK[] === nothing || AW_HOOK[](hier, -5, :R2_afterregrid_accel)
    end
    trig !== nothing && trig.verify && hz !== nothing && hz.policy !== nothing && _regrid_verify!(gs, trig, a)
    return did
end

"""
    gaszoom_step!(gs, a_next; a_ref = nothing) -> dτ

One root step a → a_next: [snapshot] → gravity half-kick (gas + CDM) → CDM drift → gas hydro + chemistry (W-cycle, no gravity inside) → new gravity →
half-kick → exact exponential Compton drag over the whole step (impulse q = Γ(a_m) st(a_m) Δτ, force weighted by φ₁(q), target `vtarget(a_m)`).
Without `hz` there is no gravity and no CDM.
"""
function gaszoom_step!(gs::GasZoom, a_next::Real)
    gc = gs.gc; hier = gs.hier; hz = gs.hz; a = gs.a
    a_next > a || error("gaszoom_step!: a_next must exceed a")
    am = sqrt(a * a_next)
    dτ = gc.drift(a, a_next); dx0 = level_dx(hier, 0)
    hier.λ = Float32(dτ / dx0)
    # outside state: evolve to a_next first (its mid-point value defines the drag), boundary installed with the START state
    install_bc!(gs, a, a_next)
    o = gs.outside
    _gz_regrid!(gs, a)
    hz !== nothing && (hz.nstep += 1)
    AW_HOOK[] === nothing || AW_HOOK[](hier, -6, :P_prekick)
    xe0 = gas_xe(gc, o)
    gs.drag && drag_snapshot!(hier)
    k = hz === nothing ? 0.0 : 1.5 * hz.spec.Ωm
    kf1 = hz === nothing ? 0.0 : k * gc.kick(a, am)
    kf2 = hz === nothing ? 0.0 : k * gc.kick(am, a_next)
    if hz !== nothing
        hz.acc_valid || hybrid_compute_accel!(hz, a)
        _tg = _tic(hier.be)
        dyn = get(_DYNFRAME, hz, nothing)
        if dyn === nothing
            _, _, _, gf1, _ = _frame(hz.spec, a)
            gas_kick_fused!(hier, kf1, ntuple(i -> kf1 * gf1[i] / hz.L, 3))
        else                                              # dynamic / baryon frame: the frame is a particle kicked by the external (l = 1) force; gas and DM feel -g
            gas_kick_fused!(hier, kf1, ntuple(i -> -kf1 * dyn.g[i] / hz.L, 3))
        end
        _toc(hier.be, :gz_gaskick, 0, _tg); _tg = _tic(hier.be)
        _gz_pkick!(hz, kf1)
        dyn === nothing || _dyn_kick_drift!(dyn, kf1, hz.spec.drift_factor(a, a_next))
        _gz_pdrift!(hz, gc.drift(a, a_next))
        _toc(hier.be, :gz_pkickdrift, 0, _tg)
    end
    AW_HOOK[] === nothing || AW_HOOK[](hier, -1, :A_afterkickdrift)
    _gm_units!(gs, am)
    advance_level_w!(hier, 0, hier.λ; chem = gs.chem === nothing ? nothing : _chem_args(gs, am))
    AW_HOOK[] === nothing || AW_HOOK[](hier, -2, :B_afteradvance)
    outside_chem_step!(o, gc, a, a_next, dτ; itcap = get(something(gs.chem, (;)), :itcap, 5000), dtfrac = get(something(gs.chem, (;)), :dtfrac, 0.1))
    if hz !== nothing
        _tg = _tic(hier.be)
        ps_ = get(_PSTREAM, hz, nothing)
        ps_ === nothing || (_PS_K2DONE[ps_] = false; _PS_FK2[ps_] = Float32(kf2))      # streamed particles: K2 (+ max|v|) fused into pass B
        hybrid_compute_accel!(hz, a_next)
        ps_ === nothing || delete!(_PS_FK2, ps_)
        _toc(hier.be, :gz_accel2, 0, _tg); _tg = _tic(hier.be)
        AW_HOOK[] === nothing || AW_HOOK[](hier, -3, :C_afteraccel2)
        if dyn === nothing
            _, _, _, gf2, _ = _frame(hz.spec, a_next)
            gas_kick_fused!(hier, kf2, ntuple(i -> kf2 * gf2[i] / hz.L, 3))
        else
            gas_kick_fused!(hier, kf2, ntuple(i -> -kf2 * dyn.g[i] / hz.L, 3))
        end
        _toc(hier.be, :gz_gaskick, 0, _tg); _tg = _tic(hier.be)
        (ps_ !== nothing && get(_PS_K2DONE, ps_, false)) ? (_PS_K2DONE[ps_] = false) : _gz_pkick!(hz, kf2)
        _toc(hier.be, :gz_pkickdrift, 0, _tg)
        dyn === nothing || (dyn.pd .+= kf2 .* dyn.g)
        hz.a = a_next
    end
    _gz_finish!(gs, a, a_next, am, dτ, xe0)
    return dτ
end

"End of a root step: exact Compton drag over the step, clock, pinned and outer-buffer resets (the outside state has been advanced to `a_next`)."
function _gz_finish!(gs::GasZoom, a, a_next, am, dτ, xe0)
    gc = gs.gc; hier = gs.hier; o = gs.outside
    if gs.drag
        xem = 0.5 * (xe0 + gas_xe(gc, o))
        q = gas_drag_rate(gc, am, xem) * gas_units(gc, am).t * dτ
        vt = gas_code_velocity(gc, am, gs.vtarget(am))
        drag_exponential!(hier, q; target_velocity = vt)
        push!(gs.log, (a = a_next, z = 1 / a_next - 1, q = q, gamma_over_H = gas_drag_over_H(gc, am, xem), dtau = dτ))
    end
    gs.a = a_next; gs.nstep += 1
    if haskey(_GASPIN, gs)
        install_bc!(gs, a_next, a_next); N0 = hier.nbase[1]; bcv = Array(hier.levels[1].tabs[:gasbc].v)
        if _GASPIN[gs] === nothing
            z = () -> device_zeros(hier.be, Float32, (N0^3,)); Dt = z(); Dt .= Float32(bcv[1]); _GASPIN[gs] = (Dt, z(), z(), z())
        end
        Dt, S1, S2, S3 = _GASPIN[gs]; S1 .= Float32(bcv[1] * bcv[2]); S2 .= Float32(bcv[1] * bcv[3]); S3 .= Float32(bcv[1] * bcv[4])
        gas_reset_field!(hier, 1e-6, Dt, S1, S2, S3)
    end
    rr = get(_GASRESET, gs, 0.0)
    if rr > 0                                            # outer buffer: state at the END of the step (outside track already advanced to a_next)
        install_bc!(gs, a_next, a_next)
        lp = get(_GASLPT, gs, nothing)
        if lp === nothing
            gas_reset_outer!(hier, rr)
        else
            gas_outer_lpt_fields!(gs, a_next)
            gs.nstep % 20 == 0 && _outer_mismatch!(gs, lp, rr, a_next)
            gas_reset_field!(hier, rr, lp.Dt, lp.S1, lp.S2, lp.S3)
        end
    end
    return nothing
end

"""
    gaszoom_run!(gs, a_end; callback = nothing, maxsteps = typemax(Int))

Step until `a_end`; the last step is clipped to land on `a_end`.  `callback(gs)` after every step.
"""
function gaszoom_run!(gs::GasZoom, a_end::Real; callback = nothing, maxsteps::Int = typemax(Int))
    n = 0
    while gs.a < a_end * (1 - 1e-12) && n < maxsteps
        an, _ = gas_timestep(gs)
        an = min(an, a_end)
        gaszoom_step!(gs, an)
        n += 1
        callback === nothing || callback(gs)
    end
    return gs
end

# ── two-fluid restart state ───────────────────────────────────────────────────────────────────────────────────────────────────────────────────────
"""
    gas_restart_state(gs) -> NamedTuple

Host snapshot of the non-hierarchy state of a `GasZoom` + `HybridZoom` at a root-step boundary: the RAW particle arrays (slot order: px/cx/vx ..., bit-exact, incl. the compensated low parts), the
step counters (regrid cadence), the clock and the outside-state ODE.  Together with `save_checkpoint(hier; extra = (; gas_restart_state(gs)...))` this is the full two-fluid state; everything else
(frame, tables, gravity, tiers, LPT outer field, policy) is a pure function of `a` / the setup and is rebuilt by the driver.  Errors when the particles are sorted/streamed (not saved).
"""
# ── baryon rest frame (docs/zoomlpt/reports/baryon_frame.md) ──────────────────────────────────────────────────────────────────────────────────────────
"""
    set_baryon_frame!(gs, vbc_code; shift_gas = true)

Run the gas in its own bulk frame.  `vbc_code` = the baryon-minus-CDM bulk velocity at `a0` in code units (box-normalised, super-comoving: ṽ = a v/(100 L); p_bc = L ṽ is constant while v_bc ∝ 1/a).
The window follows a DYNAMIC frame (`set_dynamic_frame!(hz; source = :l1)`) started with momentum p_f + p_bc, so the CDM particles get p_rel = -p_bc, and every gas cell has ṽ_bc subtracted
(the IC; `shift_gas = false` when the gas IC already is in the baryon frame).  Φ_ext, the hole and the shell stay centred on the table frame (the dynamic frame's expansion centre), so they are
evaluated at the true offset p_bc·τ.  The stream of the outer buffer / boundary is the physical stream minus (p_d - p_f,table)/L (`_stream_code`).  Call before the first step, after the gas IC.
"""
function set_baryon_frame!(gs::GasZoom, vbc_code; shift_gas::Bool = true)
    hz = gs.hz; hz === nothing && error("set_baryon_frame!: needs a HybridZoom")
    v = collect(Float64.(vbc_code))
    set_dynamic_frame!(hz; source = :l1, pd0 = hz.pf .+ v .* hz.L)
    shift_gas && gas_uniform_kick!(gs.hier, ntuple(i -> -v[i], 3))
    _BARYFRAME[gs] = true
    return gs
end
const _BARYFRAME = IdDict{Any,Any}()

"""
    set_frame_boost!(gs, dv, a, a_next)

Minihalo-following frame: change the frame velocity by `dv` (code velocity ṽ = p/L, i.e. the same units as the particle/gas velocities relative to the window) over the root step `a -> a_next`, as a
constant extra frame acceleration `gx = L dv / (1.5 Ωm kick(a, a_next))` (`set_frame_accel!`).  Gas and DM velocities in the window drop by `dv` over the step (fictitious force, both halves of the KDK
step), the frame momentum rises by L dv.  `dv = 0` ends the boost.
"""
function set_frame_boost!(gs, dv, a, a_next)
    hz = gs.hz; kf = 1.5 * hz.spec.Ωm * gs.gc.kick(a, a_next)
    set_frame_accel!(hz, ntuple(i -> dv[i] * hz.L / kf, 3))
end

"Code velocity of the outside stream relative to the WINDOW: gas_code_velocity(vbc(a)) minus the offset (p_d - p_f,table(a))/L of a dynamic frame (0 for the table frame)."
function _stream_code(gs, a)
    vb = gas_code_velocity(gs.gc, a, gs.vbc(a))
    hz = gs.hz; hz === nothing && return vb
    dyn = get(_DYNFRAME, hz, nothing); dyn === nothing && return vb
    pf = _frame(hz.spec, a)[3]
    return ntuple(i -> vb[i] - (dyn.pd[i] - pf[i]) / hz.L, 3)
end

"Offset p_d - p_f,table(a) of the dynamic (baryon) frame momentum from the table frame [h^-1 Mpc, H0 = 1], and the drift x_d - x_c,table [h^-1 Mpc]; `nothing` for the table frame."
function baryon_frame_state(gs::GasZoom, a)
    hz = gs.hz; dyn = get(_DYNFRAME, hz, nothing); dyn === nothing && return nothing
    pf = _frame(hz.spec, a)[3]
    return (; dp = dyn.pd .- collect(pf), drift = dyn.xd .- dyn.xtab, g = copy(dyn.g))
end

function gas_restart_state(gs::GasZoom)
    hz = gs.hz; hz === nothing && error("gas_restart_state: no HybridZoom")
    haskey(_PSORT, hz) && error("gas_restart_state: sorted particles are not supported")
    P = hz.parts; o = gs.outside
    # streamed particles (gaszoom-stream G5): the pinned host store in the ORIGINAL order (pending ops applied first)
    pparts = haskey(_PSTREAM, hz) ? NamedTuple{keys(P)}(map(k -> Array(_hz_host(hz, k)), keys(P))) : NamedTuple{keys(P)}(map(a -> Array(a), values(P)))
    # exact-restart state: the per-particle acceleration carried into the next step's first kick (computed at the END of the last step with the mid-step gas state, so a recompute at restart
    # differs at the 1e-4 level), the top-grid potential and the levels' potentials (the latter are in the checkpoint's level records)
    acc = ntuple(i -> Array(_hz_host(hz, (:ax, :ay, :az)[i])), 3)
    # the frozen static-refinement selections (positions at the time of their first use, z = 200): without them a restart re-selects from the CURRENT positions (a different particle set, and the cold
    # rebuild that made the first step after a restore 3x slower)
    ps0 = get(_PSTREAM, hz, nothing)
    subs = ps0 === nothing ? nothing : Dict{Int,Any}(l => (; n = s.n, px = s.host[:px], py = s.host[:py], pz = s.host[:pz], mass = s.host[:mass]) for (l, s) in ps0.subs)
    return (; parts = pparts, acc, subs, phitop = Array(hz.φ), tops = map(Array, (hz.g1, hz.g2, hz.g3, hz.rhoext, hz.rhos)), hz_nstep = hz.nstep, hz_a = hz.a, gs_nstep = gs.nstep, gs_a = gs.a,
            outside = (o.rho, o.e, o.X_HII, o.X_H2, o.a, o.X_HD),
            dyn = (d = get(_DYNFRAME, hz, nothing); d === nothing ? nothing : (; xd = copy(d.xd), pd = copy(d.pd), g = copy(d.g), xtab = copy(d.xtab), gx = copy(d.gx))))
end
"""
    _save_level_phi(hier) -> Vector

The level potentials of `hier`: a copy of each resident level's φ pool and, for a STREAMED level (empty device `phi`), a copy of its host φ store (`stream_field`).
`_restore_level_phi!` puts them back (streamed levels through `stream_map!`, which also re-exports the φ face buffers of the warm start).  Used by `restore_gas_restart_state!`: the
accel recompute re-solves φ on every level, and the checkpoint's φ must come back on the streamed levels too (M5: they kept the re-solved φ, 1e-8 off the checkpoint, so a streamed restart
diverged from the resident one from its first step).
"""
function _save_level_phi(hier::AMRHierarchy)
    return [_isstreamed(l) && !isempty(l.live) ? stream_field(hier, l.l, :phi) : copy(l.phi) for l in hier.levels]
end
function _restore_level_phi!(hier::AMRHierarchy, saved)
    for (l, ph) in zip(hier.levels, saved)
        if _isstreamed(l)
            isempty(l.live) && continue
            st_ = l.stride
            stream_map!(hier, l.l, Symbol[], Symbol[:phi]) do cl, s0
                copyto!(cl.phi, 1, ph, (s0 - 1) * st_ + 1, cl.cap * st_)
            end
        else
            length(l.phi) == length(ph) && copyto!(l.phi, ph)
        end
    end
    return nothing
end

"""
    restore_gas_restart_state!(gs, st)

Inverse of `gas_restart_state` (call AFTER `restore_checkpoint!` of the hierarchy).  Sets the particles, counters, clock and outside state, invalidates the force and re-evaluates it at `a` (which also
re-derives the frame W, xc, p_f, D from `a`).
"""
function restore_gas_restart_state!(gs::GasZoom, st)
    hz = gs.hz; P = hz.parts
    # ic-l29: a checkpoint of the compensated store (px + cx) restarts under an uncompensated one (cx folded into px, rounded to Float32) and vice versa (cx = 0)
    # gaszoom-stream: streamed particles are written into the pinned host store (original order) instead of the device arrays
    cmp_ = (:cx, :cy, :cz); sk = keys(st.parts)
    if keys(P) != sk
        Set(k for k in keys(P) if !(k in cmp_)) == Set(k for k in sk if !(k in cmp_)) || error("restore_gas_restart_state!: particle fields differ ($(keys(P)) vs $sk)")
    end
    ps_ = get(_PSTREAM, hz, nothing)
    if ps_ !== nothing && hasproperty(st, :subs) && st.subs !== nothing      # the frozen static selections of the checkpointed run (BEFORE anything can freeze new ones from the current positions)
        for (l, sb) in st.subs
            hh = Dict{Symbol,Any}()
            for k in (:px, :py, :pz, :mass); a_ = _st_host_alloc(ps_.be, Float32, sb.n); copyto!(a_, getfield(sb, k)); hh[k] = a_; end
            ps_.subs[l] = PStore(sb.n, hh)
        end
    end
    if ps_ !== nothing; _ps_flush!(ps_); _ps_sync!(ps_); _psg_unsort!(ps_); end              # host store back in the original order, then overwritten
    dst(k) = ps_ === nothing ? getfield(P, k) : ps_.main.host[k]
    for k in keys(P)
        if k in sk
            copyto!(dst(k), st.parts[k])
        else                                            # cx, cy, cz absent from the checkpoint
            fill!(dst(k), zero(eltype(dst(k))))
        end
    end
    if !hasproperty(P, :cx) && :cx in sk
        for (a, c) in ((:px, :cx), (:py, :cy), (:pz, :cz))
            ps_ === nothing ? (getfield(P, a) .+= to_device(hz.hier.be, Float32.(st.parts[c]), Float32)) : (ps_.main.host[a] .+= Float32.(st.parts[c]))
        end
    end
    hz.nstep = st.hz_nstep; gs.nstep = st.gs_nstep; gs.a = st.gs_a
    o = gs.outside; o.rho, o.e, o.X_HII, o.X_H2, o.a, o.X_HD = st.outside
    if hasproperty(st, :dyn) && st.dyn !== nothing
        _DYNFRAME[hz] = DynFrame(:l1, copy(st.dyn.xd), copy(st.dyn.pd), copy(st.dyn.g), copy(st.dyn.xtab), hasproperty(st.dyn, :gx) ? copy(st.dyn.gx) : zeros(3)); hz.xcq .= st.dyn.xd; hz.pf .= st.dyn.pd; _BARYFRAME[gs] = true
    end
    hz.a = st.hz_a; hz.acc_valid = false
    exact = hasproperty(st, :acc) && st.acc !== nothing
    lphi = exact ? _save_level_phi(hz.hier) : nothing                       # the checkpoint's level potentials (the recompute below overwrites them)
    hybrid_compute_accel!(hz, st.hz_a)                                      # re-derives the frame, the deposits, the force fields ...
    if exact       # ... and then the carried state of the last step is put back: the particle accelerations, the top-grid and level potentials
        be = hz.hier.be
        _restore_level_phi!(hz.hier, lphi)
        copyto!(hz.φ, to_device(be, st.phitop, eltype(hz.φ)))
        hasproperty(st, :tops) && for (d, h) in zip((hz.g1, hz.g2, hz.g3, hz.rhoext, hz.rhos), st.tops); copyto!(d, to_device(be, h, eltype(d))); end
        ps2 = get(_PSTREAM, hz, nothing)
        if ps2 !== nothing
            _ps_flush!(ps2); _ps_sync!(ps2); _psg_unsort!(ps2)
            for (i, k) in enumerate((:ax, :ay, :az)); copyto!(ps2.main.host[k], st.acc[i]); end
        else
            for (i, k) in enumerate((:ax, :ay, :az)); copyto!(getfield(hz, k), to_device(be, st.acc[i], eltype(getfield(hz, k)))); end
        end
        hz.acc_valid = true
    end
    return gs
end


# ── adaptive regrid trigger ───────────────────────────────────────────────────────────────────────────────────────────────────────────────────────
# Replaces the fixed cadence (`regrid_every`, 1 in the collapse runs) by a test that GUARANTEES the refinement criteria hold on the mesh every step starts with.
#   The regrid BUILDS the mesh with every threshold tightened by (1 + build_margin) (anticipates the growth), the trigger CHECKS with the tighter-than-build `margin` <= build_margin, so a
#   regrid is only needed once the fields have grown by (1+build_margin)/(1+margin) (guarantee: with margin >= 0 the criteria hold on the mesh every step starts with).
#   The test runs the regrid's own criterion flags (`_criterion_flags`: gas density, DM / tier / must-refine presence, gas Jeans) with every threshold tightened by (1 + margin)
#   (λ_J/Δx < N_J (1+margin), ρ > ρ_thr / (1+margin), ...) and asks whether any flagged cell is a LEAF (not covered by a finer level) on a refinable level inside the zoom spheres.
#   If none, the mesh a regrid would build refines nothing new (only derefinement / buffer changes are skipped), so every criterion holds with the margin.  If some, regrid (the old path).
#   Additional triggers: (b) the max gas density on any level grew by > `growth` since the last regrid; (d) `maxint` steps since the last regrid.  Streamed levels: always regrid.
# The checks are device reductions (flag kernel + coverage mask), nothing but one count per level goes to the host.
mutable struct RegridTrigger
    margin::Float64; build_margin::Float64; growth::Float64; maxint::Int; verify::Bool
    born::Dict{Int,Set{Any}}
    vlog::Vector{Any}
    fullevery::Int; since_full::Int; streak::Int; go::Bool
    last::Int; dref::Vector{Float64}
    nchk::Int; nreg::Int; reasons::Dict{Symbol,Int}; tchk::Float64; nviol_skipped::Int
end
RegridTrigger(; margin = 0.05, build_margin = 0.25, growth = 1.5, maxint = 16, verify = false, fullevery = 1, backoff = true) = RegridTrigger(margin, build_margin, growth, maxint, verify, Dict{Int,Set{Any}}(), Any[], fullevery, 0, backoff ? 0 : -(10^9), false, -1, Float64[], 0, 0, Dict{Symbol,Int}(), 0.0, 0)
const _RGTRIG = IdDict{Any,RegridTrigger}()
set_adaptive_regrid!(gs; kw...) = (_RGTRIG[gs] = RegridTrigger(; kw...))
clear_adaptive_regrid!(gs) = delete!(_RGTRIG, gs)
regrid_trigger(gs) = get(_RGTRIG, gs, nothing)
# exact restart: the trigger's decision state (born sets, last regrid step, growth reference, streak, ...) is carried through the checkpoint
regrid_trigger_snapshot(gs) = (t = get(_RGTRIG, gs, nothing); t === nothing ? nothing : deepcopy(t))
# exact restart: the regrid bookkeeping that lives outside the trigger -- the level birth registry (newlev_delay gate) and the no-change regrid streak (regrid skipping)
regrid_misc_snapshot(gs) = (; lev_born = copy(_LEV_BORN), rgfix = get(_RGFIX, gs.hz, 0))
function regrid_misc_apply!(gs, snap)
    snap === nothing && return false
    empty!(_LEV_BORN); merge!(_LEV_BORN, snap.lev_born); _RGFIX[gs.hz] = snap.rgfix
    return true
end
function regrid_trigger_apply!(gs, snap)
    t = get(_RGTRIG, gs, nothing); (t === nothing || snap === nothing) && return false
    for f in (:born, :vlog, :fullevery, :since_full, :streak, :go, :last, :dref, :nchk, :nreg, :reasons, :tchk, :nviol_skipped)
        setfield!(t, f, deepcopy(getfield(snap, f)))
    end
    return true
end

function _scaled_policy(pol::BlockRefinementPolicy, m::Real)
    kw = Dict{Symbol,Any}(f => getfield(pol, f) for f in fieldnames(BlockRefinementPolicy))
    kw[:dthresh] = pol.dthresh / (1 + m); kw[:dm_thresh] = pol.dm_thresh / (1 + m); kw[:must_refine_thr] = pol.must_refine_thr / (1 + m); kw[:jeans_ncells] = pol.jeans_ncells * (1 + m)
    return BlockRefinementPolicy(; kw...)
end

"""
Exact refinability of each (octant, slot) of level l: device UInt8 (9 x cap; row 9 = 0 = non-interior cell).  A flagged cell of octant o of block s can only be refined if the regrid keeps the child block
that holds it: its centre inside the depth-shrunk zoom spheres of child level l+1 (the very filter of `regrid!`, same arithmetic), and the new-level rate limit (`newlev_delay`) is not closed.  Cells whose child
block is dropped by these filters are LEGITIMATELY unrefinable: the check excludes them explicitly (they are not lag).  (The cap `Lcap`/`lmax` is excluded by the level loop; the Jeans region by the flags.)
"""
function _zoom_octant_mask(hier::AMRHierarchy, pol::BlockRefinementPolicy, l::Int)
    lev = hier.levels[l + 1]; lc = l + 1; B = hier.B; Bh = B ÷ 2
    h = zeros(UInt8, 9, lev.cap)
    Pc = level_period(hier.nbase, lc)
    function reff(zr, zl)
        mg = 0.0
        for k in (zl + 1):lc; mg += sqrt(3.0) * (B + hier.ng + pol.nbuf) / (hier.nbase[1] * 2.0^(k - 1)); end
        max(zr - mg, 0.0)
    end
    s1 = (pol.zoom_r > 0 && lc >= pol.zoom_lmin) ? reff(pol.zoom_r, pol.zoom_lmin)^2 : Inf
    s2 = (pol.zoom_r2 > 0 && lc >= pol.zoom_lmin2) ? reff(pol.zoom_r2, pol.zoom_lmin2)^2 : Inf
    newlev = lc + 1 > length(hier.levels) || isempty(hier.levels[lc + 1].live)
    delayed = pol.newlev_delay > 0 && newlev && Int(hier.nstep[1]) - get(_LEV_BORN, l, typemin(Int) ÷ 2) < pol.newlev_delay
    for s in lev.live
        delayed && continue
        for o in 0:7
            off = ntuple(d -> Int16(((o >> (d - 1)) & 1) * Bh), 3)
            org = child_origin(lev.meta[s].origin, off, Pc); d2 = 0.0
            for d in 1:3
                x = (Float64(org[d]) + B / 2) / Float64(Pc[d]); δ = abs(x - pol.zoom_center[d]); δ = min(δ, 1.0 - δ); d2 += δ * δ
            end
            h[o + 1, s] = (d2 <= s1 && d2 <= s2) ? 0x01 : 0x00
        end
    end
    return to_device(lev.be, h, UInt8)
end
const _OCTPAT = IdDict{Any,Any}()
"device Int32 per local cell: octant 1..8 of an interior cell, 9 for ghost cells"
function _octant_pattern(lev)
    get!(_OCTPAT, (lev.be, lev.B, lev.ng, lev.stride)) do
        B = lev.B; ng = lev.ng; nd = lev.nd; Bh = B ÷ 2; v = fill(Int32(9), lev.stride)
        for k in 0:B-1, j in 0:B-1, i in 0:B-1
            v[((k + ng) * nd + (j + ng)) * nd + (i + ng) + 1] = Int32(1 + (i >= Bh) + 2 * (j >= Bh) + 4 * (k >= Bh))
        end
        to_device(lev.be, v, Int32)
    end
end

"number of flagged leaf cells (margin-tightened criteria) over the refinable levels; streamed particles and streamed grid levels are handled (gaszoom-stream G3/G5)"
function _criterion_violations(gs, margin::Real, a::Real; report = nothing)
    hz = gs.hz; hier = gs.hier; pol0 = hz.policy
    pol = margin == 0 ? pol0 : _scaled_policy(pol0, margin)
    tref = get(_TIERREF, hz, nothing)
    kw = tref === nothing ? (;) : (static_parts = tref.static_parts, static_mass_code = tref.static_mass)
    hasproperty(gs, :gc) && set_jeans_efix!(gs.gc, a, hier.gamma)
    jc = pol0.jeans_ncells > 0 ? 8π^2 * hier.gamma * (hier.gamma - 1) / (3 * hz.spec.Ωm * a) : 0.0
    jc > 0 && (kw = merge(kw, (jeans_coef = Float64(jc), jeans_efix = 0.0)))
    ps_ = get(_PSTREAM, hz, nothing)
    if ps_ !== nothing                         # gaszoom-stream: streamed particles — the same driving selection as `_do_regrid!` (a class of the pinned store), flags deposited tile by tile
        kw = merge(kw, (parts = PSel(ps_, ps_.main, _PS_X, ps_.fine ? :mfine : :mass), mass_code = 0.0))
    elseif hz.fine_idx === nothing
        kw = merge(kw, (parts = hz.parts, mass_code = hz.mass))
    else
        ix = hz.fine_idx; pt = hz.parts
        kw = merge(kw, (parts = (px = pt.px[ix], py = pt.py[ix], pz = pt.pz[ix], vx = pt.vx[ix], vy = pt.vy[ix], vz = pt.vz[ix]), mass_code = hz.mass[ix]))
    end
    return _flag_violations(hier, pol0, pol, kw; report)
end

"flagged LEAF cells (criterion flags of `pol`, refinable child block, not covered by a finer level) on the levels `regrid!` refines from; the core of `_criterion_violations`, usable on a bare hierarchy"
_fuse_trigger() = get(ENV, "BAM_FUSE_TRIGGER", "1") == "1"      # read at run time (a const Ref would be baked at precompile)
const _TRIG_STATIC = IdDict{Any,Any}()       # hier -> Dict(key => (topo, dm copy)): the deposits of the FROZEN static selections (sub stores), a function of the mesh alone
_trig_topo(lev) = (lev.cap, length(lev.live), hash(Origin[lev.meta[s].origin for s in lev.live]), hash(Array(lev.live)))
"""
Trigger deposits of streamed particles.  The criterion of every level used to deposit its own selection (one pass over the particle store per level: 6 passes = 96 B/particle of PCIe per check at lstat 5).
Here (i) the adaptive levels (live positions of the main store) are deposited in ONE pass (same kernels per level, tile by tile) and (ii) the static levels (frozen sub stores: positions and masses
never change) reuse the dm array of their last deposit while the level's mesh is unchanged.  Returns the levels whose `lev.dm` is filled (`predone`).
"""
function _ps_trigger_deposits!(hier::AMRHierarchy, pol::BlockRefinementPolicy, kw, ltop::Int)
    done = Set{Int}()
    parts = get(kw, :parts, nothing)
    (_fuse_trigger() && parts isa PSel && get(kw, :conf_parts, nothing) === nothing) || return done
    ps = parts.ps; (ps.pb !== nothing && ps.pb.active) && return done
    sp_f = get(kw, :static_parts, nothing); cache = get!(() -> Dict{Any,Any}(), _TRIG_STATIC, hier)
    adapt = Int[]; sadapt = Int[]
    for l in 0:ltop
        lev = hier.levels[l + 1]; isempty(lev.live) && continue
        isstr = _isstreamed(lev)
        ismr = pol.dm_criterion && pol.must_refine_lmax > 0 && l < pol.must_refine_lmax
        sp = sp_f isa Function ? sp_f(l) : sp_f
        dparts = (ismr && sp !== nothing) ? sp : parts
        (pol.dm_criterion && dparts isa PSel && l <= _plmax_default(hier)) || continue
        if dparts.st === ps.main
            dparts === parts || (dparts.pos == parts.pos && dparts.mass == parts.mass) || continue
            isstr ? push!(sadapt, l) : push!(adapt, l)      # M6: streamed levels deposit in one batched sweep (below)
        elseif isstr
            continue                                        # a streamed level with a static sub-store selection deposits chunk-wise in `_stream_criterion!`
        else
            key = (l, objectid(dparts.st), dparts.pos, dparts.mass); topo = _trig_topo(lev); n = lev.cap * lev.stride; e = get(cache, key, nothing)
            if e !== nothing && e.topo == topo
                length(lev.dm) < n && (lev.dm = device_zeros(lev.be, Float32, (n,)))
                copyto!(view(lev.dm, 1:n), e.dm)
            else
                _ps_deposit_level!(hier, l, dparts)
                cache[key] = (; topo, dm = copy(view(lev.dm, 1:n)))
            end
            push!(done, l)
        end
    end
    if !isempty(sadapt)
        sel = PSel(ps, ps.main, parts.pos, parts.mass)
        if _psg_batch_ok(hier, sadapt)
            _stream_deposit_ps_levels!(hier, sadapt, sel)
        else
            for l in sadapt; _stream_deposit_ps!(hier, l, sel); end
        end
        union!(done, sadapt)
    end
    if !isempty(adapt)
        p1, p2, p3 = parts.pos
        for l in adapt; _dm_prepare!(hier, l); end
        (parts.st === ps.main && p1 === :px) && _ps_flush!(ps; positions = true)
        _ps_pass!(ps, parts.st, [p1, p2, p3, parts.mass], Symbol[]; tag = :ps_deposit) do t, r, k
            for l in adapt; _dm_deposit_views!(hier, l, t[p1], t[p2], t[p3], t[parts.mass]); end
        end
        for l in adapt; _dm_fold!(hier, l); end
        union!(done, adapt)
    end
    return done
end
"""
M13: the coverage mask of a STREAMED level as a chunk-wise provider `(ch, cl) -> view` (the level-wide mask `_cov_mask!` is `cap × stride` bytes per level, 1.7 GiB at
1 M blocks, kept on the device for ever).  The mask of a chunk is painted from the restriction jobs of the children under it (the chunk branch of `_cov_mask!`), into one shared
scratch; values identical to the corresponding slice of the level-wide mask.  `BAM_STREAM_COVCHUNK=0` restores the level-wide mask.
"""
function _cov_mask_chunks(hier::AMRHierarchy, l::Int)
    get(ENV, "BAM_STREAM_COVCHUNK", "1") == "1" || return _cov_mask!(hier, l)
    lev = hier.levels[l + 1]; be = lev.be; ss = _stream(lev)
    clev = l + 2 <= length(hier.levels) ? hier.levels[l + 2] : nothing
    haschild = clev !== nothing && !isempty(clev.live)
    cb = ss.cb; byc = [Int[] for _ in ss.chunks]
    chunk_of = _st_chunk_of(ss)
    haschild && for s in clev.live; push!(byc[chunk_of(clev.meta[s].parent)], s); end
    stride = lev.stride
    return function (ch, cl)
        n = ch.n * stride
        cm = _st_gbuf!(be, :covmask, UInt8, n); fill!(view(cm, 1:n), 0x00)
        kids = byc[ch.c]
        if !isempty(kids)
            Bh = clev.B ÷ 2; acc = _JobAcc(length(kids))
            for s in kids
                m = clev.meta[s]; p = Int(m.parent)
                _push_job!(acc, typeof(m.parent)(p - ch.s0 + 1), s, ntuple(d -> lev.ng + Int(m.offset[d]), 3), ntuple(_ -> clev.ng, 3), ntuple(_ -> Bh, 3))
            end
            res = to_device_table(be, _finish(acc))
            res.total > 0 && _rect_paint_k!(be)(cm, res.jobs, res.cellstart, Int32(res.njobs), Int32(lev.nd), Int32(lev.stride); ndrange = res.total)
        end
        return view(cm, 1:n)
    end
end
function _flag_violations(hier::AMRHierarchy, pol0::BlockRefinementPolicy, pol::BlockRefinementPolicy, kw; report = nothing, only_level = nothing)
    ltop = min(min(pol.lmax, hier.Lcap) - 1, length(hier.levels) - 1)
    nv = 0
    predone = only_level === nothing ? _ps_trigger_deposits!(hier, pol, kw, ltop) : Set{Int}()
    for l in (only_level === nothing ? (0:ltop) : (only_level:only_level))
        lev = hier.levels[l + 1]; isempty(lev.live) && continue
        if _isstreamed(lev)                                  # gaszoom-stream G3: chunk-wise count, nothing is gathered
            cm = _cov_mask_chunks(hier, l); om = _zoom_octant_mask(hier, pol0, l)
            nvl = _stream_criterion!(hier, l, pol; kw..., violations = (cm, om, _octant_pattern(lev)), predone = l in predone)
            nv += nvl
            nothing
            continue
        end
        F, cnt = _criterion_flags(hier, l, pol; kw..., predone = l in predone)
        sum(cnt) == 0 && continue
        cm = _cov_mask!(hier, l); om = _zoom_octant_mask(hier, pol0, l)
        Fm = reshape(F, lev.stride, :); Cm = reshape(cm, lev.stride, :)
        V = (Fm .!= 0x00) .& (Cm .== 0x00) .& (om[_octant_pattern(lev), :] .!= 0x00)
        nv += Int(count(V))
        report === nothing || !any(V) || report(l, Array(V), pol0)
    end
    return nv
end

"""
    cap_jeans_violations(gs, a) -> (n, lcap)

Cap-level guard: number of Jeans-flagged leaf cells (λ_J/Δx < jeans_ncells, the regrid's own gas-Jeans flag at margin 0, restricted to the Jeans region and the zoom spheres, no density / DM terms) on the
CAP level `lcap = min(pol.lmax, Lcap)` -- the level `_flag_violations` never examines because it cannot be refined.  n > 0 means the Jeans criterion is violated on the finest allowed mesh.
`(0, lcap)` when the cap level is not populated yet or the Jeans criterion is off.
"""
function cap_jeans_violations(gs, a::Real)
    hz = gs.hz; hier = gs.hier; pol0 = hz.policy
    lcap = min(pol0.lmax, hier.Lcap)
    (pol0.jeans_ncells > 0 && lcap <= length(hier.levels) - 1 && !isempty(hier.levels[lcap + 1].live)) || return (0, lcap)
    kw = Dict{Symbol,Any}(f => getfield(pol0, f) for f in fieldnames(BlockRefinementPolicy))
    kw[:dthresh] = Inf; kw[:dm_criterion] = false; kw[:dm_thresh] = 0.0; kw[:must_refine_lmax] = 0
    pol = BlockRefinementPolicy(; kw...)
    hasproperty(gs, :gc) && set_jeans_efix!(gs.gc, a, hier.gamma)
    jc = 8π^2 * hier.gamma * (hier.gamma - 1) / (3 * hz.spec.Ωm * a)
    n = _flag_violations(hier, pol0, pol, (; jeans_coef = Float64(jc), jeans_efix = 0.0); only_level = lcap)
    return (n, lcap)
end

# M20: leaf-cell Jeans diagnostic of ONE resident level.  Per cell of a live block (interior, not covered by a finer level, block inside the Jeans region) with rho > rho_floor:
# count the cells with rho > thr (lamJ(T_J)/dx < NJ, the cold-T term of `_flag_k!`) and write rho (else 0) for the max reduction.
@kernel function _jleaf_k!(cnt, rho_out, @Const(D), @Const(Dsc), @Const(cov), @Const(live_d), @Const(jon), thr::Float32, rfloor::Float32,
                           B::Int32, ng::Int32, nd::Int32, stride::Int32)
    t = @index(Global)
    t0 = Int32(t) - Int32(1)
    B3 = B * B * B
    bi = t0 ÷ B3; c = t0 % B3
    @inbounds begin
        slot = live_d[bi + Int32(1)]
        base = (slot - Int32(1)) * stride
        i = c % B + ng; j = (c ÷ B) % B + ng; k = c ÷ (B * B) + ng
        idx = base + _lidx(i, j, k, nd)
        if cov[idx] == 0x00 && jon[slot] != 0x00
            ρ = Float32(D[idx]) * Dsc[slot]
            if ρ > rfloor
                rho_out[idx] = ρ
                ρ > thr && (KA.@atomic cnt[slot] += Int32(1))
            end
        end
    end
end
"""
    jeans_leaf_stats(hier, l, pol; jeans_coef, jeans_efix) -> (nviol, lamdx_min, nlev)

M20 diagnostic: over the LEAF cells of the resident level `l` inside the Jeans region (rho above the policy's Jeans density floor): the number of cells with
lambda_J(T_J)/dx < `pol.jeans_ncells` (T_J via `jeans_efix`, or the global `JEANS_EFIX`) and the minimum lambda_J/dx (Inf when no cell qualifies).
`nlev` = 0 for a streamed / empty level (not evaluated).
"""
function jeans_leaf_stats(hier::AMRHierarchy, l::Int, pol::BlockRefinementPolicy; jeans_coef::Real, jeans_efix::Real = 0.0)
    lev = hier.levels[l + 1]
    (isempty(lev.live) || _isstreamed(lev) || isempty(lev.Ge)) && return (0, Inf, 0)
    ef = JEANS_EFIX[] > 0 ? JEANS_EFIX[] : Float64(jeans_efix)
    ef > 0 || return (0, Inf, 0)
    dx = level_dx(hier, l)
    thr = Float32(Float64(jeans_coef) * ef / (pol.jeans_ncells * dx)^2)
    be = lev.be
    cnt = device_zeros(be, Int32, (lev.cap,)); rho = device_zeros(be, Float32, (lev.cap * lev.stride,))
    cov = _cov_mask!(hier, l); jon = _jeans_block_mask(hier, l)
    _jleaf_k!(be)(cnt, rho, lev.D, lev.Dsc, cov, lev.live_d, jon, thr, Float32(pol.jeans_rho_floor), Int32(lev.B), Int32(lev.ng), Int32(lev.nd), Int32(lev.stride);
                  ndrange = length(lev.live) * lev.B^3)
    nv = Int(sum(Array(cnt))); rmx = Float64(maximum(rho))
    return (nv, rmx > 0 ? sqrt(Float64(jeans_coef) * ef / rmx) / dx : Inf, 1)
end

function _level_rhomax(hier)
    r = zeros(length(hier.levels))
    for l in 0:length(hier.levels)-1
        lev = hier.levels[l + 1]; isempty(lev.live) && continue
        mx = _isstreamed(lev) ? vec(maximum(reshape(hostpool(hier, lev, :D), lev.stride, :); dims = 1)) : Array(vec(maximum(reshape(lev.D, lev.stride, :); dims = 1))); ds = Array(lev.Dsc)
        r[l + 1] = maximum(Float64(mx[Int(s)]) * Float64(ds[Int(s)]) for s in lev.live)
    end
    return r
end

function _regrid_due!(gs, trig::RegridTrigger, a)
    hz = gs.hz; hier = gs.hier; t0 = time(); trig.nchk += 1
    reason = :none
    trig.go = false
    if trig.last < 0; reason = :first
    elseif hz.nstep - trig.last >= trig.maxint; reason = :maxint
    elseif trig.streak >= 3 && trig.nchk % 4 != 0; reason = :streak        # every-step phase: skip the (wasted) check except every 4th step
    else
        update_jeans_region!(gs)
        rm = _level_rhomax(hier)
        get(ENV, "BAM_NSUBDBG", "0") == "1" && println("RGDBG nstep=", hz.nstep, " last=", trig.last, " rhomax=", rm[1:min(end, 8)], " dref=", trig.dref[1:min(end, 8)])
        for l in 1:min(length(rm), length(trig.dref))
            trig.dref[l] > 0 && rm[l] > trig.growth * trig.dref[l] && (reason = :growth; break)
        end
        if trig.verify && get(ENV, "GAS_RGLADDER", "0") == "1"      # diagnostic: violation counts at a ladder of margins on the state the step ends with (before the regrid decision)
            push!(trig.vlog, (hz.nstep, :pre, Tuple(_criterion_violations(gs, m, a) for m in (0.0, 0.02, 0.05, 0.1, 0.2))))
        end
        if reason === :none
            nv = _criterion_violations(gs, trig.margin, a)
            nv === nothing ? (reason = :stream) : (nv > 0 && (reason = :criteria))
        end
    end
    if reason === :criteria || reason === :streak
        trig.streak += 1
        if trig.since_full + 1 < trig.fullevery; trig.go = true; trig.since_full += 1; else; trig.since_full = 0; end      # grow-only regrids between full ones
    elseif reason !== :none
        trig.since_full = 0; trig.streak = 0
    else
        trig.streak = 0
    end
    trig.tchk += time() - t0
    trig.reasons[reason] = get(trig.reasons, reason, 0) + 1
    return reason !== :none
end
# M14: (what, round) hook of the cascade for an external sampling profiler (the driver wrapper installs Profile when BAM_RGPROFILE=1)
const RGPROFILE_HOOK = Ref{Any}(nothing)
# M15: host garbage guard.  Julia's collector triggers on allocation volume scaled by the live heap, so with a ~1.5 TB heap hundreds of GB of dead arrays can sit uncollected; CUDA.jl's maybe_collect used to
# run young collections often enough to hide that, and it is switched off for streamed runs (GAS_CUDA_GC_EARLY).  At the heavy host points (cascade round start, before the accel of a new mesh)
# run ONE full collection when MemAvailable is below BAM_HOSTGC_GIB (default 320 GiB; 0 = never).  Returns true when it collected.
function _host_avail_gib()
    try
        for l in eachline("/proc/meminfo"); startswith(l, "MemAvailable:") && return parse(Int, split(l)[2]) / 2^20; end
    catch; end
    return Inf
end
function _host_gc_if_low!(what::AbstractString = "")
    thr = parse(Float64, get(ENV, "BAM_HOSTGC_GIB", "320"))
    thr > 0 || return false
    av = _host_avail_gib(); av < thr || return false
    t0 = time(); GC.gc(true); av2 = _host_avail_gib()
    @printf("   HOSTGC %s: MemAvailable %.0f -> %.0f GiB (full GC %.1f s)\n", what, av, av2, time() - t0); flush(stdout)
    return true
end
# M15: called (no arguments) after a complete regrid (cascade + trigger bookkeeping), before the step's kicks; the driver uses it to checkpoint the first regridded state
const RG_DONE_HOOK = Ref{Any}(nothing)
"""
Cascade closure.  One regrid refines a level only below the cells flagged on the mesh it STARTED from: a block it creates at level l+1 cannot be flagged (-> level l+2 children) before it exists, so the
criteria can lag one level per regrid there (measured: 1-6 flagged cells in the freshly born L5 blocks, 5 of 50 early steps, zoom spheres NOT involved).  After every regrid the trigger's own check (margin) is
repeated and the regrid re-run (build margin, new blocks inherit their data from the parent as in any regrid) until it passes: at most `Lcap` rounds (each round can only add one level), stops early when a round
changes no block (then the remaining flagged cells are legitimately unrefinable: child block outside the zoom spheres / new-level rate limit, which `_criterion_violations` already excludes exactly).
"""
function _regrid_cascade!(gs, trig::RegridTrigger, a, jc)
    hz = gs.hz; hier = gs.hier
    for it in 1:max(hier.Lcap, 1)
        _tc = time()
        _host_gc_if_low!("cascade round $it")
        RGPROFILE_HOOK[] === nothing || RGPROFILE_HOOK[](:start, it)
        nv = _criterion_violations(gs, trig.margin, a)
        _tc = _rgp("cascade round $it: _criterion_violations (nviol $nv)", _tc)
        (nv === nothing || nv == 0) && (RGPROFILE_HOOK[] === nothing || RGPROFILE_HOOK[](:stop, it); return it - 1)
        nb0 = [length(l.live) for l in hier.levels]; sig0 = [hash(sort!(Origin[l.meta[s].origin for s in l.live])) for l in hier.levels]
        haskey(ENV, "BAM_RGSTAT") && (println("CASCADE round ", it, " step ", hz.nstep, " nviol ", nv, " blocks ", nb0); flush(stdout))
        _do_regrid!(hz, get(_TIERREF, hz, nothing); jeans_coef = jc, grow_only = trig.go, margin = trig.build_margin)
        _tc = _rgp("cascade round $it: _do_regrid! TOTAL", _tc)
        RGPROFILE_HOOK[] === nothing || RGPROFILE_HOOK[](:stop, it)
        nb1 = [length(l.live) for l in hier.levels]; sig1 = [hash(sort!(Origin[l.meta[s].origin for s in l.live])) for l in hier.levels]
        trig.reasons[:cascade] = get(trig.reasons, :cascade, 0) + 1
        _rgp("cascade round $it: bookkeeping (sig hashes)", _tc)
        nb0 == nb1 && sig0 == sig1 && (trig.reasons[:cascade_stuck] = get(trig.reasons, :cascade_stuck, 0) + 1; return it)
    end
    return hier.Lcap
end
function _regrid_done!(gs, trig::RegridTrigger)
    trig.last = gs.hz.nstep; trig.nreg += 1; trig.dref = _level_rhomax(gs.hier)
end
"""
Where are the residual flagged leaf cells?  (GAS_RGWHERE diagnostic.)  One line per violating cell (up to 12 per level): global cell, distance to the zoom centre vs the regrid's depth-shrunk keep
radius for the child level (sphere 1 / 2), and `born` = the cell's block did not exist before this step's regrid (its flag could only be evaluated once the regrid created it: cascade lag).
"""
function _violation_where(gs, l::Int, V, pol, born)
    hier = gs.hier; lev = hier.levels[l + 1]; lc = l + 1; B = hier.B; ng = lev.ng; nd = lev.nd
    function reff(zr, zl)
        mg = 0.0
        for k in (zl + 1):lc; mg += sqrt(3.0) * (B + hier.ng + pol.nbuf) / (hier.nbase[1] * 2.0^(k - 1)); end
        max(zr - mg, 0.0)
    end
    r1 = (pol.zoom_r > 0 && lc >= pol.zoom_lmin) ? reff(pol.zoom_r, pol.zoom_lmin) : Inf
    r2 = (pol.zoom_r2 > 0 && lc >= pol.zoom_lmin2) ? reff(pol.zoom_r2, pol.zoom_lmin2) : Inf
    Pc = ntuple(d -> hier.nbase[d] * 2^lc, 3); P = ntuple(d -> hier.nbase[d] * 2^l, 3)
    n = 0
    for ci in findall(V)
        n += 1; n > 12 && break
        li, slot = Tuple(ci); r = li - 1; i = r % nd; j = (r ÷ nd) % nd; k = r ÷ (nd * nd)
        o = lev.meta[slot].origin
        g = (Int(o[1]) + i - ng, Int(o[2]) + j - ng, Int(o[3]) + k - ng)                      # global level-l cell
        # child block (level lc, B cells) that must hold the cell's refinement
        co = ntuple(d -> fld(2 * g[d], B) * B, 3)
        d2 = 0.0
        for d in 1:3; x = (co[d] + B / 2) / Pc[d]; δ = abs(x - pol.zoom_center[d]); δ = min(δ, 1 - δ); d2 += δ * δ; end
        dd = sqrt(d2)
        xc = ntuple(d -> (g[d] + 0.5) / P[d], 3)
        println("   RGWHERE L", l, " cell ", g, " x=", round.(xc; digits = 5), " childblk-centre d=", round(dd; sigdigits = 4), " keep r1=", round(r1; sigdigits = 4), " r2=", round(r2; sigdigits = 4),
                " in1=", dd <= r1, " in2=", dd <= r2, " born=", !(o in get(born, l, Set{Any}())), " Lcap=", hier.Lcap, " lmax=", pol.lmax)
    end
end
"verification (GAS verify mode): strict (margin 0) violation count on the mesh the step starts with; must be 0"
function _regrid_verify!(gs, trig::RegridTrigger, a)
    nv = _criterion_violations(gs, 0.0, a)
    nv === nothing && return nothing
    if nv > 0 && get(ENV, "GAS_RGWHERE", "0") == "1"
        println("   RGWHERE step ", gs.hz.nstep, ": ", nv, " flagged leaf cells; regrid this step: ", trig.last == gs.hz.nstep)
        _criterion_violations(gs, 0.0, a; report = (l, V, pol) -> _violation_where(gs, l, V, pol, trig.born))
    end
    push!(trig.vlog, (gs.hz.nstep, :post, nv))
    nv > 0 && (trig.nviol_skipped += 1)
    trig.reasons[nv > 0 ? :verify_violation : :verify_ok] = get(trig.reasons, nv > 0 ? :verify_violation : :verify_ok, 0) + 1
    return nv
end
