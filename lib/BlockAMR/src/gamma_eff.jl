# gamma_eff.jl — per-cell effective adiabatic index Γ₁(x_H2, T) for the RK2 hydro.
#
# The hydro (kernels.jl) closes P = (γ−1)·Ge with ONE constant γ = 5/3.  Where H₂ carries a share of the particles
# (f_H2 > 0.1 in the collapsing core) rotation (and, above ~2000 K, vibration) make the true index
# Γ₁ = 1 + (n_other + n_H2) / (1.5 n_other + Γ_H2⁻¹(T) n_H2) fall to ~1.4, so the constant overestimates P/(ρe) by up to ~65 %.
#
# With `set_gamma_eff!` every RK2 stage first evaluates Γ₁ in every cell of the level (ghosts included) from the stage-input
# state (ρ, Ge, the HII and H2 species) with the SAME relation the chemistry inverts for T:
#   :onepass  (default; chem_level! without highdens: `ChemistryKernels.gas_temperature`) — T_raw = (5/3−1)ρe/(k n_tot),
#             Γ₁ = 1 + n_tot/(n_H2 Γ⁻¹_H2(T_raw) + 1.5 n_other) (the Γ⁻¹_H2 gate nH2 > 1e-3 n_other as in the chemistry), so that
#             T = P/(k n_tot) with P = (Γ₁−1)ρe is EXACTLY the chemistry's temperature;
#   :exact    (chem_level!(highdens = …), the dense path: `_temperature_dense`) — Γ₁ at the self-consistent T (12 fixed-point
#             iterations on the H2 term), identical to `gamma_eff`.
# Γ₁ is a per-cell label frozen over the stage; the Riemann problem uses Γ_L, Γ_R of the two cells on either side of a face
# (HLLC needs only E_K = P_K/(Γ_K−1) + KE and c_K = sqrt(Γ_K P_K/ρ_K): exact for different ideal gases on the two sides),
# the cell update P_c div u uses its own Γ, the CFL signal speed its own c_s.  Off ⇒ every kernel takes the old scalar path
# (`Val(false)`), bit-identical.  CTU / streamed levels are not supported with it (error).
import KernelAbstractions as _KAg

mutable struct GammaEffCfg
    mode::Symbol
    fh::Float64
    du::Float64          # code density -> g cm^-3
    vu2::Float64         # code specific energy -> erg g^-1  ((length_units/time_units)^2)
    gmin::Float32
end
const GAMMAEFF = Ref{Any}(nothing)
const _GMTOKEN = Ref{Any}(nothing)      # (level id, buffer, serial): the scratch holds Γ₁ of this stage input
const _GMSERIAL = Ref(0)

"""
    set_gamma_eff!(; fh = 0.76, du, vu2, mode = :onepass, gmin = 1.1)

Switch the RK2 hydro to the per-cell Γ₁(x_H2, T).  `du`/`vu2` convert code density / specific energy to cgs (the gas driver keeps them
current each step: `set_gamma_eff_units!`); `fh` = hydrogen mass fraction.  `clear_gamma_eff!()` restores the constant γ.
"""
function set_gamma_eff!(; fh::Real = 0.76, du::Real = 1.0, vu2::Real = 1.0, mode::Symbol = :onepass, gmin::Real = 1.1)
    mode in (:onepass, :exact) || error("set_gamma_eff!: mode must be :onepass or :exact")
    GAMMAEFF[] = GammaEffCfg(mode, Float64(fh), Float64(du), Float64(vu2), Float32(gmin)); _GMTOKEN[] = nothing
    return nothing
end
clear_gamma_eff!() = (GAMMAEFF[] = nothing; _GMTOKEN[] = nothing; nothing)
"Update the unit conversions of the active per-cell Γ₁ (no-op when off)."
function set_gamma_eff_units!(; du::Real, vu2::Real, fh::Real = NaN)
    c = GAMMAEFF[]; c === nothing && return nothing
    c.du = Float64(du); c.vu2 = Float64(vu2); isnan(fh) || (c.fh = Float64(fh)); _GMTOKEN[] = nothing
    return nothing
end
gamma_eff_active() = GAMMAEFF[] !== nothing

# Γ₁ of one cell from cgs state.  ρ [g cm^-3], e [erg g^-1] (specific internal), X_HII, X_H2 mass fractions (u16-decoded).
@inline function _gamma1_cell(ρ::Float32, e::Float32, XHII::Float32, XH2::Float32, fh::Float32, mode::Val{M}) where {M}
    kB = Float32(ChemistryKernels.KBOLTZ); mh = Float32(ChemistryKernels.MH); tiny = 1.0f-20
    ok = (ρ > 1.0f-35) & (e > tiny)
    d = max(ρ, 1.0f-35) / mh
    yHII = XHII * d; yH2I = XH2 * d
    yHI = max(fh * d - yHII - yH2I, tiny)
    yHeI4 = (1.0f0 - fh) * d / 4.0f0
    n_no = yHeI4 + tiny + tiny + yHI + yHII + tiny + yHII          # He, He+, He++, HI, HII, H-, e (as gas_temperature's call)
    nH2 = yH2I / 2.0f0 + tiny
    n_tot = n_no + nH2
    ρe = max(ρ, 1.0f-35) * max(e, tiny)
    use_h2 = nH2 > 1.0f-3 * n_no
    Γinv(T) = (x = 6100.0f0 / T; x < 10.0f0 ? 0.5f0 * (5.0f0 + 2.0f0 * x * x * exp(x) / (expm1(x) * expm1(x))) : 2.5f0)
    if M === :onepass
        Traw = clamp((2.0f0 / 3.0f0) * ρe / (kB * n_tot), 1.0f0, 1.0f9)
        gH2 = use_h2 ? Γinv(Traw) : 2.5f0
        γ = 1.0f0 + n_tot / (nH2 * gH2 + n_no * 1.5f0)
    else
        T = clamp(ρe / (kB * (1.5f0 * n_no + 2.5f0 * nH2)), 1.0f0, 1.0f9)
        if use_h2
            for _ in 1:12
                T = clamp(ρe / (kB * (1.5f0 * n_no + Γinv(T) * nH2)), 1.0f0, 1.0f9)
            end
        end
        gH2 = use_h2 ? Γinv(T) : 2.5f0
        γ = 1.0f0 + n_tot / (1.5f0 * n_no + gH2 * nH2)
    end
    return ifelse(ok, γ, 5.0f0 / 3.0f0)
end

@kernel function _gm_fill_k!(gm, @Const(D), @Const(Ge), @Const(sp1), @Const(sp2), @Const(live_d), @Const(Dsc), @Const(Gsc),
                             du::Float32, vu2::Float32, fh::Float32, gmin::Float32, nd3::Int32, stride::Int32, mode::Val{M}) where {M}
    t = @index(Global)
    t0 = Int32(t) - Int32(1)
    bi = t0 ÷ stride; c = t0 % stride
    @inbounds begin
        slot = live_d[bi + Int32(1)]
        idx = (slot - Int32(1)) * stride + c + Int32(1)
        ρ = ifelse(c < nd3, Float32(D[idx]) * Dsc[slot], 0.0f0)       # padding cells and vacuum: ρ = 0 -> gamma 5/3
        e = Float32(Ge[idx]) * Gsc[slot] / max(ρ, 1.0f-30)
        XH = decode_log2sp(Float32, sp1[idx]); X2 = decode_log2sp(Float32, sp2[idx])
        g = _gamma1_cell(ρ * du, e * vu2, XH, X2, fh, mode)
        gm[idx] = ifelse(ρ > 0.0f0, min(max(g, gmin), 5.0f0 / 3.0f0), 5.0f0 / 3.0f0)
    end
end

"The per-cell Γ₁ scratch of level `lev` for the stage-input buffer `buf` (:R or :O): (gm, Val(true)); (dummy, Val(false)) when off."
function _gm_fill!(lev::Level, buf::Symbol)
    cfg = GAMMAEFF[]
    cfg === nothing && return (_gm_dummy(lev.be), Val(false))
    isempty(lev.live) && return (_gm_dummy(lev.be), Val(false))
    lev.nsp >= 2 || error("per-cell gamma_eff needs the HII and H2 species (nsp ≥ 2)")
    gm = shared_scratch(lev.be, :gamma_eff, Float32, lev.cap * lev.stride)
    D = buf === :R ? lev.D : lev.Do; Ge = buf === :R ? lev.Ge : lev.Geo
    sp = buf === :R ? lev.sp : lev.spo
    n = length(lev.live) * lev.stride
    _gm_fill_k!(lev.be)(gm, D, Ge, sp[1], sp[2], lev.live_d, lev.Dsc, lev.Gsc,
                        Float32(cfg.du), Float32(cfg.vu2), Float32(cfg.fh), cfg.gmin, Int32(lev.nd^3), Int32(lev.stride), Val(cfg.mode); ndrange = n)
    _GMSERIAL[] += 1; _GMTOKEN[] = (objectid(lev), buf, _GMSERIAL[])
    return (gm, Val(true))
end
"Like `_gm_fill!` but reuses the scratch when it already holds Γ₁ of (lev, buf) from this stage."
function _gm_ensure!(lev::Level, buf::Symbol)
    cfg = GAMMAEFF[]
    cfg === nothing && return (_gm_dummy(lev.be), Val(false))
    t = _GMTOKEN[]
    (t !== nothing && t[1] == objectid(lev) && t[2] === buf) && return (shared_scratch(lev.be, :gamma_eff, Float32, lev.cap * lev.stride), Val(true))
    return _gm_fill!(lev, buf)
end
const _GMDUMMY = Dict{Any,Any}()
_gm_dummy(be) = get!(() -> device_zeros(be, Float32, (1,)), _GMDUMMY, be)
@inline _gof(γ::Float32, gm, ::Val{false}, idx) = γ
@inline _gof(γ::Float32, gm, ::Val{true}, idx) = @inbounds gm[idx]
