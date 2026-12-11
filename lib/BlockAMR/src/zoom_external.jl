# zoom_external.jl — kernels for the ZoomLPT "outside" in an isolated BlockAMR domain (ADR-0007/0008 P3).
# OPT-IN: no existing BlockAMR path calls anything here.
#
# Everything lives on the cell-centred N³ topgrid in BOX-NORMALISED CODE UNITS (box = 1, h = 1/N,
# hier.box = 1): code length = physical / L, φ_code = Φ̂/L², a_code = g/L, v_code = p/L.
#   * Φ_ext   = Σ_{l≥lmin} a_lm R_lm(x − x_c): interior multipole expansion of the outside LPT potential
#               (harmonic inside the region ⇒ refined levels inherit it through their Dirichlet rings);
#               coefficients are passed pre-scaled  ã_lm = a_lm L^{l−2} ρ0^l  so that R_lm(x̃), x̃ = x_code/ρ0,
#               stays in Float32 range at l = 24 (the ZoomLPT GPU kernel does the same).
#   * hole    = analytic potential/density of the taper profile δ = −W(r) (ZoomLPT `TaperProfile`), the
#               −1 background of the isolated region; tabulated on the taper band, closed form inside/outside.
#   * shell   = zone-S LPT elements x = q + Σ Dⁿψₙ (relative to x_c) with weights V·W_S, CIC-deposited.
# R_lm: real solid harmonics, Racah normalisation (ZoomLPT multipoles.jl): flat index l²+l+m+1.

@inline _li(l, m) = l * l + l + m + 1

# ── CIC onto the cell-centred N³ grid (non-periodic; counts nodes closer than 2 cells to the edge) ──
@inline function _cic_add!(rho, ux::Float32, uy::Float32, uz::Float32, w::Float32, N::Int32, bad, S::Float32 = 1.0f0)
    gx = ux * N - 0.5f0; gy = uy * N - 0.5f0; gz = uz * N - 0.5f0
    i0 = unsafe_trunc(Int32, floor(gx)); j0 = unsafe_trunc(Int32, floor(gy)); k0 = unsafe_trunc(Int32, floor(gz))
    if i0 < Int32(2) || j0 < Int32(2) || k0 < Int32(2) || i0 > N - Int32(4) || j0 > N - Int32(4) || k0 > N - Int32(4) ||
       !(isfinite(gx) & isfinite(gy) & isfinite(gz))
        KA.@atomic bad[1] += Int32(1)
        return nothing
    end
    fx = gx - Float32(i0); fy = gy - Float32(j0); fz = gz - Float32(k0)
    for c3 in Int32(0):Int32(1), c2 in Int32(0):Int32(1), c1 in Int32(0):Int32(1)
        wt = w * (c1 == 0 ? 1.0f0 - fx : fx) * (c2 == 0 ? 1.0f0 - fy : fy) * (c3 == 0 ? 1.0f0 - fz : fz)
        _dadd!(rho, (i0 + c1) + N * ((j0 + c2) + N * (k0 + c3)) + Int32(1), wt, S)
    end
    return nothing
end

@kernel function _cic_top_k!(rho, @Const(px), @Const(py), @Const(pz), @Const(m), fac::Float32, N::Int32, bad, S::Float32)
    p = @index(Global)
    @inbounds _cic_add!(rho, px[p], py[p], pz[p], m[p] * fac, N, bad, S)
end

# P20: RUN-AGGREGATED CIC deposit.  One work item handles `R` consecutive particles (the streamed store is in Lagrangian order, so consecutive
# particles hit the same cell: at level 28 thousands of consecutive tier-0 particles share one top cell) and sums their 8 corner weights in
# registers while the cell stays the same, flushing with 8 atomics when it changes: the atomics (same-address serialisation in L2) drop by the
# run length.  The same per-particle weights as `_cic_add!`; only the Float32 summation order changes (the atomic order was already arbitrary).
# `BAM_DEPRUN` > 1 enables it (default 32; the run length is fixed at 15 particles per work item, 0/1 = the per-particle kernel).
const DEPRUN = Ref(parse(Int, get(ENV, "BAM_DEPRUN", "32")))
@inline function _cic_flush!(rho, lin::Int32, N::Int32, a0, a1, a2, a3, a4, a5, a6, a7)
    NN = N * N
    KA.@atomic rho[lin + Int32(1)] += a0
    KA.@atomic rho[lin + Int32(2)] += a1
    KA.@atomic rho[lin + N + Int32(1)] += a2
    KA.@atomic rho[lin + N + Int32(2)] += a3
    KA.@atomic rho[lin + NN + Int32(1)] += a4
    KA.@atomic rho[lin + NN + Int32(2)] += a5
    KA.@atomic rho[lin + NN + N + Int32(1)] += a6
    KA.@atomic rho[lin + NN + N + Int32(2)] += a7
    return nothing
end
@kernel function _cic_top_run_k!(rho, @Const(px), @Const(py), @Const(pz), @Const(m), fac::Float32, N::Int32, bad, n::Int32, S::Float32, ::Val{T}, ::Val{R}) where {T,R}
    # a workgroup of T work items handles T*R consecutive particles: the four classes are staged COALESCED into shared memory, then each work
    # item sums its R consecutive particles (R odd: conflict-free shared access)
    lid = @index(Local, Linear); grp = @index(Group, Linear)
    sx = @localmem Float32 (T * R); sy = @localmem Float32 (T * R); sz = @localmem Float32 (T * R); sm = @localmem Float32 (T * R)
    base = (Int32(grp) - Int32(1)) * Int32(T * R)
    for j in Int32(0):Int32(R - 1)
        idx = base + j * Int32(T) + Int32(lid); s = j * Int32(T) + Int32(lid)
        @inbounds if idx <= n
            sx[s] = px[idx]; sy[s] = py[idx]; sz[s] = pz[idx]; sm[s] = m[idx]
        else
            sx[s] = 0.0f0; sy[s] = 0.0f0; sz[s] = 0.0f0; sm[s] = 0.0f0
        end
    end
    @synchronize
    lid = @index(Local, Linear); base = (Int32(@index(Group, Linear)) - Int32(1)) * Int32(T * R)      # re-derived: the CPU backend splits the kernel at the barrier
    cell = Int32(-1)
    TD = eltype(rho); z0 = zero(TD)
    a0 = z0; a1 = z0; a2 = z0; a3 = z0; a4 = z0; a5 = z0; a6 = z0; a7 = z0
    @inbounds for i in Int32(1):Int32(R)
        s = (Int32(lid) - Int32(1)) * Int32(R) + i
        if base + s <= n
            w = sm[s] * fac
            gx = sx[s] * N - 0.5f0; gy = sy[s] * N - 0.5f0; gz = sz[s] * N - 0.5f0
            i0 = unsafe_trunc(Int32, floor(gx)); j0 = unsafe_trunc(Int32, floor(gy)); k0 = unsafe_trunc(Int32, floor(gz))
            if i0 < Int32(2) || j0 < Int32(2) || k0 < Int32(2) || i0 > N - Int32(4) || j0 > N - Int32(4) || k0 > N - Int32(4) ||
               !(isfinite(gx) & isfinite(gy) & isfinite(gz))
                KA.@atomic bad[1] += Int32(1)
            else
                lin = i0 + N * (j0 + N * k0)
                if lin != cell
                    cell >= Int32(0) && _cic_flush!(rho, cell, N, a0, a1, a2, a3, a4, a5, a6, a7)
                    cell = lin
                    a0 = z0; a1 = z0; a2 = z0; a3 = z0; a4 = z0; a5 = z0; a6 = z0; a7 = z0
                end
                fx = gx - Float32(i0); fy = gy - Float32(j0); fz = gz - Float32(k0)
                gx0 = 1.0f0 - fx; gy0 = 1.0f0 - fy; gz0 = 1.0f0 - fz
                a0 += _dterm(TD, w * gx0 * gy0 * gz0, S); a1 += _dterm(TD, w * fx * gy0 * gz0, S)
                a2 += _dterm(TD, w * gx0 * fy * gz0, S);  a3 += _dterm(TD, w * fx * fy * gz0, S)
                a4 += _dterm(TD, w * gx0 * gy0 * fz, S);  a5 += _dterm(TD, w * fx * gy0 * fz, S)
                a6 += _dterm(TD, w * gx0 * fy * fz, S);   a7 += _dterm(TD, w * fx * fy * fz, S)
            end
        end
    end
    cell >= Int32(0) && _cic_flush!(rho, cell, N, a0, a1, a2, a3, a4, a5, a6, a7)
end
const DEPRUN_T = 128                           # work items per workgroup
"""the top-grid CIC deposit of one tile (run-aggregated, shared-memory staged, unless `BAM_DEPRUN` ≤ 1)"""
function _cic_top_tile!(be, rho, px, py, pz, m, fac::Float32, N::Int32, bad, n::Int)
    R = DEPRUN[]; S = _dS(rho)
    if R <= 1
        _cic_top_k!(be)(rho, px, py, pz, m, fac, N, bad, S; ndrange = n)
    else
        T = DEPRUN_T
        _cic_top_run_k!(be, T)(rho, px, py, pz, m, fac, N, bad, Int32(n), S, Val(T), Val(15); ndrange = cld(n, T * 15) * T)
    end
    return nothing
end

"""
    deposit_topgrid!(rho, parts, mass_code, N, bad) -> rho

Non-periodic CIC deposit of the SoA `parts` (box-normalised positions) with per-particle code mass
`mass_code` (= V/L³) onto the flat cell-centred `N³` grid; density in units of ρ̄ (weight mass·N³).
`bad[1]` counts particles within 2 cells of the box edge (an isolated run must keep all mass inside).
"""
function deposit_topgrid!(rho, parts, mass_code, N::Int, bad; top64::Bool = TOPDEP64[])
    if top64                                         # P18: Float32 partial grids per chunk, Float64 accumulation (see TOPDEP64)
        acc = _top64_begin!(rho)
        for r in ptile_ranges(length(parts.px))
            _top64_add!(acc, rho, view(parts.px, r), view(parts.py, r), view(parts.pz, r), view(mass_code, r), N, bad; i0 = first(r))
        end
        return _top64_finish!(rho, acc)
    end
    fill!(rho, 0.0f0)
    for r in ptile_ranges(length(parts.px))
        _cic_top_k!(get_backend(rho))(rho, view(parts.px, r), view(parts.py, r), view(parts.pz, r),
                                      view(mass_code, r), Float32(N)^3, Int32(N), bad, 1.0f0; ndrange = length(r))
    end
    return rho
end

"""
    TOPDEP64[], TOPDEP64_CHUNK[]

P18 (ADR-0008): the top-grid CIC deposit of the particles with Float64 accumulation.  The plain deposit adds every particle's weights to
the Float32 grid with atomics; at level 28 ~1e6–1e7 tier-0 particles land in each top-grid cell of the fine region, and the Float32 sums
lose the smallest CIC contributions (below half an ulp of the large cell sums) systematically: the "grid mass drift" (−2.2e-7 per step,
−3.5e-6 after 16 level-28 steps, reproducible run to run).  With `TOPDEP64[] = true` (env `BAM_TOPDEP64`, default on; `BAM_TOPDEP64=0` =
the plain Float32-atomic deposit) the particles are deposited in chunks of `TOPDEP64_CHUNK[]` (env `BAM_TOPDEP64_CHUNK`, 2^20) of the
GLOBAL particle index into a Float32 partial grid; each completed chunk's partial grid is added into a Float64 accumulator, rounded once
to the Float32 grid at the end (16 level-28 steps: |ΔM/M| ≤ 4e-10; +4 % step time).  Chunks are aligned to the global index and carried
across calls, so the result does not depend on how a caller tiles the particles (streamed ≡ device-resident).  No FP64 atomics.
Only the particles' own deposit uses it (softened sub-points and the lattice hole keep the plain deposit).
"""
const TOPDEP64 = Ref(get(ENV, "BAM_TOPDEP64", "1") == "1")
const TOPDEP64_CHUNK = Ref(parse(Int, get(ENV, "BAM_TOPDEP64_CHUNK", string(1 << 20))))
const _TOP64BUF = IdDict{Any,Any}()
mutable struct _Top64Buf; acc::Any; part::Any; cur::Int; end
function _top64_bufs(rho)
    b = get(_TOP64BUF, rho, nothing)
    TP = _depint_on() ? Int64 : Float32          # BAM_DEPINT: the partial grid is Int64 fixed point (order-independent atomics), exact into the Float64 accumulator
    if b === nothing || length(b.acc) != length(rho) || eltype(b.part) !== TP
        be = get_backend(rho)
        b = _Top64Buf(KA.zeros(be, Float64, length(rho)), KA.zeros(be, TP, length(rho)), -1)
        _TOP64BUF[rho] = b
    end
    return b
end
"Start a Float64-accumulated deposit into `rho` (returns the accumulator, zeroed)."
_top64_begin!(rho) = (b = _top64_bufs(rho); fill!(b.acc, 0.0); fill!(b.part, zero(eltype(b.part))); b.cur = -1; b.acc)
_dS(rho) = eltype(rho) === Int64 ? _depint_S() : 1.0f0
_top64_flush!(acc, b) = (eltype(b.part) === Int64 ? (invS = Float64(1.0 / _depint_S()); acc .+= invS .* b.part) : (acc .+= b.part); fill!(b.part, zero(eltype(b.part))); nothing)
"Deposit particles `i0 … i0+n-1` (global index; box units, code masses) into the partial grid of their chunk; a completed chunk is added to `acc` in Float64."
function _top64_add!(acc, rho, px, py, pz, m, N::Int, bad; i0::Int = 1)
    b = _top64_bufs(rho); be = get_backend(rho); n = length(px); ch = max(1, TOPDEP64_CHUNK[])
    lo = 1
    while lo <= n
        g = i0 + lo - 1; c = (g - 1) ÷ ch; hi = min(n, lo + (c + 1) * ch - g)
        if c != b.cur
            b.cur >= 0 && _top64_flush!(acc, b)
            b.cur = c
        end
        _cic_top_tile!(be, b.part, view(px, lo:hi), view(py, lo:hi), view(pz, lo:hi), view(m, lo:hi), Float32(N)^3, Int32(N), bad, hi - lo + 1)
        lo = hi + 1
    end
    return acc
end
"Add the last partial grid and round the accumulator once into `rho`."
function _top64_finish!(rho, acc)
    b = _top64_bufs(rho)
    b.cur >= 0 && (_top64_flush!(acc, b); b.cur = -1)
    rho .= acc
    return rho
end

# ── zone-S shell: positions x_rel = qrel + dq + Σ_n D^n ψ_n (physical, rel. to x_c), u = (x_rel + cb·L)/L ──
@kernel function _shell_dep_k!(rho, @Const(qrel), @Const(psi), @Const(wv), nord::Int32, nS::Int32,
                               pw1::Float32, pw2::Float32, pw3::Float32, pw4::Float32,
                               o1::Float32, o2::Float32, o3::Float32, invL::Float32, fac::Float32, N::Int32, bad, S::Float32)
    j = @index(Global)
    @inbounds begin
        v1 = qrel[1, j]; v2 = qrel[2, j]; v3 = qrel[3, j]
        for o in Int32(1):nord
            pw = o == 1 ? pw1 : o == 2 ? pw2 : o == 3 ? pw3 : pw4
            v1 += pw * psi[1, j, o]; v2 += pw * psi[2, j, o]; v3 += pw * psi[3, j, o]
        end
        _cic_add!(rho, (v1 + o1) * invL, (v2 + o2) * invL, (v3 + o3) * invL, wv[j] * fac, N, bad, S)
    end
end

"""
    ShellData(qrel, psi, vw)

Device zone-S elements: `qrel` (3×nS Float32, Lagrangian offset from q_c, physical), `psi` (3×nS×nord
Float32, the Dⁿ displacement fields, nord ≤ 4), `vw` (nS Float32, volume × taper weight, physical (h⁻¹Mpc)³).
"""
struct ShellData{A2,A3,A1}
    qrel::A2
    psi::A3
    vw::A1
    nS::Int
    nord::Int
    wfun::Any             # P7a opt-in: D -> order weights (tuple/vector, ≥ nord entries); nothing = legacy Dⁿ
end
ShellData(qrel, psi, vw, nS, nord) = ShellData(qrel, psi, vw, nS, nord, nothing)

"""
    deposit_shell!(rho, sh, D, offset_phys, L, N, bad)

CIC-deposit the zone-S elements at x = q + Σ Dⁿψₙ − x_c + `offset_phys` (the box-coordinate offset
`dq + c_b·L`, host Float64 → Float32) with weights V·W_S, density in ρ̄ units (weight V W N³/L³).
"""
# Int64 scratch grids (BAM_DEPINT) for the shell deposits, one per (backend, length, slot)
const _I64GRID = Dict{Tuple{Any,Int,Int},Any}()
_i64grid(rho, k::Int) = get!(() -> KA.zeros(get_backend(rho), Int64, length(rho)), _I64GRID, (get_backend(rho), length(rho), k))
function deposit_shell!(rho, sh::ShellData, D::Real, offset_phys, L::Real, N::Int, bad)
    fill!(rho, 0.0f0)
    sh.nS == 0 && return rho
    pw = sh.wfun === nothing ? ntuple(o -> Float32(D^o), 4) : (w = sh.wfun(D); ntuple(o -> o <= length(w) ? Float32(w[o]) : 0.0f0, 4))
    di = _depint_on(); tgt = di ? _i64grid(rho, 1) : rho; S = di ? _depint_S() : 1.0f0     # BAM_DEPINT: Int64 accumulation (order independent), one Float32 rounding
    di && fill!(tgt, Int64(0))
    _shell_dep_k!(get_backend(rho))(tgt, sh.qrel, sh.psi, sh.vw, Int32(sh.nord), Int32(sh.nS), pw...,
                                    Float32(offset_phys[1]), Float32(offset_phys[2]), Float32(offset_phys[3]),
                                    Float32(1 / L), Float32(N^3 / L^3), Int32(N), bad, S; ndrange = sh.nS)
    di && (rho .= Float32.(tgt) .* (1.0f0 / S))
    return rho
end

# zone-S momentum: the same CIC as `_shell_dep_k!`, depositing weight x (frame-relative code velocity p/L) into three arrays; p = Σ_o vw_o ψ_o
@kernel function _shell_mom_k!(mx, my, mz, @Const(qrel), @Const(psi), @Const(wv), nord::Int32, nS::Int32,
                               pw1::Float32, pw2::Float32, pw3::Float32, pw4::Float32, vw1::Float32, vw2::Float32, vw3::Float32, vw4::Float32,
                               o1::Float32, o2::Float32, o3::Float32, invL::Float32, fac::Float32, N::Int32, bad, S::Float32)
    j = @index(Global)
    @inbounds begin
        v1 = qrel[1, j]; v2 = qrel[2, j]; v3 = qrel[3, j]
        p1 = 0.0f0; p2 = 0.0f0; p3 = 0.0f0
        for o in Int32(1):nord
            pw = o == 1 ? pw1 : o == 2 ? pw2 : o == 3 ? pw3 : pw4
            vw = o == 1 ? vw1 : o == 2 ? vw2 : o == 3 ? vw3 : vw4
            v1 += pw * psi[1, j, o]; v2 += pw * psi[2, j, o]; v3 += pw * psi[3, j, o]
            p1 += vw * psi[1, j, o]; p2 += vw * psi[2, j, o]; p3 += vw * psi[3, j, o]
        end
        ux = (v1 + o1) * invL; uy = (v2 + o2) * invL; uz = (v3 + o3) * invL
        w = wv[j] * fac
        _cic_add!(mx, ux, uy, uz, w * p1 * invL, N, bad, S)
        _cic_add!(my, ux, uy, uz, w * p2 * invL, N, bad, S)
        _cic_add!(mz, ux, uy, uz, w * p3 * invL, N, bad, S)
    end
end

"""
    deposit_shell_mom!(mx, my, mz, sh, pw_pos, pw_vel, offset_phys, L, N, bad)

CIC-deposit the zone-S elements' MOMENTUM density (ρ̄ × frame-relative code velocity p/L; the mass weight is that of [`deposit_shell!`](@ref)) at the positions x = q + Σ pw_pos[o] ψ_o + offset.
`pw_pos` = the D-time position weights (`sh.wfun(D)` or Dⁿ), `pw_vel` = `spec.shell_pw(a)` (p = Σ pw_vel[o] ψ_o).  Zero-fills the three arrays first.
"""
function deposit_shell_mom!(mx, my, mz, sh::ShellData, pw_pos, pw_vel, offset_phys, L::Real, N::Int, bad)
    fill!(mx, 0.0f0); fill!(my, 0.0f0); fill!(mz, 0.0f0)
    sh.nS == 0 && return mx
    pp = ntuple(o -> o <= length(pw_pos) ? Float32(pw_pos[o]) : 0.0f0, 4); pv = ntuple(o -> o <= length(pw_vel) ? Float32(pw_vel[o]) : 0.0f0, 4)
    di = _depint_on(); tx, ty, tz = di ? (_i64grid(mx, 1), _i64grid(mx, 2), _i64grid(mx, 3)) : (mx, my, mz); S = di ? _depint_S() : 1.0f0
    di && (fill!(tx, Int64(0)); fill!(ty, Int64(0)); fill!(tz, Int64(0)))
    _shell_mom_k!(get_backend(mx))(tx, ty, tz, sh.qrel, sh.psi, sh.vw, Int32(sh.nord), Int32(sh.nS), pp..., pv...,
                                    Float32(offset_phys[1]), Float32(offset_phys[2]), Float32(offset_phys[3]),
                                    Float32(1 / L), Float32(N^3 / L^3), Int32(N), bad, S; ndrange = sh.nS)
    di && (mx .= Float32.(tx) .* (1.0f0 / S); my .= Float32.(ty) .* (1.0f0 / S); mz .= Float32.(tz) .* (1.0f0 / S))
    return mx
end

"D-time position weights of a shell: `sh.wfun(D)` (law tables) or Dⁿ."
shell_pos_weights(sh::ShellData, D::Real) = sh.wfun === nothing ? ntuple(o -> Float64(D)^o, 4) : (w = sh.wfun(D); ntuple(o -> o <= length(w) ? Float64(w[o]) : 0.0, 4))

# evaluation radius² as a host scalar or a 1-element device array (ADR-0009 S1: Rmax never leaves the device)
@inline _r2v(x::Float32) = x
@inline _r2v(a) = @inbounds a[1]

# ── real solid harmonics, per-node accumulation Σ a_lm R_lm (no scratch: recurrence in l at fixed m) ──
@kernel function _ext_pot_k!(φ, @Const(atil), @Const(ca), @Const(cb), @Const(fm), @Const(km),
                             N::Int32, h::Float32, c1::Float32, c2::Float32, c3::Float32,
                             invrho::Float32, Rev2v, lmin::Int32, lmax::Int32)
    t = @index(Global)
    t0 = Int32(t) - Int32(1)
    i = t0 % N; j = (t0 ÷ N) % N; k = t0 ÷ (N * N)
    @inbounds begin
        Rev2 = _r2v(Rev2v)
        px = (Float32(i) + 0.5f0) * h - c1; py = (Float32(j) + 0.5f0) * h - c2; pz = (Float32(k) + 0.5f0) * h - c3
        if px * px + py * py + pz * pz <= Rev2
            x = px * invrho; y = py * invrho; z = pz * invrho
            r2 = x * x + y * y + z * z
            s = 0.0f0
            cpc = 1.0f0; cps = 0.0f0          # R_{m-1,m-1}, R_{m-1,-(m-1)} (unnormalised recursion values)
            for m in Int32(0):lmax
                if m == Int32(0)
                    rc = 1.0f0; rs = 0.0f0
                else
                    f = fm[m+1]
                    s0 = m > Int32(1) ? cps : 0.0f0
                    rc = f * (x * cpc - y * s0)
                    rs = f * (x * s0 + y * cpc)
                    if m == Int32(1); rc = f * x; rs = f * y; end
                end
                cpc = rc; cps = rs
                # l = m, m+1, then three-term recurrence
                lm1c = 0.0f0; lm1s = 0.0f0     # R_{l-2,m}
                curc = rc; curs = rs           # R_{l-1... start at l = m
                s2 = m == Int32(0) ? 1.0f0 : sqrt(2.0f0)
                # l = m
                if m >= lmin
                    s += s2 * (atil[_li(m, m)] * curc + (m > Int32(0) ? atil[_li(m, -m)] * curs : 0.0f0))
                end
                if m < lmax
                    kk = km[m+1]
                    nc = kk * z * curc; ns = kk * z * curs      # l = m+1
                    lm1c = curc; lm1s = curs; curc = nc; curs = ns
                    l1 = m + Int32(1)
                    if l1 >= lmin
                        s += s2 * (atil[_li(l1, m)] * curc + (m > Int32(0) ? atil[_li(l1, -m)] * curs : 0.0f0))
                    end
                    for l in (m+Int32(2)):lmax
                        idx = _li(l, m)
                        nc = ca[idx] * z * curc - cb[idx] * r2 * lm1c
                        ns = ca[idx] * z * curs - cb[idx] * r2 * lm1s
                        lm1c = curc; lm1s = curs; curc = nc; curs = ns
                        if l >= lmin
                            s += s2 * (atil[idx] * curc + (m > Int32(0) ? atil[_li(l, -m)] * curs : 0.0f0))
                        end
                    end
                end
            end
            φ[t] += s
        end
    end
end

"""
    ExternalField(lmax, lmin, rho0, L)

Device tables for [`add_external_potential!`](@ref): recurrence coefficients (from `ZoomLPT.harm_table`),
the pre-scaled coefficient buffer and the scaling radius `rho0` (physical).
"""
mutable struct ExternalField{V}
    lmax::Int
    lmin::Int
    rho0::Float64          # physical scaling radius
    L::Float64
    ca::V; cb::V; fm::V; km::V
    atil::V
end
function ExternalField(be, tab, L::Real, rho0::Real; lmin::Int = 1)
    lmax = tab.lmax
    dv(x) = to_device(be, Float32.(x), Float32)
    return ExternalField(lmax, lmin, Float64(rho0), Float64(L), dv(tab.ca), dv(tab.cb), dv(tab.fm), dv(tab.km),
                         device_zeros(be, Float32, ((lmax + 1)^2,)))
end

"Upload physical coefficients `alm` (length (lmax+1)²) as ã_lm = a_lm L^{l−2} ρ0_code^l, ρ0_code = ρ0/L."
function set_external_coefficients!(ef::ExternalField, alm::AbstractVector{<:Real})
    nl = (ef.lmax + 1)^2
    at = zeros(Float32, nl)
    r0c = ef.rho0 / ef.L
    for l in 0:ef.lmax, m in -l:l
        i = _li(l, m)
        i <= length(alm) && (at[i] = Float32(alm[i] * ef.L^(l - 2) * r0c^l))
    end
    copyto!(ef.atil, at)
    return ef
end

"""
    add_external_potential!(φ, N, ef, c_box, Rev)

φ_code += Σ_{l=lmin}^{lmax} ã_lm R_lm((x − c)/ρ0) at the cell centres within code radius `Rev` of `c_box`
(box-unit centre).  Nodes outside are untouched (the series diverges beyond the table's R_valid).
"""
function add_external_potential!(φ, N::Int, ef::ExternalField, c_box, Rev::Real)
    _ext_pot_k!(get_backend(φ))(φ, ef.atil, ef.ca, ef.cb, ef.fm, ef.km, Int32(N), Float32(1 / N),
                                Float32(c_box[1]), Float32(c_box[2]), Float32(c_box[3]),
                                Float32(ef.L / ef.rho0), Float32(Rev^2), Int32(ef.lmin), Int32(ef.lmax); ndrange = N^3)
    return φ
end
"Device-radius variant: `rev2` is a 1-element device Float32 array holding Float32(Rev²) (computed by `_rev2_k!`)."
function add_external_potential!(φ, N::Int, ef::ExternalField, c_box, rev2::AbstractVector{Float32})
    _ext_pot_k!(get_backend(φ))(φ, ef.atil, ef.ca, ef.cb, ef.fm, ef.km, Int32(N), Float32(1 / N),
                                Float32(c_box[1]), Float32(c_box[2]), Float32(c_box[3]),
                                Float32(ef.L / ef.rho0), rev2, Int32(ef.lmin), Int32(ef.lmax); ndrange = N^3)
    return φ
end

# Rev² on the device, with the host arithmetic of hybrid_compute_accel! (Float64 sqrt of the Float32 max, + 4/N,
# max with the refined-union term, Float32 of the square): bit-identical to the host path.
@kernel function _rev2_k!(rev2, @Const(r2max), add::Float64, rb::Float64, hasrb::Bool)
    @inbounds begin
        R = sqrt(Float64(r2max[1])) + add
        hasrb && (R = max(R, rb))
        rev2[1] = Float32(R^2)
    end
end

# ── taper-profile hole: potential (tabulated on the band, closed form inside/outside) and density ──
"""
    ZoomHole

Radial profile of the hole δ = −W(r): code radii `rl`, `ru` (taper band), `Q` (Φ = Q/r outside), Φ(rl), and a
uniform table of (Φ, dΦ/dr) on [rl, ru] (cubic Hermite).  All in code units (φ_code = Φ̂/L²).
"""
struct ZoomHole{V}
    rl::Float32; ru::Float32; Q::Float32; Phil::Float32
    tabP::V; tabD::V
    n::Int
end
function ZoomHole(be, rl, ru, Q, Phil, P::AbstractVector, Dv::AbstractVector)
    return ZoomHole(Float32(rl), Float32(ru), Float32(Q), Float32(Phil), to_device(be, Float32.(P), Float32),
                    to_device(be, Float32.(Dv), Float32), length(P))
end

@inline function _hole_phi(r::Float32, rl::Float32, ru::Float32, Q::Float32, Phil::Float32, tabP, tabD, n::Int32)
    if r >= ru
        return Q / r
    elseif r <= rl
        return Phil + (rl * rl - r * r) / 6.0f0
    else
        Δ = (ru - rl) / Float32(n - Int32(1))
        s = (r - rl) / Δ
        i = min(unsafe_trunc(Int32, floor(s)), n - Int32(2))
        τ = s - Float32(i)
        τ2 = τ * τ; τ3 = τ2 * τ
        @inbounds begin
            y0 = tabP[i+Int32(1)]; y1 = tabP[i+Int32(2)]; d0 = tabD[i+Int32(1)]; d1 = tabD[i+Int32(2)]
        end
        return (2τ3 - 3τ2 + 1.0f0) * y0 + (τ3 - 2τ2 + τ) * Δ * d0 + (-2τ3 + 3τ2) * y1 + (τ3 - τ2) * Δ * d1
    end
end
@inline function _smootherstep32(x::Float32)
    x <= 0.0f0 ? 0.0f0 : x >= 1.0f0 ? 1.0f0 : x * x * x * (x * (6.0f0 * x - 15.0f0) + 10.0f0)
end

@kernel function _hole_k!(φ, ρ, @Const(tabP), @Const(tabD), N::Int32, h::Float32, c1::Float32, c2::Float32, c3::Float32,
                          rl::Float32, ru::Float32, Q::Float32, Phil::Float32, n::Int32, dopot::Bool, doden::Bool)
    t = @index(Global)
    t0 = Int32(t) - Int32(1)
    i = t0 % N; j = (t0 ÷ N) % N; k = t0 ÷ (N * N)
    @inbounds begin
        px = (Float32(i) + 0.5f0) * h - c1; py = (Float32(j) + 0.5f0) * h - c2; pz = (Float32(k) + 0.5f0) * h - c3
        r = sqrt(px * px + py * py + pz * pz)
        if dopot
            φ[t] += _hole_phi(max(r, 1.0f-12), rl, ru, Q, Phil, tabP, tabD, n)
        end
        if doden
            w = 1.0f0 - _smootherstep32((r - rl) / (ru - rl))      # taper weight, band [rl, ru]
            ρ[t] += -w
        end
    end
end

"φ_code += Φ_hole(|x − c|) at every cell centre (the analytic −1 background of the isolated region)."
function add_hole_potential!(φ, N::Int, hole::ZoomHole, c_box)
    _hole_k!(get_backend(φ))(φ, φ, hole.tabP, hole.tabD, Int32(N), Float32(1 / N), Float32(c_box[1]), Float32(c_box[2]),
                             Float32(c_box[3]), hole.rl, hole.ru, hole.Q, hole.Phil, Int32(hole.n), true, false; ndrange = N^3)
    return φ
end
"ρ += −W(|x − c|): the hole as a density (for the refined-level source `rho_ext`)."
function add_hole_density!(ρ, N::Int, hole::ZoomHole, c_box)
    _hole_k!(get_backend(ρ))(ρ, ρ, hole.tabP, hole.tabD, Int32(N), Float32(1 / N), Float32(c_box[1]), Float32(c_box[2]),
                             Float32(c_box[3]), hole.rl, hole.ru, hole.Q, hole.Phil, Int32(hole.n), false, true; ndrange = N^3)
    return ρ
end

# ── FD4 gradient + CIC gather on the topgrid (opt-in alternative to the native 2nd-order pool gather) ──
@kernel function _fd4_k!(g1, g2, g3, @Const(φ), N::Int32, c::Float32)
    t = @index(Global)
    t0 = Int32(t) - Int32(1)
    i = t0 % N; j = (t0 ÷ N) % N; k = t0 ÷ (N * N)
    @inbounds begin
        ix(a) = clamp(a, Int32(0), N - Int32(1))
        f(a, b, cc) = φ[ix(a) + N * (ix(b) + N * ix(cc)) + Int32(1)]
        g1[t] = -c * (8.0f0 * (f(i + 1, j, k) - f(i - 1, j, k)) - (f(i + 2, j, k) - f(i - 2, j, k)))
        g2[t] = -c * (8.0f0 * (f(i, j + 1, k) - f(i, j - 1, k)) - (f(i, j + 2, k) - f(i, j - 2, k)))
        g3[t] = -c * (8.0f0 * (f(i, j, k + 1) - f(i, j, k - 1)) - (f(i, j, k + 2) - f(i, j, k - 2)))
    end
end
@kernel function _cic_gather_k!(ax, ay, az, @Const(g1), @Const(g2), @Const(g3), @Const(px), @Const(py), @Const(pz), N::Int32)
    p = @index(Global)
    @inbounds begin
        gx = px[p] * N - 0.5f0; gy = py[p] * N - 0.5f0; gz = pz[p] * N - 0.5f0
        i0 = clamp(unsafe_trunc(Int32, floor(gx)), Int32(0), N - Int32(2))
        j0 = clamp(unsafe_trunc(Int32, floor(gy)), Int32(0), N - Int32(2))
        k0 = clamp(unsafe_trunc(Int32, floor(gz)), Int32(0), N - Int32(2))
        fx = gx - Float32(i0); fy = gy - Float32(j0); fz = gz - Float32(k0)
        sx = 0.0f0; sy = 0.0f0; sz = 0.0f0
        for c3 in Int32(0):Int32(1), c2 in Int32(0):Int32(1), c1 in Int32(0):Int32(1)
            w = (c1 == 0 ? 1.0f0 - fx : fx) * (c2 == 0 ? 1.0f0 - fy : fy) * (c3 == 0 ? 1.0f0 - fz : fz)
            idx = (i0 + c1) + N * ((j0 + c2) + N * (k0 + c3)) + Int32(1)
            sx += w * g1[idx]; sy += w * g2[idx]; sz += w * g3[idx]
        end
        ax[p] = sx; ay[p] = sy; az[p] = sz
    end
end

"""
    gather_topgrid_fd4!(ax, ay, az, parts, φ, N, g1, g2, g3)

a = −∇φ by the 4th-order centred difference on the flat `N³` topgrid, CIC-interpolated to the particles
(the operator of the ZoomLPT reference PM; the native BlockAMR gather is the 2nd-order trilinear one).
"""
function gather_topgrid_fd4!(ax, ay, az, parts, φ, N::Int, g1, g2, g3)
    be = get_backend(φ)
    _fd4_k!(be)(g1, g2, g3, φ, Int32(N), Float32(N / 12); ndrange = N^3)
    for r in ptile_ranges(length(parts.px))
        _cic_gather_k!(be)(view(ax, r), view(ay, r), view(az, r), g1, g2, g3,
                           view(parts.px, r), view(parts.py, r), view(parts.pz, r), Int32(N); ndrange = length(r))
    end
    return nothing
end

# shift all particle positions by a (box-unit) vector, wrapping into [0,1) (cells-mode recentring)
@kernel function _pshift_k!(px, py, pz, s1::Float32, s2::Float32, s3::Float32)
    p = @index(Global)
    @inbounds begin
        px[p] = px[p] + s1; py[p] = py[p] + s2; pz[p] = pz[p] + s3
    end
end
function shift_particles!(parts, s)
    for r in ptile_ranges(length(parts.px))
        _pshift_k!(get_backend(parts.px))(view(parts.px, r), view(parts.py, r), view(parts.pz, r),
                                          Float32(s[1]), Float32(s[2]), Float32(s[3]); ndrange = length(r))
    end
    return nothing
end
