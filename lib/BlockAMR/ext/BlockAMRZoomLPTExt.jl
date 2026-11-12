# BlockAMRZoomLPTExt — glue between BlockAMR's opt-in hybrid-zoom machinery and ZoomLPT (ADR-0008 P3).
# Loaded by `using ZoomLPT` next to `using BlockAMR`.  Provides
#   isolated_topgrid(be, N, h; kernel_M)   matched-kernel Hockney solver (kernel = ZoomLPT.matched_green_octant)
#   zoom_spec(be, table; N, L, Ωm, ...)    ZoomSpec from a ZoomLPT.ZoomTable (read_table)
module BlockAMRZoomLPTExt

using BlockAMR, ZoomLPT
import BlockAMR: isolated_topgrid, zoom_spec
const ZL = ZoomLPT
const FFTW = ZL.FFTW
const LA = ZL.LinearAlgebra

function BlockAMR.isolated_topgrid(be, N::Int, h::Real; kernel_M::Int = 0)
    Np = ZL._good_size(2N + 4)
    M = kernel_M > 0 ? kernel_M : ZL._good_size(4N)
    M >= 4N || error("kernel_M = $M must be ≥ 4N")
    oct = ZL.matched_green_octant(h, M)
    md(m) = min(m, Np - m)
    ker = Array{Float64}(undef, Np, Np, Np)
    Threads.@threads for k in 0:Np-1
        for j in 0:Np-1, i in 0:Np-1
            ker[i+1, j+1, k+1] = oct[md(i)+1, md(j)+1, md(k)+1]
        end
    end
    Ĝ = real.(FFTW.rfft(ker)) .* (h^3 / Np^3)
    return BlockAMR._make_isolated(be, N, Np, h, Ĝ, x -> FFTW.plan_rfft(x), (c, n) -> FFTW.plan_brfft(c, n), LA.mul!)
end

"Code-unit `ZoomHole` of the ZoomLPT taper profile (R, t physical; domain edge L)."
function taper_hole(be, R, t, L; nband::Int = 513)
    prof = ZL.TaperProfile(R, t)
    rs = range(prof.rl, prof.ru; length = nband)
    P = [ZL.profile_potential(prof, r) / L^2 for r in rs]
    Dd = [ZL._dphi(prof, r) / L for r in rs]
    return BlockAMR.ZoomHole(be, prof.rl / L, prof.ru / L, prof.Q / L^3, ZL.profile_potential(prof, prof.rl) / L^2, P, Dd)
end

"""
    zoom_spec(be, table; N, L, Ωm, rho0 = table.R_N, lmin = 1, nband = 513) -> ZoomSpec

Spec of the ZoomLPT outside for a cubic domain of `N³` topgrid cells and edge `L` (h⁻¹Mpc).
"""
function BlockAMR.zoom_spec(be, table; N::Int, L::Real, Ωm::Real, rho0::Real = table.R_N, lmin::Int = 1, nband::Int = 513)
    Lb = haskey(table.cosmology, "box_size") ? Float64(table.cosmology["box_size"]) :
         haskey(table.cosmology, "boxsize") ? Float64(table.cosmology["boxsize"]) : error("table has no box size")
    gm = ZL.GrowthMemo(Ωm)
    # frame position RELATIVE to the target (x_c − q_c): the table stores it so for P6a tables, else the constant q_c is removed node by node before the Chebyshev fit
    ftab = ZL.ChebTable(vcat(ZL.table_xc_rel(table), table.dx_c_dD, table.frame_accel), table.D[1], table.D[end]; var = :D)
    atab = ZL.ChebTable(table.alm, table.D[1], table.D[end]; var = :D)
    qc = copy(table.q_c)
    # zone-S displacements relative to the frame (ψ_n − m_n): then x − x_c = qrel + Σ Dⁿ ψ_rel and dq = 0.  Tables without a recorded mean_psi (the lattice generator) keep the absolute path.
    psi_rel = ZL.shell_psi_rel(table)
    relpsi = psi_rel !== nothing
    function frame_rel(a)
        D, dDda = ZL.growth_at(gm, a)
        y = zeros(9); ZL.eval!(y, ftab, D)
        xcq = y[1:3]; dxc = y[4:6]; ddxc = y[7:9]
        pf = ZL.frame_momentum(a, Ωm, dxc, dDda)
        gf = ZL.frame_force(a, Ωm, D, dDda, dxc, ddxc)
        dq = relpsi ? (0.0, 0.0, 0.0) : ntuple(c -> -xcq[c], 3)          # q_c − x_c (absolute ψ path); the old minimum image was a no-op for |x_c − q_c| < L/2
        return (D, Tuple(xcq), Tuple(pf), Tuple(gf), dq)
    end
    function frame_state(a)                                              # legacy absolute form: x_c = q_c + (x_c − q_c)
        D, xcq, pf, gf, dq = frame_rel(a)
        return (D, ntuple(c -> qc[c] + xcq[c], 3), pf, gf, dq)
    end
    function alm_at(D)
        v = zeros(size(table.alm, 1)); ZL.eval!(v, atab, D); return v
    end
    # shell
    sh = table.shell; nS = length(sh.V)
    psis = relpsi ? psi_rel : vcat([sh.psi1, sh.psi2], sh.psi_higher)
    nord = length(psis); nord <= 4 || error("at most 4 LPT orders")
    qr64 = ZL.shell_qrel(table; boxsize = Lb)          # q − q_c, whatever the table's storage frame (absolute or relative)
    qrel = Float32.(qr64)
    psi = Array{Float32}(undef, 3, nS, nord)
    for (o, ps) in enumerate(psis); psi[:, :, o] = Float32.(ps); end
    tt = table.taper_t > 0 ? table.taper_t : error("table has no taper width")
    sw = haskey(table.provenance, "generator")
    W = sw ? ones(nS) : [ZL.taper_weight(sqrt(sum(c -> qr64[c, j]^2, 1:3)); R = table.R_S, t = tt) for j in 1:nS]
    dv(x) = BlockAMR.to_device(be, x, Float32)
    shell = BlockAMR.ShellData(dv(qrel), BlockAMR.to_device(be, psi, Float32), dv(Float32.(sh.V .* W)), nS, nord)
    # hole
    hole = taper_hole(be, table.R_S, tt, L; nband)
    ef = BlockAMR.ExternalField(be, ZL.harm_table(table.l_max), L, rho0; lmin)
    origin = haskey(table.criterion, "q_ref_idx2") ?
             (; level = Int(table.criterion["q_ref_level"]), idx2 = Tuple(parse.(Int128, split(String(table.criterion["q_ref_idx2"]), ','))), boxlength = Lb) : nothing
    return BlockAMR.ZoomSpec(; Ωm = Float64(Ωm), L = Float64(L), frame_state, frame_rel, q_c = qc, origin, alm_at,
                             kick_factor = (a1, a2) -> ZL.kick_factor(a1, a2, Ωm),
                             drift_factor = (a1, a2) -> ZL.drift_factor(a1, a2, Ωm),
                             ext = ef, hole, shell)
end

end # module
