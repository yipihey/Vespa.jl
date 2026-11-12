# P7c shared setup: a two-fluid GasZoom (CDM particles + gas, isolated topgrid, inflow/outflow gas boundaries) from a TwoFluidICs h5, with NO outside table
# (ext/hole/shell off): the matter background is removed over the CDM sphere (sharp mask W = 1 for the lattice cells that carry CDM) and the gas is weighted by the
# same W in the gravity source (design rule 5 of zoom_gas.jl).  Used by val_b_growth.jl and demo_c_streaming.jl.
using ZoomLPT, BlockAMR, Printf, Statistics, FFTW
BE = Symbol(get(ENV, "P7C_BE", "cuda")); BE === :cuda && @eval using CUDA
include(joinpath(@__DIR__, "common.jl"))
ENV["BAM_TCMB_FLOOR"] = "0"

mutable struct Trk; a::Float64; v::Vector{Float64}; xe::Float64; end

function build_gaszoom(icspath; vscale = 1.0, zoom_r = 0.15, B = 8, dlna = 0.01, coarsen = 2, pad = 4, chem = (;), amr = 0, refine = nothing)
    ics = read_ics(icspath); th = read_thermo()
    ng = Int(ics.gas["n"]); dxg = ics.gas["dx"]; m = coarsen; nc = ng ÷ m; N = nc + 2pad; dx0 = m * dxg
    L = N * dx0           # topgrid domain: the gas cube padded by `pad` cells per side with the uniform outside state
    gc, bg = make_gascosmo(ics, L)
    a0 = ics.astart; fc = gc.Ωc / (gc.Ωb + gc.Ωc); fb = 1 - fc; fh = 1 - gc.YHe
    be = BlockAMR.backend(BE)
    hier = AMRHierarchy(; nbase = (N, N, N), B = B, backend = BE, T = Float32, nsp = 2, gamma = 5/3, cfl = 0.3, Lcap = max(amr, 1), scheme = :rk2)
    init_base_level!(hier); build_level_tables!(hier, 0)
    # CDM particles (lattice points sit on gas cell centres; box coordinates are shifted by +dx/2 so that the topgrid cell centres coincide with them)
    x = ics.cdm["x"]; v = ics.cdm["v"]; dxl = ics.cdm["dx"]
    @assert abs(dxl - dxg) < 1e-12 && nc * m == ng "topgrid cell = m^3 lattice cells (m >= 2 avoids the CIC sign-noise of a barely displaced lattice, see report)"
    x_rel = x .- ics.frame["disp_c"] .+ 0.5 * dxg
    p_rel = a0 .* v ./ 100
    Vp = fill(dxl^3 * fc, size(x, 2))
    it = BlockAMR.isolated_topgrid(be, N, 1 / N)
    spec = BlockAMR.ZoomSpec(; Ωm = (gc.Ωb + gc.Ωc) * parse(Float64, get(ENV, "P7C_GSCALE", "1")), L, frame_state = a -> (1.0, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), (0.0, 0.0, 0.0)),
                           alm_at = D -> zeros(1), kick_factor = gc.kick, drift_factor = gc.drift, ext = nothing, hole = nothing, shell = nothing,
                           q_c = zeros(3), frame_rel = a -> (1.0, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), (0.0, 0.0, 0.0)))
    pol = amr > 0 ? BlockRefinementPolicy(; dthresh = 0.01, nbuf = 2, every = 4, lmax = amr, zoom_center = (0.5, 0.5, 0.5), zoom_r = zoom_r, zoom_lmin = 1) : nothing
    hz = HybridZoom(hier, spec, it; x_rel = x_rel, p_rel = p_rel, V = Vp, a0 = a0, mode = :frame, gradient = :native, amr_levels = amr, ldm = amr,
                    policy = pol, regrid_every = 4, mg = (ncycle = 12, mgeps = 1e-5))
    hz.use_ext = false; hz.use_hole = false; hz.use_shell = false
    # mask W: cell centres within R_ics of the target (same selection as the CDM lattice)
    Rics = ics.target["R_ics"]; W = zeros(Float32, N^3)
    for k in 1:ng, j in 1:ng, i in 1:ng
        d2 = ((i - 1 - ng ÷ 2)^2 + (j - 1 - ng ÷ 2)^2 + (k - 1 - ng ÷ 2)^2) * dxg^2
        d2 <= Rics^2 && (W[((i - 1) ÷ m + 1 + pad) + N * ((j - 1) ÷ m + pad) + N^2 * ((k - 1) ÷ m + pad)] += 1.0f0 / m^3)
    end
    Wd = BlockAMR.to_device(be, W, Float32); bgd = BlockAMR.to_device(be, -W, Float32)
    attach_gas!(hz, GasGravity(be, N; wmask = Wd, background = bgd))
    # gas initial state
    u0 = BlockAMR.gas_units(gc, a0)
    e0 = BlockAMR.gas_e_of_T(gc, ics.gas["T"], ics.gas["xe"]) / u0.v^2
    out = GasOutside(fb, e0, fh * ics.gas["xe"], 1.0e-12, a0)
    h1 = CK.encode_log2sp(Float32(out.X_HII)); h2 = CK.encode_log2sp(Float32(out.X_H2))
    δb = Float64.(ics.gas["delta_b"]); vg = ics.gas["v"]       # (n,n,n), (3, n^3)
    vgc = reshape(Float64.(vg), 3, ng, ng, ng)
    cavg(A) = [sum(A[(I-1)*m+1:I*m, (J-1)*m+1:J*m, (K-1)*m+1:K*m]) / m^3 for I in 1:nc, J in 1:nc, K in 1:nc]
    δbc = cavg(δb); vcc = [cavg(vgc[d, :, :, :]) for d in 1:3]
    v0full = Tuple(ics.frame["v_bc"])
    for d in 1:3; vcc[d] .-= (1 - vscale) * v0full[d]; end      # vscale != 1: rescaled streaming (control run), cell fluctuations kept
    get(ENV, "P7C_UNIFV", "0") == "1" && for d in 1:3; vcc[d] .= vscale * v0full[d]; end   # diagnostic: remove the IC velocity structure of the gas (uniform stream)
    v0 = vscale .* v0full; vb0 = BlockAMR.gas_code_velocity(gc, a0, v0)
    D0 = fill(fb, N, N, N); VX = fill(vb0[1], N, N, N); VY = fill(vb0[2], N, N, N); VZ = fill(vb0[3], N, N, N)
    ci = pad+1:pad+nc
    D0[ci, ci, ci] .= fb .* (1 .+ δbc)
    for (V, d) in ((VX, 1), (VY, 2), (VZ, 3))
        V[ci, ci, ci] .= [BlockAMR.gas_code_velocity(gc, a0, (vcc[1][I, J, K], vcc[2][I, J, K], vcc[3][I, J, K]))[d] for I in 1:nc, J in 1:nc, K in 1:nc]
    end
    set_gas_bc!(hier; rho = fb, v = vb0, e = e0, sp = (h1, h2))
    set_level0_gas!(hier; D = vec(D0), vx = vec(VX), vy = vec(VY), vz = vec(VZ), e = fill(e0, N^3), sp1 = fill(h1, N^3), sp2 = fill(h2, N^3))
    # outside velocity: self-consistent float64 drag law with the simulation's own x_e (as in val_a_uniform.jl)
    trk = Trk(a0, collect(v0), ics.gas["xe"])
    function vbc_fun(a)
        a == trk.a && return Tuple(trk.v)
        xe1 = BlockAMR.gas_xe(gc, out); xe0 = trk.xe
        la0 = log(trk.a); la1 = log(a); n = max(1, ceil(Int, (la1 - la0) / 2e-4)); h = (la1 - la0) / n; la = la0; vv = trk.v
        f(l, vv) = (aa = exp(l); xe = xe0 + (xe1 - xe0) * (l - la0) / (la1 - la0); g = BlockAMR.gas_drag_over_H(gc, aa, xe); t = vscale .* drag_target(ics, aa); ntuple(d -> -vv[d] - g * (vv[d] - t[d]), 3))
        for _ in 1:n
            k1 = f(la, vv); k2 = f(la + h/2, vv .+ h/2 .* k1); k3 = f(la + h/2, vv .+ h/2 .* k2); k4 = f(la + h, vv .+ h .* k3)
            vv = vv .+ h/6 .* (k1 .+ 2 .* k2 .+ 2 .* k3 .+ k4); la += h
        end
        trk.a = a; trk.v = collect(vv); trk.xe = xe1
        Tuple(trk.v)
    end
    gs = GasZoom(; gc, hier, hz, outside = out, vbc = vbc_fun, vtarget = a -> vscale .* drag_target(ics, a), a0, dlnamax = dlna, chem = chem)
    hybrid_compute_accel!(hz, a0)
    return (; gs, ics, th, gc, bg, N, L, fb, fc, fh, hz, hier, trk)
end
