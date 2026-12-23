# evolve_census.jl — M21 S0: per-level required time step from EACH limit separately (read-only).  Limits measured here:
#   CFL (cfl·dx_l/smax_l), gas acceleration (sqrt(eta·dx_l/(ν·max|∇φ|_l)), ν = 1.5 Ω_m kick(a,a')/drift(a,a') the code acceleration per unit drift time),
#   densest-cell free fall (eta_ff·0.44/sqrt(ρmax_l/ρ̄) in dln a, the driver's own formula, converted to drift time), particle crossing
#   (cfl_part·dx_l/vmax with the GLOBAL max |v| of the particles: a per-level lower bound, NOT a per-level measurement).
# NOT measured (returned as NaN): per-level particle acceleration criterion (needs the per-tile particle-level pass).
@kernel function _max_rho_k!(out, @Const(D), @Const(live_d), @Const(Dsc), B::Int32, ng::Int32, nd::Int32, stride::Int32)
    t = @index(Global)
    t0 = Int32(t) - Int32(1)
    B3 = B * B * B
    bi = t0 ÷ B3; c = t0 % B3
    @inbounds begin
        slot = live_d[bi + Int32(1)]
        i = c % B + ng; j = (c ÷ B) % B + ng; k = c ÷ (B * B) + ng
        r = Float32(D[(slot - Int32(1)) * stride + _lidx(i, j, k, nd)]) * Dsc[slot]
        out[Int32(t)] = ifelse(isfinite(r), r, 0.0f0)
    end
end

# max over the live cells of level l of a per-cell scalar kernel; resident: one launch, streamed: one pass over the chunks (read-only)
function _census_levelmax(hier::AMRHierarchy, l::Int, which::Symbol)
    lev = hier.levels[l + 1]
    isempty(lev.live) && return 0.0
    function launch!(cl, out, nn)
        if which === :rho
            _max_rho_k!(cl.be)(out, cl.D, cl.live_d, cl.Dsc, Int32(cl.B), Int32(cl.ng), Int32(cl.nd), Int32(cl.stride); ndrange = nn)
        elseif which === :dm                                   # M21 S3b: the DM deposit of the level (lev.dm), unit scale
            _max_rho_k!(cl.be)(out, cl.dm, cl.live_d, device_ones(cl.be, Float32, (length(cl.Dsc),)), Int32(cl.B), Int32(cl.ng), Int32(cl.nd), Int32(cl.stride); ndrange = nn)
        else
            inv2h = Float32(1.0 / (2.0 * level_dx(hier, l)))
            _max_accel_k!(cl.be)(out, cl.phi, cl.live_d, inv2h, Int32(cl.B), Int32(cl.ng), Int32(cl.nd), Int32(cl.stride); ndrange = nn)
        end
    end
    if !_isstreamed(lev)
        nn = length(lev.live) * lev.B^3
        out = device_zeros(lev.be, Float32, (nn,)); launch!(lev, out, nn)
        return Float64(maximum(out))
    end
    ss = _stream(lev); proxy = nothing
    acc = device_zeros(lev.be, Float32, (length(ss.chunks),))
    which === :dm && error("DM density census: streamed levels are not supported (S3b-2)")
    ld = which === :rho ? Symbol[:D] : Symbol[:phi]
    _st_pass!(ss, ld, Symbol[]; tag = :ev_census) do ch, cl
        nn = ch.nl * cl.B^3
        out = device_zeros(lev.be, Float32, (nn,)); launch!(cl, out, nn)
        _devreduce!(view(acc, ch.c:ch.c), identity, max, out)
    end
    return Float64(maximum(acc))
end

"""
    evolve_census(gs; eta_acc = 1.0, eta_ff = (0.4, 0.2), cfl_part = 0.3) -> NamedTuple

Per level (index = level + 1): blocks, cells, streamed?, smax, max|∇φ|, ρmax/ρ̄ and the required dt from each limit (drift-time units), plus the
global particle |v|max.  Valid for the CURRENT state (call after the accelerations / φ of the step are computed).
"""
function evolve_census(gs; eta_acc::Real = 1.0, eta_ff = (0.4, 0.2), cfl_part::Real = 0.3, rho_mean::Real = 1.0)
    hier = gs.hier; hz = gs.hz; gc = gs.gc; a = gs.a
    nl = length(hier.levels)
    live = [!isempty(hier.levels[l].live) for l in 1:nl]
    lmax = something(findlast(live), 1) - 1
    nblk = [length(hier.levels[l+1].live) for l in 0:lmax]
    strm = [_isstreamed(hier.levels[l+1]) for l in 0:lmax]
    dxl = [level_dx(hier, l) for l in 0:lmax]
    smax = [live[l+1] ? Float64(max_signal(hier.levels[l+1], hier.gamma)) : 0.0 for l in 0:lmax]
    gmax = [live[l+1] ? _census_levelmax(hier, l, :phi) : 0.0 for l in 0:lmax]
    rmax = [live[l+1] ? _census_levelmax(hier, l, :rho) / rho_mean : 0.0 for l in 0:lmax]     # ρ/ρ̄ of the GAS (code mean gas density = f_b)
    dt_cfl = [smax[l+1] > 0 ? Float64(hier.cfl) * dxl[l+1] / smax[l+1] : Inf for l in 0:lmax]
    # code acceleration per unit drift time over a nominal step a -> a·e^{1e-4}: ν = 1.5 Ω_m kick/drift (kick/drift ratio is smooth in a)
    an0 = a * exp(1e-4)
    ν = hz === nothing ? 0.0 : 1.5 * hz.spec.Ωm * gc.kick(a, an0) / gc.drift(a, an0)
    dt_acc = [gmax[l+1] * ν > 0 ? sqrt(Float64(eta_acc) * dxl[l+1] / (ν * gmax[l+1])) : Inf for l in 0:lmax]
    dlna_ff = [[rmax[l+1] > 0 ? e * 0.44 / sqrt(rmax[l+1]) : Inf for l in 0:lmax] for e in eta_ff]
    tdl(dl) = isfinite(dl) ? gc.drift(a, a * exp(dl)) : Inf
    dt_ff = [[tdl(d) for d in dl_] for dl_ in dlna_ff]
    vmax = hz === nothing ? 0.0 : Float64(_gz_vmax(hz))
    dt_cross = [vmax > 0 ? Float64(cfl_part) * dxl[l+1] / vmax : Inf for l in 0:lmax]
    return (; a, lmax, nblk, strm, dxl, smax, gmax, rmax, ν, dt_cfl, dt_acc, dlna_ff, dt_ff, vmax, dt_cross, eta_acc, eta_ff, cfl_part, B3 = hier.B^3)
end
