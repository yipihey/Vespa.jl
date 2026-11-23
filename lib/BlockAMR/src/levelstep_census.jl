# levelstep_census.jl — ADR-0009 S10 measurement: per-level own stable steps (gas CFL from the level's own max signal, DM acceleration
# criterion tau_i = sqrt(eps_i/|a_i|) of the particles whose finest covering level is l) and the resulting Enzo-style substep counts /
# cell- and particle-update totals versus the strict 2:1 W-cycle with one global lambda.  Read-only (no state change).

"""
    levelstep_census(gs::GasZoom; dt_dm = nothing, dt_cur = nothing, dt_root_cap = nothing, qref = 0.003) -> NamedTuple

`dt_dm` = the DM root rule step in drift units (the driver's `dlna_dm` mapped through `gc.drift`); `dt_root_cap` = the expansion cap (drift
units).  Per level: blocks, cells, own gas dt (cfl·dx_l/smax_l), particle count, DM dt (dt_dm·τ_min,l/τ_ref).  Returns the 2:1 and the
Enzo substep counts (equal-division and literal-last-shortened) and the update totals per unit drift time.
"""
function levelstep_census(gs; dt_dm = nothing, dt_cur = nothing, dt_root_cap = nothing, qref::Real = 0.003)
    hier = gs.hier; hz = gs.hz; be = hier.be
    nl = length(hier.levels); B3 = hier.B^3
    live = [!isempty(hier.levels[l].live) for l in 1:nl]
    lmax = something(findlast(live), 1) - 1
    nblk = [length(hier.levels[l+1].live) for l in 0:lmax]
    smax = [live[l+1] ? Float64(max_signal(hier.levels[l+1], hier.gamma)) : 0.0 for l in 0:lmax]
    dxl = [level_dx(hier, l) for l in 0:lmax]
    dt_g = [smax[l+1] > 0 ? Float64(hier.cfl) * dxl[l+1] / smax[l+1] : Inf for l in 0:lmax]
    npl = zeros(Int, lmax + 1); dt_p = fill(Inf, lmax + 1); tauref = NaN
    if hz !== nothing && !isempty(hz.parts.px)
        hz.acc_valid || hybrid_compute_accel!(hz, gs.a)
        np = length(hz.parts.px)
        plev = device_zeros(be, UInt8, (np,))
        particle_levels!(hier, hz.parts, plev; lmax_dm = hz.amr_levels > 0 ? min(hz.amr_levels, nl - 1) : 0)
        lt = device_zeros(be, Float32, (np,))
        d_ = get(_DYNFRAME, hz, nothing)
        gq = d_ === nothing ? (0.0f0, 0.0f0, 0.0f0) : (0.0f0, 0.0f0, 0.0f0)    # raw peculiar acceleration (frame subtraction omitted: conservative)
        for r in ptile_ranges(np)
            _pb_lt_k!(be)(view(lt, r), view(plev, r), view(hz.ax, r), view(hz.ay, r), view(hz.az, r), gq, _pb_le(hier); ndrange = length(r))
        end
        ltH = to_host(lt); plH = to_host(plev)
        tauref = _pb_quantile(ltH, qref)
        mn = fill(Inf32, lmax + 1)
        for i in eachindex(ltH)
            l = Int(plH[i]); l = l > lmax ? 0 : l
            npl[l+1] += 1
            v = ltH[i]; isfinite(v) && v < mn[l+1] && (mn[l+1] = v)
        end
        # DM step at level l: dt_dm * 2^(log2 tau_min,l - log2 tau_ref) (the global rule is set by the core particles = qref quantile)
        dt_dm !== nothing && (dt_p = [npl[l+1] > 0 && isfinite(mn[l+1]) ? dt_dm * exp2(Float64(mn[l+1]) - tauref) : Inf for l in 0:lmax])
    end
    own = min.(dt_g, dt_p)
    cap = dt_root_cap === nothing ? Inf : dt_root_cap
    root = min(own[1], cap)
    # 2:1 reference: the actual global step (lambda_glob*dx0): min over levels of dt_g,l * 2^l (its own dx scaling), further capped by DM rule / expansion
    dt2 = min(minimum(dt_g[l+1] * 2.0^l for l in 0:lmax if isfinite(dt_g[l+1])), dt_cur === nothing ? Inf : dt_cur, cap)
    # Enzo substeps per root step, equal-division and literal (own step, last shortened)
    n_eq = zeros(Int, lmax + 1); n_lit = zeros(Int, lmax + 1)
    dtp = root; cnt = 1; nlit = 1; n_eq[1] = 1; n_lit[1] = 1; dts = root
    cum_eq = 1.0; cum_lit = 1.0
    for l in 1:lmax
        k = isfinite(own[l+1]) ? max(1, ceil(Int, dtp / own[l+1] - 1e-9)) : 1
        cum_eq *= k; n_eq[l+1] = round(Int, cum_eq); dtp = dtp / k
    end
    # literal: total steps at level l per root step = ceil(T_{l-1,sub}/own_l) summed over parent substeps; with fixed own, = cumulative sum of ceil(parent step / own)
    ptimes = [root]
    for l in 1:lmax
        new = Float64[]
        for T in ptimes
            k = isfinite(own[l+1]) ? max(1, ceil(Int, T / own[l+1] - 1e-9)) : 1
            for _ in 1:k; push!(new, min(own[l+1], T) ); end    # (last one shortened in reality; equal sizes for counting)
        end
        n_lit[l+1] = length(new); ptimes = new
        length(new) > 5_000_000 && break
    end
    # per unit drift time
    cells = nblk .* B3
    n_g = zeros(Int, lmax + 1); n_g[1] = 1; dtq = dt2; cg = 1.0
    for l in 1:lmax          # gas-only variable ratios at the CURRENT root step (DM/gravity stay global KDK): n_l = ceil(dt_{l-1}/own_gas_l), equal division
        k = isfinite(dt_g[l+1]) ? max(1, ceil(Int, dtq / dt_g[l+1] - 1e-9)) : 1
        cg *= k; n_g[l+1] = round(Int, cg); dtq /= k
    end
    work_gv = sum(cells[l+1] * n_g[l+1] for l in 0:lmax) / dt2
    work2 = sum(cells[l+1] * 2.0^l for l in 0:lmax) / dt2
    worke = sum(cells[l+1] * n_eq[l+1] for l in 0:lmax) / root
    worke_lit = sum(cells[l+1] * n_lit[l+1] for l in 0:lmax) / root
    pw2 = sum(npl[l+1] * 2.0^l for l in 0:lmax) / dt2          # particle kick/drift updates (2:1: every particle every ROOT... see report: global KDK = np per root step)
    pwe = sum(npl[l+1] * n_eq[l+1] for l in 0:lmax) / root
    pw2g = sum(npl) / dt2
    return (; a = gs.a, nblk, cells, smax, dt_g, dt_p, npl, tauref, dt2, root, n_eq, n_lit, work2, worke, worke_lit, n_g, work_gv, pw2, pw2g, pwe, own, cap, dt_dm)
end
