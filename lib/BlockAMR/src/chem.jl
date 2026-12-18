# chem.jl — the fast analytic H+H₂ chemistry (ChemistryKernels.evolve_cell_analytic)
# over a level's block batch.  Species live as UInt16 log₂ mass fractions in the
# block pools (the ChemistryKernels codec — scale-free); gas state decodes through
# the per-block scales.  Flow per level: gather active cells → contiguous f32/u16
# buffers → `solve_chem_analytic_device_u16!` in place (zero-copy on the device)
# → scatter e_int back into Ge (and the ΔGe into Tau, keeping the dual-energy
# pair consistent — the patchgrid convention) + species codes.
#
# nsp convention (analytic_h2): sp[1] = HII, sp[2] = H2I mass fractions.

import ChemistryKernels

lev_nsp(hier::AMRHierarchy) = hier.levels[1].nsp

@kernel function _chem_gather_k!(rho32, e32, h16, m16, hd16,
                                 @Const(D), @Const(Ge), @Const(sp1), @Const(sp2), @Const(sp3),
                                 @Const(cov), @Const(live_d), @Const(Dsc), @Const(Gsc),
                                 B::Int32, ng::Int32, nd::Int32, stride::Int32,
                                 hfloor::UInt16, ecap::Float32, usehd::Bool)
    t = @index(Global)
    t0 = Int32(t) - Int32(1)
    B3 = B * B * B
    bi = t0 ÷ B3; c = t0 % B3
    @inbounds begin
        slot = live_d[bi + Int32(1)]
        base = (slot - Int32(1)) * stride
        i = c % B + ng; j = (c ÷ B) % B + ng; k = c ÷ (B * B) + ng
        idx = base + _lidx(i, j, k, nd)
        d16 = Float32(D[idx])
        ρ = d16 * Dsc[slot]
        # HOT-CELL SKIP (ecap > 0, code specific energy): guard-frozen garbage
        # cells (velocity/energy caps keep-old at unphysical states, T near the
        # 1e9 K solver cap) have cooling times of SECONDS — evolve_cell_analytic
        # grinds its full itcap on them EVERY substep (the j256h "hang": hours
        # per root step at 100% compute).  Feed them ρ=0, e=0: the solver's
        # density clamp makes every rate ~0 → one-iteration exit; the scatter
        # re-derives the same gate and discards the result.
        ehot = ecap > 0.0f0 &&
               Float32(Ge[idx]) * Gsc[slot] > ecap * max(ρ, 1.0f-30)
        # covered cells (child-restriction targets) skip chem the same way —
        # their results are overwritten by restriction (leaf-only chem)
        skip = ehot | (cov[idx] != 0x00)
        skip && (ρ = 0.0f0)
        rho32[Int32(t)] = ρ
        # Representability gate: a cell whose STORED density is below the f16
        # normal range (2^-14; 0, subnormal, or NaN) has ≤10 mantissa bits —
        # its Ge/D ratio is quantization garbage, and the gas_temperature cap
        # then "bounds" it at 1e9 K ⇒ cs ~ 3000× the real signal, re-seeded
        # every step (the bamr256L10 chem-powered blast).  Such cells enter
        # chem as COLD vacuum (e=0 → solver evolves from its tiny floor).
        # skipped cells (covered / hot) enter as rho = 0, e = 0 as documented above: Ge*Gsc/ρ with the zeroed ρ was +Inf/NaN
        # (an Inf-energy cell is inactive, its result is discarded by the scatter, but it must not poison a device launch)
        e32[Int32(t)]   = (d16 > 6.103515625f-5 && !skip) ?
                          Float32(Ge[idx]) * Gsc[slot] / ρ : 0.0f0
        # x_HII floor (codec units): a cell can reach the solver with e = 0 (its
        # stored-f16 Ge underflows in a block whose Ge window is set by a hot
        # dense neighbor — the C/F skin geometry) AND its HII at the codec zero;
        # evolve_cell_analytic's closed-form x_HII then hits a 0/0 corner → NaN.
        # Flooring x_HII at ~1e-12 (six decades below the relic fraction) kills
        # the corner for every cell; the codec is monotonic in the u16 code.
        h16[Int32(t)]   = max(sp1[idx], hfloor)
        m16[Int32(t)]   = sp2[idx]
        usehd && (hd16[Int32(t)] = max(sp3[idx], hfloor))      # HDI (nsp = 3); floored like HII (codec zero → 0/0 corner)
    end
end

@kernel function _chem_scatter_k!(Ge, Tau, sp1, sp2, sp3,
                                  @Const(rho32), @Const(e32), @Const(h16), @Const(m16), @Const(hd16),
                                  @Const(D), @Const(cov), @Const(live_d), @Const(Dsc), @Const(Esc), @Const(Gsc),
                                  B::Int32, ng::Int32, nd::Int32, stride::Int32,
                                  efloor::Float32, ecap::Float32, usehd::Bool)
    t = @index(Global)
    t0 = Int32(t) - Int32(1)
    B3 = B * B * B
    bi = t0 ÷ B3; c = t0 % B3
    @inbounds begin
        slot = live_d[bi + Int32(1)]
        base = (slot - Int32(1)) * stride
        i = c % B + ng; j = (c ÷ B) % B + ng; k = c ÷ (B * B) + ng
        idx = base + _lidx(i, j, k, nd)
        # Representability gate, same test as the gather: a stored-subnormal
        # density cell entered chem as e=0 "cold vacuum" — and with its HII
        # also quantized to the codec floor, evolve_cell_analytic hits a 0/0
        # x_e corner and returns NaN (haloA L2 blocks holding restricted core
        # gas next to voids: 1e8 in-block contrast).  Such cells SKIP chem:
        # write nothing, so solver garbage never leaves the scratch buffers.
        d16s = Float32(D[idx])
        ehot = ecap > 0.0f0 &&
               Float32(Ge[idx]) * Gsc[slot] > ecap * max(d16s * Dsc[slot], 1.0f-30)
        if d16s > 6.103515625f-5 && !ehot && cov[idx] == 0x00
            esc = Esc[slot]; gsc = Gsc[slot]     # Ge on its own scale, Tau on Esc
            ge_old = Float32(Ge[idx]) * gsc
            # CMB temperature floor on the specific internal energy: in a hypersonic
            # f16 collapse the deep core's Ge decays to the chem MIN_TEMPERATURE (1 K,
            # sub-CMB) — unphysical (gas can't Compton-cool below the CMB).  efloor is
            # the code specific-energy at T_CMB(z); 0 disables (library default).
            en = e32[Int32(t)]
            ρn = rho32[Int32(t)]
            # NONFINITE GATE (keep-old-state, the hydro-epilogue philosophy): a
            # solver edge case returning NaN/Inf must never leave the scratch
            # buffers — `NaN < efloor` is FALSE, so without this check the NaN
            # sailed through the floor into Ge AND Tau (the firststar1 z≈24
            # stochastic crash: deposit-atomics jitter shifts which cells hit
            # the evolve_cell_analytic corners run-to-run).
            if isfinite(en) && isfinite(ρn) && ρn > 0.0f0
                en < efloor && (en = efloor)
                ge_new = en * ρn
                Ge[idx]  = _narrow(eltype(Ge), ge_new / gsc)
                Tau[idx] = _narrow(eltype(Tau), (Float32(Tau[idx]) * esc + (ge_new - ge_old)) / esc)
                sp1[idx] = h16[Int32(t)]
                sp2[idx] = m16[Int32(t)]
                usehd && (sp3[idx] = hd16[Int32(t)])
            end
        end
    end
end

"""
    chem_level!(hier, l, dt; a_value, density_units, length_units, time_units,
                hubble = 71, Om = 0.27, OL = 0.73, fh = 0.76)

Advance the fast analytic H+H₂ chemistry over every active cell of level `l`
(`dt` in code time; the `*_units` convert code → CGS exactly as in
`ChemistryKernels.solve_chem_analytic!`).  Needs `hier` built with `nsp ≥ 2`
(sp[1] = HII, sp[2] = H2I).  Updates Ge, Tau (ΔGe-consistent) and the species.
"""
# cached per-level chem staging buffers (cap·B³; reallocated only on pool
# growth — the previous 4×device_zeros per call was per-substep alloc churn)
function _chembufs(lev::Level{V,U,F,I}) where {V,U,F,I}
    nb = lev.cap * lev.B^3
    _slim_on(8) && return (shared_scratch(lev.be, :chem_a, Float32, nb), shared_scratch(lev.be, :chem_b, Float32, nb),
                            shared_scratch(lev.be, :chem_c, UInt16, nb), shared_scratch(lev.be, :chem_d, UInt16, nb))::Tuple{F,F,U,U}
    cb = get(lev.tabs, :chembuf, nothing)
    if cb === nothing || length((cb::Tuple{F,F,U,U})[1]) < nb
        cb = (device_zeros(lev.be, Float32, (nb,)),
              device_zeros(lev.be, Float32, (nb,)),
              device_zeros(lev.be, UInt16, (nb,)),
              device_zeros(lev.be, UInt16, (nb,)))
        lev.tabs[:chembuf] = cb
    end
    return cb::Tuple{F,F,U,U}
end

# HDI u16 code scratch (nsp = 3); a 1-element dummy when HD is off
function _chembuf_hd(lev::Level{V,U,F,I}, usehd::Bool) where {V,U,F,I}
    nb = usehd ? lev.cap * lev.B^3 : 1
    _slim_on(8) && return shared_scratch(lev.be, :chem_e, UInt16, nb)::U
    cb = get(lev.tabs, :chembufhd, nothing)
    if cb === nothing || length(cb::U) < nb
        cb = device_zeros(lev.be, UInt16, (nb,))
        lev.tabs[:chembufhd] = cb
    end
    return cb::U
end

# f32 species MASS-DENSITY scratch (HII_m = ρ·X, H2I_m = 2·n_H2·mh) for the
# full-network solve_chem_device! path (mode = :full_f32).
function _chembufs_f32(lev::Level{V,U,F,I}, usehd::Bool = false) where {V,U,F,I}
    nb = lev.cap * lev.B^3
    nh = usehd ? nb : 1
    _slim_on(8) && return (shared_scratch(lev.be, :chem_f, Float32, nb), shared_scratch(lev.be, :chem_g, Float32, nb),
                            shared_scratch(lev.be, :chem_h, Float32, nh))::Tuple{F,F,F}
    cb = get(lev.tabs, :chembuf32, nothing)
    if cb === nothing || length((cb::Tuple{F,F,F})[1]) < nb || length((cb::Tuple{F,F,F})[3]) < nh
        cb = (device_zeros(lev.be, Float32, (nb,)), device_zeros(lev.be, Float32, (nb,)),
              device_zeros(lev.be, Float32, (nh,)))
        lev.tabs[:chembuf32] = cb
    end
    return cb::Tuple{F,F,F}
end

# u16 FRACTION → f32 MASS DENSITY (ρ·decode) before the f32 full-network solve
@kernel function _sp_u16_to_massdens_k!(hf, mf, df, @Const(h16), @Const(m16), @Const(d16), @Const(rho), usehd::Bool)
    t = @index(Global)
    @inbounds begin
        ρ = rho[t]
        hf[t] = decode_log2sp(Float32, h16[t]) * ρ
        mf[t] = decode_log2sp(Float32, m16[t]) * ρ
        usehd && (df[t] = decode_log2sp(Float32, d16[t]) * ρ)
    end
end

# f32 MASS DENSITY → u16 FRACTION (encode(HII_m/ρ)) after the solve
@kernel function _sp_massdens_to_u16_k!(h16, m16, @Const(hf), @Const(mf), @Const(rho))
    t = @index(Global)
    @inbounds begin
        invρ = 1.0f0 / max(rho[t], 1.0f-30)
        h16[t] = encode_log2sp(max(hf[t] * invρ, 0.0f0))
        m16[t] = encode_log2sp(max(mf[t] * invρ, 0.0f0))
    end
end

# :full_f32 scatter: identical gating to _chem_scatter_k!, but the species come
# back as f32 MASS DENSITIES and the u16 encode happens HERE, through the σΔ
# residual (_sd_spstore!).  Without the carry, a slow process (e.g. IGM H₂
# formation) whose per-call change is below the codec quantum re-freezes to the
# same code every call and never advances — the chem twin of the advective
# fH2/xe pump fixed in _rk_stage_k!.
@kernel function _chem_scatter_f32_k!(Ge, Tau, sp1, sp2, sp3, spr1, spr2, spr3,
                                  @Const(rho32), @Const(e32), @Const(hf), @Const(mf), @Const(df),
                                  @Const(D), @Const(cov), @Const(live_d), @Const(Dsc), @Const(Esc), @Const(Gsc),
                                  B::Int32, ng::Int32, nd::Int32, stride::Int32,
                                  efloor::Float32, ecap::Float32, usehd::Bool)
    t = @index(Global)
    t0 = Int32(t) - Int32(1)
    B3 = B * B * B
    bi = t0 ÷ B3; c = t0 % B3
    @inbounds begin
        slot = live_d[bi + Int32(1)]
        base = (slot - Int32(1)) * stride
        i = c % B + ng; j = (c ÷ B) % B + ng; k = c ÷ (B * B) + ng
        idx = base + _lidx(i, j, k, nd)
        d16s = Float32(D[idx])
        ehot = ecap > 0.0f0 &&
               Float32(Ge[idx]) * Gsc[slot] > ecap * max(d16s * Dsc[slot], 1.0f-30)
        if d16s > 6.103515625f-5 && !ehot && cov[idx] == 0x00
            esc = Esc[slot]; gsc = Gsc[slot]
            ge_old = Float32(Ge[idx]) * gsc
            en = e32[Int32(t)]
            ρn = rho32[Int32(t)]
            if isfinite(en) && isfinite(ρn) && ρn > 0.0f0
                en < efloor && (en = efloor)
                ge_new = en * ρn
                Ge[idx]  = _narrow(eltype(Ge), ge_new / gsc)
                Tau[idx] = _narrow(eltype(Tau), (Float32(Tau[idx]) * esc + (ge_new - ge_old)) / esc)
                ρq = max(ρn, 1.0f-30)
                m1 = hf[Int32(t)]
                m2 = mf[Int32(t)]
                isfinite(m1) && (sp1[idx] = _sd_spstore!(spr1, idx, max(m1, 0.0f0), ρq))
                isfinite(m2) && (sp2[idx] = _sd_spstore!(spr2, idx, max(m2, 0.0f0), ρq))
                if usehd
                    m3 = df[Int32(t)]
                    isfinite(m3) && (sp3[idx] = _sd_spstore!(spr3, idx, max(m3, 1.0f-12 * ρq), ρq))   # HDI floored like the u16 gather (codec zero → 0/0 corner)
                end
            end
        end
    end
end

# LEAF-ONLY chem (RAMSES cooling-on-leaves): cells covered by a child level
# are overwritten by restriction every substep — chem iterations there are
# discarded work, and at a stiff collapse core EVERY level except the deepest
# covers the core, making chem cost grow linearly with depth.  The coverage
# mask is painted from the CHILD level's :res (restriction-target) table.
function _cov_mask!(hier::AMRHierarchy, l::Int)
    lev = hier.levels[l + 1]
    ischunk = haskey(lev.tabs, :chunk_s0)                 # a chunk of a streamed level: the executor's proxy hierarchy ends at the chunk's level, the child comes from the stream record
    clev = ischunk ? lev.tabs[:chunk_child][] : (l + 2 <= length(hier.levels) ? hier.levels[l + 2] : nothing)
    haschild = clev !== nothing && !isempty(clev.live)
    haschild || (clev = nothing)
    # gaszoom-stream: a streamed (pool-less) child keeps no `:res` table that follows regrids, so the mask is keyed by the topology of both levels
    # (every table build bumps the epoch) and the restriction jobs of a streamed child are rebuilt from its metadata
    key = (_topo_epoch(lev), length(lev.live), haschild ? (_topo_epoch(clev), length(clev.live)) : (0, 0))
    cm = get(lev.tabs, :covmask, nothing)
    (cm !== nothing && (get(lev.tabs, :covmask_key, nothing) == key || (!haschild && !haskey(lev.tabs, :covmask_key)))) && return cm      # (a chunk Level of the executor carries its own shared mask)
    # M15: a chunk of a streamed level paints into the executor's ONE shared mask buffer (`lev.tabs[:covmask]`, cmax x stride bytes) instead of allocating a private cap x stride array per chunk
    # (20 k chunk Levels held 5.8 GiB of masks at the 3.4 M-block state, M15_S5 audit).  The painted bytes are cached on the HOST per chunk (keyed by the topology) and uploaded stream-ordered
    # into the shared buffer on each use: same bytes as before.  BAM_STREAM_COVSHARE=0 restores the private device masks.
    nbytes = lev.cap * lev.stride
    if ischunk && haschild && cm !== nothing && length(cm) >= nbytes && get(ENV, "BAM_STREAM_COVSHARE", "1") == "1"
        hc = get(lev.tabs, :covmask_host, nothing)
        if hc !== nothing && get(lev.tabs, :covmask_hkey, nothing) == key && length(hc) == nbytes
            _bs_h2d_s!(lev.be, cm, 1, hc, 1, nbytes)
            return cm
        end
        fill!(view(cm, 1:nbytes), 0x00)
        res = to_device_table(lev.be, build_restrict_jobs_range(clev, lev, lev.tabs[:chunk_s0]::Int, lev.cap))
        res.total > 0 &&
            _rect_paint_k!(lev.be)(cm, res.jobs, res.cellstart, Int32(res.njobs),
                                   Int32(lev.nd), Int32(lev.stride); ndrange = res.total)
        hc = Vector{UInt8}(undef, nbytes)
        _bs_d2h_s!(lev.be, hc, 1, cm, 1, nbytes)
        KernelAbstractions.synchronize(lev.be)          # the host cache must hold the painted bytes before anything else touches it
        lev.tabs[:covmask_host] = hc; lev.tabs[:covmask_hkey] = key
        return cm
    end
    cm = device_zeros(lev.be, UInt8, (lev.cap * lev.stride,))
    if haschild
        # a CHUNK of a streamed parent (tabs[:chunk_s0]): only the children whose parent lies in the chunk's global slot range, parent slots renumbered chunk-locally
        # (the whole-level jobs painted global slot numbers into the chunk's mask: chem then ran on covered cells of some chunks and skipped leaf cells of others; M5)
        res = haskey(lev.tabs, :chunk_s0) ? to_device_table(lev.be, build_restrict_jobs_range(clev, lev, lev.tabs[:chunk_s0]::Int, lev.cap)) :
              _isstreamed(clev) || _poolless(clev) ? to_device_table(lev.be, build_restrict_jobs(clev, lev)) : _tabt(clev, :res)
        res.total > 0 &&
            _rect_paint_k!(lev.be)(cm, res.jobs, res.cellstart, Int32(res.njobs),
                                   Int32(lev.nd), Int32(lev.stride); ndrange = res.total)
    end
    lev.tabs[:covmask] = cm; lev.tabs[:covmask_key] = key
    return cm
end

const _CHEM_MODE_LOGGED = Ref(false)
const _U16_WARNED = Ref(false)
function chem_level!(hier::AMRHierarchy, l::Int, dt::Real;
                     a_value::Real, density_units::Real, length_units::Real,
                     time_units::Real, hubble::Real = 71.0, Om::Real = 0.27,
                     OL::Real = 0.73, fh::Real = 0.76,
                     dtfrac::Real = 0.1, itcap::Int = 5000, rho_switch::Real = 0.0,
                     tmax::Real = 0.0, rate_tables = nothing, cool_tables = nothing,
                     mode::Symbol = :full_f32, deuterium::Bool = lev_nsp(hier) >= 3,
                     highdens = nothing, solver::Symbol = :subcycle, unified_rtol::Real = 1.0e-3)
    lev = hier.levels[l + 1]
    isempty(lev.live) && return nothing
    _isstreamed(lev) && _st_unsupported("chem_level! (the stream W-cycle runs chem per chunk)")
    @assert lev.nsp >= 2 "chem_level! needs nsp ≥ 2 (HII, H2I)"
    usehd = deuterium
    if !_CHEM_MODE_LOGGED[]; _CHEM_MODE_LOGGED[] = true; println("CHEMMODE chem_level! active: mode=", mode, " deuterium=", deuterium, " (level ", l, ")"); flush(stdout); end
    if mode === :full_u16 && !_U16_WARNED[]
        _U16_WARNED[] = true
        @warn "chem_level! mode=:full_u16 encodes u16 INSIDE the solver (ChemistryKernels fast.jl `encode_log2sp`) with NO sigma-Delta carry (lev.spr): any per-call change < half a log2-u16 ULP (0.058 %) is rounded away every call, freezing slow chemistry (x_e, H2) at deep AMR levels (dt ~ 600 yr at L9).  Use :full_f32 = u16 storage + f32 update + sigma-Delta carry (the default)."
    end
    usehd && @assert lev.nsp >= 3 && (mode === :full_u16 || mode === :full_f32) "deuterium chemistry needs nsp ≥ 3 (HII, H2I, HDI) and mode = :full_f32 | :full_u16"
    n = length(lev.live) * lev.B^3
    bufs = _chembufs(lev)
    rho32 = view(bufs[1], 1:n)
    e32   = view(bufs[2], 1:n)
    h16   = view(bufs[3], 1:n)
    m16   = view(bufs[4], 1:n)
    hfloor = ChemistryKernels.encode_log2sp(1.0f-12)
    d16 = _chembuf_hd(lev, usehd)
    sp3 = usehd ? lev.sp[3] : lev.sp[1]
    # hot-cell skip threshold: tmax [K] → code specific internal energy
    T2K  = (length_units / time_units)^2 * 1.21148e-8      # K per code e
    ecap = tmax > 0 ? Float32(tmax / ((hier.gamma - 1) * 1.22 * T2K)) : 0.0f0
    cov = _cov_mask!(hier, l)
    _chem_gather_k!(lev.be)(rho32, e32, h16, m16, d16, lev.D, lev.Ge, lev.sp[1], lev.sp[2], sp3,
                            cov, lev.live_d, lev.Dsc, lev.Gsc, Int32(lev.B), Int32(lev.ng),
                            Int32(lev.nd), Int32(lev.stride), hfloor, ecap, usehd; ndrange = n)
    # BAM_CHEMTRACE=<level>: per-call trace of the densest cell's chem in/out
    # (the in-situ state-history probe — 0-D reconstructions of the fH2 pump all
    # came out clean, so record what states the run ACTUALLY feeds the solver).
    trl = parse(Int, get(ENV, "BAM_CHEMTRACE", "-1"))
    if trl == l
        im = argmax(Array(rho32)[1:n])
        ρi = Array(view(rho32, im:im))[1]; ei = Array(view(e32, im:im))[1]
        xi = ChemistryKernels.decode_log2sp(Float32, Array(view(h16, im:im))[1])
        mi = ChemistryKernels.decode_log2sp(Float32, Array(view(m16, im:im))[1])
        @printf("CHEMTRACE L%d IN : dt=%.3e rho=%.4e e=%.4e T=%.1fK xHII=%.4e fH2=%.4e\n",
                l, dt, ρi, ei, ei*(hier.gamma-1)*1.22*T2K, xi/fh, mi/fh)
    end
    dbg = get(ENV, "BAM_CHEMDBG", "0") == "1"
    local rin, ein, hin, min_
    if dbg
        rin = Array(rho32); ein = Array(e32); hin = Array(h16); min_ = Array(m16)
    end
    # rho_switch > 0 (CGS g/cm³): per-cell handoff — cells denser than rho_switch
    # run the FULL primordial network (3-body H₂ + dissociation), the rest the
    # cheap analytic path.  The analytic path is our IC generator; the dense
    # collapsing core continues on the full network.  0 ⇒ analytic everywhere.
    # solver mode: the FULL primordial network (solve_chem_device*!, evolve_cell)
    # is now as fast as the reduced analytic path (ChemistryKernels Jul-2026), so
    # it is the default.  :full_f32 gathers species as f32 MASS DENSITIES and runs
    # the f32 device solver (the clean-precision validation path); :full_u16 runs
    # the same network directly on the u16 fraction codes (production storage);
    # :analytic_u16 keeps the old reduced path; :hybrid the per-cell density switch.
    ckw = (; a_value, dt, density_units, length_units, time_units,
           hubble, Om, OL, fh, dtfrac, itcap, rate_tables, cool_tables,
           backend = hier.besym, precision = Float32)
    # highdens = ChemistryKernels.HighDensity(...): three-body H₂ (selectable), H₂/HD line
    # opacity (Jeans length from the cell's own ρ,T), CIE; needs the dense closure.  f32 path
    # only (u16 storage + σΔ carry are untouched: the physics lives inside the f32 update).
    if highdens !== nothing
        mode === :full_f32 || error("chem_level!: highdens needs mode = :full_f32")
        # the default solver (ChemistryKernels subcycle_full.jl) always has the high-density physics on and only takes the
        # parametrisation; the legacy dense closure is kept for solver = :legacy
        ckw = solver === :legacy ? merge(ckw, (; highdens, dense = true)) : merge(ckw, (; highdens))
    end
    # solver = :unified: the gate-free implicit Rosenbrock solver of ChemistryKernels (unified.jl): all physics
    # always on (three-body H2, opacity, CIE, He, chemical heating, gamma_eff), no dense/highdens/closure
    # switches; accuracy knob `unified_rtol`.  f32 path only (u16 storage + sigma-Delta carry untouched).
    if solver === :unified
        mode === :full_f32 || error("chem_level!: solver = :unified needs mode = :full_f32")
        ckw = merge(ckw, (; solver = :unified, rtol = unified_rtol,
                          highdens = highdens === nothing ? ChemistryKernels.HighDensity() : highdens))
    elseif solver === :legacy
        ckw = merge(ckw, (; solver = :legacy))        # the pre-2026-11-29 default (explicit sub-cycler + closures; no opacity / chemical heating unless highdens)
    elseif solver !== :subcycle
        error("chem_level!: solver must be :subcycle, :legacy or :unified")
    end
    local hf32, mf32, df32
    if mode === :full_f32
        hf, mf, df = _chembufs_f32(lev, usehd); hf = view(hf, 1:n); mf = view(mf, 1:n); df = view(df, 1:(usehd ? n : 1))
        _sp_u16_to_massdens_k!(lev.be)(hf, mf, df, h16, m16, d16, rho32, usehd; ndrange = n)
        usehd ? ChemistryKernels.solve_chem_device!(rho32, e32, hf, mf, df; deuterium = true, ckw...) :
                ChemistryKernels.solve_chem_device!(rho32, e32, hf, mf; ckw...)
        # NO re-encode into h16/m16 here: the u16 encode happens in the σΔ
        # scatter below (it knows the cell index, so it can carry the per-cell
        # sub-quantum remainder in lev.spr).
        hf32 = hf; mf32 = mf; df32 = df
    elseif mode === :full_u16
        usehd ? ChemistryKernels.solve_chem_device_u16!(rho32, e32, h16, m16, view(d16, 1:n); deuterium = true, ckw...) :
                ChemistryKernels.solve_chem_device_u16!(rho32, e32, h16, m16; ckw...)
    elseif rho_switch > 0 || mode === :hybrid
        ChemistryKernels.solve_chem_hybrid_device_u16!(rho32, e32, h16, m16;
            rho_switch = max(rho_switch, eps(Float64)), ckw...)
    else   # :analytic_u16
        ChemistryKernels.solve_chem_analytic_device_u16!(rho32, e32, h16, m16; ckw...)
    end
    if dbg
        eo = Array(e32)
        # Flag EVERY nonfinite output (a NaN input fails `> 0` comparisons, so
        # gating the check on ein > 0 hid the real culprits), plus finite-but-
        # EXTREME outputs (≥1e4× input) that overflow the f16 Ge encode at
        # scatter.  GATED cells (stored D subnormal) never scatter back — their
        # scratch NaN is benign; print them flagged but only ERROR on non-gated.
        bad = i -> !isfinite(eo[i]) || (ein[i] > 0 && eo[i] > 1.0f4 * ein[i])
        if any(bad, eachindex(eo))
            hd = Array(lev.D); live = Array(lev.live_d)
            B3 = lev.B^3
            gated = i -> begin
                bi = (i - 1) ÷ B3; c = (i - 1) % B3
                slot = Int(live[bi + 1])
                ci = c % lev.B + lev.ng; cj = (c ÷ lev.B) % lev.B + lev.ng
                ck = c ÷ (lev.B^2) + lev.ng
                idx = (slot - 1) * lev.stride + ((ck * lev.nd) + cj) * lev.nd + ci + 1
                Float32(hd[idx]) <= 6.103515625f-5
            end
            nbad = 0; shown = 0
            for i in eachindex(eo)
                bad(i) || continue
                g = gated(i)
                g || (nbad += 1)
                if shown < 12
                    println("CHEMDBG l=", l, " dt=", dt, " a=", a_value,
                            g ? " GATED" : " LIVE",
                            " OUT: e=", eo[i],
                            " IN: rho=", rin[i], " e=", ein[i],
                            " hii_code=", hin[i], " h2_code=", min_[i],
                            " xHII=", ChemistryKernels.decode_log2sp(Float64, hin[i]),
                            " xH2=", ChemistryKernels.decode_log2sp(Float64, min_[i]),
                            " du=", density_units, " tu=", time_units,
                            " vu2=", (length_units/time_units)^2)
                    shown += 1
                end
            end
            flush(stdout)
            nbad > 0 && error("chem NaN: $nbad live cells at level $l")
        end
    end
    # CMB specific-energy floor (code units) at the current redshift, μ=1.22
    # (neutral primordial).  T_CMB = 2.725·(1+z) = 2.725/a; T2 = (l/t)²·mH/kB.
    # Primordial gas cannot Compton- or H₂-cool below the CMB (the H₂ cooling
    # function is CMB-pumped → 0 at T_CMB), so the floor is ON by default at
    # exactly T_CMB.  BAM_TCMB_FLOOR overrides the multiple (0 ⇒ disable, e.g.
    # for a non-cosmological chem test where a_value is a dummy).
    tcmb_mult = parse(Float64, get(ENV, "BAM_TCMB_FLOOR", "1"))
    efloor = 0.0f0
    if tcmb_mult > 0
        T_cmb = tcmb_mult * 2.725 / a_value
        T2 = (length_units / time_units)^2 * 1.21148e-8   # K per code specific-energy
        efloor = Float32(T_cmb / ((hier.gamma - 1) * 1.22 * T2))
    end
    if trl == l
        im = argmax(Array(rho32)[1:n])
        ρi = Array(view(rho32, im:im))[1]; ei = Array(view(e32, im:im))[1]
        if mode === :full_f32
            xi = Array(view(hf32, im:im))[1] / max(ρi, 1.0f-30)
            mi = Array(view(mf32, im:im))[1] / max(ρi, 1.0f-30)
        else
            xi = ChemistryKernels.decode_log2sp(Float32, Array(view(h16, im:im))[1])
            mi = ChemistryKernels.decode_log2sp(Float32, Array(view(m16, im:im))[1])
        end
        @printf("CHEMTRACE L%d OUT: dt=%.3e rho=%.4e e=%.4e T=%.1fK xHII=%.4e fH2=%.4e\n",
                l, dt, ρi, ei, ei*(hier.gamma-1)*1.22*T2K, xi/fh, mi/fh)
        flush(stdout)
    end
    if mode === :full_f32
        _chem_scatter_f32_k!(lev.be)(lev.Ge, lev.Tau, lev.sp[1], lev.sp[2], sp3,
                             lev.spr[1], lev.spr[2], usehd ? lev.spr[3] : lev.spr[1],
                             rho32, e32, hf32, mf32, df32, lev.D, cov, lev.live_d, lev.Dsc, lev.Esc, lev.Gsc,
                             Int32(lev.B), Int32(lev.ng), Int32(lev.nd),
                             Int32(lev.stride), efloor, ecap, usehd; ndrange = n)
    else
        _chem_scatter_k!(lev.be)(lev.Ge, lev.Tau, lev.sp[1], lev.sp[2], sp3,
                             rho32, e32, h16, m16, d16, lev.D, cov, lev.live_d, lev.Dsc, lev.Esc, lev.Gsc,
                             Int32(lev.B), Int32(lev.ng), Int32(lev.nd),
                             Int32(lev.stride), efloor, ecap, usehd; ndrange = n)
    end
    return nothing
end
