# stream_model.jl — ADR-0009 S6: the cost model of the streamed W-cycle, the predicted-vs-measured line of `memory_report`, and the
# auto-tuner for (chunk size, K, resident chunks).
#
# Model of one ROOT STEP of a gas + DM + self-gravity W-cycle with the finest (leaf) level l_s streamed:
#   kernel time      K = k_unit · U,           U = Σ_l blocks_l · 2^l           (touch-weighted block count: the strict 2:1 W-cycle)
#   bytes            H = h_unit · S,  D = d_unit · S,   S = blocks(l_s) · 2^l_s · (1 − nres/nchunks)    (block-substeps that cross PCIe)
#   copy time        X = H/bw_h2d + D/bw_d2h − β · D/bw_d2h                    (β: the part of the D2H time that runs with H2D)
#   root-step time   T = K + X − η · min(X, K)                                 (η: the part of the copy time hidden behind kernels)
#   ramp             + (H/bw + D/bw)/nchunks  per pass pair  — the first load and the last store of a pass cannot overlap
# The constants are MEASURED (A6000, PCIe 4 x16, pinned memory on the GPU's NUMA node, ADR-0009 S3/S4 benchmark; see `STREAM_CAL`):
# bytes per block-substep are the same at 0.9×, 1.8× and 2.6× (0.387 / 0.220 MB per L2 block-substep), the copy engines run at 24.8 /
# 22.0 GB/s while active, 62 % of the copy time hides behind kernels, and a kernel unit costs 21 µs on the over-size hierarchy (18 µs on the
# 0.9× device run: the one place the model is not exact).  `calibrate_stream!` refits k_unit, η and the byte constants from a measured step.

const STREAM_CAL = Ref((; k_unit = 21.0e-6, eta = 0.62, bw_h2d = 24.8e9, bw_d2h = 22.0e9, beta = 0.55,
                        h_unit = 0.3865e6, d_unit = 0.2204e6, ramp = true))

"Touch-weighted block count U = Σ_l blocks_l · 2^l (`touches = :global`: Σ_l blocks_l)."
function stream_units(hier::AMRHierarchy; touches::Symbol = :wcycle)
    sum((length(lev.live) * (touches === :wcycle ? 2.0^(l - 1) : 1.0) for (l, lev) in enumerate(hier.levels)); init = 0.0)
end

"""
    stream_predict(hier; plan = nothing, cal = STREAM_CAL[], touches = :wcycle) -> NamedTuple

Predicted root-step time of `hier` under `plan` (a `stream_plan` result; default: the streaming configuration the hierarchy is in, or
everything resident): `(; T, K, X, H, D, units, streamed, nres, nchunks)` (seconds / bytes).  Valid for the gas + DM W-cycle of the
benchmark class; HybridZoom's global KDK has a different pass structure (`touches = :global` rescales the kernel units only).
"""
function stream_predict(hier::AMRHierarchy; plan = nothing, cal = STREAM_CAL[], touches::Symbol = :wcycle)
    blocks = Int[length(lev.live) for lev in hier.levels]
    ls = nothing; nres = 0; nch = 1
    if plan === nothing
        for (l, lev) in enumerate(hier.levels)
            if _isstreamed(lev)
                ss = _stream(lev); ls = l - 1; nch = length(ss.chunks); nres = count(c -> c.resident, ss.chunks)
            end
        end
    elseif plan.streamed !== nothing
        ls = plan.streamed; nch = plan.nchunks; nres = plan.nresident
    end
    return stream_predict_counts(blocks; streamed = ls, nchunks = nch, nres, cal, touches)
end

"`stream_predict` from block counts per level (index 1 = level 0) and the streaming configuration — no hierarchy needed (tests, planning)."
function stream_predict_counts(blocks::AbstractVector{<:Integer}; streamed = nothing, nchunks::Int = 1, nres::Int = 0, cal = STREAM_CAL[], touches::Symbol = :wcycle)
    U = sum(blocks[i] * (touches === :wcycle ? 2.0^(i - 1) : 1.0) for i in eachindex(blocks); init = 0.0)
    K = cal.k_unit * U
    streamed === nothing && return (; T = K, K, X = 0.0, H = 0.0, D = 0.0, units = U, streamed = nothing, nres = 0, nchunks = 0)
    S = blocks[streamed + 1] * (touches === :wcycle ? 2.0^streamed : 1.0) * (1 - nres / nchunks)
    H = cal.h_unit * S; D = cal.d_unit * S
    th = H / cal.bw_h2d; td = D / cal.bw_d2h
    X = th + td - cal.beta * td
    T = K + X - cal.eta * min(X, K)
    cal.ramp && (T += (th + td) / max(nchunks - nres, 1) * 2)
    return (; T, K, X, H, D, units = U, streamed, nres, nchunks)
end

"""
    calibrate_stream!(hier, wall; kernel_s = nothing, h2d = nothing, d2h = nothing, eta = nothing) -> cal

Refit `STREAM_CAL` from one measured root step of `hier` (wall seconds; CUPTI kernel seconds, executor byte counters and the hidden-copy
fraction when known).  Only the constants that were measured are changed; without `kernel_s`, k_unit is solved from the wall time with the
other constants fixed.
"""
function calibrate_stream!(hier::AMRHierarchy, wall::Real; kernel_s = nothing, h2d = nothing, d2h = nothing, eta = nothing, touches::Symbol = :wcycle)
    c = STREAM_CAL[]; U = stream_units(hier; touches)
    ls = nothing; nres = 0; nch = 1
    for (l, lev) in enumerate(hier.levels)
        _isstreamed(lev) && (ss = _stream(lev); ls = l - 1; nch = length(ss.chunks); nres = count(x -> x.resident, ss.chunks))
    end
    h_unit, d_unit = c.h_unit, c.d_unit
    if ls !== nothing && h2d !== nothing && d2h !== nothing
        S = length(hier.levels[ls + 1].live) * (touches === :wcycle ? 2.0^ls : 1.0) * (1 - nres / nch)
        h_unit = h2d / S; d_unit = d2h / S
    end
    etan = eta === nothing ? c.eta : Float64(eta)
    k_unit = c.k_unit
    if kernel_s !== nothing
        k_unit = kernel_s / U
    else
        k_unit = (wall - (stream_predict(hier; cal = merge(c, (; k_unit = 0.0, h_unit, d_unit, eta = etan))).T)) / U      # T − K is independent of k_unit only when X > K; first-order refit
        k_unit = max(k_unit, 1e-7)
    end
    STREAM_CAL[] = merge(c, (; k_unit, h_unit, d_unit, eta = etan))
    return STREAM_CAL[]
end

"""
    stream_autotune(hier; budget, chunk_gb = (0.25, 0.4, 0.6, 1.0, 1.5), Ks = (2, 3, 4), touches = :wcycle, verbose = false) -> plan

Choose the chunk size and the number of slot sets K by minimising the predicted root-step time over `stream_plan`s for the device
`budget` (bytes; `margin` = 1 GiB is kept free: the plan's resident estimate was 0.9 GiB low on the 1.8× benchmark): bigger chunks cut the pipeline ramp but their K slot sets and fewer resident chunks cost device memory; more sets hide
more latency but each one is a chunk of device memory.  Candidates whose resident set alone exceeds the budget are discarded.  The
streamed level is the finest one (S3: leaf levels only).  The returned plan carries `predicted` (the `stream_predict` of the choice).
"""
function stream_autotune(hier::AMRHierarchy; budget::Real, chunk_gb = (0.25, 0.4, 0.6, 1.0, 1.5), Ks = (2, 3, 4), touches::Symbol = :wcycle,
                         verbose::Bool = false, margin::Real = 1.0 * 2.0^30, kw...)
    best = nothing; cands = NamedTuple[]
    for cg in chunk_gb, K in Ks
        p = stream_plan(hier; budget = budget - margin, chunk_bytes = cg * 2.0^30, K, touches, warn = false, kw...)
        p.streamed === nothing && return merge(p, (; predicted = stream_predict(hier; plan = p, touches)))      # everything fits
        p.device_fixed > budget - margin && continue
        pr = stream_predict(hier; plan = p, touches)
        push!(cands, (; chunk_gb = cg, K, nres = p.nresident, nchunks = p.nchunks, T = pr.T))
        (best === nothing || pr.T < best.pr.T) && (best = (; p, pr))
    end
    best === nothing && error("stream_autotune: no (chunk, K) fits the budget $(round(budget / 2^30; digits = 1)) GiB")
    if verbose
        for c in sort(cands; by = c -> c.T)[1:min(end, 8)]
            @printf("  chunk %.2f GiB K=%d: %d chunks, %d resident, predicted %.2f s\n", c.chunk_gb, c.K, c.nchunks, c.nres, c.T)
        end
    end
    return merge(best.p, (; predicted = best.pr))
end

function _model_report(io, hier::AMRHierarchy; measured = nothing)
    pr = stream_predict(hier)
    pr.streamed === nothing && return nothing
    @printf(io, "  cost model: predicted root step %.2f s (kernels %.2f s, copies %.2f s = H2D %.0f GB + D2H %.0f GB, %.0f %% hidden)",
            pr.T, pr.K, pr.X, pr.H / 1e9, pr.D / 1e9, 100 * STREAM_CAL[].eta)
    (measured === nothing || measured <= 0) || @printf(io, "; measured %.2f s (%+.0f %%)", measured, 100 * (pr.T / measured - 1))
    println(io)
    return nothing
end

"Record the measured root-step wall time so `memory_report` can print it next to the prediction."
stream_set_measured!(hier::AMRHierarchy, wall::Real) = (for lev in hier.levels; _isstreamed(lev) && (_stream(lev).stats[:measured] = Float64(wall)); end; nothing)

# ── ADR-0009 S8: the cost model of a streamed HybridZoom step (several streamed grid levels + streamed particles) ──────
#
# One global KDK step is a sequence of PASSES; each pass is a pipeline whose time is bounded by its slowest engine:
#   t_pass = max(H/bw_h2d, D/bw_d2h, k_pass) + ramp,     ramp = (H/bw_h2d + D/bw_d2h) / nunits   (first load, last store)
# with k_pass = kp · particle-visits + kb · block-visits (the kernel time of the pass).  The S6 W-cycle model summed all
# bytes of a root step into ONE copy time with a global overlap factor; the S7 streamed parents (several levels, passes of
# very different byte mixes) broke it (−45…−54 %).  Here every pass is counted from the configuration:
#   particle pass A   loads the pending-op classes + positions + mass(es), stores velocities + positions (+ low parts)
#   particle pass B   loads positions (+ mass, + accelerations and stamps with streamed grid levels), stores accelerations
#   per streamed level l (N_l = particles in its chunk ranges, nb_l blocks):
#     deposit         grid: dm stored (packed B³ or the full frame);  particles: N_l × (positions + mass) loaded
#     fold            grid: dm loaded + stored
#     MG entry (A)    grid: dm loaded, the entry defect parked (B³ f32 per block, D2H)
#     MG exit (B)     grid: φ stored (full frame)
#     gather          grid: φ loaded;  particles: N_l × (positions [+ accelerations + stamp]) loaded, accelerations + stamp stored
#   + the resident remainder t_res (topgrid solve, resident level solves, MG iterations, host waits): kr · resident blocks + t0.
# The constants (`STREAM_CAL_HZ`) are calibrated on one measured configuration (`calibrate_stream_hz!`) and predict others.
const STREAM_CAL_HZ = Ref((; bw_h2d = 22.0e9, bw_d2h = 20.0e9, kp = 2.0e-10, kb = 2.0e-7, kr = 1.0e-6, t0 = 0.5, it_mg = 12.0))

"Byte / visit inventory of one streamed HybridZoom step (no regrid)."
function stream_passes_hz(hz)
    ps = get(_PSTREAM, hz, nothing); hier = hz.hier
    N = ps === nothing ? length(hz.parts.px) : ps.main.n
    comp = ps === nothing ? hasproperty(hz.parts, :cx) : ps.comp
    soft = ps !== nothing && ps.massk === :mmain
    bins = get(_TIMEBINS, hz, nothing) !== nothing
    dyn = get(_DYNFRAME, hz, nothing); sums = (dyn !== nothing && dyn.source !== :l1) || get(_MEANACC, hz, false)
    g = ps === nothing ? nothing : _psg(ps)
    sl = [l for l in 1:length(hier.levels)-1 if _isstreamed(hier.levels[l + 1]) && !isempty(hier.levels[l + 1].live)]
    gmode = !isempty(sl)
    passes = NamedTuple[]
    if ps !== nothing
        nA = 3 + 3 + 3 + (comp ? 3 : 0) + 1 + (soft ? 1 : 0)                  # x v a (c) mass (mmain)
        push!(passes, (; name = :passA, H = N * (4nA + (bins ? 1 : 0)), D = N * 4 * (6 + (comp ? 3 : 0)), np = N, nb = 0, units = cld(N, ps.tile)))
        push!(passes, (; name = :passB, H = N * 4 * (3 + (sums ? 1 : 0) + (gmode ? 4 : 0)), D = N * 12, np = N, nb = 0, units = cld(N, ps.tile)))
    end
    for (i, l) in enumerate(sort(sl; rev = true))
        lev = hier.levels[l + 1]; ss = _stream(lev); nb = ss.nb; B3 = lev.B^3; st = lev.stride
        pk = ss.shared[:pack]::Bool
        dmb = (pk ? B3 : st) * 4; phib = st * 4; nch = length(ss.chunks)
        Nl = (g === nothing || ps === nothing || !_psg_sorted(g, ps.main)) ? 0 :
             sum(length(_psg_range(g, ps.main, l, c.c)) for c in ss.chunks; init = 0) + g.novf
        push!(passes, (; name = Symbol(:deposit, l), H = Nl * 16, D = nb * dmb, np = Nl, nb, units = nch))
        push!(passes, (; name = Symbol(:fold, l), H = nb * dmb, D = nb * dmb, np = 0, nb, units = nch))
        # a streamed parent: every MG pass loads the chunk's parent window (φ frames: the Dirichlet ring and the seed)
        wins = get(ss.shared, :pwin, nothing)
        wb = wins === nothing ? 0 : sum(w.nw for w in wins) * hier.levels[l].stride * 8      # φ + dm frames (measured: the executor counters)
        push!(passes, (; name = Symbol(:mgA, l), H = nb * dmb + wb, D = nb * B3 * 4, np = 0, nb, units = nch))
        push!(passes, (; name = Symbol(:mgB, l), H = wb, D = nb * phib, np = 0, nb, units = nch))
        push!(passes, (; name = Symbol(:gather, l), H = nb * phib + Nl * (i == 1 ? 12 : 28), D = Nl * 16, np = Nl, nb, units = nch))
    end
    nres = sum((length(lev.live) for lev in hier.levels if !_isstreamed(lev)); init = 0)
    nstr = sum((length(lev.live) for lev in hier.levels if _isstreamed(lev)); init = 0)
    return (; passes, nres, nstr, N)
end

"Predicted s/step of a streamed HybridZoom (no regrid): `(; T, passes = [(name, t, H, D)], t_res, H, D)`."
function stream_predict_hz(hz; cal = STREAM_CAL_HZ[])
    inv = stream_passes_hz(hz)
    out = NamedTuple[]; T = 0.0; Ht = 0.0; Dt = 0.0
    for p in inv.passes
        th = p.H / cal.bw_h2d; td = p.D / cal.bw_d2h
        k = cal.kp * p.np + cal.kb * p.nb
        t = max(th, td, k) + (th + td) / max(p.units, 1)
        push!(out, (; name = p.name, t, H = p.H, D = p.D)); T += t; Ht += p.H; Dt += p.D
    end
    # the streamed levels' MG iterations run on the resident compact vectors: kb-scaled per iteration
    t_res = cal.t0 + cal.kr * inv.nres + cal.kb * cal.it_mg * inv.nstr
    return (; T = T + t_res, passes = out, t_res, H = Ht, D = Dt)
end

"""
    calibrate_stream_hz!(hz, timers; wall) -> cal

Fit `STREAM_CAL_HZ` from one measured streamed HybridZoom step: `timers` = Dict(pass name => measured seconds per step)
for the particle passes (`:passA`, `:passB`) and the streamed-level passes; `wall` the measured s/step.  The kernel
constants kp, kb are fitted from the passes that are not copy-bound; t0 absorbs the remainder.
"""
function calibrate_stream_hz!(hz, timers::AbstractDict; wall::Real)
    c = STREAM_CAL_HZ[]; inv = stream_passes_hz(hz)
    # per-particle kernel unit from the particle passes, per-block unit from the grid passes (where the measured time
    # exceeds the copy bound, the excess is kernel time)
    kp = c.kp; kb = c.kb; npv = 0.0; ex_p = 0.0; nbv = 0.0; ex_b = 0.0
    for p in inv.passes
        haskey(timers, p.name) || continue
        tx = max(p.H / c.bw_h2d, p.D / c.bw_d2h)
        if p.np > 0; npv += p.np; ex_p += max(timers[p.name], tx); else; nbv += p.nb; ex_b += max(timers[p.name], tx); end
    end
    npv > 0 && (kp = ex_p / npv * 0.9)
    nbv > 0 && (kb = ex_b / nbv * 0.9)
    STREAM_CAL_HZ[] = merge(c, (; kp, kb))
    pr = stream_predict_hz(hz)
    STREAM_CAL_HZ[] = merge(STREAM_CAL_HZ[], (; t0 = max(0.0, c.t0 + wall - pr.T)))
    return STREAM_CAL_HZ[]
end

# ── multi-level residency plan (gaszoom-stream): WHICH levels go to the host ───────────────────────────────────────────────────────────────
"Padded block stride and device bytes per block of the `stream_plan_levels` byte model."
function _stream_perblk(B::Int, ng::Int, nsp::Int, slim::Bool)
    nd = B + 2ng; stride = ((nd^3 + 63) ÷ 64) * 64
    perblk = stride * 4.0 * (6 + (slim ? 0 : 6) + nsp * 2 + 3) + 16.0 * stride / 4          # gas R (+O), species (u16 R + f32 residual ~ 2 words), phi, rhs, dm, scales/tables
    return stride, perblk
end

"""
    stream_plan_levels(blocks, nsub; B, ng, nsp, budget, fixed, K = 3, chunk_blocks = 2048, slim = true, overhead = 0.15)

Choose the levels to stream (level >= 1) so that the resident set fits `budget` bytes.  `blocks[l+1]` = live blocks of level l, `nsub[l+1]` = substeps of level l
per root step (touches; 2^l for the strict W-cycle, measured ratios of `hier.nstep` or the per-level step rule otherwise), `fixed` = device bytes outside the level pools
(top grid + HybridZoom, particles, MG work vectors, scratch).  A level costs `bytes[l] = blocks x stride x (6 + 6 O (unless slim) + nsp x 8 + 12) x 4 B`-ish on the device;
streaming it leaves `overhead x bytes[l]` (face buffers, chunk tables) plus the shared slot pool `K x chunk_blocks x per-block bytes`.  The levels with the LOWEST
touches per byte are streamed first: the large, rarely stepped coarse/static levels go to the host, the many-times-stepped hot fine levels stay resident as long as they fit.
Returns `(levels, resident_bytes, host_bytes, fits)`.  M20: levels `>= resident_from` (the subcycling levels: GROWREGRID refines their children every substep, and they take many
substeps per root step) are never streamed and stay in the resident byte count.
"""
function stream_plan_levels(blocks::AbstractVector{<:Integer}, nsub::AbstractVector{<:Real}; B::Int, ng::Int, nsp::Int, budget::Real, fixed::Real,
                            K::Int = 3, chunk_blocks::Union{Int,Symbol} = 2048, slim::Bool = true, overhead::Real = 0.15,
                            fresh::Bool = fresh_pghost(), resident_from::Int = typemax(Int))
    if chunk_blocks === :auto          # the LARGEST chunk (fewest passes, best copy/compute overlap: 4096 was 1.7x faster than 1024 at C5) whose plan still fits 90 % of the budget
        best = nothing
        for cb in (16384, 8192, 4096, 2048, 1024, 512)
            p = stream_plan_levels(blocks, nsub; B, ng, nsp, budget = 0.9 * budget, fixed, K, chunk_blocks = cb, slim, overhead, fresh, resident_from)
            p.fits && (best = (; p..., chunk_blocks = cb); break)
        end
        # M19: nothing fits the budget (everything is streamed anyway) -> 4096-block chunks, NOT 512: M18/M19 at L28: 512 265 s, 2048 184-192 s, 4096 ~164 s/step (fewer launches, smaller parent-window halo; +3.3 GiB device vs 2048)
        best === nothing && (best = (; stream_plan_levels(blocks, nsub; B, ng, nsp, budget, fixed, K = max(K, 3), chunk_blocks = 4096, slim, overhead, fresh, resident_from)..., chunk_blocks = 4096))
        return best
    end
    stride, perblk = _stream_perblk(B, ng, nsp, slim)
    bytes = [b * perblk for b in blocks]
    total = fixed + sum(bytes) + (slim ? 6 * stride * 4.0 * maximum(blocks; init = 0) : 0.0)       # the shared slim O set is sized by the largest level
    total <= budget && return (; levels = Int[], chunk_blocks, resident_bytes = total, host_bytes = 0.0, fits = true)
    cand = [l for l in 1:length(blocks)-1 if blocks[l+1] > 0 && l < resident_from]      # M20: levels >= resident_from (the subcycling ones) are never streamed
    sort!(cand; by = l -> nsub[l+1] / max(bytes[l+1], 1.0))
    chosen = Int[]; res = total
    pool = K * chunk_blocks * perblk * (1.3 + 0.35)        # slot sets + parent-window buffers (measured: 1.65 GiB for K 2, 2048 blocks)
    for l in cand
        res <= budget && break
        isempty(chosen) && (res += pool)                       # the shared slot pool appears with the first streamed level
        res -= bytes[l+1] * (1 - overhead); push!(chosen, l)
    end
    sort!(chosen)
    if fresh && !isempty(chosen)
        # M17: BAM_FRESH_PGHOST=1 (regrid.jl `_fresh_news_prefix!`): below the first streamed level a RESIDENT level may only have a STREAMED parent (its news go through the
        # parent's window, `resnews`); a resident level under a resident parent below a streamed level gets fresh news the prefix refresh cannot give
        # ("resident level .. below the streamed level .. gets regrid news (unsupported)": GAS_STREAM=auto:13 once picked [2,3,4,5,7,8]).  Stream the finer level of every such pair.
        for l in (chosen[1] + 1):min(length(blocks) - 1, resident_from - 1)       # (M20: resident chains below the streamed prefix get their news in `_fresh_news_tail!`)
            (blocks[l+1] > 0 && !(l in chosen) && !((l - 1) in chosen)) || continue
            push!(chosen, l); res -= bytes[l+1] * (1 - overhead)
        end
        sort!(chosen)
    end
    return (; levels = chosen, chunk_blocks, resident_bytes = res, host_bytes = sum(bytes[l+1] for l in chosen; init = 0.0) * 0.4, fits = res <= budget)
end

"""
    stream_plan_residency(blocks; B, ng, nsp, budget, fixed, chunk_blocks, ldm, K = 3, headroom = 0.0, slim = true, overhead = 0.15) -> NamedTuple

S4 R1 (SPEC.md Amendment 14): residency BY SUFFIX.  Levels `1..lr-1` are streamed, levels `lr..finest` resident (level 0 is always resident).  `blocks[l+1]` = live blocks of level l;
`finest` = the last level with blocks.  Same byte model as `stream_plan_levels`: a level costs `blocks x perblk`; a streamed level leaves `overhead x` that on the device; the shared slot pool
`K x chunk_blocks x perblk x (1.3 + 0.35)` exists only when some level is streamed (lr > 1); the slim shared O set is `6 stride 4 B x` the largest RESIDENT level (level 0 included).
Resident levels with children (level 0 and lr..finest-1) also hold `stepwork` = (9 + nsp/2) stride words per block during their step (start-of-step copy, phi at the start, two phi rings).
Total(lr) = fixed + level 0 + resident levels lr..finest + stepwork + O set + overhead of the streamed levels + pool + headroom.  `lr` = the SMALLEST lr in 1..finest with Total(lr) <= budget; if that lr > `ldm`
(or none fits) nothing is resident: `lr = nothing`, `ok = false`.  Pure: no environment reads.
Returns `(; lr, ok, lr_fit, why, parts, total, budget)`; `lr_fit` = the smallest fitting lr whatever ldm says (nothing if none), `parts` = NamedTuple of bytes of the lr_fit (lr if resident)
configuration: `(fixed, level0, resident, stepwork, oset, overhead, pool, headroom)`; `why` is :ok, :above_ldm or :budget.
"""
function stream_plan_residency(blocks::AbstractVector{<:Integer}; B::Int, ng::Int, nsp::Int, budget::Real, fixed::Real, chunk_blocks::Integer, ldm::Integer,
                               K::Int = 3, headroom::Real = 0.0, slim::Bool = true, overhead::Real = 0.15)
    stride, perblk = _stream_perblk(B, ng, nsp, slim)
    bytes = [b * perblk for b in blocks]
    fin = findlast(>(0), blocks); fin = fin === nothing ? 0 : fin - 1            # finest level with blocks
    pool = K * chunk_blocks * perblk * (1.3 + 0.35)
    function parts(lr)
        res = sum((bytes[l+1] for l in lr:fin); init = 0.0)
        mx = maximum((blocks[l+1] for l in vcat(0, lr:fin)); init = 0)
        oset = slim ? 6 * stride * 4.0 * mx : 0.0
        ov = overhead * sum((bytes[l+1] for l in 1:min(lr - 1, fin)); init = 0.0)
        # work arrays a resident level with children holds DURING its step (PFCACHE): start-of-step copy of gas (6 words) + species (u16), phi at the start, two phi rings
        work = fin >= 1 ? stride * 4.0 * (6 + nsp / 2 + 3) * (blocks[1] + sum((blocks[l+1] for l in lr:(fin - 1)); init = 0)) : 0.0
        (; fixed = Float64(fixed), level0 = bytes[1], resident = res, stepwork = work, oset, overhead = ov, pool = lr > 1 ? pool : 0.0, headroom = Float64(headroom))
    end
    tot(p) = p.fixed + p.level0 + p.resident + p.stepwork + p.oset + p.overhead + p.pool + p.headroom
    for lr in 1:fin
        p = parts(lr)
        if tot(p) <= budget
            ok = lr <= ldm
            return (; lr = ok ? lr : nothing, ok, lr_fit = lr, why = ok ? :ok : :above_ldm, parts = p, total = tot(p), budget = Float64(budget))
        end
    end
    return (; lr = nothing, ok = false, lr_fit = nothing, why = :budget, parts = fin >= 1 ? parts(fin) : parts(1), total = fin >= 1 ? tot(parts(fin)) : tot(parts(1)), budget = Float64(budget))
end
