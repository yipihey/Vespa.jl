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
