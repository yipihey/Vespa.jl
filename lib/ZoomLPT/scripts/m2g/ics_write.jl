# Step 1 after the MUSIC2 GPU port: the per-level x, v of run_ic_stream! (l27_stream.jl dump: x_c_Lxx.f32 / v_c_Lxx.f32, padded Poisson boxes, NB = 4 ghosts)
# written as a deepzoom-ics/2 particle set (ics.h5 + ics_tiers.h5) with the SAME writers as prepare17.jl
# (ZL.write_deep_zoom_ics_streamed, ZL.write_tier_mask) and the same particle layout (cells, order, tiers, mask) as a dense reference run.
#
#   julia -t 16 --project=lib/ZoomLPT/scripts/p10 ics_write.jl <dense run dir (layout: ics.h5, ics_tiers.h5, run.toml)> <noise/meta dir> <x,v dump dir> <out dir>
#
# CONVENTIONS (verified against the dense ics.h5: LSQ slope of dense dx on L*x_box = 0.9990-0.9997 at L27..L24, sign +; v scale = 1.2 % above dense p = ZeroRadiation, see commit):
#   x_box = +grad(u1 - 3/7 u2) in BOX units  ->  displacement [h^-1 Mpc] = boxlength * x_box (sign +), at a_start = 1/(1+zstart);
#   v_dump = vfact * grad(u1 + 6/7 u2) (box units) -> peculiar velocity [km/s] = boxlength * v_dump, vfact = f a H/h (MUSIC, ZeroRadiation);
#   canonical momentum (prepare17 / hybrid_particles): p = a^3 E dx/da = a * v_pec / 100 (E drops out: v_pec = a^2 H dx/da, H = 100 E km/s/(h^-1 Mpc)).
# The law (ode_law_all / LawTime, as prepare17) has 3 components at a_start: x-weights w = (D0, 0, w3), p-weights dW/da = (0, dw2, dw3).  The MUSIC field is
# written as psi_1 = displacement / D0 (x only) and psi_2 = p / (a^3 E dw2) (p only), psi_3 = 0: x = q + sum_o w_o (psi_o - mean), p = a^3 E sum_o dw_o (psi_o - mean) are
# then EXACTLY the MUSIC displacement and velocity (frame-relative, V-weighted mean over the particles, as hybrid_particles / the streamed writer do).
# OUT-OF-CORE (step 7): the dense layout is read in particle chunks, x/v are gathered level by level into a file-backed Float32 scratch (6 x N, Mmap) and the writer
# (ZL.write_deep_zoom_ics_blocks) pulls particle blocks from it: host anon memory O(chunk + one level of dumps), no N-sized heap arrays.  Output identical to the in-core version.
using ZoomLPT, HDF5, Printf, Statistics, Mmap, TOML, LinearAlgebra
const ZL = ZoomLPT; const NB = 4
include(joinpath(@__DIR__, "ics_common.jl"))
include(joinpath(@__DIR__, "..", "p13b", "common13.jl")); include(joinpath(@__DIR__, "..", "p13b", "lin13.jl"))
const T00 = time()
const LOGF = Ref{IO}(devnull)
lg(args...) = (s = string(args...); println(s); println(LOGF[], s); flush(LOGF[]))

function build_law(a0, LEV)
    L = BOX13; Din = ZL.lcdm_growth_ratio(ZSTART13; Om=COSMO13.Omega_m)
    bg, lt = load_lin13(); kt = exp.(lt.lnk[:m])
    law = ode_law_all(lt; kband=(kt[1] * 1.0001, kt[end]), arange=(exp(lt.lna[1]), min(1 / (1 + parse(Float64, get(ENV, "P14_ZLAW", "8"))), exp(lt.lna[end]))), nodes=600, scale=Din)
    return ZL.LawTime(law, bg; order2=true, kref=π / (L / 2.0^LEV))
end

# threaded helpers (post-pass speed-up: same results as the serial loops they replace)
"bbox of the cell index (relative to the box origin) of the particles tt[:, r] of a level, and the number outside [0, pn): threaded, deterministic"
function level_cover(tt::Matrix{Int}, r::UnitRange{Int}, st, pn, nl::Int)
    n = length(r); nch = max(1, min(4 * Threads.nthreads(), n ÷ 65536))
    LO = fill(typemax(Int), 3, nch); HI = fill(typemin(Int), 3, nch); NO = zeros(Int, nch); h = nl ÷ 2
    Threads.@threads for c in 1:nch
        e0 = first(r) + div((c - 1) * n, nch); e1 = first(r) + div(c * n, nch) - 1; nout = 0
        @inbounds for e in e0:e1
            out = false
            for a in 1:3
                x = mod(tt[a, e] - st[a], nl); x >= h && (x -= nl)
                x < LO[a, c] && (LO[a, c] = x); x > HI[a, c] && (HI[a, c] = x)
                (x < 0 || x >= pn[a]) && (out = true)
            end
            out && (nout += 1)
        end
        NO[c] = nout
    end
    return [minimum(LO[a, :]) for a in 1:3], [maximum(HI[a, :]) for a in 1:3], sum(NO)
end
"first index e in r minimising |q[:, e]|^2 (= argmin of the comprehension sum(abs2, q[:, e]), first index on ties)"
function nearest_idx(q::Matrix{Float64}, r::UnitRange{Int})
    n = length(r); nch = max(1, min(4 * Threads.nthreads(), n ÷ 65536)); bv = fill(Inf, nch); bi = zeros(Int, nch)
    Threads.@threads for c in 1:nch
        e0 = first(r) + div((c - 1) * n, nch); e1 = first(r) + div(c * n, nch) - 1; v = Inf; ix = 0
        @inbounds for e in e0:e1
            w = abs2(q[1, e]) + abs2(q[2, e]) + abs2(q[3, e])
            w < v && (v = w; ix = e)
        end
        bv[c] = v; bi[c] = ix
    end
    k = 1; for c in 2:nch; bv[c] < bv[k] && (k = c); end
    return bi[k]
end

"element data of the block e0 .. e0+m-1 from the Float32 x/v scratch (type-stable kernel behind a function barrier)"
function fill_block_src!(B::DZSrcBlock, XV::Matrix{Float32}, lev::Vector{UInt8}, li_of::Vector{UInt8}, Vlev::Vector{Float64}, e0::Int, m::Int, want_psi::Bool, L::Float64, D0::Float64, b1::NTuple{3,Float64}, b2::NTuple{3,Float64}, s1::Float64, den2::Float64)
    p1 = B.psi[1]; p2 = B.psi[2]; p3 = B.psi[3]
    Threads.@threads for i in 1:m
        @inbounds begin
            e = e0 + i - 1; li = li_of[Int(lev[e])+1]; B.li[i] = li; B.V[i] = Vlev[Int(li)]
            if want_psi
                for c in 1:3
                    p1[c, i] = L * Float64(XV[c, e]) / D0 - b1[c]; p2[c, i] = s1 * Float64(XV[3+c, e]) / den2 - b2[c]; p3[c, i] = 0.0
                end
            end
        end
    end
    return nothing
end
function main(denseDir, dumpDir, xvDir, outDir)
    mkpath(outDir); LOGF[] = open(joinpath(outDir, "ics_write.log"), "a")
    ip_d = joinpath(denseDir, "ics.h5"); tp_d = joinpath(denseDir, "ics_tiers.h5"); rc = TOML.parsefile(joinpath(denseDir, "run.toml"))
    meta = read_m2g_meta(dumpDir); L = meta.L
    t0 = time(); lay = open_layout(ip_d); d = lay; lg(@sprintf("[prof] open_layout %.1f s", time() - t0))
    a0 = lay.a_start; R_T = lay.RT; lmax = lay.levs[end]; N = lay.N
    lawtask = Threads.@spawn build_law(a0, lmax)          # the growth law (10 s) runs while the coverage / gather loops use the other threads
    lg("layout from ", ip_d, ": ", N, " particles, levels ", lay.levs, ", a_start ", a0, ", R_T ", R_T, @sprintf("  [%.1f s]", time() - t0))
    # ---- coverage: every particle cell inside the Poisson interior of its level (+ the particle nearest q_ref on the finest level, for the bulk)
    nbad = 0; qn = 0; qnv = Inf
    lg("COVERAGE (tier cells vs MUSIC Poisson interior, cell index relative to the box origin; margin = distance of the tier bbox to the box edge)")
    for l in sort(lay.levs; rev=true)
        r = lay.ranges[l]; st = true_start(meta, l); pn = meta.lev[l].pn; nl = 2^l
        LO = fill(typemax(Int), 3); HI = fill(typemin(Int), 3); nout = 0
        foreach_chunk(lay, r) do rr, tt, qrel, m
            lo, hi, no = level_cover(tt, 1:m, st, pn, nl)
            LO .= min.(LO, lo); HI .= max.(HI, hi); nout += no
            if l == lmax
                i = nearest_idx(qrel, 1:m); w = abs2(qrel[1, i]) + abs2(qrel[2, i]) + abs2(qrel[3, i])
                w < qnv && (qnv = w; qn = first(rr) + i - 1)
            end
        end
        nbad += nout
        lg(@sprintf("  L%d (tier %d): %d cells, bbox lo %s hi %s, box [0,%s), outside %d, margin lo %s hi %s", l, lmax - l, length(r), string(LO), string(HI), string(pn), nout, string(LO), string([pn[a] - 1 - HI[a] for a in 1:3])))
    end
    lg(@sprintf("[prof] coverage %.1f s", time() - t0)); nbad == 0 || error("$nbad particle cells lie outside the MUSIC Poisson boxes (see COVERAGE above): rerun with a MUSIC config whose boxes cover the tiers")
    # ---- law, momentum conversion
    t1 = time(); LT = fetch(lawtask); D0 = ZL.lt_D(LT, a0); w = ZL.lt_weights(LT, D0); dwda = ZL.lt_dWda(LT, D0); pref = a0^3 * ZL.lt_E(LT, a0)
    length(w) == 3 && w[2] == 0.0 && dwda[1] == 0.0 || error("unexpected law structure w=$w dwda=$dwda")
    lg(@sprintf("law: D0 %.8e w %s dW/da %s a^3E %.6e  [%.1f s]", D0, string(w), string(dwda), pref, time() - t1))
    # ---- gather x, v at the particle cells into the scratch (Float32 exactly as dumped / fine-averaged).  Covered cells: M2G_COVERED = fine (default) | mg | own, as before
    cmode = get(ENV, "M2G_COVERED", "fine"); cmode in ("mg", "own", "fine") || error("M2G_COVERED=$cmode")
    lg("covered-cell mode: ", cmode)
    t2 = time(); scr = joinpath(outDir, "scratch"); mkpath(scr); XV = scratch_array(joinpath(scr, "xv.f32"), Float32, 6, N)
    prevdir = get(ENV, "M2G_PRE_DIR", joinpath(xvDir, "pre")); TP = Dict{String,Float64}()
    bases(s, l) = (nm = s <= 3 ? "x" : "v"; c = (s - 1) % 3; (cmode == "own" && l == lmax - 1) ? joinpath(prevdir, @sprintf("%s_%d_L%02d", nm, c, l)) : joinpath(xvDir, @sprintf("%s_%d_L%02d", nm, c, l)))
    stream_gather(meta, lay, bases, 6; cmode, NB, tprof=TP) do l, rr, G, m
        Threads.@threads for e in 1:m
            @inbounds for s in 1:6; XV[s, first(rr)+e-1] = Float32(G[s, e]); end
        end
    end
    lg(@sprintf("gathered x, v at %d cells [%.1f s]  (open+fine_average %.1f, gather %.1f; gc total %.1f s)", N, time() - t2, get(TP, "levels", 0.0), get(TP, "gather", 0.0), Base.gc_time_ns() / 1e9))
    # ---- sources: psi_1 = L x / D0, psi_2 = a v L / 100 / (a^3 E dw2), psi_3 = 0; bulk = psi at the particle nearest q_ref (finest level)
    lg(@sprintf("[prof] pre-sources t=%.1f s", time() - t0)); levels = lay.levs; dxl = [L / 2.0^l for l in levels]
    li_of = zeros(UInt8, 256); for (i, l) in enumerate(levels); li_of[l+1] = UInt8(i); end
    s1 = a0 * 0.01 * L; den2 = pref * dwda[2]
    b1 = [L * Float64(XV[c, qn]) / D0 for c in 1:3]; b2 = [s1 * Float64(XV[3+c, qn]) / den2 for c in 1:3]; bulk = hcat(b1, b2, zeros(3))
    Vlev = dxl .^ 3
    TTB = Matrix{Int}(undef, 3, min(ZL.DZ2_CHUNK[], N)); lev8 = lay.lev; b1t = (b1[1], b1[2], b1[3]); b2t = (b2[1], b2[2], b2[3]); XVm = XV
    function load_block!(B::DZSrcBlock, e0::Int, e1::Int, want_psi::Bool)
        layout_chunk!(TTB, B.qr, lay, e0:e1)
        fill_block_src!(B, XVm, lev8, li_of, Vlev, e0, e1 - e0 + 1, want_psi, L, D0, b1t, b2t, s1, den2)
        return nothing
    end
    # ---- write ics.h5 (blockwise, the prepare17 arithmetic) and ics_tiers.h5 (the make_ics block)
    ip = joinpath(outDir, "ics.h5"); t3 = time()
    ats = Dict("R_N" => lay.RN, "R_T" => R_T, "levelmax" => lmax, "spec" => "zoom_P17", "descriptor" => DESC13, "source" => "m2g (MUSIC2 GPU port, ic-music2gpu)")
    wr = ZL.write_deep_zoom_ics_blocks(ip, N, levels, dxl, lay.q_c, bulk, R_T, load_block!; a0, law=LT, attrs=ats, origin=lay.origin)
    lg(@sprintf("[prof] writer validate pass %.1f s", wr.t_validate)); lg(@sprintf("ics.h5 deepzoom-ics/2: %d particles, %.1f B/particle, written in %.1f s; x_c0_rel %s p_f0 %s", wr.n, filesize(ip) / wr.n, time() - t3, string(wr.x_c0_rel), string(wr.p_f0)))
    wr.n == N || error("particle count $(wr.n) != $N")
    tier_of = Int8.(lmax .- wr.level)
    h5open(joinpath(outDir, "ics_tiers.h5"), "w") do h
        h5open(tp_d, "r") do hd
            h["tier"] = tier_of; h["r_out"] = read(hd["r_out"]); h["r_in"] = read(hd["r_in"]); h["d"] = read(hd["d"])
            haskey(hd, "tiermask") && (ZL.write_tier_mask(h, ZL.read_tier_mask(hd)); h["mask_centre"] = read(hd["mask_centre"]); h["n_mask_tiers"] = read(hd["n_mask_tiers"]))
        end
    end
    lg(@sprintf("[prof] tiers.h5 t=%.1f s", time() - t0)); lg("particles per tier: ", join([@sprintf("t%d:%d", j, (i = findfirst(==(lmax - j), wr.levels); i === nothing ? 0 : wr.level_count[i])) for j in 0:lmax-first(levels)], " "), " ; total ", N)
    # ---- run.toml (the dense run's, with our ics / tiers)
    rc["ics"] = ip; rc["tiers"] = joinpath(outDir, "ics_tiers.h5"); rc["name"] = "zoom_m2g"
    open(joinpath(outDir, "run.toml"), "w") do io; TOML.print(io, rc); end
    close(lay.h); rm(scr; recursive=true, force=true)
    lg(@sprintf("ics_write total %.1f s", time() - T00))
    println("===== EXIT 0 =====")
end
main(ARGS[1], ARGS[2], ARGS[3], ARGS[4])
