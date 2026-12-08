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

function main(denseDir, dumpDir, xvDir, outDir)
    mkpath(outDir); LOGF[] = open(joinpath(outDir, "ics_write.log"), "a")
    ip_d = joinpath(denseDir, "ics.h5"); tp_d = joinpath(denseDir, "ics_tiers.h5"); rc = TOML.parsefile(joinpath(denseDir, "run.toml"))
    meta = read_m2g_meta(dumpDir); L = meta.L
    t0 = time(); d = dense_cells(ip_d); lg(@sprintf("[prof] dense_cells %.1f s", time() - t0)); issorted(d.lev) || error("dense particle order is not level-ascending")
    ic = ZL.read_deep_zoom_ics(ip_d; lean=true); qrel = ZL._dz_collect(ic.q)          # only q (lattice qrel), a_start, R_T, q_c, R_N are used
    lg(@sprintf("[prof] read_deep_zoom_ics %.1f s", time() - t0)); a0 = ic.a_start; R_T = ic.RT; lmax = d.levs[end]; N = d.N
    lawtask = Threads.@spawn build_law(a0, lmax)          # the growth law (10 s) runs while the coverage / gather loops use the other threads
    lg("layout from ", ip_d, ": ", N, " particles, levels ", d.levs, ", a_start ", a0, ", R_T ", R_T, @sprintf("  [%.1f s]", time() - t0))
    # ---- coverage: every particle cell inside the Poisson interior of its level
    nbad = 0; ranges = Dict{Int,Tuple{UnitRange{Int},UnitRange{Int}}}()
    lg("COVERAGE (tier cells vs MUSIC Poisson interior, cell index relative to the box origin; margin = distance of the tier bbox to the box edge)")
    for l in sort(d.levs; rev=true)
        lo_ = findfirst(==(l), d.lev); hi_ = findlast(==(l), d.lev); ranges[l] = (lo_:hi_, 1:0)
        st = true_start(meta, l); pn = meta.lev[l].pn; nl = 2^l
        lo, hi, nout = level_cover(d.tt, lo_:hi_, st, pn, nl)
        nbad += nout
        lg(@sprintf("  L%d (tier %d): %d cells, bbox lo %s hi %s, box [0,%s), outside %d, margin lo %s hi %s", l, lmax - l, hi_ - lo_ + 1, string(lo), string(hi), string(pn), nout, string(lo), string([pn[a] - 1 - hi[a] for a in 1:3])))
    end
    lg(@sprintf("[prof] coverage %.1f s", time() - t0)); nbad == 0 || error("$nbad particle cells lie outside the MUSIC Poisson boxes (see COVERAGE above): rerun with a MUSIC config whose boxes cover the tiers")
    # ---- law, momentum conversion
    t1 = time(); LT = fetch(lawtask); D0 = ZL.lt_D(LT, a0); w = ZL.lt_weights(LT, D0); dwda = ZL.lt_dWda(LT, D0); pref = a0^3 * ZL.lt_E(LT, a0)
    length(w) == 3 && w[2] == 0.0 && dwda[1] == 0.0 || error("unexpected law structure w=$w dwda=$dwda")
    lg(@sprintf("law: D0 %.8e w %s dW/da %s a^3E %.6e  [%.1f s]", D0, string(w), string(dwda), pref, time() - t1))
    # ---- gather x, v at the particle cells.  Covered cells (all 8 children inside the level-(l+1) box): M2G_COVERED selects what a tier-l particle in such a cell gets
    #   mg   MUSIC's output as dumped: level lmax-1 = 8-mean of level lmax (coarsen_density), levels < lmax-1 = FD gradient of the FAS state u_L (u_L = restricted fine u under the finer box)
    #   own  as mg, but level lmax-1 from its own solution BEFORE the lmax -> lmax-1 restriction (xv dir ../pre, written by l27_stream.jl with M2G_PRE_DIR)
    #   fine (default) every covered cell = 8-mean of the (recursively treated) children, down from lmax: the mean over the 8^m cells of the finest covering level (mass-consistent, centre of mass of the finest descendants)
    cmode = get(ENV, "M2G_COVERED", "fine"); cmode in ("mg", "own", "fine") || error("M2G_COVERED=$cmode")
    lg("covered-cell mode: ", cmode)
    t2 = time(); GC.enable(false); X = zeros(3, N); V = zeros(3, N); TG = zeros(3); lg(@sprintf("[prof] zeros %.1f s", time() - t2))
    prevdir = get(ENV, "M2G_PRE_DIR", joinpath(xvDir, "pre"))
    for c in 0:2, (nm, dst) in (("x", X), ("v", V))
        prev = nothing
        for l in sort(d.levs; rev=true)
            st = true_start(meta, l); pn = meta.lev[l].pn; nl = 2^l; r = ranges[l][1]
            base = (cmode == "own" && l == lmax - 1) ? joinpath(prevdir, @sprintf("%s_%d_L%02d", nm, c, l)) : joinpath(xvDir, @sprintf("%s_%d_L%02d", nm, c, l))
            t_ = time(); A = open_level(base, pn; NB); TG[1] += time() - t_                                    # dense padded .f32 (Mmap) or sparse .tiles (TileLevel)
            if cmode == "fine" && prev !== nothing && l <= lmax - 2
                pv, pst, ppn, pl = prev
                t_ = time(); A = fine_average(A, pv, st, pn, nl, pst, ppn, pl; NB); TG[2] += time() - t_
            end
            t_ = time(); gather_level!(dst, c, A, d.tt, r, st, nl, 1.0, NB); TG[3] += time() - t_
            prev = (A, st, pn, l)
        end
    end
    GC.enable(true); lg(@sprintf("gathered x, v at %d cells [%.1f s]  (open %.1f, fine_average %.1f, gather %.1f; gc total %.1f s)", N, time() - t2, TG..., Base.gc_time_ns() / 1e9))
    # ---- NestedSources (all particles are own cells inside R_T): psi_1 = L x / D0, psi_2 = a v L / 100 / (a^3 E dw2), psi_3 = 0; bulk = psi at the particle nearest q_ref (finest level)
    lg(@sprintf("[prof] pre-sources t=%.1f s", time() - t0)); levels = d.levs; nlev = length(levels); dxl = [L / 2.0^l for l in levels]
    li = Vector{UInt8}(undef, N); for (i, l) in enumerate(levels); li[ranges[l][1]] .= UInt8(i); end         # the particles are level-sorted (checked above)
    qn = nearest_idx(qrel, ranges[lmax][1])
    s1 = a0 * 0.01 * L; den2 = pref * dwda[2]
    b1 = [L * X[c, qn] / D0 for c in 1:3]; b2 = [s1 * V[c, qn] / den2 for c in 1:3]; bulk = hcat(b1, b2, zeros(3))
    psi1 = Matrix{Float64}(undef, 3, N); psi2 = Matrix{Float64}(undef, 3, N); Vc = Vector{Float64}(undef, N)
    Threads.@threads for e in 1:N
        @inbounds begin
            for c in 1:3; psi1[c, e] = L * X[c, e] / D0 - b1[c]; psi2[c, e] = s1 * V[c, e] / den2 - b2[c]; end
            Vc[e] = dxl[li[e]]^3
        end
    end
    psi = [psi1, psi2, zeros(3, N)]
    offs = [findfirst(==(l), d.lev) - 1 for l in levels]; sizes = [length(ranges[l][1]) for l in levels]
    src = ZL.NestedSources(L, meta.lmin, collect(Float64.(ic.q_c)), 3, levels, dxl, [meta.lev[l].pn for l in levels], [true_start(meta, l) for l in levels], offs, sizes, li,
                           qrel, Vc, psi, bulk, Float64[])
    lg(@sprintf("[prof] NestedSources built t=%.1f s", time() - t0))
    # ---- write ics.h5 (the prepare17 writer) and ics_tiers.h5 (the make_ics block)
    ip = joinpath(outDir, "ics.h5"); t3 = time(); origin = (; level=d.ql, idx2=Tuple(d.idx2), boxlength=L)
    ats = Dict("R_N" => ic.RN, "R_T" => R_T, "levelmax" => lmax, "spec" => "zoom_P17", "descriptor" => DESC13, "source" => "m2g (MUSIC2 GPU port, ic-music2gpu)")
    wr = ZL.write_deep_zoom_ics_streamed(ip, src, R_T; a0, Omega_m=COSMO13.Omega_m, law=LT, attrs=ats, origin)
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
    lg(@sprintf("ics_write total %.1f s", time() - T00))
    println("===== EXIT 0 =====")
end
main(ARGS[1], ARGS[2], ARGS[3], ARGS[4])
