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

function main(denseDir, dumpDir, xvDir, outDir)
    mkpath(outDir); LOGF[] = open(joinpath(outDir, "ics_write.log"), "a")
    ip_d = joinpath(denseDir, "ics.h5"); tp_d = joinpath(denseDir, "ics_tiers.h5"); rc = TOML.parsefile(joinpath(denseDir, "run.toml"))
    meta = read_m2g_meta(dumpDir); L = meta.L
    t0 = time(); d = dense_cells(ip_d); issorted(d.lev) || error("dense particle order is not level-ascending")
    ic = ZL.read_deep_zoom_ics(ip_d)
    a0 = ic.a_start; R_T = ic.RT; lmax = d.levs[end]; N = d.N
    lg("layout from ", ip_d, ": ", N, " particles, levels ", d.levs, ", a_start ", a0, ", R_T ", R_T, @sprintf("  [%.1f s]", time() - t0))
    # ---- coverage: every particle cell inside the Poisson interior of its level
    nbad = 0; ranges = Dict{Int,Tuple{UnitRange{Int},UnitRange{Int}}}()
    lg("COVERAGE (tier cells vs MUSIC Poisson interior, cell index relative to the box origin; margin = distance of the tier bbox to the box edge)")
    for l in sort(d.levs; rev=true)
        lo_ = findfirst(==(l), d.lev); hi_ = findlast(==(l), d.lev); ranges[l] = (lo_:hi_, 1:0)
        st = true_start(meta, l); pn = meta.lev[l].pn; nl = 2^l; lo = fill(typemax(Int), 3); hi = fill(typemin(Int), 3); nout = 0
        for e in lo_:hi_
            out = false
            for a in 1:3; r = mod(d.tt[a, e] - st[a], nl); r >= nl ÷ 2 && (r -= nl); lo[a] = min(lo[a], r); hi[a] = max(hi[a], r); (r < 0 || r >= pn[a]) && (out = true); end
            out && (nout += 1)
        end
        nbad += nout
        lg(@sprintf("  L%d (tier %d): %d cells, bbox lo %s hi %s, box [0,%s), outside %d, margin lo %s hi %s", l, lmax - l, hi_ - lo_ + 1, string(lo), string(hi), string(pn), nout, string(lo), string([pn[a] - 1 - hi[a] for a in 1:3])))
    end
    nbad == 0 || error("$nbad particle cells lie outside the MUSIC Poisson boxes (see COVERAGE above): rerun with a MUSIC config whose boxes cover the tiers")
    # ---- law, momentum conversion
    t1 = time(); LT = build_law(a0, lmax); D0 = ZL.lt_D(LT, a0); w = ZL.lt_weights(LT, D0); dwda = ZL.lt_dWda(LT, D0); pref = a0^3 * ZL.lt_E(LT, a0)
    length(w) == 3 && w[2] == 0.0 && dwda[1] == 0.0 || error("unexpected law structure w=$w dwda=$dwda")
    lg(@sprintf("law: D0 %.8e w %s dW/da %s a^3E %.6e  [%.1f s]", D0, string(w), string(dwda), pref, time() - t1))
    # ---- gather x, v at the particle cells.  Covered cells (all 8 children inside the level-(l+1) box): M2G_COVERED selects what a tier-l particle in such a cell gets
    #   mg   MUSIC's output as dumped: level lmax-1 = 8-mean of level lmax (coarsen_density), levels < lmax-1 = FD gradient of the FAS state u_L (u_L = restricted fine u under the finer box)
    #   own  as mg, but level lmax-1 from its own solution BEFORE the lmax -> lmax-1 restriction (xv dir ../pre, written by l27_stream.jl with M2G_PRE_DIR)
    #   fine (default) every covered cell = 8-mean of the (recursively treated) children, down from lmax: the mean over the 8^m cells of the finest covering level (mass-consistent, centre of mass of the finest descendants)
    cmode = get(ENV, "M2G_COVERED", "fine"); cmode in ("mg", "own", "fine") || error("M2G_COVERED=$cmode")
    lg("covered-cell mode: ", cmode)
    t2 = time(); X = zeros(3, N); V = zeros(3, N)
    prevdir = get(ENV, "M2G_PRE_DIR", joinpath(xvDir, "pre"))
    for c in 0:2, (nm, dst) in (("x", X), ("v", V))
        prev = nothing
        for l in sort(d.levs; rev=true)
            st = true_start(meta, l); pn = meta.lev[l].pn; nl = 2^l; r = ranges[l][1]
            dims = (pn[3] + 2NB, pn[2] + 2NB, pn[1] + 2NB)
            fn = (cmode == "own" && l == lmax - 1) ? joinpath(prevdir, @sprintf("%s_%d_L%02d.f32", nm, c, l)) : joinpath(xvDir, @sprintf("%s_%d_L%02d.f32", nm, c, l))
            A = open(io -> Mmap.mmap(io, Array{Float32,3}, dims), fn)
            if cmode == "fine" && prev !== nothing && l <= lmax - 2
                B = Array{Float32,3}(undef, dims); copyto!(B, A); pv, pst, ppn, pl = prev; n1 = 2^pl; hn = n1 ÷ 2
                Threads.@threads for i in 0:pn[1]-1
                    ri = mod(2 * mod(st[1] + i, nl) - pst[1], n1); ri >= hn && (ri -= n1); (ri >= 0 && ri + 1 < ppn[1]) || continue
                    for j in 0:pn[2]-1
                        rj = mod(2 * mod(st[2] + j, nl) - pst[2], n1); rj >= hn && (rj -= n1); (rj >= 0 && rj + 1 < ppn[2]) || continue
                        for k in 0:pn[3]-1
                            rk = mod(2 * mod(st[3] + k, nl) - pst[3], n1); rk >= hn && (rk -= n1); (rk >= 0 && rk + 1 < ppn[3]) || continue
                            a = 0.0
                            for dk in 0:1, dj in 0:1, di in 0:1; a += pv[rk+dk+1+NB, rj+dj+1+NB, ri+di+1+NB]; end
                            @inbounds B[k+1+NB, j+1+NB, i+1+NB] = Float32(a / 8)
                        end
                    end
                end
                A = B
            end
            Threads.@threads for e in r
                i = mod(d.tt[1, e] - st[1], nl); j = mod(d.tt[2, e] - st[2], nl); k = mod(d.tt[3, e] - st[3], nl)
                @inbounds dst[c+1, e] = A[k+1+NB, j+1+NB, i+1+NB]
            end
            prev = (A, st, pn, l)
        end
    end
    lg(@sprintf("gathered x, v at %d cells [%.1f s]", N, time() - t2))
    # ---- NestedSources (all particles are own cells inside R_T): psi_1 = L x / D0, psi_2 = a v L / 100 / (a^3 E dw2), psi_3 = 0; bulk = psi at the particle nearest q_ref (finest level)
    levels = d.levs; nlev = length(levels); dxl = [L / 2.0^l for l in levels]
    li = UInt8[UInt8(searchsortedfirst(levels, l)) for l in d.lev]
    psi1 = L .* X ./ D0; psi2 = (a0 * 0.01 * L) .* V ./ (pref * dwda[2]); psi3 = zeros(3, N)
    qn = argmin([sum(abs2, ic.q[:, e]) for e in findall(==(lmax), d.lev)]) + findfirst(==(lmax), d.lev) - 1
    bulk = hcat(psi1[:, qn], psi2[:, qn], zeros(3)); psi = [psi1 .- bulk[:, 1], psi2 .- bulk[:, 2], psi3]
    offs = [findfirst(==(l), d.lev) - 1 for l in levels]; sizes = [count(==(l), d.lev) for l in levels]
    Vc = [dxl[li[e]]^3 for e in 1:N]
    src = ZL.NestedSources(L, meta.lmin, collect(Float64.(ic.q_c)), 3, levels, dxl, [meta.lev[l].pn for l in levels], [true_start(meta, l) for l in levels], offs, sizes, li,
                           Matrix{Float64}(ic.q), Vc, psi, bulk, Float64[])
    # ---- write ics.h5 (the prepare17 writer) and ics_tiers.h5 (the make_ics block)
    ip = joinpath(outDir, "ics.h5"); t3 = time(); origin = (; level=d.ql, idx2=Tuple(d.idx2), boxlength=L)
    ats = Dict("R_N" => ic.RN, "R_T" => R_T, "levelmax" => lmax, "spec" => "zoom_P17", "descriptor" => DESC13, "source" => "m2g (MUSIC2 GPU port, ic-music2gpu)")
    wr = ZL.write_deep_zoom_ics_streamed(ip, src, R_T; a0, Omega_m=COSMO13.Omega_m, law=LT, attrs=ats, origin)
    lg(@sprintf("ics.h5 deepzoom-ics/2: %d particles, %.1f B/particle, written in %.1f s; x_c0_rel %s p_f0 %s", wr.n, filesize(ip) / wr.n, time() - t3, string(wr.x_c0_rel), string(wr.p_f0)))
    wr.n == N || error("particle count $(wr.n) != $N")
    tier_of = Int8.(lmax .- wr.level)
    h5open(joinpath(outDir, "ics_tiers.h5"), "w") do h
        h5open(tp_d, "r") do hd
            h["tier"] = tier_of; h["r_out"] = read(hd["r_out"]); h["r_in"] = read(hd["r_in"]); h["d"] = read(hd["d"])
            haskey(hd, "tiermask") && (ZL.write_tier_mask(h, ZL.read_tier_mask(hd)); h["mask_centre"] = read(hd["mask_centre"]); h["n_mask_tiers"] = read(hd["n_mask_tiers"]))
        end
    end
    lg("particles per tier: ", join([@sprintf("t%d:%d", j, count(==(j), tier_of)) for j in 0:lmax-first(levels)], " "), " ; total ", N)
    # ---- run.toml (the dense run's, with our ics / tiers)
    rc["ics"] = ip; rc["tiers"] = joinpath(outDir, "ics_tiers.h5"); rc["name"] = "zoom_m2g"
    open(joinpath(outDir, "run.toml"), "w") do io; TOML.print(io, rc); end
    lg(@sprintf("ics_write total %.1f s", time() - T00))
    println("===== EXIT 0 =====")
end
main(ARGS[1], ARGS[2], ARGS[3], ARGS[4])
