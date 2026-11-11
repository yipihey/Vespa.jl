# T6 step 1 (CPU): merged-level particle sets from the parent ICs for the hybrid zooms (R_T = 1.5, 2, 3 R_N) and the conv-merge comparison
# (the R_T = 2 R_N layout, R_2 = 1.5 R_N, extended over the whole periodic box).  Tests exact mass / momentum / displacement-moment conservation
# and the exact tiling of {s < R_T}.   usage: julia -t 8 --project=lib/ZoomLPT/scripts/gpu lib/ZoomLPT/scripts/t6/build_hybrid.jl
using HDF5, Printf, Statistics
include(joinpath(@__DIR__, "common_n.jl"))
t0 = time()
x_par, p_par, V_par = h5open(joinpath(WJ, "ics", "parent_ics.h5"), "r") do h; (read(h["x"]), read(h["p"]), read(h["V"])); end
say(@sprintf("parent ICs read (%.1f s)", time() - t0))
tg = h5open(joinpath(WG, "targets.h5"), "r")
summary = String[]
for name in HALOS
    qc = read(tg[name]["q_c"]); RL = read_attribute(tg[name], "R_L"); RN = RL + BFINE
    s = lattice_s(qc)
    idxN = Int.(h5open(f -> read(f["ids"]), joinpath(NDIR, @sprintf("%s_B%02d.h5", name, round(Int, BFINE))), "r"))
    @assert sort(idxN) == findall(<(RN), s) "zone-N (B=10) set differs from s < R_N"
    say(@sprintf("%s: q_c=%s R_L=%.3f R_N=%.3f, zone N = %d points", name, string(round.(qc, digits = 2)), RL, RN, length(idxN)))
    cases = [(RT_FACS[i], RT_FACS[i] * RN) for i in eachindex(RT_FACS)]
    push!(cases, (Inf, Inf))
    for (fac, RT) in cases
        R2 = isfinite(RT) ? RN + 0.5 * (RT - RN) : RN + 0.5 * (CONV_FAC * RN - RN)
        tag = isfinite(RT) ? rtname(fac) : "conv"
        t1 = time()
        blocks, st = build_blocks(s, qc, RN, R2, RT)
        part = make_particles(blocks, x_par, p_par, V_par, qc)
        cons = conservation(part, blocks, x_par, p_par, V_par)
        # tiling: lattice points covered exactly once for s < R_T, none for s >= R_T
        cover = zeros(UInt8, NP^3)
        for (lev, I0, J0, K0) in blocks
            sz = lev == 8 ? 1 : lev == 7 ? 2 : 4
            for k in 0:sz-1, j in 0:sz-1, i in 0:sz-1; cover[lattice_e(I0 + i, J0 + j, K0 + k)] += 0x01; end
        end
        want = [s[e] < RT ? UInt8(1) : UInt8(0) for e in 1:NP^3]
        @assert cover == want "tiling of {s < R_T} failed for $name $tag"
        @assert all(part.lid[part.level .== 8] .> 0)
        n8 = count(==(8), part.level); n7 = count(==(7), part.level); n6 = count(==(6), part.level)
        nfine_in = count(<(RN), s[part.lid[(part.level .== 8)]])
        @assert nfine_in == length(idxN)
        ok = cons.mass < 1e-13 && cons.mom < 1e-12 && cons.dmoment < 1e-12
        line = @sprintf("%s %s: R_T=%.2f R_2=%.2f: %d particles (L8 %d [%d zone N + %d skin], L7 %d, L6 %d; demoted L7 in rejected 4^3: %d, 4^3 blocks straddling: %d), lattice points covered %d; |dM|/M=%.1e |dP|/P=%.1e |dDispMoment|=%.1e %s (%.1fs)",
                        name, tag, RT, R2, length(blocks), n8, nfine_in, n8 - nfine_in, n7, n6, st[:l7_in_dem4], st[:straddle4], sum(cover), cons.mass, cons.mom, cons.dmoment, ok ? "OK" : "FAIL", time() - t1)
        say(line); push!(summary, line)
        ok || error("conservation test failed")
        out = joinpath(ICDIR, tag == "conv" ? @sprintf("conv_%s.h5", name) : @sprintf("hyb_%s_%s.h5", name, tag))
        h5open(out, "w") do h
            h["x"] = part.x; h["p"] = part.p; h["V"] = part.V; h["level"] = part.level; h["lid"] = part.lid; h["q"] = part.q; h["npts"] = part.npts
            a = attrs(h); a["target"] = name; a["R_N"] = RN; a["R_T"] = RT; a["R_2"] = R2; a["a_start"] = 1 / 50; a["q_c"] = qc
            a["mass_err"] = cons.mass; a["mom_err"] = cons.mom; a["dispmoment_err"] = cons.dmoment
            a["n_L8"] = n8; a["n_L7"] = n7; a["n_L6"] = n6; a["n_zoneN_fine"] = nfine_in; a["n_skin"] = n8 - nfine_in; a["sumV"] = sum(part.V)
        end
    end
end
write(joinpath(ADIR, "build_hybrid_summary.txt"), join(summary, "\n") * "\n")
say("DONE")
