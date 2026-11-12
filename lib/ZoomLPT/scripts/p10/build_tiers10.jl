# P10 step 5 (CPU): merged-lattice tier particle sets H1 (all fine to R_T), H2 = {1,4^3}, H3 = {1,2^3,4^3} of the target from the parent's own ICs (S/P files), exact tiling of {s < R_T}, conservation tests.
#   P10_TARGET=T0xx P10_ZEND=20 julia -t 16 --project=lib/ZoomLPT/scripts/p10 build_tiers10.jl [H1 H2 H3]
using HDF5, Printf, Statistics
include(joinpath(@__DIR__, "common_h10.jl"))
const ZL = ZoomLPT
S = ic_S(); P = ic_P()
qc = h5open(f -> read(f["$TARGET/q_c"]), joinpath(WL, "targets.h5"), "r")
sfun = sfun_of(qc); cfun = cfun_of(qc)
say(@sprintf("%s: R_L = %.1f cells, R_f = %.1f cells (%.2f R_L), R_T = %.1f cells (%.2f R_L)", TARGET, TR.RL_cells, RF_CELLS, RF_CELLS / TR.RL_cells, RT / H_MESH, RT / H_MESH / TR.RL_cells))
summary = String[]
for name in (isempty(ARGS) ? ["H1", "H2", "H3"] : ARGS)
    sizes = VARIANTS[name]; r_out = variant_radii(name)
    r_in = r_out[1:end-1]
    t1 = time()
    blocks = name == "H1" ? let m = ceil(Int, RT / H_MESH) + 2, c0 = ntuple(c -> floor(Int, qc[c] / H_MESH), 3), bl = NTuple{4,Int}[]
            for dk in -m:m, dj in -m:m, di in -m:m
                I, J, K = c0[1] + di, c0[2] + dj, c0[3] + dk
                sfun(I, J, K) < RT && push!(bl, (1, mod(I, NP), mod(J, NP), mod(K, NP)))
            end; bl end :
            ZL.merged_lattice_tiling(NP, H_MESH, sfun, cfun, sizes, r_in, RF, RT)
    part = make_particles(blocks, S, P, qc)
    cons = conservation(part, blocks, S, P)
    # exact tiling of {s < R_T}: every covered lattice point once, count equals the direct count
    ncov = sum(b[1]^3 for b in blocks)
    m = ceil(Int, RT / H_MESH) + 2; c0 = ntuple(c -> floor(Int, qc[c] / H_MESH), 3)
    ndirect = 0
    for dk in -m:m, dj in -m:m, di in -m:m; sfun(c0[1] + di, c0[2] + dj, c0[3] + dk) < RT && (ndirect += 1); end
    ncov == ndirect || error("tiling covers $ncov points, {s<R_T} holds $ndirect")
    ids = Set{Int}(); dup = 0
    for (b, I0, J0, K0) in blocks, k in 0:b-1, j in 0:b-1, i in 0:b-1
        e = lattice_e(I0 + i, J0 + j, K0 + k); e in ids && (dup += 1); push!(ids, e)
    end
    dup == 0 || error("tiling overlaps: $dup")
    nsz = [count(==(Int8(b)), part.size) for b in sizes]
    s1 = [sfun(lattice_ijk(part.lid[j])...) for j in findall(==(1), part.size)]
    nfine = count(<(RF), s1); nskin = length(s1) - nfine
    ok = cons.mass < 1e-13 && cons.mom < 1e-12 && cons.dmoment < 1e-12
    line = @sprintf("%s: sizes=%s r_out=%s cells: %d particles; by block size %s; fine (s<R_f) %d, singles beyond R_f (skin) %d; tiles %d lattice points = {s<R_T}; |dM/M|=%.1e |dP/P|=%.1e |dDM|=%.1e %s (%.0f s)",
                    name, string(sizes), string(round.(r_out ./ H_MESH, digits = 2)), length(blocks), string(nsz), nfine, nskin, ncov, cons.mass, cons.mom, cons.dmoment, ok ? "OK" : "FAIL", time() - t1)
    say(line); push!(summary, line); ok || error("conservation failed")
    h5open(joinpath(ICDIR, "tier_$(name).h5"), "w") do h
        h["x"] = part.x; h["p"] = part.p; h["V"] = part.V; h["size"] = part.size; h["lid"] = part.lid; h["q"] = part.q; h["r_out"] = r_out; h["sizes"] = sizes
        a = attrs(h); a["variant"] = name; a["R_f"] = RF; a["R_T"] = RT; a["a_start"] = 1 / (1 + ZSTART_PM); a["q_c"] = qc
        a["n_fine"] = nfine; a["n_skin"] = nskin; a["sumV"] = sum(part.V); a["mass_err"] = cons.mass; a["mom_err"] = cons.mom; a["dm_err"] = cons.dmoment
    end
end
open(joinpath(ADIR, "build_tiers_summary.txt"), "a") do io; foreach(l -> println(io, l), summary); end
say("DONE")
