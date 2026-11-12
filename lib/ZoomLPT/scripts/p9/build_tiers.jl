# P9 step 1 (CPU): merged-lattice tier particle sets (H2, H3, H4) of B1 from the T4 parent ICs, exact tiling of {s < R_T}, conservation tests.
#   julia -t 8 --project=lib/ZoomLPT/scripts/gpu_gen lib/ZoomLPT/scripts/p9/build_tiers.jl [H2 H3 H4]
using HDF5, Printf, Statistics
include(joinpath(@__DIR__, "common9.jl"))
const ZL = ZoomLPT
t0 = time()
RT = load_rt()
tab = ZL.read_table(TABLE); abs(tab.R_N - RT) < 1e-12 || error("table R_N $(tab.R_N) != r_tau $RT")
qc = h5open(f -> read(f["B1"]["q_c"]), joinpath(WL, "targets.h5"), "r"); abs.(qc .- tab.q_c) |> maximum < 1e-12 || error("table q_c differs")
x_par, p_par = h5open(joinpath(WL, "ics", "parent_ics.h5"), "r") do h; (read(h["x"]), read(h["p"])); end
V_par = fill(H_MESH^3, NP^3)                       # equal-mass lattice: V = h^3
say(@sprintf("parent ICs read (%.1f s): x %s %s", time() - t0, size(x_par), eltype(x_par)))
idxN = Int.(h5open(f -> read(f["ids"]), joinpath(WM, "t4", "ics_N", "B1_tau0.4.h5"), "r"))
sfun = sfun_of(qc); cfun = cfun_of(qc)
summary = String[]
for name in (isempty(ARGS) ? ["H2", "H3", "H4"] : ARGS)
    sizes = VARIANTS[name]; r_out = variant_radii(name, RT)
    r_in = r_out[1:end-1]                       # inner radius of the tier of each merged size (sizes[2:end]); tier m has r_in = r_out[m-1]
    t1 = time()
    blocks = ZL.merged_lattice_tiling(NP, H_MESH, sfun, cfun, sizes, r_in, RF, RT)
    part = make_particles(blocks, x_par, p_par, V_par, qc)
    cons = conservation(part, blocks, x_par, p_par, V_par)
    # exact tiling vs the table's excluded set (= the T4 zone-N ids, s < R_N = R_T)
    cover = zeros(UInt8, NP^3)
    for (b, I0, J0, K0) in blocks, k in 0:b-1, j in 0:b-1, i in 0:b-1; cover[lattice_e(I0 + i, J0 + j, K0 + k)] += 0x01; end
    @assert findall(==(0x01), cover) == sort(idxN) && all(<=(0x01), cover) "tiling differs from the table's excluded set"
    nsz = [count(==(Int8(b)), part.size) for b in sizes]
    s1 = [sfun_of(qc)(lattice_ijk(part.lid[j])...) for j in findall(==(1), part.size)]
    nfine = count(<(RF), s1); nskin = length(s1) - nfine
    ok = cons.mass < 1e-13 && cons.mom < 1e-12 && cons.dmoment < 1e-12
    line = @sprintf("%s: sizes=%s r_out=%s cells: %d particles; by block size %s; fine (s<R_f) %d, singles beyond R_f (skin) %d; tiles %d lattice points = T4 zone N exactly; |dM|/M=%.1e |dP|/P=%.1e |dDM|=%.1e %s (%.1fs)",
                    name, string(sizes), string(round.(r_out ./ H_MESH, digits = 2)), length(blocks), string(nsz), nfine, nskin, sum(cover), cons.mass, cons.mom, cons.dmoment, ok ? "OK" : "FAIL", time() - t1)
    say(line); push!(summary, line); ok || error("conservation failed")
    h5open(joinpath(ICDIR, "tier_$(name)$(TAG).h5"), "w") do h
        h["x"] = part.x; h["p"] = part.p; h["V"] = part.V; h["size"] = part.size; h["lid"] = part.lid; h["q"] = part.q; h["r_out"] = r_out; h["sizes"] = sizes
        a = attrs(h); a["variant"] = name; a["R_f"] = RF; a["R_T"] = RT; a["a_start"] = 1 / (1 + ZSTART_PM); a["q_c"] = qc
        a["n_fine"] = nfine; a["n_skin"] = nskin; a["sumV"] = sum(part.V); a["mass_err"] = cons.mass; a["mom_err"] = cons.mom; a["dm_err"] = cons.dmoment
    end
end
open(joinpath(ADIR, "build_tiers_summary$(TAG).txt"), "a") do io; foreach(l -> println(io, l), summary); end
say("DONE")
