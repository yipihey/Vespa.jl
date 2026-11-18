# P18 step 1: K6 (tier-j particles in tiles finer than l_j) of a tier layout, on the CPU, without ICs.
# Synthetic lattice (psi = 0) per tier shell at ONE particle per flagging cell (spacing 2 d_j: tier j drives level l_j by flagging level l_j - 1 cells
# of side 2 d_j), the run's static-refinement machinery (BlockAMR.regrid! with the frozen per-level driving selections and the marg_fac rim trim of
# set_tier_refinement!, B = 8, ng = 3, must_refine_thr 0.5), K6 measured as tier_refine_violations does (octant tiles of each level > l_j).
#   julia -t 16 --project=lib/ZoomLPT/scripts/p10 layout18.jl <layout.toml>      (keys: r_out [h^-1Mpc], d [h^-1Mpc, the IC tier spacings], h_top, NB,
#                                                                                optional lstat_max, nbuf (2), nbuf_coarse / lcoarse (per-level nbuf), marg_fac (3))
using BlockAMR, TOML, Printf, LinearAlgebra
const BA = BlockAMR
cfg = TOML.parsefile(ARGS[1])
r_out = Float64.(cfg["r_out"]); d_ic = Float64.(cfg["d"]); htop = Float64(cfg["h_top"]); NB = Int(cfg["NB"])
LMAX = get(cfg, "lstat_max", 99); NBUF = get(cfg, "nbuf", 2); MARG = Float64(get(cfg, "marg_fac", 3.0)); B = 8
d_tier = LMAX < 99 ? max.(d_ic, htop / 2.0^LMAX) : d_ic
lj = [max(0, ceil(Int, log2(htop / d) - 1e-9)) for d in d_tier]; lst = maximum(lj); J = length(r_out)
Ldom = NB * htop
# synthetic lattice, cell-centred on the flagging level l_j - 1 (all levels' cell edges pass through the domain centre: NB even)
xs = Float64[]; ys = Float64[]; zs = Float64[]; tier = Int8[]; ms = Float64[]
for j in 0:J-1
    s = lj[j+1] >= 1 ? htop / 2.0^(lj[j+1] - 1) : htop          # one particle per flagging cell
    rin = j == 0 ? 0.0 : r_out[j]; ro = r_out[j+1]; n = ceil(Int, ro / s) + 1
    for k in -n:n-1, jj in -n:n-1, i in -n:n-1
        x = (i + 0.5) * s; y = (jj + 0.5) * s; z = (k + 0.5) * s; r2 = x * x + y * y + z * z
        (r2 >= rin^2 && r2 < ro^2) || continue
        push!(xs, 0.5 + x / Ldom); push!(ys, 0.5 + y / Ldom); push!(zs, 0.5 + z / Ldom); push!(tier, j); push!(ms, (s / Ldom)^3)
    end
end
np = length(xs)
@printf("layout %s: J = %d, h_top %.4f kpc/h, NB %d (L_dom %.3f), l_j = %s, lstat %d, nbuf %d, marg_fac %.1f, %d synthetic particles %s\n", ARGS[1], J, htop * 1e3, NB, Ldom,
        string(lj), lst, NBUF, MARG, np, string([count(==(j), tier) for j in 0:J-1]))
@printf("shells [own spacing d_j]: %s\n", join([@sprintf("%.1f", (r_out[j+1] - (j == 0 ? 0.0 : r_out[j])) / d_ic[j+1]) for j in 0:J-1], " "))
hier = AMRHierarchy(; nbase = (NB, NB, NB), ng = 3, B, backend = :cpu, T = Float32, nsp = 0, gamma = 5/3, cfl = 0.3, Lcap = max(lst, 1), scheme = :ctu, gravity_only = true)
init_base_level!(hier); build_level_tables!(hier, 0)
ENV["BAM_PSPREAD"] = "0"
pol = BlockRefinementPolicy(; dthresh = 1.0, nbuf = NBUF, every = 4, lmax = lst, dm_criterion = true, must_refine_lmax = lst, must_refine_thr = 0.5)
rad = [sqrt((xs[i] - 0.5)^2 + (ys[i] - 0.5)^2 + (zs[i] - 0.5)^2) * Ldom for i in 1:np]
cache = Dict{Int,Any}()
function sel(l)      # = set_tier_refinement!'s selection: tiers with l_j >= l+1, the outermost driving tier's rim trimmed by marg_fac (B/2 - 1 + nbuf) h_l
    get!(cache, l) do
        ids = findall(t -> lj[Int(t)+1] >= l + 1, tier); isempty(ids) && (ids = findall(==(0), tier))
        jm = maximum(tier[ids]); hl = htop / 2.0^l; marg = MARG * (B ÷ 2 - 1 + NBUF) * hl
        keep = [!(tier[i] == jm && rad[i] > r_out[Int(jm)+1] - marg) for i in ids]; any(keep) && (ids = ids[keep])
        (parts = (px = Float32.(xs[ids]), py = Float32.(ys[ids]), pz = Float32.(zs[ids]), vx = zeros(Float32, length(ids)), vy = zeros(Float32, length(ids)), vz = zeros(Float32, length(ids))),
         mass = Float32.(ms[ids]))
    end
end
t0 = time()
for k in 1:lst+1
    regrid!(hier, pol; parts = sel(lst - 1).parts, mass_code = sel(lst - 1).mass, static_parts = l -> sel(l).parts, static_mass_code = l -> sel(l).mass)
end
live = [length(hier.levels[l+1].live) for l in 0:lst]
# K6 as tier_refine_violations: tier-j particles in octant tiles of a level l > l_j (counted once per violating level)
cnt = zeros(Int, J); byl = zeros(Int, J, lst); Rl = zeros(lst)
for l in 1:lst
    lev = hier.levels[l+1]; ncell = NB * 2^l; tiles = Set{NTuple{3,Int}}()
    for s in lev.live
        o = lev.meta[s].origin
        for a in (0, B ÷ 2), b in (0, B ÷ 2), c in (0, B ÷ 2); push!(tiles, ((Int(o[1]) + a) ÷ (B ÷ 2), (Int(o[2]) + b) ÷ (B ÷ 2), (Int(o[3]) + c) ÷ (B ÷ 2))); end
        for ca in (0, B), cb in (0, B), cc in (0, B)
            Rl[l] = max(Rl[l], sqrt(sum(((Float64(o[q]) + (ca, cb, cc)[q]) / ncell - 0.5)^2 for q in 1:3)) * Ldom)
        end
    end
    for i in 1:np
        t = Int(tier[i]); l > lj[t+1] || continue
        (floor(Int, xs[i] * ncell) ÷ (B ÷ 2), floor(Int, ys[i] * ncell) ÷ (B ÷ 2), floor(Int, zs[i] * ncell) ÷ (B ÷ 2)) in tiles && (byl[t+1, l] += 1; cnt[t+1] += 1)
    end
end
frac = [cnt[j+1] / max(1, count(==(j), tier)) for j in 0:J-1]
Ru = BA.refined_union_radius(hier, (0.5, 0.5, 0.5)) * Ldom
@printf("live blocks per level 0..%d: %s (regrids %.0f s)\n", lst, string(live), time() - t0)
@printf("level-l union (max corner radius) [h^-1Mpc]: %s\n", join([@sprintf("%.4f", r) for r in Rl], " "))
@printf("tier inner radii                [h^-1Mpc]: %s\n", join([@sprintf("%.4f", j == 0 ? 0.0 : r_out[j]) for j in 0:J-1], " "))
@printf("K6 frac per tier: %s (max %.4f; gate 0.02) ; R_union (level 1) %.4f h^-1Mpc\n", string(round.(frac, digits = 4)), maximum(frac), Ru)
println("K6RESULT ", ARGS[1], " max=", round(maximum(frac), digits = 4), " frac=", round.(frac, digits = 4), " R_union=", round(Ru, digits = 4), " live=", live)
