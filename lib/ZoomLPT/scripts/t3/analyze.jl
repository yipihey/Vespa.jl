# T3 analysis: C1-C6 (metrics.jl, frozen in T2a) against the CPU Float64 parent for  floor (GPU unigrid), LPT B=15 (reused WI runs),
# conv-merge, conv-MUSIC;  contamination of the conventional zooms;  T3 pass criterion.   Writes WJ/analysis/*.csv
# usage: julia -t 8 --project=lib/ZoomLPT/scripts/gpu lib/ZoomLPT/scripts/t3/analyze.jl
using HDF5, Printf, Statistics
include(joinpath(@__DIR__, "common.jl")); include(joinpath(@__DIR__, "..", "t2a", "metrics.jl"))
const ADIR = joinpath(WJ, "analysis")
# ---- parent (CPU Float64 run): Float32 snapshots at z = 1, 0.5; Float64 final positions at z = 0
XP = Dict{Float64,Matrix{Float64}}()
for z in OUT_Z
    XP[z] = z == 0.0 ? h5open(f -> read(f["x"]), joinpath(WG, "parent", "final_x64.h5"), "r") :
                       Float64.(h5open(f -> read(f["pos"]), joinpath(WG, "parent", @sprintf("snap_z%.1f.h5", z)), "r"))
end
say("parent snapshots loaded")
tg = h5open(joinpath(WG, "targets.h5"), "r")
TG = Dict(n => (; qc = read(tg[n]["q_c"]), RL = read_attribute(tg[n], "R_L"), R200 = read_attribute(tg[n], "R200m"), ids = Int.(read(tg[n]["ids"]))) for n in HALOS)
close(tg)
struct Ref
    idxN::Vector{Int}; mask::Vector{Bool}; XN::Matrix{Float64}; X6::Matrix{Float64}; cf::Vector{Float64}; R_N::Float64; R200::Float64
end
const REF = Dict{Tuple{String,Float64},Ref}()
function make_ref(n, z)
    get!(REF, (n, z)) do
        t = TG[n]; RN = t.RL + BZONE
        idxN = h5open(f -> Int.(read(f["ids"])), joinpath(NDIR, @sprintf("%s_B%02d.h5", n, round(Int, BZONE))), "r")
        mk = falses(NP^3); mk[t.ids] .= true; mask = mk[idxN]
        Xp = XP[z]; XN = Xp[:, idxN]
        cf = shrinking_sphere(XN[:, mask], L_BOX)
        Ref(idxN, mask, XN, near(Xp, cf, RN / 2 + 3H_MESH), cf, RN, t.R200)
    end
end
"columns of X within the cube |dx| < half about c (periodic)"
near(X, c, half) = X[:, [all(k -> abs(minimg(X[k, j] - c[k], L_BOX)) < half, 1:3) for j in 1:size(X, 2)]]
near_idx(X, c, half) = findall(j -> all(k -> abs(minimg(X[k, j] - c[k], L_BOX)) < half, 1:3), 1:size(X, 2))

function cic_sphere_nodes_w(X::AbstractMatrix, w::AbstractVector, c::AbstractVector, R::Real, L::Real, h::Real)
    nloc = ceil(Int, R / h) + 3; i0 = round.(Int, c ./ h); M = 2nloc + 1
    rho = zeros(M, M, M)
    for j in axes(X, 2)
        u = ntuple(k -> minimg(X[k, j] - (i0[k] - nloc) * h, L) / h, 3)
        all(k -> 0 <= u[k] < M - 1, 1:3) || continue
        f = ntuple(k -> floor(Int, u[k]), 3); ww = ntuple(k -> u[k] - f[k], 3)
        for dz in 0:1, dy in 0:1, dx in 0:1
            rho[f[1]+dx+1, f[2]+dy+1, f[3]+dz+1] += w[j] * (dx == 0 ? 1 - ww[1] : ww[1]) * (dy == 0 ? 1 - ww[2] : ww[2]) * (dz == 0 ? 1 - ww[3] : ww[3])
        end
    end
    vals = Float64[]
    for k in 1:M, j in 1:M, i in 1:M
        d = ntuple(l -> minimg((i0[l] - nloc + ((i, j, k)[l] - 1)) * h - c[l], L), 3)
        sqrt(d[1]^2 + d[2]^2 + d[3]^2) < R && push!(vals, rho[i, j, k])
    end
    return vals
end

# C1-C5 (target_metrics on the zone-N particles, as for the LPT zoom) and C6 with the run's own full density (all particles, weights V/h^3)
function metrics_run(XNrun, R::Ref; Xall = nothing, wall = nothing)
    m = target_metrics(; run = (XN = XNrun, X6 = XNrun[:, 1:1]), ref = (XN = R.XN, X6 = R.X6[:, 1:1]), ids_mask = R.mask, L = L_BOX, h = H_MESH, R_N = R.R_N, R200 = R.R200)
    cf = m.centre_ref
    if Xall === nothing           # LPT zoom: only zone-N particles exist (frozen WI convention)
        vr = cic_sphere_nodes(XNrun, cf, R.R_N / 2, L_BOX, H_MESH)
    else
        sel = near_idx(Xall, cf, R.R_N / 2 + 3H_MESH)
        vr = cic_sphere_nodes_w(Xall[:, sel], wall[sel], cf, R.R_N / 2, L_BOX, H_MESH)
    end
    vf = cic_sphere_nodes(R.X6, cf, R.R_N / 2, L_BOX, H_MESH)
    return merge(m, (; C6 = ks_stat(vr, vf)))
end

rows = NamedTuple[]
addrow!(model, n, z, m) = push!(rows, (; model, name = n, z, C1 = m.C1, C2 = m.C2, C3d = m.C3d, C4 = m.C4, C5 = m.C5, C6 = m.C6, M_run = m.M_run, M_ref = m.M_ref))

# ---- floor (GPU unigrid parent)
for z in OUT_Z
    Xf = Float64.(h5open(f -> read(f["pos"]), joinpath(WJ, "floor", @sprintf("snap_z%.1f.h5", z)), "r"))
    for n in HALOS
        R = make_ref(n, z)
        m = metrics_run(Xf[:, R.idxN], R; Xall = Xf, wall = ones(size(Xf, 2)))
        addrow!("floor", n, z, m)
    end
    say("floor z=$z done")
end
# ---- LPT B = 15 (WI runs; zone-N particles only)
for n in HALOS
    pos = h5open(f -> read(f["pos_out"]), joinpath(WI, "runs", "frozen", "lpt", @sprintf("%s_B15.h5", n)), "r")
    for (jz, z) in enumerate(OUT_Z)
        addrow!("lpt", n, z, metrics_run(pos[:, :, jz], make_ref(n, z)))
    end
end
# cross-check against WI's published rows
let csv = readlines(joinpath(WI, "analysis_b15", "results.csv")), maxd = 0.0
    for ln in csv[2:end]
        f = split(ln, ','); (f[1] == "frozen" && f[2] == "lpt" && f[3] == "" && f[4] in HALOS && f[5] == "15") || continue
        r = only(filter(r -> r.model == "lpt" && r.name == f[4] && r.z == parse(Float64, f[6]), rows))
        for (a, b) in ((r.C1, parse(Float64, f[7])), (r.C2, parse(Float64, f[8])), (r.C4, parse(Float64, f[11])), (r.C5, parse(Float64, f[12])), (r.C6, parse(Float64, f[13])))
            maxd = max(maxd, abs(a - b))
        end
    end
    say(@sprintf("LPT rows recomputed vs WI results.csv: max |diff| = %.3e", maxd))
end
# ---- conventional zooms
contam = NamedTuple[]
for var in ("merge", "music"), n in HALOS
    fn = joinpath(WJ, "runs", "conv_$(var)_$n.h5"); isfile(fn) || continue
    pos, V, level, id, wall = h5open(fn, "r") do h; (read(h["pos_out"]), read(h["V"]), read(h["level"]), read(h["id"]), read(h["step_seconds"])); end
    site = zeros(Int, NP^3); for j in eachindex(id); id[j] > 0 && (site[id[j]] = j); end
    for (jz, z) in enumerate(OUT_Z)
        R = make_ref(n, z)
        jj = site[R.idxN]; all(>(0), jj) || error("$var $n: zone-N sites missing from the level-8 set")
        X = pos[:, :, jz]
        m = metrics_run(X[:, jj], R; Xall = X, wall = V ./ H_MESH^3)
        addrow!("conv-" * var, n, z, m)
        # contamination about the reference (parent) target centre; mass fraction = heavy V / total V (all particles in the sphere)
        cf = m.centre_ref; D = vec(sqrt.(sum(abs2, minimg_vec(X, cf, L_BOX); dims = 1)))
        for (lab, rad) in (("R200", R.R200), ("2R200", 2R.R200), ("R_N", R.R_N))
            ins = D .< rad; heavy = ins .& (level .< 8)
            h7 = ins .& (level .== 7); h6 = ins .& (level .== 6)
            push!(contam, (; model = "conv-" * var, name = n, z, sphere = lab, radius = rad, n_all = count(ins), n_heavy = count(heavy), n_L7 = count(h7), n_L6 = count(h6),
                           mfrac = sum(V[heavy]) / max(sum(V[ins]), eps()), dmin_heavy = minimum(D[level .< 8]) ))
        end
    end
    say("$var $n done")
end

# ---- write
open(joinpath(ADIR, "results.csv"), "w") do io
    println(io, "model,target,z,C1_h,C2,C3diag,C4_h,C5_h,C6,M_run,M_ref")
    for r in sort(rows; by = r -> (r.model, r.name, -r.z))
        @printf io "%s,%s,%.1f,%.6g,%.6g,%.6g,%.6g,%.6g,%.6g,%d,%d\n" r.model r.name r.z r.C1 r.C2 r.C3d r.C4 r.C5 r.C6 r.M_run r.M_ref
    end
end
open(joinpath(ADIR, "contamination.csv"), "w") do io
    println(io, "model,target,z,sphere,radius,n_particles,n_heavy,n_level7,n_level6,heavy_mass_fraction,nearest_heavy_dist")
    for r in contam
        @printf io "%s,%s,%.1f,%s,%.4f,%d,%d,%d,%d,%.6g,%.4f\n" r.model r.name r.z r.sphere r.radius r.n_all r.n_heavy r.n_L7 r.n_L6 r.mfrac r.dmin_heavy
    end
end
say("DONE analysis")
