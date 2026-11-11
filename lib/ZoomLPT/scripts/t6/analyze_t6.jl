# T6 analysis (CPU): C1-C6 (metrics.jl exactly as frozen in T2a) of the hybrid zooms (R_T = 1.5, 2, 3 R_N) and the conv-merge runs against the parent
# (CPU Float64), fine set = zone N at B = 10;  T6 criterion, frozen T2a verdict per R_T, contamination, particle counts / mesh / cost.
# usage: julia -t 8 --project=lib/ZoomLPT/scripts/gpu lib/ZoomLPT/scripts/t6/analyze_t6.jl
using HDF5, Printf, Statistics
include(joinpath(@__DIR__, "common_n.jl")); include(joinpath(@__DIR__, "..", "t2a", "metrics.jl"))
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
near_idx(X, c, half) = findall(j -> all(k -> abs(minimg(X[k, j] - c[k], L_BOX)) < half, 1:3), 1:size(X, 2))
const REF = Dict{Tuple{String,Float64},Ref}()
function make_ref(n, z)
    get!(REF, (n, z)) do
        t = TG[n]; RN = t.RL + BFINE
        idxN = h5open(f -> Int.(read(f["ids"])), joinpath(NDIR, @sprintf("%s_B%02d.h5", n, round(Int, BFINE))), "r")
        mk = falses(NP^3); mk[t.ids] .= true; mask = mk[idxN]
        Xp = XP[z]; XN = Xp[:, idxN]
        cf = shrinking_sphere(XN[:, mask], L_BOX)
        Ref(idxN, mask, XN, Xp[:, near_idx(Xp, cf, RN / 2 + 3H_MESH)], cf, RN, t.R200)
    end
end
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
# C1-C5 on the fine zone-N (B = 10) particles; C6 from the run's own density of ALL its particles (weights V/h^3) in the Eulerian sphere R_N/2
function metrics_run(XNrun, R::Ref, Xall, wall)
    m = target_metrics(; run = (XN = XNrun, X6 = XNrun[:, 1:1]), ref = (XN = R.XN, X6 = R.X6[:, 1:1]), ids_mask = R.mask, L = L_BOX, h = H_MESH, R_N = R.R_N, R200 = R.R200)
    cf = m.centre_ref
    sel = near_idx(Xall, cf, R.R_N / 2 + 3H_MESH)
    vr = cic_sphere_nodes_w(Xall[:, sel], wall[sel], cf, R.R_N / 2, L_BOX, H_MESH)
    vf = cic_sphere_nodes(R.X6, cf, R.R_N / 2, L_BOX, H_MESH)
    return merge(m, (; C6 = ks_stat(vr, vf)))
end
rows = NamedTuple[]; contam = NamedTuple[]; cost = NamedTuple[]
VARS = vcat([(; var = "hyb", fac = f, lab = @sprintf("hybrid R_T=%.1f R_N", f)) for f in RT_FACS], [(; var = "conv", fac = Inf, lab = "conv-merge")])
for v in VARS, n in HALOS
    fn = v.var == "conv" ? joinpath(RDIR, "conv_$n.h5") : joinpath(RDIR, @sprintf("hyb_%s_%s.h5", n, rtname(v.fac)))
    isfile(fn) || (say("missing $fn"); continue)
    pos, V, level, lid, wall, at = h5open(fn, "r") do h; (read(h["pos_out"]), read(h["V"]), read(h["level"]), Int.(read(h["lid"])), read(h["step_seconds"]), Dict(k => read_attribute(h, k) for k in keys(attrs(h)))); end
    if haskey(at, "fail_step") && at["fail_step"] > 0; say("DIVERGED $fn at step $(at["fail_step"])"); end
    site = zeros(Int, NP^3); for j in eachindex(lid); lid[j] > 0 && (site[lid[j]] = j); end
    for (jz, z) in enumerate(OUT_Z)
        R = make_ref(n, z)
        jj = site[R.idxN]; all(>(0), jj) || error("$fn: zone-N B=10 sites missing from the fine set")
        X = pos[:, :, jz]
        m = metrics_run(X[:, jj], R, X, V ./ H_MESH^3)
        push!(rows, (; v.lab, v.var, v.fac, name = n, z, C1 = m.C1, C2 = m.C2, C3d = m.C3d, C4 = m.C4, C5 = m.C5, C6 = m.C6, M_run = m.M_run, M_ref = m.M_ref))
        cf = m.centre_ref; D = vec(sqrt.(sum(abs2, minimg_vec(X, cf, L_BOX); dims = 1)))
        for (lab, rad) in (("R200", R.R200), ("2R200", 2R.R200), ("fine sphere R_N", R.R_N))
            ins = D .< rad; heavy = ins .& (level .< 8)
            push!(contam, (; v.lab, v.var, v.fac, name = n, z, sphere = lab, radius = rad, n_all = count(ins), n_heavy = count(heavy), n_L7 = count(ins .& (level .== 7)), n_L6 = count(ins .& (level .== 6)),
                           mfrac = sum(V[heavy]) / max(sum(V[ins]), eps()), dmin_heavy = minimum(D[level .< 8])))
        end
    end
    n8 = count(==(8), level); fine_zone = length(make_ref(n, 0.0).idxN)
    push!(cost, (; v.lab, v.var, v.fac, name = n, n_all = length(V), n_L8 = n8, n_zoneN = fine_zone, n_L7 = count(==(7), level), n_L6 = count(==(6), level),
                 mesh = v.var == "conv" ? NP : Int(at["mesh_N"]), nS = get(at, "nS_elements", 0), s_step = median(filter(>(0), wall)[2:end]),
                 wall_run = at["wall_run_s"], setup = get(at, "wall_setup_s", get(at, "setup_s", NaN)), mem = at["gpu_mem_gib"], R_S = get(at, "R_S", NaN), R_T = get(at, "R_T", NaN)))
    say("$(v.lab) $n done")
end
open(joinpath(ADIR, "t6_results.csv"), "w") do io
    println(io, "variant,target,z,C1_h,C2,C3diag,C4_h,C5_h,C6,M_run,M_ref")
    for r in sort(rows; by = r -> (r.lab, r.name, -r.z)); @printf io "%s,%s,%.1f,%.6g,%.6g,%.6g,%.6g,%.6g,%.6g,%d,%d\n" r.lab r.name r.z r.C1 r.C2 r.C3d r.C4 r.C5 r.C6 r.M_run r.M_ref; end
end
open(joinpath(ADIR, "t6_contamination.csv"), "w") do io
    println(io, "variant,target,z,sphere,radius,n_particles,n_coarse,n_L7,n_L6,coarse_mass_fraction,nearest_coarse_dist")
    for r in contam; @printf io "%s,%s,%.1f,%s,%.4f,%d,%d,%d,%d,%.6g,%.4f\n" r.lab r.name r.z r.sphere r.radius r.n_all r.n_heavy r.n_L7 r.n_L6 r.mfrac r.dmin_heavy; end
end
open(joinpath(ADIR, "t6_cost.csv"), "w") do io
    println(io, "variant,target,n_particles,n_L8,n_zoneN,n_L7,n_L6,mesh_N,nS_elements,R_T,R_S,s_per_step,wall_run_s,setup_s,gpu_mem_gib")
    for r in cost; @printf io "%s,%s,%d,%d,%d,%d,%d,%d,%d,%.3f,%.3f,%.5f,%.2f,%.2f,%.2f\n" r.lab r.name r.n_all r.n_L8 r.n_zoneN r.n_L7 r.n_L6 r.mesh r.nS r.R_T r.R_S r.s_step r.wall_run r.setup r.mem; end
end
# ---- verdicts
thr(c, z) = c == :C1 ? (z > 0 ? 0.1 : 0.25) : c == :C2 ? (z > 0 ? 0.01 : 0.03) : c == :C4 ? (z > 0 ? 0.1 : 0.5) : c == :C5 ? 0.1 : 0.02
med(lab, c, z) = (v = [getproperty(r, c) for r in rows if r.lab == lab && r.z == z]; isempty(v) ? NaN : median(v))
fmt(x) = isfinite(x) ? @sprintf("%.3g", x) : "n/a"
io = IOBuffer()
println(io, "## Medians over halo01-03 (C1, C4, C5 in h_mesh)\n")
println(io, "| C | z | thr | ", join([v.lab for v in VARS], " | "), " |\n|---|---|---|", repeat("---|", length(VARS)))
for c in (:C1, :C2, :C4, :C5, :C6, :C3d), z in OUT_Z
    println(io, "| ", c, " | ", z, " | ", c == :C3d ? "-" : fmt(thr(c, z)), " | ", join([fmt(med(v.lab, c, z)) for v in VARS], " | "), " |")
end
println(io, "\n## T6 criterion: hybrid median <= 1.5 x conv-merge median, or <= 0.25 x T2a threshold; and the frozen T2a verdict (median <= threshold)\n")
sm = Dict{Float64,Bool}()
for v in VARS[1:end-1]
    ok6 = true; ok2 = true; fails = String[]
    println(io, "### ", v.lab, "\n\n| C | z | hybrid | conv-merge | 1.5 x conv | 0.25 thr | T6 | thr | T2a |\n|---|---|---|---|---|---|---|---|---|")
    for c in (:C1, :C2, :C4, :C5, :C6), z in OUT_Z
        h = med(v.lab, c, z); cm = med("conv-merge", c, z); t = thr(c, z)
        p6 = h <= 1.5cm || h <= 0.25t; p2 = h <= t
        ok6 &= p6; ok2 &= p2; p6 || push!(fails, "$c@z=$z")
        println(io, "| ", c, " | ", z, " | ", fmt(h), " | ", fmt(cm), " | ", fmt(1.5cm), " | ", fmt(0.25t), " | ", p6 ? "PASS" : "FAIL", " | ", fmt(t), " | ", p2 ? "PASS" : "FAIL", " |")
    end
    sm[v.fac] = ok6
    println(io, "\n**", v.lab, ": T6 ", ok6 ? "PASS" : "FAIL", isempty(fails) ? "" : " (failing: " * join(fails, ", ") * ")", "; frozen T2a verdict ", ok2 ? "PASS" : "FAIL", "**\n")
end
println(io, "## Per halo (C1,C2,C4,C5,C6)\n\n| variant | halo | z | C1 | C2 | C4 | C5 | C6 | M_ref |\n|---|---|---|---|---|---|---|---|---|")
for v in VARS, n in HALOS, z in OUT_Z
    for r in rows
        (r.lab == v.lab && r.name == n && r.z == z) && println(io, "| ", v.lab, " | ", n, " | ", z, " | ", fmt(r.C1), " | ", fmt(r.C2), " | ", fmt(r.C4), " | ", fmt(r.C5), " | ", fmt(r.C6), " | ", r.M_ref, " |")
    end
end
println(io, "\n## Particles, mesh, cost\n\n| variant | halo | particles | L8 (zone N + skin) | L7 | L6 | mesh | S elements | s/step | GPU GiB |\n|---|---|---|---|---|---|---|---|---|---|")
for r in cost
    println(io, "| ", r.lab, " | ", r.name, " | ", r.n_all, " | ", r.n_L8, " (", r.n_zoneN, " + ", r.n_L8 - r.n_zoneN, ") | ", r.n_L7, " | ", r.n_L6, " | ", r.mesh, "^3 | ", r.nS, " | ", @sprintf("%.4f", r.s_step), " | ", @sprintf("%.2f", r.mem), " |")
end
println(io, "\n## Contamination: coarse (level 7/6) particles; per halo and z; n_coarse (mass fraction) in R200 / 2 R200 / fine sphere R_N\n\n| variant | halo | z | R200 | 2 R200 | fine sphere | nearest coarse [Mpc/h] |\n|---|---|---|---|---|---|---|")
for v in VARS, n in HALOS, z in OUT_Z
    cs = [r for r in contam if r.lab == v.lab && r.name == n && r.z == z]; isempty(cs) && continue
    g(lab) = (r = only(filter(r -> r.sphere == lab, cs)); @sprintf("%d (%.3g)", r.n_heavy, r.mfrac))
    println(io, "| ", v.lab, " | ", n, " | ", z, " | ", g("R200"), " | ", g("2R200"), " | ", g("fine sphere R_N"), " | ", @sprintf("%.1f", cs[1].dmin_heavy), " |")
end
pf = [f for f in RT_FACS if get(sm, f, false)]; println(io, "\nPassing R_T (x R_N): ", isempty(pf) ? "none" : join(pf, ", "), ";  smallest passing R_T = ", isempty(pf) ? "none" : minimum(pf), " R_N")
write(joinpath(ADIR, "t6_summary.md"), String(take!(io)))
println(read(joinpath(ADIR, "t6_summary.md"), String))
