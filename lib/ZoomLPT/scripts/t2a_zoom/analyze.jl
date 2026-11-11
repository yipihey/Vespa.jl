# WP-H step 4: C1-C6 of the T2a zoom runs against the parent (metrics.jl exactly as frozen), LPT-vs-oracle decomposition, R_valid diagnostics,
# C5 track.  Writes  WH/analysis/results.csv, floor.csv, curves.h5, maps.h5 .
#   usage: julia -t 16 --project=$WH/env analyze.jl [set ...]    (default: frozen auto variants)
using HDF5, Printf, Statistics, Dates, ZoomLPT
include(joinpath(@__DIR__, "common_h.jl")); include(joinpath(@__DIR__, "..", "t2a", "metrics.jl"))
const ADIR = joinpath(WH, "analysis"); mkpath(ADIR)
const SETS = isempty(ARGS) ? ["frozen", "auto", "variants"] : ARGS
const NAMES = vcat([@sprintf("halo%02d", i) for i in 1:10], [@sprintf("rand%02d", i) for i in 1:5])
const TAGS = Dict("frozen" => [""], "auto" => [""], "variants" => ["_o2", "_o7", "_unf"])
const MODELS = Dict("frozen" => ["lpt", "oracle", "swapA", "swapB"], "auto" => ["lpt", "oracle"], "variants" => ["lpt"])

# ---- parent snapshots (Float64 final at z = 0)
rd32(z) = Float64.(h5open(f -> read(f["pos"]), joinpath(WG, "parent", @sprintf("snap_z%.1f.h5", z)), "r"))
const XP = Dict{Float64,Matrix{Float64}}()
for z in OUT_Z
    XP[z] = z == 0.0 ? h5open(f -> read(f["x"]), joinpath(WG, "parent", "final_x64.h5"), "r") : rd32(z)
end
say("parent snapshots loaded")
tg = h5open(joinpath(WG, "targets.h5"), "r")
TG = Dict(n => (; qc = read(tg[n]["q_c"]), RL = read_attribute(tg[n], "R_L"), R200 = read_attribute(tg[n], "R200m"), ids = Int.(read(tg[n]["ids"]))) for n in NAMES)
close(tg)

# ---- reference cache per (target, B, z)
struct Ref
    idxN::Vector{Int}; mask::Vector{Bool}; XN::Matrix{Float64}; X6::Matrix{Float64}; cf::Vector{Float64}; R_N::Float64; R200::Float64
end
const REF = Dict{Tuple{String,Float64,Float64},Ref}()
function make_ref(n, B, z)
    get!(REF, (n, B, z)) do
        t = TG[n]; RN = t.RL + B
        idxN = h5open(f -> Int.(read(f["ids"])), joinpath(NDIR, tname(n, B)), "r")
        mk = falses(NP^3); mk[t.ids] .= true; mask = mk[idxN]
        Xp = XP[z]; XN = Xp[:, idxN]
        cf = shrinking_sphere(XN[:, mask], L_BOX)
        keep = [all(k -> abs(minimg(Xp[k, j] - cf[k], L_BOX)) < RN / 2 + 3H_MESH, 1:3) for j in 1:size(Xp, 2)]
        Ref(idxN, mask, XN, Xp[:, keep], cf, RN, t.R200)
    end
end

function metrics_vs(XNrun, R::Ref; refXN = R.XN, refX6 = R.X6, R200 = R.R200)
    m = target_metrics(; run = (XN = XNrun, X6 = XNrun), ref = (XN = refXN, X6 = refX6), ids_mask = R.mask, L = L_BOX, h = H_MESH, R_N = R.R_N, R200)
    # C6 against the parent's zone-N particles only (no non-zone-N parent particles in the sphere)
    vr = cic_sphere_nodes(XNrun, m.centre_ref, R.R_N / 2, L_BOX, H_MESH); vN = cic_sphere_nodes(refXN, m.centre_ref, R.R_N / 2, L_BOX, H_MESH)
    return merge(m, (; C6N = ks_stat(vr, vN)))
end


# ---- C6S (post hoc, NOT a frozen quantity): the zoom's own density field in the sphere = zone-N particles + the zone-S mass elements it deposits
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
function shell_lpt(tabpath, a)
    D = ZoomLPT.growth_D(a; Ωm = 0.3099)
    h5open(tabpath, "r") do h
        q = read(h["shell/q"]); V = read(h["shell/V"]); x = copy(q); Dn = 1.0
        for k in 1:20
            nm = "shell/psi$k"; haskey(h, nm) || break
            Dn *= D; x .+= Dn .* read(h[nm])
        end
        return x, V ./ H_MESH^3
    end
end
function c6s(set, model, tag, n, B, jz, z, XNrun, R::Ref)
    cf = R.cf
    if model in ("lpt", "swapA")
        x, w = shell_lpt(joinpath(set == "auto" ? TDIR_A : TDIR_F, tname(n, B, tag)), 1 / (1 + z))
    else
        fo = joinpath(set == "auto" ? ODIR_A : joinpath(WG, "oracle"), tname(n, B))
        a_ = h5open(f -> read(f["a"]), fo, "r"); k = argmin(abs.(a_ .- 1 / (1 + z)))
        x = h5open(f -> f["S_pos"][:, :, k], fo, "r"); w = h5open(f -> read(f["S_w"]), fo, "r")
    end
    X = hcat(XNrun, x); ww = vcat(ones(size(XNrun, 2)), w)
    return ks_stat(cic_sphere_nodes_w(X, ww, cf, R.R_N / 2, L_BOX, H_MESH), cic_sphere_nodes(R.X6, cf, R.R_N / 2, L_BOX, H_MESH))
end

# ---- per-run analysis
struct Row
    set::String; model::String; tag::String; name::String; B::Float64; z::Float64
    C1::Float64; C2::Float64; C3::Float64; C3d::Float64; C4::Float64; C5::Float64; C6::Float64; C6N::Float64; C6S::Float64
    nrun::Int; nref::Int
end
rows = Row[]; lk = ReentrantLock()
curves = Dict{String,Any}()
dec = NamedTuple[]      # LPT - oracle direct comparison rows
runfile(set, model, n, B, tag) = joinpath(RDIR, set, model, tname(n, B, tag))
function oracle_parent(set, n, B)     # N_com (parent) from the frozen WG oracle files (zone-N COM is independent of the zone-S width), R_valid(parent) from the matching set
    fn = joinpath(WG, "oracle", tname(n, B))
    ncom = h5open(f -> read(f["N_com"]), fn, "r")
    fa = set == "auto" ? joinpath(ODIR_A, tname(n, B)) : fn
    rv = isfile(fa) ? h5open(f -> read(f["R_valid"]), fa, "r") : fill(NaN, size(ncom, 2))
    return ncom, rv
end

jobs = [(; set, model, tag, n, B) for set in SETS for model in MODELS[set] for tag in TAGS[set] for n in NAMES for B in (set == "variants" ? [10.0] : BS)
        if isfile(runfile(set, model, n, B, tag))]
say("$(length(jobs)) runs to analyse")
# build references first (serial, they are cached)
for j in jobs, z in OUT_Z; make_ref(j.n, j.B, z); end
say("references ready")
sumrows = NamedTuple[]
nxt = Threads.Atomic{Int}(1)
ws = [Threads.@spawn begin
          while (ji = Threads.atomic_add!(nxt, 1)) <= length(jobs)
              j = jobs[ji]
              h5open(runfile(j.set, j.model, j.n, j.B, j.tag), "r") do h
                  pos = read(h["pos_out"]); com = read(h["com"]); rmaxN = read(h["rmaxN"]); rvS = read(h["Rvalid_shell"]); rvR = read(h["Rvalid_ref"])
                  wall = read(h["step_seconds"]); a = attrs(h)
                  aa = read(h["a"])
                  nlast = haskey(a, "last_step_done") ? Int(a["last_step_done"]) + 1 : length(aa)    # last recorded state (1-based)
                  diverged = haskey(a, "fail_step") && Int(a["fail_step"]) > 0
                  rows_ = Row[]
                  for (jz, z) in enumerate(OUT_Z)
                      R = make_ref(j.n, j.B, z)
                      iz = argmin(abs.(aa .- 1 / (1 + z)))
                      if iz > nlast            # run diverged before this output: all criteria fail (NaN recorded, flagged)
                          push!(rows_, Row(j.set, j.model, j.tag, j.n, j.B, z, NaN, NaN, NaN, NaN, NaN, NaN, NaN, NaN, NaN, 0, 0))
                          continue
                      end
                      m = metrics_vs(pos[:, :, jz], R)
                      push!(rows_, Row(j.set, j.model, j.tag, j.n, j.B, z, m.C1, m.C2, m.C3, m.C3d, m.C4, m.C5, m.C6, m.C6N, j.tag == "" ? c6s(j.set, j.model, j.tag, j.n, j.B, jz, z, pos[:, :, jz], R) : NaN, m.M_run, m.M_ref))
                  end
                  ncom, rvP = oracle_parent(j.set, j.n, j.B)
                  com = com[:, 1:nlast]; rmaxN = rmaxN[1:nlast]; rvS = rvS[1:nlast]; rvR = rvR[1:nlast]; rvP = rvP[1:nlast]; ncom = ncom[:, 1:nlast]
                  c5t = [sqrt(sum(abs2, com[:, i] .- ncom[:, i])) / H_MESH for i in 1:size(com, 2)]
                  ratioP = rvP ./ rmaxN; ratioR = rvR ./ rmaxN; ratioS = rvS ./ rmaxN
                  lock(lk) do
                      append!(rows, rows_)
                      push!(sumrows, (; j.set, j.model, j.tag, j.n, j.B, c5max = maximum(c5t), c5end = c5t[end], rminP = minimum(filter(isfinite, ratioP); init = Inf),
                                      rendP = ratioP[end], rminR = minimum(filter(isfinite, ratioR); init = Inf), rendR = ratioR[end], rminS = minimum(filter(isfinite, ratioS); init = Inf),
                                      rendS = ratioS[end], nbadP = count(<(1.0), filter(isfinite, ratioP)), nbadR = count(<(1.0), filter(isfinite, ratioR)),
                                      diverged = diverged, nlast = nlast, wall_run = a["wall_run_s"], wall_setup = a["wall_setup_s"], wall_total = a["wall_total_s"], meshN = a["mesh_N"], R_S = a["R_S"], R_N = a["R_N"]))
                      curves["$(j.set)/$(j.model)$(j.tag)/$(j.n)_B$(Int(j.B))"] = (; a = aa[1:nlast], c5 = c5t, ratioP, ratioR, ratioS, rmaxN)
                  end
              end
          end
      end for _ in 1:min(Threads.nthreads(), 12)]
foreach(wait, ws)
say("run metrics done")

# ---- LPT - oracle decomposition (direct zone-N comparison, oracle run as the reference)
for set in SETS, n in NAMES, B in (set == "variants" ? [10.0] : BS), tag in TAGS[set]
    fl = runfile(set, "lpt", n, B, tag); fo = runfile(set == "variants" ? "frozen" : set, "oracle", n, B, "")
    (isfile(fl) && isfile(fo)) || continue
    pl = h5open(f -> read(f["pos_out"]), fl, "r"); po = h5open(f -> read(f["pos_out"]), fo, "r")
    dv(fn) = h5open(f -> haskey(attrs(f), "fail_step") && Int(read_attribute(f, "fail_step")) > 0, fn, "r")
    (dv(fl) || dv(fo)) && continue
    for (jz, z) in enumerate(OUT_Z)
        R = make_ref(n, B, z)
        m = target_metrics(; run = (XN = pl[:, :, jz], X6 = pl[:, :, jz]), ref = (XN = po[:, :, jz], X6 = po[:, :, jz]), ids_mask = R.mask, L = L_BOX, h = H_MESH, R_N = R.R_N, R200 = NaN)
        push!(dec, (; set, tag, n, B, z, C1 = m.C1, C2 = m.C2, C4 = m.C4, C5 = m.C5, C6 = m.C6))
    end
end

# ---- write CSVs
open(joinpath(ADIR, "results.csv"), "w") do io
    println(io, "set,model,tag,target,B,z,C1_h,C2,C3,C3diag,C4_h,C5_h,C6_vs_allparent,C6_vs_parentN,C6_zoomNplusS_vs_allparent,M_run,M_ref")
    for r in sort(rows; by = r -> (r.set, r.model, r.tag, r.name, r.B, -r.z))
        @printf io "%s,%s,%s,%s,%d,%.1f,%.6g,%.6g,%.6g,%.6g,%.6g,%.6g,%.6g,%.6g,%.6g,%d,%d\n" r.set r.model r.tag r.name r.B r.z r.C1 r.C2 r.C3 r.C3d r.C4 r.C5 r.C6 r.C6N r.C6S r.nrun r.nref
    end
end
open(joinpath(ADIR, "runs_summary.csv"), "w") do io
    println(io, "set,model,tag,target,B,R_N,R_S,mesh_N,wall_setup_s,wall_run_s,wall_total_s,C5track_max_h,C5track_end_h,Rv_over_rmaxN_min_parentRv,Rv_over_rmaxN_end_parentRv,n_steps_below1_parentRv,Rv_over_rmaxN_min_ref,Rv_over_rmaxN_end_ref,n_steps_below1_ref,Rvshell_min,Rvshell_end,diverged,last_state")
    for r in sort(sumrows; by = r -> (r.set, r.model, r.tag, r.n, r.B))
        @printf io "%s,%s,%s,%s,%d,%.3f,%.3f,%d,%.2f,%.2f,%.2f,%.5g,%.5g,%.4f,%.4f,%d,%.4f,%.4f,%d,%.4f,%.4f,%d,%d\n" r.set r.model r.tag r.n r.B r.R_N r.R_S r.meshN r.wall_setup r.wall_run r.wall_total r.c5max r.c5end r.rminP r.rendP r.nbadP r.rminR r.rendR r.nbadR r.rminS r.rendS Int(r.diverged) r.nlast
    end
end
open(joinpath(ADIR, "lpt_minus_oracle.csv"), "w") do io
    println(io, "set,tag,target,B,z,C1_h,C2,C4_h,C5_h,C6")
    for r in dec; @printf io "%s,%s,%s,%d,%.1f,%.6g,%.6g,%.6g,%.6g,%.6g\n" r.set r.tag r.n r.B r.z r.C1 r.C2 r.C4 r.C5 r.C6; end
end
h5open(joinpath(ADIR, "curves.h5"), "w") do h
    for (k, c) in curves
        g = create_group(h, k); g["a"] = c.a; g["c5"] = c.c5; g["ratio_parentRv"] = c.ratioP; g["ratio_ref"] = c.ratioR; g["ratio_shell"] = c.ratioS; g["rmaxN"] = c.rmaxN
    end
end
# ---- displacement-difference maps for halo01 B = 10 (z = 0 and z = 1): positions (parent), dx(LPT), dx(oracle) for frozen and auto
h5open(joinpath(ADIR, "maps.h5"), "w") do h
    n = "halo01"; B = 10.0
    for (jz, z) in enumerate(OUT_Z)
        R = make_ref(n, B, z); g = create_group(h, @sprintf("z%.1f", z)); g["xpar"] = R.XN; g["centre"] = R.cf; g["mask"] = Int.(R.mask)
        for set in ("frozen", "auto"), model in ("lpt", "oracle")
            fn = runfile(set, model, n, B, ""); isfile(fn) || continue
            pos = h5open(f -> read(f["pos_out"]), fn, "r")[:, :, jz]
            d = similar(pos); for i in axes(pos, 2), k in 1:3; d[k, i] = minimg(pos[k, i] - R.XN[k, i], L_BOX); end
            g["$(set)_$(model)"] = d
        end
    end
end
# ---- the WG chaos floor in the same layout (from its CSV)
say("DONE analysis")
