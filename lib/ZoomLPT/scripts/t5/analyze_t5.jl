# T5 (analysis only; frozen in ADR-0007): environment consistency of several zooms in one PANPHASIA universe.
#   E1  bulk flow:  |dp̄| / |p̄_parent|  <= 0.02,  p̄ = V-weighted mean canonical momentum p = a^2 dx/dt of the fine (zone-N) particles
#   E2  tide:       ||dT||_F * R200 <= 1e-3 g_self(R200)   (units derived in the report: T_ij = d_i d_j Phi_hat, lap Phi_hat = delta,
#                   g_self = M200/(4 pi R200^2) = (200/3) R200  =>  ||dT|| <= 1e-3 (200/3) = 0.0667)
#   E3  position:   C1 (shrinking-sphere centre, zoom - parent) <= 0.1 h (z=1, 0.5), 0.25 h (z=0)
# Cases: post-fix T2a B = 15 LPT zooms (WM, halo01-10) and the T6 hybrid zooms (WN, B = 10 fine set; only if present).
# usage: julia -t 8 --project=lib/ZoomLPT/scripts/gpu lib/ZoomLPT/scripts/t5/analyze_t5.jl
using HDF5, Printf, Statistics, LinearAlgebra, ZoomLPT
include(joinpath(@__DIR__, "..", "t6", "common_n.jl")); include(joinpath(@__DIR__, "..", "t2a", "metrics.jl"))
const ZL = ZoomLPT
const T5DIR = joinpath(WN, "analysis_t5"); mkpath(T5DIR)
const NAMES10 = [@sprintf("halo%02d", i) for i in 1:10]
const E1_THR = 0.02
E3_THR(z) = z > 0 ? 0.1 : 0.25
tg = h5open(joinpath(WG, "targets.h5"), "r")
TG = Dict(n => (; qc = read(tg[n]["q_c"]), RL = read_attribute(tg[n], "R_L"), R200 = read_attribute(tg[n], "R200m"), ids = Int.(read(tg[n]["ids"]))) for n in NAMES10)
close(tg)
# ---- parent snapshots: positions (z = 0 in Float64) and canonical momenta
XP = Dict{Float64,Matrix{Float64}}(); PP = Dict{Float64,Matrix{Float64}}()
for z in OUT_Z
    f = joinpath(WG, "parent", @sprintf("snap_z%.1f.h5", z))
    XP[z] = z == 0.0 ? h5open(h -> read(h["x"]), joinpath(WG, "parent", "final_x64.h5"), "r") : Float64.(h5open(h -> read(h["pos"]), f, "r"))
    PP[z] = Float64.(h5open(h -> read(h["mom"]), f, "r"))
end
say("parent snapshots loaded")

"Traceless tidal tensor of point sources V_j at columns of X, at point c (minimum image about c): -1/(4 pi) sum V (3 d d' - r^2 I)/(r^2+eps^2)^(5/2).  eps = 0: exact Hessian of Phi_hat = -V/(4 pi r) (frozen E2); eps2 > 0: Plummer-softened denominator (variant); rmin2 > 0: sources with r^2 < rmin2 skipped (variant)."
function tide_sum(X::AbstractMatrix, V, c::AbstractVector; skip = nothing, eps2 = 0.0, rmin2 = 0.0)
    n = size(X, 2); nt = Threads.nthreads()
    chunks = collect(Iterators.partition(1:n, cld(n, 4nt))); acc = [zeros(6) for _ in chunks]
    Threads.@threads for ci in eachindex(chunks)
        a = acc[ci]
        @inbounds for j in chunks[ci]
            skip !== nothing && skip[j] && continue
            dx = minimg(X[1, j] - c[1], L_BOX); dy = minimg(X[2, j] - c[2], L_BOX); dz = minimg(X[3, j] - c[3], L_BOX)
            r2 = dx * dx + dy * dy + dz * dz; (r2 == 0 || r2 < rmin2) && continue
            q2 = r2 + eps2; w = (V isa Number ? V : V[j]) / (q2 * q2 * sqrt(q2))
            a[1] += w * (3dx * dx - r2); a[2] += w * (3dy * dy - r2); a[3] += w * (3dz * dz - r2)
            a[4] += w * 3dx * dy; a[5] += w * 3dx * dz; a[6] += w * 3dy * dz
        end
    end
    s = sum(acc) .* (-1 / 4π)
    return [s[1] s[4] s[5]; s[4] s[2] s[6]; s[5] s[6] s[3]]
end
"""
Hessian of the l = 2 interior-multipole potential Phi_2(x) = sum_m a_2m R_2m(x - x_c)  (ADR-0007: interior Phi_hat = sum a_lm R_lm, real solid harmonics, Racah
normalisation; R_2,-2 = sqrt3 xy, R_2,-1 = sqrt3 yz, R_2,0 = z^2 - (x^2+y^2)/2, R_2,1 = sqrt3 xz, R_2,2 = (sqrt3/2)(x^2 - y^2)).
Phi_2 is a homogeneous quadratic form, so H_ij = d_i d_j Phi_2 is constant (independent of the point) and exactly traceless.
"""
function hessian_l2(a2::AbstractVector)         # a2[m + 3], m = -2..2
    R = zeros(9)
    phi(x, y, z) = (ZL.regular_harmonics!(R, x, y, z, 2); sum(a2[m+3] * R[ZL.lm_index(2, m)] for m in -2:2))
    H = zeros(3, 3); e = (Float64[1, 0, 0], Float64[0, 1, 0], Float64[0, 0, 1])
    for i in 1:3
        H[i, i] = 2phi(e[i]...)
        for j in i+1:3
            H[i, j] = H[j, i] = phi((e[i] .+ e[j])...) - phi(e[i]...) - phi(e[j]...)
        end
    end
    return H
end
# closed-form check of the harmonics used by hessian_l2
let a2 = [0.3, -0.7, 1.1, 0.4, -0.2]
    H = hessian_l2(a2); s3 = sqrt(3.0)
    Hc = [ -a2[3] + s3 * a2[5]  s3 * a2[1]  s3 * a2[4]; s3 * a2[1]  -a2[3] - s3 * a2[5]  s3 * a2[2]; s3 * a2[4]  s3 * a2[2]  2a2[3] ]
    @assert maximum(abs.(H .- Hc)) < 1e-12 "hessian_l2 mismatch with the closed form: $(maximum(abs.(H .- Hc)))"
    @assert abs(tr(H)) < 1e-12
end

"S-shell element positions x_S(D) = q + sum D^n psi_n and weights V (taper weight already contained) from a table."
function shell_xv(tab, a)
    D = ZL.growth_D(a; Ωm = OMEGA_M); sh = tab.shell
    x = copy(sh.q); Dn = 1.0
    for ps in vcat([sh.psi1, sh.psi2], sh.psi_higher); Dn *= D; x .+= Dn .* ps; end
    return x, sh.V, D
end

# ---- the cases ------------------------------------------------------------------------------------------------
struct Case
    label::String; kind::String; name::String; runfile::String; tabfile::String; zone_ids::Vector{Int}   # zone_ids: lattice ids of the fine (zone-N) particles
end
function load_case(c::Case)
    h5open(c.runfile, "r") do h
        pos = read(h["pos_out"]); mom = read(h["mom_out"])
        if c.kind == "lpt"
            ids = Int.(read(h["ids"])); V = fill(H_MESH^3, length(ids)); lid = ids; q = nothing
        else
            V = read(h["V"]); lid = Int.(read(h["lid"]))
        end
        return (; pos, mom, V, lid)
    end
end

rows = NamedTuple[]
detail = NamedTuple[]
function analyse(c::Case)
    t = TG[c.name]; qc = t.qc; sl = lattice_s(qc); tab = ZL.read_table(c.tabfile)
    d = load_case(c)
    n = length(d.V)
    # fine-particle map (lattice id -> run particle index)
    site = zeros(Int, NP^3); for j in 1:n; d.lid[j] > 0 && (site[d.lid[j]] = j); end
    jf = site[c.zone_ids]; all(>(0), jf) || error("$(c.label): fine ids missing")
    mk = falses(NP^3); mk[t.ids] .= true; mask = mk[c.zone_ids]
    # Lagrangian s of every run particle: lattice -> sl; merged blocks -> block centre
    sp = Vector{Float64}(undef, n)
    qblk = c.kind == "lpt" ? nothing : h5open(h -> read(h["q"]), replace(c.runfile, joinpath(WN, "runs") => ICDIR), "r")
    for j in 1:n
        sp[j] = d.lid[j] > 0 ? sl[d.lid[j]] : s_of((qblk[1, j], qblk[2, j], qblk[3, j]), qc)
    end
    skip = sp .<= t.RL          # mass with s <= R_L is the target itself
    for (jz, z) in enumerate(OUT_Z)
        Xpar = XP[z]; Ppar = PP[z]
        # centre = shrinking sphere of the parent target particles (frozen C1 convention)
        cf = shrinking_sphere(Xpar[:, c.zone_ids[mask]], L_BOX)
        Xz = Float64.(d.pos[:, :, jz]); Pz = Float64.(d.mom[:, :, jz])
        # ---- E3 (C1)
        cz = shrinking_sphere(Xz[:, jf[mask]], L_BOX)
        C1 = sqrt(sum(abs2, minimg.(cz .- cf, L_BOX))) / H_MESH
        # ---- E1
        Vf = d.V[jf]; pz = vec(sum(Pz[:, jf] .* Vf'; dims = 2)) ./ sum(Vf)
        pp = vec(mean(Ppar[:, c.zone_ids]; dims = 2))                  # parent particles all have V = h^3
        E1 = norm(pz .- pp) / norm(pp)
        # ---- E2
        xs, Vs, D = shell_xv(tab, 1 / (1 + z))
        alm, = ZL.table_eval(tab, D)
        TF = hessian_l2(alm[[ZL.lm_index(2, m) for m in -2:2]])
        R200 = t.R200
        skipP = sl .<= t.RL
        function e2(; kw...)
            Tp_ = tide_sum(Xpar, H_MESH^3, cf; skip = skipP, kw...)
            Tz_ = tide_sum(Xz, d.V, cf; skip, kw...) .+ tide_sum(xs, Vs, cf; kw...) .+ TF
            return Tz_ .- Tp_, Tp_, Tz_
        end
        dT, Tpar, Tz = e2()                                  # FROZEN: unsoftened, all mass with s > R_L
        dTx, = e2(rmin2 = R200^2)                            # variant: Eulerian distance > R200 only (environment beyond the halo)
        dTs, = e2(eps2 = H_MESH^2)                           # variant: Plummer eps = h_mesh (the PM force resolution)
        Tn = tide_sum(Xz, d.V, cf; skip); Ts = tide_sum(xs, Vs, cf)
        opn = maximum(abs.(eigvals(Symmetric(dT))))
        # diagnostic: parent far-zone (F-weight) tide vs the table's l = 2 part
        wF = [sl[e] > tab.R_S - tab.taper_t / 2 ? 1 - ZL.taper_weight(sl[e]; R = tab.R_S, t = tab.taper_t) : 0.0 for e in 1:NP^3]
        TFpar = tide_sum(Xpar, wF .* H_MESH^3, cf)
        # diagnostic: parent mass with s in (R_L, R_S + t/2) with the S weights, vs zoom N+S
        wNS = [sl[e] > t.RL && sl[e] < tab.R_S + tab.taper_t / 2 ? (sl[e] < tab.R_N ? 1.0 : ZL.taper_weight(sl[e]; R = tab.R_S, t = tab.taper_t)) : 0.0 for e in 1:NP^3]
        TNSpar = tide_sum(Xpar, wNS .* H_MESH^3, cf)
        push!(rows, (; c.label, c.kind, c.name, z, E1, E2 = norm(dT) * R200 / (200 / 3 * R200), dTF = norm(dT), dTop = opn, normTpar = norm(Tpar), C1, R200, E2rel = norm(dT) / norm(Tpar), E2x = norm(dTx) / (200 / 3), E2s = norm(dTs) / (200 / 3)))
        push!(detail, (; c.label, c.name, z, dN_S = norm((Tn .+ Ts) .- TNSpar), TF_zoom = norm(TF), TF_parent = norm(TFpar), dF = norm(TF .- TFpar), TNS_par = norm(TNSpar), Tpar = norm(Tpar), Tz = norm(Tz), l2_only_effect = norm(TF)))
    end
    say("$(c.label) done")
end
cases = Case[]
for n in NAMES10
    zid = Int.(h5open(h -> read(h["ids"]), joinpath(NDIR, @sprintf("%s_B15.h5", n)), "r"))
    push!(cases, Case("LPT B=15 " * n, "lpt", n, joinpath(WM, "runs", "frozen", "lpt", @sprintf("%s_B15.h5", n)), joinpath(WM, "tables", @sprintf("%s_B15.h5", n)), zid))
end
if get(ENV, "T5_HYBRID", "1") == "1"
    for n in HALOS, f in RT_FACS
        rf = joinpath(RDIR, @sprintf("hyb_%s_%s.h5", n, rtname(f))); isfile(rf) || continue
        zid = Int.(h5open(h -> read(h["ids"]), joinpath(NDIR, @sprintf("%s_B10.h5", n)), "r"))
        push!(cases, Case(@sprintf("hybrid R_T=%.1f R_N %s", f, n), "hyb", n, rf, joinpath(TDIR, @sprintf("%s_%s.h5", n, rtname(f))), zid))
    end
end
only_ = filter(!isempty, split(get(ENV, "T5_ONLY", ""), ','))
for c in cases
    isempty(only_) || any(o -> occursin(o, c.label), only_) || continue
    analyse(c)
end
# ---- output
open(joinpath(T5DIR, "t5_rows.csv"), "w") do io
    println(io, "case,kind,halo,z,E1_dp_over_p,E2_dT_R200_over_gself,dT_frob,dT_opnorm,T_parent_frob,dT_over_T_parent,C1_h,R200,E2_variant_rex,E2_variant_soft")
    for r in rows; @printf io "%s,%s,%s,%.1f,%.6g,%.6g,%.6g,%.6g,%.6g,%.6g,%.6g,%.4f,%.6g,%.6g\n" r.label r.kind r.name r.z r.E1 r.E2 r.dTF r.dTop r.normTpar r.E2rel r.C1 r.R200 r.E2x r.E2s; end
end
open(joinpath(T5DIR, "t5_detail.csv"), "w") do io
    println(io, "case,halo,z,dT_NS_vs_parentNS,T_l2_table,T_parentF,dT_l2_vs_parentF,T_parentNS,T_parent,T_zoom")
    for r in detail; @printf io "%s,%s,%.1f,%.6g,%.6g,%.6g,%.6g,%.6g,%.6g,%.6g\n" r.label r.name r.z r.dN_S r.TF_zoom r.TF_parent r.dF r.TNS_par r.Tpar r.Tz; end
end
fmt(x) = @sprintf("%.3g", x)
io = IOBuffer()
groups = unique([r.kind == "lpt" ? "LPT B=15 (10 halos)" : replace(r.label, r"\s+halo\d+" => "") for r in rows])
println(io, "# T5 summary\n\nThresholds: E1 <= 0.02, E2 <= 1e-3, E3 (C1) <= 0.1 h (z=1, 0.5), 0.25 h (z=0).  Pass: medians pass at all z and max <= 3x threshold.\n")
for g in groups
    sel = [r for r in rows if (r.kind == "lpt" ? "LPT B=15 (10 halos)" : replace(r.label, r"\s+halo\d+" => "")) == g]
    println(io, "## ", g, "\n\n| z | E1 median | E1 max | E2 median | E2 max | E3 median [h] | E3 max [h] | median pass | max<=3x |\n|---|---|---|---|---|---|---|---|---|")
    okm = true; okx = true
    for z in OUT_Z
        s = [r for r in sel if r.z == z]
        e1 = [r.E1 for r in s]; e2 = [r.E2 for r in s]; e3 = [r.C1 for r in s]
        pm = median(e1) <= E1_THR && median(e2) <= 1e-3 && median(e3) <= E3_THR(z); px = maximum(e1) <= 3 * E1_THR && maximum(e2) <= 3e-3 && maximum(e3) <= 3 * E3_THR(z)
        okm &= pm; okx &= px
        println(io, "| ", z, " | ", fmt(median(e1)), " | ", fmt(maximum(e1)), " | ", fmt(median(e2)), " | ", fmt(maximum(e2)), " | ", fmt(median(e3)), " | ", fmt(maximum(e3)), " | ", pm ? "PASS" : "FAIL", " | ", px ? "PASS" : "FAIL", " |")
    end
    for (vn, f) in (("E2 variant (Eulerian r > R200 only; post hoc)", r -> r.E2x), ("E2 variant (Plummer eps = h; post hoc)", r -> r.E2s))
        println(io, "\n", vn, ": median / max at z = ", join([@sprintf("%.1f: %s / %s", z, fmt(median([f(r) for r in sel if r.z == z])), fmt(maximum([f(r) for r in sel if r.z == z]))) for z in OUT_Z], ";  "))
    end
    println(io, "\n**", g, ": T5 ", okm && okx ? "PASS" : "FAIL", " (medians ", okm ? "pass" : "fail", ", 3x-cap ", okx ? "pass" : "fail", ")**\n")
end
println(io, "## Per zoom\n\n| case | z | E1 | E2 | ||dT||_F | ||dT||/||T_par|| | E2 (r>R200) | E2 (eps=h) | E3 C1 [h] |\n|---|---|---|---|---|---|---|---|---|")
for r in rows; println(io, "| ", r.label, " | ", r.z, " | ", fmt(r.E1), " | ", fmt(r.E2), " | ", fmt(r.dTF), " | ", fmt(r.E2rel), " | ", fmt(r.E2x), " | ", fmt(r.E2s), " | ", fmt(r.C1), " |"); end
println(io, "\n## E2 decomposition (Frobenius norms)\n\n| case | z | ||T_parent|| | ||T_zoom|| | ||T_l2 table|| | ||T_F parent (1-W weights)|| | ||l2 - F_parent|| | ||(N+S)_zoom - (N+S)_parent|| |\n|---|---|---|---|---|---|---|---|")
for r in detail; println(io, "| ", r.label, " | ", r.z, " | ", fmt(r.Tpar), " | ", fmt(r.Tz), " | ", fmt(r.TF_zoom), " | ", fmt(r.TF_parent), " | ", fmt(r.dF), " | ", fmt(r.dN_S), " |"); end
write(joinpath(T5DIR, "t5_summary.md"), String(take!(io)))
println(read(joinpath(T5DIR, "t5_summary.md"), String))
