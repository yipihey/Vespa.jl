# P2 validation 2: nested MUSIC (7→9) vs unigrid 512³ (level 9) source tables, same universe/descriptor/filter.
#   Tables (all GPU, Float32):  U = existing lattice generator (ZoomSetup, order 2, MUSIC unigrid ψ₁, ψ₂);
#                               A = nested sources from the MUSIC nested run;
#                               B = the SAME nested layout filled with block-averaged (restricted) UNIGRID ψ (bookkeeping control).
#   Common frame mean_psi (= U's zone-N mean).  Zone-N points: U lattice s < R_N displaced by D ψ_U.  Profile normalisation OFF for A, B, U (the existing
#   generator has none); A with normalisation reported separately.
# CRITERIA (stated before the run):  (V1) B vs U (pure restriction) ≲ 2e-3 rms g_N;  (V2) A vs U within the expectation set by WP-C (nested patch 3–8 % in δ at the
#   fine patch, ψ FD 0.5–3 %): report the number, no pass threshold, but the far (s > R_S) part must be ≤ the near part per unit mass and the difference
#   must decrease with source distance.
#   JULIA_CUDA_HARD_MEMORY_LIMIT=20GiB julia -t 8 --project=lib/ZoomLPT/scripts/gpu_gen lib/ZoomLPT/scripts/p2_nested/compare_AU.jl
using CUDA, Serialization
include(joinpath(@__DIR__, "common_tab.jl"))
const R_N = 5.0; const W_ = 3.3; const LMAX = 24
q_ref = [37.0, 52.0, 44.0]
h = P2_BOX / 512
t00 = time()
# ---------------- unigrid fields -----------------
d1 = joinpath(P2DIR, "A_uni_1lpt"); d2 = joinpath(P2DIR, "A_uni_2lpt")
D = ZL.music_dplus_start(joinpath(d1, "music.conf_log.txt"))
shu = ZL.music_domain_shift(joinpath(d1, "music.conf_log.txt"))
@printf("unigrid domain shift %s  D+ %.7f\n", shu, D)
fl = (:delta, :dx, :dy, :dz)
mu1 = ZL.read_music_generic(joinpath(d1, "ic.hdf5"); boxlength=P2_BOX, fields=fl)
mu2 = ZL.read_music_generic(joinpath(d2, "ic.hdf5"); boxlength=P2_BOX, fields=fl)
l1 = ZL.music_level(mu1, 9); l2 = ZL.music_level(mu2, 9)
psi1 = ZL.music_psi1(l1, P2_BOX, D); psi2 = ZL.music_psi2(l2, l1, P2_BOX, D)
delta = ZL.music_delta(l1, D)
@printf("read %.1f s; rms psi1 %.3f psi2 %.3f Mpc/h\n", time() - t00, sqrt(mean(abs2, psi1)), sqrt(mean(abs2, psi2)))
mu1 = nothing; mu2 = nothing; GC.gc()
f = ZL.linear_field(delta; L=P2_BOX)
shapes = ZL.LPTShapes([psi1, psi2], P2_BOX, 2, 2.0106, 6.0)
t1 = time()
S = ZL.ZoomSetup(f; q_c=q_ref, R_N, w=W_, t=4h, order=2, l_max=LMAX, shapes, k_c=2.0106, n=6.0)
@printf("ZoomSetup U: %.1f s; zone N %d, S %d, F %d; R_S %.3f\n", time() - t1, length(S.zs.idxN), length(S.zs.idxS), length(S.zs.idxF), S.zs.R_S)
Dn = ZL.table_nodes(0.02, 1.0, 16)
t1 = time()
tabU = ZL.generate_table(S; N_t=16, device=:gpu)
@printf("table U (GPU): %.1f s, M=%d\n", time() - t1, tabU.criterion["mesh_M"])
# the eval points need psi_U on zone N; keep what we need then free the big arrays
idxN = S.zs.idxN
pN_q = S.zs.q[:, idxN]; pN_psi1 = copy(S.P[1][idxN, :]'); pN_psi2 = copy(S.P[2][idxN, :]')
mp = copy(S.mean_psi); Rv_U = copy(tabU.R_valid)
# ---------------- nested A ----------------
src, meta = p2_read_nested("A_nest_1lpt", "A_nest_2lpt"; q_ref)
function mk(src; norm)
    ZL.nested_setup(src; R_N, w=W_, h_top=h, t=4h, l_max=LMAX, mean_psi=mp, normalize_profile=norm)
end
NSA = mk(src; norm=false); NSAn = mk(src; norm=true)
# B: same layout, restricted unigrid ψ
patches = Tuple[]
for l in src.levels[2:end]
    il = findfirst(==(l), src.levels)
    st = src.level_start[il]; n = src.level_n[il]
    push!(patches, (st, st .+ n))
end
srcB = ZL.nested_from_unigrid([psi1, psi2], P2_BOX; q_ref, nlev=length(src.levels), patches, root_start=src.level_start[1])
@assert srcB.qrel == src.qrel "layout mismatch: A and B must share element positions" 
NSB = mk(srcB; norm=false)
psi1 = nothing; psi2 = nothing; delta = nothing; GC.gc()
tabA = ZL.generate_table_nested(NSA; N_t=16, device=:gpu, q_frame="absolute")
tabAn = ZL.generate_table_nested(NSAn; N_t=16, device=:gpu, q_frame="absolute")
tabB = ZL.generate_table_nested(NSB; N_t=16, device=:gpu, q_frame="absolute")
@printf("mesh M: U %d A %d B %d ; R_proj U %.3f A %.3f\n", tabU.criterion["mesh_M"], tabA.criterion["mesh_M"], tabB.criterion["mesh_M"], tabU.criterion["R_proj_fixed"], tabA.criterion["R_proj_fixed"])
# ---------------- evaluation ----------------
rng_pts = 1:max(1, length(idxN) ÷ 20000):length(idxN)      # <= 20000 points
function pts_at(D)
    xcD = ZL.nested_frame(NSA, D)[1]
    return (pN_q .+ D .* pN_psi1 .+ D^2 .* pN_psi2 .- xcD)[:, rng_pts]
end
kD = [1, 3, 5, 6, 7, 8, 9, 16]    # D = 0.02 … 0.46 are inside the validity range R_valid(D) > Eulerian radius of the zone-N points; 0.6 and 1.0 (collapsed) shown for completeness   # index into Dn (Chebyshev-Lobatto, descending or ascending: print)
function g_of(alm, pts; lmin=0) ZL.eval_accel(alm, pts; lmin) end
Q_split = [(S.zs.R_S - S.zs.t / 2, 15.0), (15.0, 25.0), (25.0, NSA.R_out + NSA.t_out / 2 + 1)]
# direct-sum bins for A and B (same engine)
function dir_bins(NS)
    out = []
    for (lo, hi) in Q_split
        nm = ZL.nested_mask(NS; s_lo=lo, s_hi=hi)
        a, _, gi = ZL.gpu_far_fields_nested(nm, Dn; mesh=tabA.criterion["mesh_M"])
        push!(out, [info.a_direct for info in gi.infos])
    end
    out
end
binsA = dir_bins(NSA); binsB = dir_bins(NSB)
# zone-S (near) contribution: interior multipoles of the shell masses, both sets (A: level-9 shell, U: lattice shell)
function shell_alm(sh::ZL.ShellData, D, xc)
    X = sh.q .+ D .* sh.psi1 .+ D^2 .* sh.psi2 .- xc
    return ZL.interior_coeffs(X, sh.V; lmax=LMAX)
end
println("\nD-nodes (index: D): ", join(["$k:$(round(Dn[k], digits=4))" for k in kD], "  "))
open(joinpath(P2DIR, "compare_AU.txt"), "w") do io
    function say(s...) println(s...); println(io, s...) end
    say(@sprintf("# P2 nested(7-9) vs unigrid 512^3.  zone N = %d points (sampled %d), R_N=%.1f, R_S=%.3f, t=%.3f, R_out=%.1f", length(idxN), length(rng_pts), R_N, NSA.R_S, NSA.t, NSA.R_out))
    say("# D     R_valid(U)  | rms g_N(D psi1)  rms g_far(U,l>=2) | table Δg/rms g_N :  A-U   B-U   A-B  An-A | A-U / rms g_far,l>=2 | max|Δg|(A-U)/rms g_N | S+table (A-U) | l=1 part of A-U | near zoneS(A-U) | direct bins A-B (3) | rem+img A-B")
    for k in kD
        D = Dn[k]; pts = pts_at(D); xcD = ZL.nested_frame(NSA, D)[1]
        gN = D * sqrt(mean(sum(abs2, pN_psi1; dims=1)))
        gU = g_of(tabU.alm[:, k], pts); gA = g_of(tabA.alm[:, k], pts); gB = g_of(tabB.alm[:, k], pts); gAn = g_of(tabAn.alm[:, k], pts)
        gfar2 = rms_g(g_of(tabU.alm[:, k], pts; lmin=2))
        r(g) = rms_g(g) / gN
        gl1 = g_of(tabA.alm[:, k] .- tabU.alm[:, k], pts; lmin=1) .- g_of(tabA.alm[:, k] .- tabU.alm[:, k], pts; lmin=2)
        # near: shell of A vs shell of U (interior multipoles of the S elements), evaluated at the points
        aSA = shell_alm(tabA.shell, D, xcD); aSU = shell_alm(tabU.shell, D, xcD)
        gS = g_of(aSA .- aSU, pts)
        gbins = [rms_g(g_of(binsA[b][k] .- binsB[b][k], pts)) / gN for b in 1:3]
        aRI = (tabA.alm[:, k] .- tabB.alm[:, k]) .- sum(binsA[b][k] .- binsB[b][k] for b in 1:3)
        gRI = rms_g(g_of(aRI, pts)) / gN
        gmax = maximum(norm.(eachcol(gA .- gU))) / gN
        say(@sprintf("%.4f %9.3f | %.4f %.4f | %.2e %.2e %.2e %.2e | %.3e %.2e %.2e | %.2e | %.2e | %.2e %.2e %.2e | %.2e", D, Rv_U[k], gN, gfar2,
                     r(gA .- gU), r(gB .- gU), r(gA .- gB), r(gAn .- gA), rms_g(gA .- gU) / gfar2, gmax, r((gA .- gU) .+ gS), r(gl1), r(gS), gbins..., gRI))
    end
    say("# per-level counts A: own ", NSA.info.per_level_own, " S ", NSA.info.per_level_S, " inner ", NSA.info.per_level_inner, " rem ", NSA.info.per_level_rem)
    say("# frame: mean_psi(U zone-N) = ", vec(mp), "   nested own zone-N mean = ", vec(ZL.nested_mean_psi(src, R_N)))
    # shell displacement differences A vs U (level-9 shell shares the lattice)
    shA = tabA.shell; shU = tabU.shell
    key(q) = round.(Int, q ./ h .- 0.5)
    ia = Dict(Tuple(key(shA.q[:, j])) => j for j in 1:size(shA.q, 2))
    dpsi1 = Float64[]; dpsi2 = Float64[]; p1 = Float64[]; p2 = Float64[]
    for j in 1:size(shU.q, 2)
        a = get(ia, Tuple(key(shU.q[:, j])), 0); a == 0 && continue
        push!(dpsi1, norm(shA.psi1[:, a] .- shU.psi1[:, j])); push!(p1, norm(shU.psi1[:, j]))
        push!(dpsi2, norm(shA.psi2[:, a] .- shU.psi2[:, j])); push!(p2, norm(shU.psi2[:, j]))
    end
    say(@sprintf("# zone-S elements matched %d of %d (U) / %d (A): rms|Δψ1|=%.4f (rms ψ1 %.3f, ratio %.4f)  rms|Δψ2|=%.4f (rms ψ2 %.3f, ratio %.4f) Mpc/h",
                 length(p1), size(shU.q, 2), size(shA.q, 2), sqrt(mean(abs2, dpsi1)), sqrt(mean(abs2, p1)), sqrt(mean(abs2, dpsi1) / mean(abs2, p1)),
                 sqrt(mean(abs2, dpsi2)), sqrt(mean(abs2, p2)), sqrt(mean(abs2, dpsi2) / mean(abs2, p2))))
end
serialize(joinpath(P2DIR, "compare_AU_tables.jls"), (; Dn, almU=tabU.alm, almA=tabA.alm, almAn=tabAn.alm, almB=tabB.alm, RvU=tabU.R_valid, RvA=tabA.R_valid))
@printf("total %.1f s\n", time() - t00)
