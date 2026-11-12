# P2 validation 1 (bookkeeping, no MUSIC).  CRITERIA (stated before running):
#  (a) tiling: |ΣV/L³ − 1| < 1e-13 for every hierarchy;
#  (b) a one-level hierarchy (= the unigrid field) reproduces ZoomSetup's CPU far field: max|Δa_lm|/max|a_lm| < 1e-9 (profile_norm off);
#  (c) three levels by restriction (block-averaged ψ): g over the zone-N points differs from the unigrid-source table by < 3e-3 rms(g_N)
#      at D = 0.04 and 1, and the difference shrinks (monotonically) when the fine patches are enlarged.
using Random, Statistics, LinearAlgebra, DiscoDJNative
import ZoomLPT; const ZL = ZoomLPT
Np = 32; L = 64.0; h = L / Np
pk(k) = 40.0 * (k / 0.3)^(-1.5) * exp(-(k / 3.0)^2)
f0 = ZL.linear_field_from_seed(Np, L, pk; seed=3)
f = ZL.linear_field(f0.delta .* (0.6 / std(f0.delta)); L)
q_c = [32.0, 32.0, 32.0]
S = ZL.ZoomSetup(f; q_c, R_N=6.0, w=8.0, order=2, l_max=16)
zs = S.zs
gN(alm, D, pts) = ZL.eval_accel(alm, pts)
rms(g) = sqrt(mean(sum(abs2, g; dims=1)))
# zone-N points (Lagrangian lattice + D ψ about x_c)
pickN = zs.idxN
res = Dict()
for D in (0.04, 1.0)
    alm_u, Rv_u, info_u = ZL.far_field(S, D)
    xc, = ZL.frame_center(S, D)
    pts = (zs.q[:, pickN] .+ ZL.displacement(S.shapes, pickN, D)) .- xc
    g_u = ZL.eval_accel(alm_u, pts)
    gnorm = rms(g_u)
    # (b) one level
    src1 = ZL.nested_from_unigrid(S.shapes.psi, L; q_ref=q_c, nlev=1, patches=[])
    println("tiling 1 level: ", ZL.nested_check_tiling(src1))
    NS1 = ZL.nested_setup(src1; R_N=6.0, w=8.0, h_top=h, R_out=S.R_out, t_out=S.t_out, t=zs.t, l_max=16, normalize_profile=false, mean_psi=S.mean_psi)
    M = 3Np
    alm1, Rv1, info1 = ZL.far_field_nested(NS1, D; M, R_proj=info_u.R_proj)
    println("D=$D (b) one-level vs ZoomSetup: max|Δa|/max|a| = ", maximum(abs, alm1 .- alm_u) / maximum(abs, alm_u), "  R_proj ", info_u.R_proj, "  Rv ", Rv1, " vs ", Rv_u)
    # (c) restriction hierarchies of growing patch size
    for (name, patches) in (("small", [((2, 2, 2), (14, 14, 14)), ((6, 6, 6), (26, 26, 26))]),
                            ("large", [((1, 1, 1), (15, 15, 15)), ((4, 4, 4), (28, 28, 28))]))
        src = ZL.nested_from_unigrid(S.shapes.psi, L; q_ref=q_c, nlev=3, patches)
        NS = ZL.nested_setup(src; R_N=6.0, w=8.0, h_top=h, R_out=S.R_out, t_out=S.t_out, t=zs.t, l_max=16, normalize_profile=false, mean_psi=S.mean_psi)
        alm, Rv, info = ZL.far_field_nested(NS, D; M, R_proj=info_u.R_proj)
        g = ZL.eval_accel(alm, pts)
        println("D=$D (c) $name: tiling ", ZL.nested_check_tiling(src), " own ", src.level_sizes, " inner ", NS.info.per_level_inner, " rem ", NS.info.per_level_rem,
                "  rms(Δg)/rms(g_N-far) = ", rms(g .- g_u) / gnorm, "  max ", maximum(norm.(eachcol(g .- g_u))) / gnorm)
    end
end
