# GPU nested engine vs CPU nested engine on a synthetic restricted hierarchy (same elements, same weights).  Criterion: |Δg| over zone N < 3e-5 rms(g_far)
# at D = 0.04 and 1 (the lattice generator's own GPU-vs-CPU agreement is ≤ 2e-5).
using CUDA, Random, Statistics, LinearAlgebra, DiscoDJNative
import ZoomLPT; const ZL = ZoomLPT
Np = 32; L = 64.0; h = L / Np
pk(k) = 40.0 * (k / 0.3)^(-1.5) * exp(-(k / 3.0)^2)
f0 = ZL.linear_field_from_seed(Np, L, pk; seed=3)
f = ZL.linear_field(f0.delta .* (0.6 / std(f0.delta)); L)
q_c = [32.0, 32.0, 32.0]
rms(g) = sqrt(mean(sum(abs2, g; dims=1)))
S = ZL.ZoomSetup(f; q_c, R_N=6.0, w=8.0, order=2, l_max=16)
zs = S.zs
src = ZL.nested_from_unigrid(S.shapes.psi, L; q_ref=q_c, nlev=3, patches=[((2,2,2),(14,14,14)), ((6,6,6),(26,26,26))])
for nrm in (false, true)
    NS = ZL.nested_setup(src; R_N=6.0, w=8.0, h_top=h, R_out=S.R_out, t_out=S.t_out, t=zs.t, l_max=16, normalize_profile=nrm, mean_psi=S.mean_psi)
    Dn = ZL.table_nodes(0.02, 1.0, 6)
    alm_g, Rv_g, gi = ZL.gpu_far_fields_nested(NS, Dn; mesh=3Np)
    println("normalize=$nrm  M=$(gi.M) R_proj=$(gi.R_proj)  timers=", round.(values(gi.timers), digits=3))
    for (k, D) in enumerate(Dn)
        alm_c, Rv_c, ic = ZL.far_field_nested(NS, D; M=3Np, R_proj=gi.R_proj)
        xc, = ZL.frame_center(S, D)
        pts = (zs.q[:, zs.idxN] .+ ZL.displacement(S.shapes, zs.idxN, D)) .- xc
        gc = ZL.eval_accel(alm_c, pts); gg = ZL.eval_accel(alm_g[:, k], pts)
        println("  D=$(round(D, digits=4))  rms Δg(gpu−cpu)/rms g = ", rms(gg .- gc) / rms(gc), "  max ", maximum(norm.(eachcol(gg .- gc))) / rms(gc),
                "  Rv ", Rv_g[k], " vs ", Rv_c)
    end
end
