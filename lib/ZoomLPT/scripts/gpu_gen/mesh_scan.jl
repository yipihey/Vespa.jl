# Remainder-mesh convergence: GPU far field with mesh M vs the CPU Float64 mesh_factor=3 far field at the same D,
# error at the zone-N points in units of rms g_N = D rms|psi_1|.
#   julia -t 8 --project=lib/ZoomLPT/scripts/gpu mesh_scan.jl <geom> <Np> <D> M1 M2 ...  [sigma=0.6]
using CUDA, DiscoDJNative
include(joinpath(@__DIR__, "common.jl"))
geom = Symbol(ARGS[1]); Np = parse(Int, ARGS[2]); D = parse(Float64, ARGS[3])
Ms = parse.(Int, filter(a -> !contains(a, "="), ARGS[4:end]))
sig = 0.6; for a in ARGS[4:end]; startswith(a, "sigma=") && (sig = parse(Float64, a[7:end])); end
f, kw = geometry(geom, Np; sigma = sig)
S = ZL.ZoomSetup(f; kw..., mesh_factor = 3)
zs = S.zs; L = S.L; h = S.h
xc, _, _ = ZL.frame_center(S, D)
a_cpu, _, ic = ZL.far_field(S, D)
pts = (zs.q[:, zs.idxN] .+ ZL.displacement(S.shapes, zs.idxN, D) .- xc)
gN = D * sqrt(mean(sum(abs2, S.P[1][zs.idxN, :]; dims = 2)))
err(a) = (dg = ZL.eval_accel(a, pts) .- ZL.eval_accel(a_cpu, pts); en = vec(sqrt.(sum(abs2, dg; dims = 1))); (maximum(en) / gN, sqrt(mean(abs2, en)) / gN))
@printf("%s Np=%d sigma=%.2f D=%.3f  L=%.0f h=%.3f R_N=%.1f R_S=%.1f R_out=%.1f R_proj=%.1f R_zero(mf3)=%.1f  margin=%.1f = %.1f h ;  n_N=%d\n", geom, Np, sig, D, L, h, zs.R_N, zs.R_S, S.R_out, S.R_proj, ic.R_zero,
        ic.R_zero - S.R_proj, (ic.R_zero - S.R_proj) / h, length(zs.idxN))
for M in Ms
    try
        alm, _, inf = ZL.gpu_far_fields(S, [D]; mesh = M)
        hm = L / M; margin = inf.infos[1].R_zero - S.R_proj
        @printf("  M=%4d  M/Np=%5.2f  hm=%.3f (=%.2f h)  margin = %6.1f hm :  max %.2e   rms %.2e   [a_rem part]\n", M, M / Np, hm, hm / h, margin / hm, err(alm[:, 1])...)
    catch ex
        @printf("  M=%4d : %s\n", M, first(split(sprint(showerror, ex), '\n')))
    end
end
