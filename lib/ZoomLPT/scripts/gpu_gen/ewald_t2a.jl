# Ewald check of the (GPU, auto mesh) table far field in the production-like T2a geometry (Np = 64, L = 500, wide inner annulus).
# Same reference construction as WP-D's repro.jl (F elements by Ewald, W_S ball analytic, dQ_F removed).
#   julia -t 8 --project=lib/ZoomLPT/scripts/gpu_gen ewald_t2a.jl <D>
using CUDA, DiscoDJNative, SpecialFunctions, Serialization, LinearAlgebra
include(joinpath(@__DIR__, "common.jl"))
include(joinpath(@__DIR__, "..", "wpd", "ewald_thr.jl"))
D = parse(Float64, ARGS[1]); Np = 64; geom = Symbol(get(ARGS, 2, "t2b"))
f, kw = geometry(geom, Np)
S = ZL.ZoomSetup(f; kw..., mesh_factor = 3, image_mesh = parse(Int, get(ENV, "IMG", "48"))); zs = S.zs; L = S.L
xc, _, _ = ZL.frame_center(S, D)
Ψn = ZL.displacement(S.shapes, zs.idxN, D)
pts = (zs.q[:, zs.idxN] .+ Ψn) .- xc
rr = vec(sqrt.(sum(abs2, pts; dims = 1)))
Ψ = ZL.displacement(S.shapes, zs.idxF, D)
Qb = 4π * ZL.TaperProfile(zs.R_S, zs.t).Q
cache = "/zpool/nvme/data/tabel_scratch/zoomlpt/wpK/ewald_$(geom)_$(D)_$(get(ENV, "QC", "off")).jls"
if isfile(cache)
    gref = deserialize(cache)
else
    gF = ewald_accel(zs.q[:, zs.idxF] .+ Ψ, zs.V .* zs.wF, pts .+ xc, L; nmax = 12)
    gpt = ewald_accel(reshape(xc, 3, 1), [Qb], pts .+ xc, L; nmax = 12)
    giso = -Qb .* pts ./ (4π .* reshape(rr, 1, :) .^ 3)
    gref = gF .- pts ./ 3 .+ (gpt .- giso)
    serialize(cache, gref)
end
dQF = sum(zs.V .* zs.wF) - (L^3 - Qb)
gref = gref .- dQF .* pts ./ (3L^3)
gN = D * sqrt(mean(sum(abs2, S.P[1][zs.idxN, :]; dims = 2)))
err(alm) = (dg = ZL.eval_accel(alm, pts) .- gref; en = vec(sqrt.(sum(abs2, dg; dims = 1))); (maximum(en) / gN, sqrt(mean(abs2, en)) / gN))
a_cpu, _, _ = ZL.far_field(S, D)
@printf("%s Np=64 D=%.3f  n_N=%d  rms g_N=%.3e rms g_ref=%.3e\n  CPU mf=3          : max %.2e rms %.2e (rms g_N)\n", geom, D, length(rr), gN, sqrt(mean(abs2, gref)), err(a_cpu)...)
for mesh in (:cpu, :auto, 96, 64, 48)
    alm, _, inf = ZL.gpu_far_fields(S, [D]; mesh)
    @printf("  GPU mesh=%-5s M=%3d (hm=%.2f h, margin %.1f hm): max %.2e rms %.2e\n", string(mesh), inf.M, L / inf.M / S.h, (inf.infos[1].R_zero - S.R_proj) / (L / inf.M), err(alm[:, 1])...)
end
# per-l decomposition of the (CPU mf=3) error at the zone-N points
dg = ZL.eval_accel(a_cpu, pts) .- gref
lm = 8; nb = (lm + 1)^2
A = zeros(3 * length(rr), nb)
for i in 1:nb
    e = zeros(nb); e[i] = 1
    A[:, i] = vec(ZL.eval_accel(vcat(e, zeros((S.l_max + 1)^2 - nb)), pts))
end
coef = A \ vec(dg)
rmsg(g) = sqrt(mean(sum(abs2, g; dims = 1)))
print("per-l rms of fitted error over the zone-N points / rms g_N:")
for l in 1:lm
    c = zeros((S.l_max + 1)^2); idx = (l^2+1):((l+1)^2); c[idx] .= coef[idx]
    @printf(" l%d:%.1e", l, rmsg(ZL.eval_accel(c, pts)) / gN)
end
println()
mdg = vec(mean(dg; dims = 2)); @printf("mean dg vector / g_N = %s ; |mean|/g_N = %.2e ; rms(dg - mean)/g_N = %.2e\n", mdg ./ gN, norm(mdg) / gN, sqrt(mean(sum(abs2, dg .- mdg; dims = 1))) / gN)
