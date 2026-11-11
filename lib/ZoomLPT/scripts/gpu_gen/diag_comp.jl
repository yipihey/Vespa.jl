# per-component (direct / remainder / image) GPU-CPU difference in g at zone-N points, units of rms g_N.
#   julia -t 8 --project=lib/ZoomLPT/scripts/gpu diag_comp.jl <geom> <Np> <D> [mesh]
using CUDA, DiscoDJNative
include(joinpath(@__DIR__, "common.jl"))
geom = Symbol(ARGS[1]); Np = parse(Int, ARGS[2]); D = parse(Float64, ARGS[3]); mesh = length(ARGS) >= 4 ? (ARGS[4] == "cpu" ? :cpu : parse(Int, ARGS[4])) : :cpu
f, kw = geometry(geom, Np)
S = ZL.ZoomSetup(f; kw..., mesh_factor = 3)
_, _, ic = ZL.far_field(S, D)
alm, Rv, info = ZL.gpu_far_fields(S, [D]; mesh)
gi = info.infos[1]
zs = S.zs; xc, _, _ = ZL.frame_center(S, D)
Ψ = ZL.displacement(S.shapes, zs.idxN, D)
pts = (zs.q[:, zs.idxN] .+ Ψ .- xc)
gN = D * sqrt(mean(sum(abs2, S.P[1][zs.idxN, :]; dims = 2)))
for (nm, a, b) in (("direct", gi.a_direct, ic.a_direct), ("remainder", gi.a_rem, ic.a_rem), ("image", gi.a_img, ic.a_img))
    dg = ZL.eval_accel(a, pts) .- ZL.eval_accel(b, pts)
    en = vec(sqrt.(sum(abs2, dg; dims = 1)))
    gb = vec(sqrt.(sum(abs2, ZL.eval_accel(b, pts); dims = 1)))
    @printf("%-10s max|Δg|/g_N %.2e  rms %.2e   (CPU component rms |g|/g_N %.2e)\n", nm, maximum(en) / gN, sqrt(mean(abs2, en)) / gN, sqrt(mean(abs2, gb)) / gN)
end
dg = ZL.eval_accel(alm[:, 1], pts) .- ZL.eval_accel(ZL.far_field(S, D)[1], pts)
@printf("total      max|Δg|/g_N %.2e\n", maximum(sqrt.(sum(abs2, dg; dims = 1))) / gN)
println("timers: ", info.timers)
