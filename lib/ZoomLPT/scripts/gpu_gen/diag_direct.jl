# error budget of the Float32 direct interior sum: Float64 vs Float32-rounded positions vs the GPU kernel
using CUDA, DiscoDJNative
include(joinpath(@__DIR__, "common.jl"))
const X = Base.get_extension(ZL, :ZoomLPTCUDAExt)
geom = Symbol(ARGS[1]); Np = parse(Int, ARGS[2]); D = parse(Float64, ARGS[3])
f, kw = geometry(geom, Np)
S = ZL.ZoomSetup(f; kw..., mesh_factor = 3)
zs = S.zs; V = zs.V
xc, _, _ = ZL.frame_center(S, D); shift = xc .- zs.q_c
Ψ = ZL._displacement(S.P, zs.idxF, D); Xrel = zs.q[:, zs.idxF] .- zs.q_c .+ Ψ .- shift
Xin = Xrel[:, S.inner_idx]; w = S.inner_w
a64 = ZL.interior_coeffs(Xin, V .* w; lmax = S.l_max)
a32pos = ZL.interior_coeffs(Float64.(Float32.(Xin)), V .* Float64.(Float32.(w)); lmax = S.l_max)
G = ZL.gpu_generator(S)
alm, _, info = ZL.gpu_far_fields(S, [D]; mesh = :cpu)
agpu = info.infos[1].a_direct
xc2, _, _ = ZL.frame_center(S, D)
pts = (zs.q[:, zs.idxN] .+ ZL.displacement(S.shapes, zs.idxN, D) .- xc2)
gN = D * sqrt(mean(sum(abs2, S.P[1][zs.idxN, :]; dims = 2)))
e(a, b) = maximum(sqrt.(sum(abs2, ZL.eval_accel(a, pts) .- ZL.eval_accel(b, pts); dims = 1))) / gN
@printf("Float32-rounded positions+weights (Float64 sum) vs exact: %.2e g_N\n", e(a32pos, a64))
@printf("GPU kernel vs exact:                                       %.2e g_N\n", e(agpu, a64))
@printf("GPU kernel vs Float32-rounded-input Float64 sum:           %.2e g_N\n", e(agpu, a32pos))
# the sign structure: error per l (rms of the g error projected l by l is hard) -> report max |Δa| per l, relative to |a| scale at l
for l in (1, 2, 3, 4, 6, 8, 12)
    idx = (l^2+1):((l+1)^2)
    @printf("  l=%2d  |a64| max %.3e   |agpu-a64| max %.2e  |a32pos-a64| max %.2e  (units: scaled by R_N^l: g err ~ %.2e g_N)\n", l, maximum(abs, a64[idx]), maximum(abs, agpu[idx] .- a64[idx]), maximum(abs, a32pos[idx] .- a64[idx]),
            maximum(abs, agpu[idx] .- a64[idx]) * l * zs.R_N^(l - 1) / gN)
end
