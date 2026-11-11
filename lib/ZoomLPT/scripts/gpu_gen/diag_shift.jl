using DiscoDJNative, FFTW
include(joinpath(@__DIR__, "common.jl"))
geom = Symbol(ARGS[1]); Np = parse(Int, ARGS[2]); D = parse(Float64, ARGS[3])
f, kw = geometry(geom, Np)
S = ZL.ZoomSetup(f; kw..., mesh_factor = 3)
zs = S.zs; V = zs.V; h = S.h
xc, _, _ = ZL.frame_center(S, D); shift = xc .- zs.q_c
Ψ = ZL._displacement(S.P, zs.idxF, D); Xrel = zs.q[:, zs.idxF] .- zs.q_c .+ Ψ .- shift
Xin = Xrel[:, S.inner_idx]; w = S.inner_w
a64 = ZL.interior_coeffs(Xin, V .* w; lmax = S.l_max)
pts = (zs.q[:, zs.idxN] .+ ZL.displacement(S.shapes, zs.idxN, D) .- xc)
gN = D * sqrt(mean(sum(abs2, S.P[1][zs.idxN, :]; dims = 2)))
e(a, b) = maximum(sqrt.(sum(abs2, ZL.eval_accel(a, pts) .- ZL.eval_accel(b, pts); dims = 1))) / gN
xs = zs.q_c ./ h; Ic = floor.(Int, xs); fc = xs .- Ic; g = 1 / 2 .- fc
gerr = (Float64.(Float32.(g)) .- g) .* h
@printf("g rounding shift (length): %s\n", gerr)
for δ in (gerr, 6e-8 .* abs.(shift), [1e-7, 0, 0] .* h)
    a = ZL.interior_coeffs(Xin .+ δ, V .* w; lmax = S.l_max)
    @printf("rigid shift %s -> %.2e g_N\n", δ, e(a, a64))
end
