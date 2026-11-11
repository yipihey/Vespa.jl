# compare GPU remainder-mesh intermediates (deposit, profile, potential) with the CPU ones.
using CUDA, DiscoDJNative
include(joinpath(@__DIR__, "common.jl"))
const X = Base.get_extension(ZL, :ZoomLPTCUDAExt)
geom = Symbol(ARGS[1]); Np = parse(Int, ARGS[2]); D = parse(Float64, ARGS[3])
f, kw = geometry(geom, Np)
S = ZL.ZoomSetup(f; kw..., mesh_factor = 3)
zs = S.zs; L = S.L; V = zs.V; M = 3Np; hm = L / M
G = ZL.gpu_generator(S)
xc, _, _ = ZL.frame_center(S, D); shift = xc .- zs.q_c
Ψ = ZL._displacement(S.P, zs.idxF, D); Xrel = zs.q[:, zs.idxF] .- zs.q_c .+ Ψ .- shift
Xr = Xrel[:, S.rem_idx]
rho_c = ZL._assign_periodic(mod.(Xr .+ xc, L), S.rem_w, L, M, V, 4)
prof_c = ZL._profile_mesh(M, L, xc, S.R_out, S.t_out; R_S = zs.R_S, t = zs.t, order = 4)
p, _ = X._gen_params(G, D)
P1 = G.P[1]; P2 = G.P[2]; P3 = G.P[3]
RS = Float32(G.R_S); t = Float32(G.t); Ro = Float32(G.R_out); to = Float32(G.t_out)
ic = floor.(Int, xc ./ hm); fc = Float32.(xc ./ hm .- ic)
rho = CUDA.zeros(Float32, M, M, M); stat = CUDA.zeros(Int32, 2); fill!(stat, reinterpret(Int32, Inf32))
n = Np^3
@cuda threads = 256 blocks = cld(n, 256) X.k_gen_dep_rem!(rho, M, n, p, P1, P2, P3, RS, t, Ro, to, Float32(1 / hm), fc[1], fc[2], fc[3], ic[1], ic[2], ic[3], Float32(V / hm^3), stat)
rg = Float64.(Array(rho))
@printf("rho deposit: max|Δ| %.2e  rms|Δ| %.2e  (rho max %.2f)\n", maximum(abs, rg .- rho_c), sqrt(mean(abs2, rg .- rho_c)), maximum(rho_c))
pr = CUDA.zeros(Float32, M, M, M)
@cuda threads = 256 blocks = cld(M^3, 256) X.k_gen_profile!(pr, M, Float32(hm), ic[1], ic[2], ic[3], fc[1], fc[2], fc[3], 1, RS, t, Ro, to)
pg = -Float64.(Array(pr))
@printf("profile: max|Δ| %.2e  rms|Δ| %.2e\n", maximum(abs, pg .- prof_c), sqrt(mean(abs2, pg .- prof_c)))
i = argmax(abs.(pg .- prof_c)); println("  worst at ", Tuple(i), " cpu ", prof_c[i], " gpu ", pg[i])
# potential: GPU solve of the CPU source
Φc = ZL._poisson_periodic(rho_c, prof_c, L; deconv = false, order = 4)
sol = X._periodic_solver_dev(M, L)
for (nm, src) in (("cpu source", Float32.(rho_c .- prof_c)), ("gpu source", Array(rho) .- Float32.(prof_c)))
    s = CuArray(src); X.solve_periodic!(s, sol, s)
    Φg = Float64.(Array(s))
    @printf("Φ (%s): max|Δ| %.2e  rms|Δ| %.2e   rms Φ %.2e max Φ %.2e\n", nm, maximum(abs, Φg .- Φc), sqrt(mean(abs2, Φg .- Φc)), sqrt(mean(abs2, Φc)), maximum(abs, Φc))
end
