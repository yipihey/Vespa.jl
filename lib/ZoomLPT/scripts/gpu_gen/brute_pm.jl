# Third reference for the l=1 question: brute-force periodic PM of (F elements - (1-W_S) profile), k=0 dropped, one fine mesh, no inner/rem/image split.
#   julia -t 8 --project=lib/ZoomLPT/scripts/gpu_gen brute_pm.jl <D> <geom> [M]      (QC=center|off env)
using CUDA, DiscoDJNative, Serialization, LinearAlgebra
include(joinpath(@__DIR__, "common.jl"))
const X = Base.get_extension(ZL, :ZoomLPTCUDAExt)
D = parse(Float64, ARGS[1]); geom = Symbol(ARGS[2]); M = length(ARGS) >= 3 ? parse(Int, ARGS[3]) : 504; Np = 64
f, kw = geometry(geom, Np)
S = ZL.ZoomSetup(f; kw..., mesh_factor = 3); zs = S.zs; L = S.L; V = zs.V
xc, _, _ = ZL.frame_center(S, D)
pts = (zs.q[:, zs.idxN] .+ ZL.displacement(S.shapes, zs.idxN, D)) .- xc
gN = D * sqrt(mean(sum(abs2, S.P[1][zs.idxN, :]; dims = 2)))
G = ZL.gpu_generator(S); G.R_out = 1e-3; G.t_out = 1e-3     # T_out = 0 everywhere: weight = W_F, profile = (1 - W_S)
p, _ = X._gen_params(G, D)
P1 = G.P[1]; P2 = G.P[2]; P3 = G.P[3]
RS = Float32(G.R_S); t = Float32(G.t); Ro = Float32(G.R_out); to = Float32(G.t_out)
hm = L / M; ic = floor.(Int, xc ./ hm); fc = Float32.(xc ./ hm .- ic)
rho = CUDA.zeros(Float32, M, M, M); stat = CUDA.zeros(Int32, 2); fill!(stat, reinterpret(Int32, Inf32))
n = Np^3
@cuda threads = 256 blocks = cld(n, 256) X.k_gen_dep_rem!(rho, M, n, p, P1, P2, P3, RS, t, Ro, to, Float32(1 / hm), fc[1], fc[2], fc[3], ic[1], ic[2], ic[3], Float32(V / hm^3), stat)
@cuda threads = 256 blocks = cld(M^3, 256) X.k_gen_profile!(rho, M, Float32(hm), ic[1], ic[2], ic[3], fc[1], fc[2], fc[3], 1, X._edges(hm, G.R_S, G.t, G.R_out, G.t_out), t, to)
sol = X._periodic_solver_dev(M, L); X.solve_periodic!(rho, sol, rho)
Φ = rho
gr = Vector{Array{Float64,3}}()
for ax in 1:3
    d = -(8 .* (circshift(Φ, ntuple(i -> i == ax ? -1 : 0, 3)) .- circshift(Φ, ntuple(i -> i == ax ? 1 : 0, 3))) .- (circshift(Φ, ntuple(i -> i == ax ? -2 : 0, 3)) .- circshift(Φ, ntuple(i -> i == ax ? 2 : 0, 3)))) ./ Float32(12hm)
    push!(gr, Float64.(Array(d)))
end
Xabs = mod.(pts .+ xc, L)
gb = vcat((ZL._interp6(gr[a], Xabs, L)' for a in 1:3)...)      # 3 x npts   (grid index (i,j,k) = node (i-1) hm)
# table
a_cpu, _, _ = ZL.far_field(S, D)
gt = ZL.eval_accel(a_cpu, pts)
rr = vec(sqrt.(sum(abs2, pts; dims = 1)))
Qb = 4π * ZL.TaperProfile(zs.R_S, zs.t).Q
gE = nothing
ec = "/zpool/nvme/data/tabel_scratch/zoomlpt/wpK/ewald_$(geom)_$(D)_$(get(ENV, "QC", "off")).jls"
if !isfile(ec) && get(ENV, "QC", "off") == "off"; ec = "/zpool/nvme/data/tabel_scratch/zoomlpt/wpK/ewald_$(geom)_$(D).jls"; end
isfile(ec) && (gE = deserialize(ec) .- (sum(zs.V .* zs.wF) - (L^3 - Qb)) .* pts ./ (3L^3))
m(g) = vec(mean(g; dims = 2)) ./ gN
println("mean (uniform) vector / g_N:")
println("  table (CPU mf3) : ", m(gt))
println("  brute PM M=$M   : ", m(gb))
gE === nothing || println("  Ewald           : ", m(gE))
println("  brute - table   : ", m(gb .- gt), "   rms of rest ", sqrt(mean(sum(abs2, (gb .- gt) .- mean(gb .- gt; dims = 2); dims = 1))) / gN)
gE === nothing || println("  brute - Ewald   : ", m(gb .- gE), "   rms of rest ", sqrt(mean(sum(abs2, (gb .- gE) .- mean(gb .- gE; dims = 2); dims = 1))) / gN)
gE === nothing || println("  table - Ewald   : ", m(gt .- gE))
# dipole of the inner part (elements - inner profile) -> predicted 3L tin-foil artefact
Ψ = ZL._displacement(S.P, zs.idxF, D); Xrel = zs.q[:, zs.idxF] .- zs.q_c .+ Ψ .- (xc .- zs.q_c)
Xi = Xrel[:, S.inner_idx]; wi = S.inner_w
pdip = vec(sum(Xi .* reshape(V .* wi, 1, :); dims = 2))   # element dipole about x_c (profile is spherical about x_c: zero dipole)
Qin = sum(V .* wi) - 4π * 0   # (monopole not needed)
println("inner element dipole p/g_N units: p = ", pdip, " ; tin-foil uniform field p/(3 L^3) per axis /g_N = ", pdip ./ (3L^3) ./ gN, "  (3L box: ", pdip ./ (3 * (3L)^3) ./ gN, ")")
