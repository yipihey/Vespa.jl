# inner (direct + image correction) vs remainder pieces against separate Ewald references, WP-E geometry.
# usage: julia -t 16 --project=lib/ZoomLPT/test split.jl <sigma> <D> [mf=3 assign=pcs ...]
using Serialization, ZoomLPT, DiscoDJNative, SpecialFunctions, Statistics, LinearAlgebra, Random, FFTW, Printf
const ZL = ZoomLPT
include(joinpath(@__DIR__, "ewald_thr.jl"))
sig = parse(Float64, ARGS[1]); D = parse(Float64, ARGS[2])
kw = Dict(split(a, "=")[1] => split(a, "=")[2] for a in ARGS[3:end])
Np = 64; L = 64.0; h = L / Np
pk(k) = 40.0 * (k / 0.3)^(-1.5) * exp(-(k / 3.0)^2)
f0 = ZL.linear_field_from_seed(Np, L, pk; seed=3)
f = ZL.linear_field(f0.delta .* (sig / std(f0.delta)); L)
mk(; kws...) = ZL.ZoomSetup(f; q_c=fill(L / 2, 3), R_N=0.25L, w=0.16L, t=4h, order=3, l_max=24, kws...)
S0 = mk(); zs = S0.zs
xc, _, _ = ZL.frame_center(S0, D)
Ψn = ZL.displacement(S0.shapes, zs.idxN, D)
rng = MersenneTwister(5); sel = sort(randperm(rng, length(zs.idxN))[1:1500])
pts = (zs.q[:, zs.idxN] .+ Ψn)[:, sel] .- xc; rr = vec(sqrt.(sum(abs2, pts; dims=1)))
Ψ = ZL.displacement(S0.shapes, zs.idxF, D)
function rad_int(pf, a, b)      # piecewise-exact: GL16 between all taper breakpoints
    bp = sort(unique(filter(x -> a <= x <= b, [a, b, zs.R_S - zs.t / 2, zs.R_S + zs.t / 2, S0.R_out - S0.t_out / 2, S0.R_out + S0.t_out / 2])))
    return sum(ZL._bint(r -> pf(r) * r^2, bp[k], bp[k+1], ZL._BGL16) for k in 1:length(bp)-1)
end
Qb = 4π * ZL.TaperProfile(zs.R_S, zs.t).Q
Qp = 4π * rad_int(r -> ZL.taper_weight(r; R=S0.R_out, t=S0.t_out) * (1 - ZL.taper_weight(r; R=zs.R_S, t=zs.t)), zs.R_S - zs.t / 2, S0.R_out + S0.t_out / 2)
imgpt(Q) = ewald_accel(reshape(xc, 3, 1), [Q], pts .+ xc, L) .+ Q .* pts ./ (4π .* reshape(rr, 1, :) .^ 3)
cache = "/zpool/nvme/data/tabel_scratch/zoomlpt/wpD/refcacheS_$(sig)_$(D).jls"
if isfile(cache); gin, grm = deserialize(cache)
else
    X(ii) = zs.q[:, zs.idxF[ii]] .+ Ψ[:, ii]
    gin = ewald_accel(X(S0.inner_idx), zs.V .* S0.inner_w, pts .+ xc, L) .- imgpt(Qp)
    grm = ewald_accel(X(S0.rem_idx), zs.V .* S0.rem_w, pts .+ xc, L) .- pts ./ 3 .+ imgpt(Qb) .+ imgpt(Qp)
    serialize(cache, (gin, grm))
end
gN = D * sqrt(mean(sum(abs2, S0.P[1][zs.idxN, :]; dims=2)))
rms(g) = sqrt(mean(sum(abs2, g; dims=1)))
println("sigma=$sig D=$D gN=$gN |gin| $(rms(gin)/gN)  |grm| $(rms(grm)/gN)  [$(join(ARGS[3:end], ' '))]")
S = mk(; mesh_factor=parse(Int, get(kw, "mf", "2")), assign=Symbol(get(kw, "assign", "pcs")),
       image_mesh=parse(Int, get(kw, "imgmesh", "48")), image_correction=get(kw, "img", "1") == "1",
       l_max=parse(Int, get(kw, "lmax", "24")), shapes=S0.shapes)
_, _, info = ZL.far_field(S, D)
for (nm, a, g0) in (("direct   ", info.a_direct, nothing), ("direct+img", info.a_direct .+ info.a_img, gin), ("remainder ", info.a_rem, grm))
    g0 === nothing && continue
    d = vec(sqrt.(sum(abs2, ZL.eval_accel(a, pts) .- g0; dims=1)))
    @printf("  %s  max %.2e rms %.2e (units gN)\n", nm, maximum(d) / gN, sqrt(mean(d .^ 2)) / gN)
end
