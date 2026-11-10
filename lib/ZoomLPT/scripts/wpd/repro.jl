# WP-E's T1 F-only geometry: Np=64, L=64, R_N=0.25L, w=0.16L, t=4h; 1500 zone-N targets incl. the edge.
# usage: julia -t 16 --project=lib/ZoomLPT/test repro.jl <sigma> <D> [key=val ...]   (kw: assign, mf, img, imgmesh, lmax, rproj)
using Serialization, ZoomLPT, DiscoDJNative, SpecialFunctions, Statistics, LinearAlgebra, Random, FFTW, Printf
const ZL = ZoomLPT
include(joinpath(@__DIR__, "ewald_thr.jl"))
const NMAX = 12
sig = parse(Float64, ARGS[1]); D = parse(Float64, ARGS[2])
kw = Dict(split(a, "=")[1] => split(a, "=")[2] for a in ARGS[3:end])
Np = 64; L = 64.0; h = L / Np
pk(k) = 40.0 * (k / 0.3)^(-1.5) * exp(-(k / 3.0)^2)
f0 = ZL.linear_field_from_seed(Np, L, pk; seed=3)
f = ZL.linear_field(f0.delta .* (sig / std(f0.delta)); L)
q_c = fill(L / 2, 3)
function mk(; shapes=nothing, kws...)
    ZL.ZoomSetup(f; q_c, R_N=0.25L, w=0.16L, t=4h, order=3, l_max=parse(Int, get(kw, "lmax", "24")),
                 mesh_factor=parse(Int, get(kw, "mf", "2")), assign=Symbol(get(kw, "assign", "pcs")),
                 image_correction=get(kw, "img", "1") == "1", image_mesh=parse(Int, get(kw, "imgmesh", "48")),
                 deconv=get(kw, "deconv", "0") == "1", R_proj=parse(Float64, get(kw, "rproj", "0")), shapes=shapes, kws...)
end
S = mk(); zs = S.zs
xc, _, _ = ZL.frame_center(S, D); shiftv = xc .- zs.q_c
Ψn = ZL.displacement(S.shapes, zs.idxN, D)
rng = MersenneTwister(5)
sel = sort(randperm(rng, length(zs.idxN))[1:1500])
pts = (zs.q[:, zs.idxN] .+ Ψn)[:, sel] .- xc
rr = vec(sqrt.(sum(abs2, pts; dims=1)))
Ψ = ZL.displacement(S.shapes, zs.idxF, D)
Qb = 4π * ZL.TaperProfile(zs.R_S, zs.t).Q
function ref_F()
    gF = ewald_accel(zs.q[:, zs.idxF] .+ Ψ, zs.V .* zs.wF, pts .+ xc, L; nmax=NMAX)
    gpt = ewald_accel(reshape(xc, 3, 1), [Qb], pts .+ xc, L; nmax=NMAX)
    giso = -Qb .* pts ./ (4π .* reshape(rr, 1, :) .^ 3)
    return gF .- pts ./ 3 .+ (gpt .- giso)
end
cache = "/zpool/nvme/data/tabel_scratch/zoomlpt/wpD/refcacheF12_$(sig)_$(D).jls"
if isfile(cache)
    gref, gfull = deserialize(cache)
else
    gref = ref_F()
end
if !isfile(cache); serialize(cache, (gref, nothing)); end
# The mean-dropped periodic reference of (F + W_S - 1) carries a LINEAR background g = dQ x/(3 L^3), dQ = sum_F V w_F - (L^3 - Q_b)
# (lattice vs analytic mass); a harmonic table cannot (and, together with the equal and opposite N+S term of the isolated zoom
# solve, should not) contain it.  Remove it from the reference.
dQF = sum(zs.V .* zs.wF) - (L^3 - Qb)
gref = gref .- dQF .* pts ./ (3L^3)
println("dQ_F = $dQF  -> linear term at R_N: $(dQF * zs.R_N / (3L^3))")
rms(g) = sqrt(mean(sum(abs2, g; dims=1)))
# scale: linear-theory force on zone-N elements, g = D psi_1 (psi_1 = -grad lap^-1 delta), the D-time force at leading order
gN = D * sqrt(mean(sum(abs2, S.P[1][zs.idxN, :]; dims=2)))
println("sigma=$sig D=$D  rms g_N(=D*rms psi_1)=$gN  rms g_F=$(rms(gref))  [$(join(ARGS[3:end], ' '))]")
alm, Rv, info = ZL.far_field(S, D)
g = ZL.eval_accel(alm, pts)
dg = g .- gref; en = vec(sqrt.(sum(abs2, dg; dims=1)))
@printf("TOTAL max %.2e rms %.2e (units rms g_N) abs max %.2e rms %.2e rms ref %.2e | Rproj %.1f Rzero %.1f\n", maximum(en) / gN, sqrt(mean(en .^ 2)) / gN, maximum(en), sqrt(mean(en .^ 2)), rms(gref), info.R_proj, info.R_zero)
for (a, b) in ((0, .25), (.25, .5), (.5, .75), (.75, .9), (.9, 1.01))
    m = (rr ./ zs.R_N .>= a) .& (rr ./ zs.R_N .< b)
    any(m) && @printf("  r/R_N in [%.2f,%.2f): n=%4d max %.2e rms %.2e\n", a, b, count(m), maximum(en[m]) / gN, sqrt(mean(en[m] .^ 2)) / gN)
end
# per-l least-squares decomposition of dg at the target points (l<=12), rms contribution at r=R_N in units rms g_N
lm = 12; nb = (lm + 1)^2
A = zeros(3 * length(rr), nb)
for i in 1:nb
    e = zeros(nb); e[i] = 1
    A[:, i] = vec(ZL.eval_accel(vcat(e, zeros((24 + 1)^2 - nb)), pts))
end
coef = A \ vec(dg)
edge = zeros(3, 400); for i in 1:400; v = randn(rng, 3); edge[:, i] = zs.R_N .* v ./ norm(v); end
print("  per-l rms of fitted error at r=R_N / rms g_N:")
for l in 1:lm
    c = zeros((24 + 1)^2); idx = (l^2+1):((l+1)^2); c[idx] .= coef[idx]
    @printf(" l%d:%.1e", l, rms(ZL.eval_accel(c, edge)) / gN)
end
println()
mdg = vec(mean(dg; dims=2))
println("  mean dg vector (abs): ", mdg, "  |mean|/gN = ", norm(mdg) / gN, "  rms(dg - mean)/gN = ", sqrt(mean(sum(abs2, dg .- mdg; dims=1))) / gN)
