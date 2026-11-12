# P6b Task 1 re-check: ADR-0007 T1 F-only geometry (scripts/wpd/repro.jl: Np = 64, L = 64, R_N = 0.25 L, w = 0.16 L, t = 4h, 3LPT, l_max = 24) against the
# cached Ewald reference, far field WITHOUT and WITH the lattice subtraction.   usage: julia -t 8 --project=lib/ZoomLPT/test t1_ewald_lattice.jl <sigma> <D> [mesh_factor=3]  (repro.jl used the even mesh_factor 2, which its own warning calls bad: elements sit on mesh nodes)
# FINDING of run 1 (recorded in P6b_P4a.md): against the DISCRETE Ewald reference (the particles of the parent N-body) the subtraction RAISES the error from 3e-6 to 8.5e-5 rms g_N,
# because the unperturbed discrete F-lattice has a real far field of 3.4e-4 g_N in this geometry (4-cell taper, point-mass lattice), which both the generator and the discrete reference
# contain.  For a continuum universe (the nested/MUSIC case) that field is a discreteness artifact, and removing it is the purpose.  The consistent test therefore compares the
# subtracted table with the Ewald reference of the PERTURBED lattice minus the Ewald field of the UNPERTURBED lattice (same sources translated to the same frame position).
# Criterion (frozen before run 2): total error of (generator - generator_lattice) against (Ewald_perturbed - Ewald_unperturbed) <= max(1.2 x the error of the unsubtracted generator
# against Ewald_perturbed, 2e-5) in rms g_N units (max and rms).
using Serialization, ZoomLPT, DiscoDJNative, SpecialFunctions, Statistics, LinearAlgebra, Random, FFTW, Printf
const ZL = ZoomLPT
include(joinpath(@__DIR__, "..", "wpd", "ewald_thr.jl"))
sig = parse(Float64, ARGS[1]); D = parse(Float64, ARGS[2]); mf = length(ARGS) >= 3 ? (occursin(".", ARGS[3]) ? parse(Float64, ARGS[3]) : parse(Int, ARGS[3])) : 3
Np = 64; L = 64.0; h = L / Np
pk(k) = 40.0 * (k / 0.3)^(-1.5) * exp(-(k / 3.0)^2)
f0 = ZL.linear_field_from_seed(Np, L, pk; seed=3)
f = ZL.linear_field(f0.delta .* (sig / std(f0.delta)); L)
q_c = fill(L / 2, 3)
S = ZL.ZoomSetup(f; q_c, R_N=0.25L, w=0.16L, t=4h, order=3, l_max=24, mesh_factor=mf, assign=:pcs, image_correction=true, image_mesh=48, deconv=false, R_proj=0.0)
zs = S.zs
xc, _, _ = ZL.frame_center(S, D)
Ψn = ZL.displacement(S.shapes, zs.idxN, D)
rng = MersenneTwister(5)
sel = sort(randperm(rng, length(zs.idxN))[1:1500])
pts = (zs.q[:, zs.idxN] .+ Ψn)[:, sel] .- xc
rr = vec(sqrt.(sum(abs2, pts; dims=1)))
Qb = 4π * ZL.TaperProfile(zs.R_S, zs.t).Q
cache = "/zpool/nvme/data/tabel_scratch/zoomlpt/wpD/refcacheF12_$(sig)_$(D).jls"
isfile(cache) || error("no cached Ewald reference $cache (run scripts/wpd/repro.jl $sig $D first)")
gref, _ = deserialize(cache)
dQF = sum(zs.V .* zs.wF) - (L^3 - Qb)
gref = gref .- dQF .* pts ./ (3L^3)
gN = D * sqrt(mean(sum(abs2, S.P[1][zs.idxN, :]; dims=2)))
# Ewald field of the UNPERTURBED lattice translated to the frame position (cavity centred on x_c), same recipe as ref_F in scripts/wpd/repro.jl
shiftv = xc .- zs.q_c
cache0 = "/zpool/nvme/data/tabel_scratch/deepzoom/p6b/ewald_unperturbed_$(sig)_$(D).jls"
if isfile(cache0)
    gref0 = deserialize(cache0)
else
    gF0 = ewald_accel(zs.q[:, zs.idxF] .+ shiftv, zs.V .* zs.wF, pts .+ xc, L; nmax=12)
    gpt0 = ewald_accel(reshape(xc, 3, 1), [Qb], pts .+ xc, L; nmax=12)
    giso0 = -Qb .* pts ./ (4π .* reshape(rr, 1, :) .^ 3)
    gref0 = gF0 .- pts ./ 3 .+ (gpt0 .- giso0)
    gref0 = gref0 .- dQF .* pts ./ (3L^3)
    serialize(cache0, gref0)
end
alm, Rv, info = ZL.far_field(S, D)
alm_lat, _, infl = ZL.far_field_lattice(S, D)
function rep(name, a, gr=gref)
    g = ZL.eval_accel(a, pts); en = vec(sqrt.(sum(abs2, g .- gr; dims=1)))
    @printf("%-22s max %.3e rms %.3e (units rms g_N = %.4e)\n", name, maximum(en) / gN, sqrt(mean(en .^ 2)) / gN, gN)
    return maximum(en) / gN, sqrt(mean(en .^ 2)) / gN
end
println("T1 geometry sigma=$sig D=$D mesh_factor=$mf, Ewald nmax 12 (cached)")
e0 = rep("no subtraction", alm)
e1d = rep("subtracted vs discrete", alm .- alm_lat)                       # expected to be worse by the lattice field
e1 = rep("subtracted vs (E-E0)", alm .- alm_lat, gref .- gref0)
@printf("Ewald field of the unperturbed lattice at the zone-N points: rms %.3e g_N;  generator lattice field vs it: rms diff %.3e g_N\n", sqrt(mean(sum(abs2, gref0; dims=1))) / gN,
        sqrt(mean(sum(abs2, ZL.eval_accel(alm_lat, pts) .- gref0; dims=1))) / gN)
gl = ZL.eval_accel(alm_lat, pts)
@printf("far field of the unperturbed lattice at the zone-N points: max %.3e rms %.3e (units rms g_N)\n", maximum(vec(sqrt.(sum(abs2, gl; dims=1)))) / gN, sqrt(mean(sum(abs2, gl; dims=1))) / gN)
ok = e1[1] <= max(1.2 * e0[1], 2e-5) && e1[2] <= max(1.2 * e0[2], 2e-5)
println(ok ? "PASS: no degradation" : "FAIL: degradation")
